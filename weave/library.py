from __future__ import annotations

import json
import math
import threading
import time
import warnings
from collections import Counter
from dataclasses import dataclass

from workspace import DATASETS, operators

from .graph import Node, Workflow, digest, encode


ELIGIBLE = """
    AND w.status='T' AND NOT coalesce(w.fallback_only,false)
    AND ($ops IS NULL OR NOT EXISTS {
        MATCH (w)-[:ROOT]->(:WeaveOp)-[:DEPENDS_ON*0..]->(n:WeaveOp)
        WHERE NOT n.op_name IN $ops
    })
"""


@dataclass
class Candidate:
    id: str
    workflow: Workflow
    similarity: float
    avg_score: float | None
    avg_latency: float | None
    default: bool = False
    avg_cost: float | None = None
    profile: str | None = None
    model: str | None = None
    optimizer_model: str | None = None

    def check_model(self, model):
        if not isinstance(model, str):
            return
        if not self.model:
            warnings.warn(f"Workflow {self.id} has no recorded source model. Reusing it with {model}.")
        elif self.model != model:
            warnings.warn(
                f"Workflow {self.id} was designed for {self.model} (optimizer: {self.optimizer_model or self.model}). "
                f"It may not suit {model}. Consider recalibrating or using a separate namespace."
            )


def select(candidates, profile=None):
    scored = [c for c in candidates if c.avg_score is not None]
    if not scored:
        return candidates[0] if candidates else None
    floor = max(c.avg_score for c in scored) - 0.02
    eligible = [c for c in scored if c.avg_score >= floor]
    if profile and len(eligible) > 1:
        if all(c.profile == profile and c.avg_cost is not None for c in eligible):
            return min(eligible, key=lambda c: (c.avg_cost, -c.avg_score))
        warnings.warn("Incomplete or incompatible cost history. Using latency for this candidate group.")
    return min(
        eligible,
        key=lambda c: (float("inf") if c.avg_latency is None else c.avg_latency, -c.avg_score),
    )


def coverage_threshold(trials, centers):
    positives = Counter()
    negatives = Counter()
    for workflow, query, solved in trials:
        if workflow not in centers:
            continue
        vector, hits = centers[workflow]
        if hits <= int(solved):
            continue
        if solved:
            vector = [v * hits - q for v, q in zip(vector, query, strict=True)]
        norm = math.hypot(*vector) * math.hypot(*query)
        if norm == 0:
            continue
        cosine = sum(v * q for v, q in zip(vector, query, strict=True)) / norm
        similarity = (1 + min(1.0, max(-1.0, cosine))) / 2
        counts = positives if solved else negatives
        counts[similarity] += 1

    total_pos, total_neg = positives.total(), negatives.total()
    cutoff, previous = 0.0, 0.0
    best = separation = 0
    for similarity in sorted(positives.keys() | negatives.keys()):
        if separation > best:
            cutoff = (previous + similarity) / 2
            best = separation
        separation += negatives[similarity] * total_pos - positives[similarity] * total_neg
        previous = similarity
    return cutoff


def victims(rows, count):
    if count <= 0 or not rows:
        return []
    fields = ["avg_score", "avg_latency", "hits", "last_used"]
    bounds = {}
    for field in fields:
        values = [r[field] for r in rows if r[field] is not None]
        if values:
            bounds[field] = min(values), max(values)

    def utility(row):
        def norm(field, missing=0):
            if row[field] is None:
                return missing
            low, high = bounds[field]
            return (row[field] - low) / (high - low) if low < high else 1

        return (
            norm("avg_score") - 0.35 * norm("avg_latency", 1) + 0.1 * norm("hits") + 0.05 * norm("last_used")
        )

    return sorted(rows, key=utility)[:count]


class Library:
    def __init__(self, driver, dataset, database="neo4j", max_active=10000, reserve=0, headroom=None):
        self.model = self.optimizer_model = self.profile = None
        self.driver = driver
        self._write_lock = threading.Lock()
        self.dataset = dataset
        name = dataset.rsplit(".", 1)[-1]
        self.ops = list(operators(name).PROMPTS) if name in DATASETS else None
        self.database = database
        self.max_active = max_active
        self.reserve = reserve
        self.headroom = headroom
        if max_active < 2:
            raise ValueError("Capacity must include the default and at least one workflow")

    def _run(self, write, fn, *args):
        with self.driver.session(database=self.database) as session:
            if write:
                with self._write_lock:
                    return session.execute_write(fn, *args)
            return session.execute_read(fn, *args)

    def initialize(self):
        for query in (
            "CREATE CONSTRAINT weave_hash IF NOT EXISTS FOR (n:WeaveOp) REQUIRE n.hash IS UNIQUE",
            "CREATE CONSTRAINT weave_id IF NOT EXISTS FOR (w:WeaveWorkflow) REQUIRE w.id IS UNIQUE",
            """CREATE VECTOR INDEX weave_vectors IF NOT EXISTS FOR (w:WeaveActive) ON w.vector
               OPTIONS {indexConfig: {`vector.dimensions`:384, `vector.similarity_function`:'cosine'}}""",
        ):
            self._run(True, lambda tx: tx.run(query).consume())
        self._run(False, lambda tx: tx.run("CALL db.awaitIndex('weave_vectors', 120)").consume())

    def insert(self, workflow, vector, default=False, fallback_only=False):
        if self.ops is not None and any(n.op not in self.ops for n in workflow.nodes.values()):
            raise ValueError(f"Workflow contains an unavailable operator for {self.dataset}")
        if len(vector) != 384:
            raise ValueError("Expected a 384-dimensional embedding")
        wid = self.dataset + ":" + ("cot" if default else digest(workflow.roots))
        nodes = [
            dict(hash=k, op=n.op, layer=n.layer, params=encode(n.params), inputs=list(n.inputs))
            for k, n in workflow.nodes.items()
        ]
        estimate = len(encode(nodes).encode()) + 8 * len(vector)
        free = self.headroom() if self.headroom else None
        pressure = max(0, self.reserve + estimate - free) if free is not None else 0

        def write(tx):
            if not default and len(nodes) == 1 and nodes[0]["op"] == "CoT":
                existing = tx.run(
                    """MATCH (w:WeaveActive {id:$id})-[:ROOT]->(:WeaveOp {hash:$root})
                       WHERE NOT coalesce(w.fallback_only,false)
                       RETURN w.id AS id""",
                    id=self.dataset + ":cot",
                    root=workflow.roots[0],
                ).single()
                if existing:
                    return existing["id"]
            tx.run(
                """UNWIND $nodes AS item
                   MERGE (n:WeaveOp {hash:item.hash})
                   ON CREATE SET n:OpNode, n.op_name=item.op, n.layer=item.layer, n.params=item.params,
                       n.arity=size(item.inputs)""",
                nodes=nodes,
            ).consume()
            tx.run(
                """UNWIND $nodes AS item
                   MATCH (n:WeaveOp {hash:item.hash})
                   UNWIND range(0, size(item.inputs)-1) AS i
                   MATCH (p:WeaveOp {hash:item.inputs[i]})
                   MERGE (n)-[:DEPENDS_ON {position:i}]->(p)""",
                nodes=nodes,
            ).consume()
            tx.run(
                """MERGE (w:WeaveWorkflow {id:$id})
                   ON CREATE SET w:Workflow, w.dataset=$dataset, w.vector=$vector,
                       w.hits=0, w.trials=0, w.last_used=$now, w.pinned=$pinned, w.bytes=$size,
                       w.model=$model, w.optimizer_model=$optimizer_model
                   SET w:WeaveActive, w.status='T'
                   SET w.fallback_only=$fallback_only
                   WITH w OPTIONAL MATCH (w)-[old:ROOT]->() DELETE old
                   WITH DISTINCT w UNWIND range(0,size($roots)-1) AS i
                   MATCH (n:WeaveOp {hash:$roots[i]})
                   CREATE (w)-[:ROOT {position:i}]->(n)""",
                id=wid,
                dataset=self.dataset,
                vector=vector,
                now=time.time(),
                pinned=default,
                fallback_only=fallback_only,
                size=estimate,
                model=self.model,
                optimizer_model=self.optimizer_model,
                roots=list(workflow.roots),
            ).consume()
            count = tx.run(
                "MATCH (w:WeaveActive {dataset:$dataset}) RETURN count(w) AS n", dataset=self.dataset
            ).single()["n"]
            if count > self.max_active or pressure:
                self._compact(tx, count - self.max_active, pressure, wid)
            return wid

        return self._run(True, write)

    @staticmethod
    def _load(tx, wid, similarity=0.0):
        meta = tx.run(
            """MATCH (w:WeaveActive {id:$id})-[r:ROOT]->(n:WeaveOp)
               WITH w,r,n ORDER BY r.position RETURN w{.avg_score,.avg_latency,.pinned,.avg_cost,.profile,.model,.optimizer_model} AS meta,
                       collect(n.hash) AS roots, collect(n) AS outputs""",
            id=wid,
        ).single()
        if not meta:
            return None
        if all(n.get("arity") == 0 for n in meta["outputs"]):
            result = [{"n": n, "inputs": []} for n in meta["outputs"]]
        else:
            result = tx.run(
                """MATCH (:WeaveActive {id:$id})-[:ROOT]->(:WeaveOp)-[:DEPENDS_ON*0..]->(n:WeaveOp)
                   WITH DISTINCT n OPTIONAL MATCH (n)-[d:DEPENDS_ON]->(p:WeaveOp)
                   WITH n,d,p ORDER BY d.position
                   RETURN n, collect(p.hash) AS inputs ORDER BY n.layer, n.hash""",
                id=wid,
            )
        nodes = []
        for row in result:
            n = row["n"]
            node = Node(n["op_name"], n["layer"], json.loads(n["params"]), tuple(row["inputs"]))
            if node.key != n["hash"]:
                raise ValueError(f"Corrupt dependency list for {n['hash']}")
            nodes.append(node)
        w = meta["meta"]
        return Candidate(
            wid,
            Workflow(nodes, meta["roots"]),
            similarity,
            w.get("avg_score"),
            w.get("avg_latency"),
            w["pinned"],
            w.get("avg_cost"), w.get("profile"), w.get("model"), w.get("optimizer_model"),
        )

    def default(self):
        result = self._run(False, self._load, self.dataset + ":cot")
        if not result:
            raise RuntimeError(f"Initialize the {self.dataset} library first")
        return result

    def initial_candidates(self):
        return self.active_candidates(untried=True)

    def active_candidates(self, untried=False):
        def read(tx):
            rows = tx.run(
                "MATCH (w:WeaveActive) WHERE w.dataset=$dataset" + ELIGIBLE
                + "RETURN w.id AS id, w.trials AS trials ORDER BY id",
                dataset=self.dataset,
                ops=self.ops,
            ).data()
            if untried and (len(rows) < 2 or any(r["trials"] for r in rows)):
                return []
            return [self._load(tx, r["id"]) for r in rows]

        return self._run(False, read)

    def calibrate(self, trials):
        def read(tx):
            rows = tx.run(
                "MATCH (w:WeaveActive) WHERE w.dataset=$dataset" + ELIGIBLE
                + "RETURN w.id AS id, w.vector AS vector, w.hits AS hits",
                dataset=self.dataset,
                ops=self.ops,
            )
            return {r["id"]: (r["vector"], r["hits"]) for r in rows}

        return coverage_threshold(trials, self._run(False, read))

    def search(self, vector, k=5, min_similarity=0.0):
        def retrieve(tx):
            rows = tx.run(
                """CALL db.index.vector.queryNodes('weave_vectors', $k, $v)
                   YIELD node AS w, score
                   WHERE w.dataset=$dataset""" + ELIGIBLE
                + "RETURN w.id AS id, score ORDER BY score DESC, id",
                dataset=self.dataset,
                ops=self.ops,
                k=k,
                v=vector,
            ).data()
            if len(rows) < k:
                rows = tx.run(
                    "MATCH (w:WeaveActive) WHERE w.dataset=$dataset" + ELIGIBLE
                    + "RETURN w.id AS id, vector.similarity.cosine(w.vector,$v) AS score "
                    "ORDER BY score DESC, id LIMIT $k",
                    dataset=self.dataset,
                    ops=self.ops,
                    k=k,
                    v=vector,
                ).data()
            return [self._load(tx, r["id"], r["score"]) for r in rows if r["score"] >= min_similarity]

        return self._run(False, retrieve)

    def min_similarity(self):
        def read(tx):
            record = tx.run(
                "MATCH (w:WeaveActive {id:$id}) RETURN w.min_similarity AS cutoff",
                id=self.dataset + ":cot",
            ).single()
            return (record["cutoff"] or 0.0) if record else 0.0

        return self._run(False, read)

    def replace_history(self, history, min_similarity=0.0):
        def write(tx):
            rows = tx.run(
                "MATCH (w:WeaveActive) WHERE w.dataset=$dataset" + ELIGIBLE + "RETURN w.id AS id",
                dataset=self.dataset,
                ops=self.ops,
            )
            if not history or {r["id"] for r in rows} != set(history):
                raise ValueError("Active workflow set changed during calibration")
            result = tx.run(
                """UNWIND $rows AS r
                   MATCH (w:WeaveActive {id:r.id, dataset:$dataset})
                   SET w.trials=r.trials, w.hits=r.hits, w.avg_score=r.score,
                       w.avg_cost=r.cost, w.profile=$profile, w.avg_latency=r.latency, w.vector=coalesce(r.vector,w.vector)
                   RETURN count(w) AS updated""",
                dataset=self.dataset,
                profile=self.profile,
                rows=[dict(id=wid, **stats) for wid, stats in history.items()],
            ).single()
            if result["updated"] != len(history):
                raise ValueError("Incomplete history update")
            saved = tx.run(
                "MATCH (w:WeaveActive {id:$id}) SET w.min_similarity=$cutoff RETURN w.id",
                id=self.dataset + ":cot",
                cutoff=min_similarity,
            ).single()
            if saved is None:
                raise ValueError("Missing default workflow")

        self._run(True, write)

    def record(self, wid, score, latency, vector, success, cost=None):
        def update(tx):
            tx.run(
                """MATCH (w:WeaveActive {id:$id, dataset:$dataset})
                   SET w.trials=w.trials+1, w.last_used=$now
                   WITH w, toFloat(w.trials) AS t, toFloat(w.hits) AS k
                   SET w.avg_score=(coalesce(w.avg_score,0)*(t-1)+$score)/t,
                       w.avg_latency=(coalesce(w.avg_latency,0)*(t-1)+$latency)/t,
                       w.avg_cost=CASE WHEN t=1 THEN $cost WHEN w.profile=$profile
                           THEN (w.avg_cost*(t-1)+$cost)/t ELSE null END
                   SET w.profile=$profile
                   FOREACH (_ IN CASE WHEN $success THEN [1] ELSE [] END |
                       SET w.vector=[i IN range(0,383) | (k*w.vector[i]+$vector[i])/(k+1)],
                           w.hits=w.hits+1)""",
                dataset=self.dataset,
                id=wid,
                score=score,
                latency=latency,
                vector=vector,
                success=success,
                cost=cost,
                profile=self.profile,
                now=time.time(),
            ).consume()

        self._run(True, update)

    def delete(self, wid):
        def deactivate(tx):
            return tx.run(
                """MATCH (w:WeaveActive {id:$id,dataset:$dataset,pinned:false})
                   REMOVE w:WeaveActive SET w.status='F' RETURN count(w) AS n""",
                dataset=self.dataset,
                id=wid,
            ).single()["n"]

        return self._run(True, deactivate)

    def compact(self, evict=0):
        return self._run(True, self._compact, evict, 0, "")

    def _compact(self, tx, count, pressure, protected):
        rows = tx.run(
            """MATCH (w:WeaveActive {dataset:$dataset,pinned:false}) WHERE w.id <> $protected
               RETURN w.id AS id,w.avg_score AS avg_score,w.avg_latency AS avg_latency,
                      w.hits AS hits,w.last_used AS last_used,w.bytes AS bytes""",
            dataset=self.dataset,
            protected=protected,
        ).data()
        ids = []
        for row in victims(rows, len(rows)):
            if len(ids) >= count and pressure <= 0:
                break
            ids.append(row["id"])
            pressure -= row["bytes"]
        removed = tx.run(
            """MATCH (w:WeaveWorkflow {dataset:$dataset})
               WHERE w.status='F' OR w.id IN $ids DETACH DELETE w RETURN count(*) AS n""",
            dataset=self.dataset,
            ids=ids,
        ).single()["n"]
        garbage = tx.run(
            """MATCH (n:WeaveOp) WHERE NOT EXISTS {
                MATCH (:WeaveActive)-[:ROOT]->(:WeaveOp)-[:DEPENDS_ON*0..]->(n)
               } DETACH DELETE n RETURN count(*) AS n"""
        ).single()["n"]
        return {"workflows": removed, "nodes": garbage}
