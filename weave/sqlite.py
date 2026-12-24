import json
import math
import sqlite3
import threading
import time

from .graph import Workflow, digest, encode
from .library import Candidate, coverage_threshold, victims
from workspace import operators


class SQLiteLibrary:
    def __init__(self, path, dataset, max_active=10000):
        if max_active < 2:
            raise ValueError("Capacity must include the default and at least one workflow")
        self.dataset = dataset
        self.max_active = max_active
        self.model = self.optimizer_model = self.profile = None
        self.ops = set(operators(dataset.rsplit(".", 1)[-1]).PROMPTS)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self.db.row_factory = sqlite3.Row
        self.initialize()

    def close(self):
        self.db.close()

    def initialize(self):
        with self.lock, self.db:
            self.db.execute("""
                CREATE TABLE IF NOT EXISTS workflows (
                    id TEXT PRIMARY KEY, dataset TEXT NOT NULL, graph TEXT NOT NULL, vector TEXT NOT NULL,
                    pinned INTEGER NOT NULL, fallback_only INTEGER NOT NULL, active INTEGER DEFAULT 1,
                    hits INTEGER DEFAULT 0, trials INTEGER DEFAULT 0, last_used REAL NOT NULL,
                    avg_score REAL, avg_latency REAL, avg_cost REAL, profile TEXT, cutoff REAL DEFAULT 0,
                    model TEXT, optimizer_model TEXT
                )
            """)

    def insert(self, workflow, vector, default=False, fallback_only=False):
        if len(vector) != 384:
            raise ValueError("Expected a 384-dimensional embedding")
        if any(n.op not in self.ops for n in workflow.nodes.values()):
            raise ValueError(f"Workflow contains an unavailable operator for {self.dataset}")
        wid = self.dataset + ":" + ("cot" if default else digest(workflow.roots))
        graph = workflow.jsonl()
        with self.lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if not default and self.db.execute(
                "SELECT 1 FROM workflows WHERE dataset=? AND pinned AND active AND NOT fallback_only AND graph=?",
                (self.dataset, graph),
            ).fetchone():
                return self.dataset + ":cot"
            self.db.execute("""
                INSERT INTO workflows(id,dataset,graph,vector,pinned,fallback_only,last_used,model,optimizer_model)
                VALUES(?,?,?,?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET active=1, fallback_only=excluded.fallback_only,
                    graph=excluded.graph
            """, (wid, self.dataset, graph, encode(vector), default, fallback_only, time.time(),
                  self.model, self.optimizer_model))
            count = self.db.execute(
                "SELECT count(*) FROM workflows WHERE dataset=? AND active", (self.dataset,)
            ).fetchone()[0]
            if count > self.max_active:
                self._compact(count - self.max_active, wid)
        return wid

    def _rows(self):
        rows = self.db.execute(
            "SELECT * FROM workflows WHERE dataset=? AND active AND NOT fallback_only ORDER BY id", (self.dataset,)
        )
        for row in rows:
            graph = Workflow.parse(row["graph"])
            if all(n.op in self.ops for n in graph.nodes.values()):
                yield row, graph

    @staticmethod
    def _candidate(row, graph, similarity=0):
        return Candidate(row["id"], graph, similarity, row["avg_score"], row["avg_latency"], bool(row["pinned"]),
                         row["avg_cost"], row["profile"], row["model"], row["optimizer_model"])

    def default(self):
        with self.lock:
            row = self.db.execute(
                "SELECT * FROM workflows WHERE dataset=? AND pinned AND active", (self.dataset,)
            ).fetchone()
            if not row:
                raise RuntimeError(f"Initialize the {self.dataset} library first")
            return self._candidate(row, Workflow.parse(row["graph"]))

    def active_candidates(self, untried=False):
        with self.lock:
            rows = list(self._rows())
            if untried and (len(rows) < 2 or any(r["trials"] for r, _ in rows)):
                return []
            return [self._candidate(r, g) for r, g in rows]

    def initial_candidates(self):
        return self.active_candidates(untried=True)

    def search(self, vector, k=5, min_similarity=0.0):
        norm = math.hypot(*vector)
        results = []
        with self.lock:
            for row, graph in self._rows():
                center = json.loads(row["vector"])
                scale = norm * math.hypot(*center)
                dot = sum(x * y for x, y in zip(vector, center, strict=True))
                similarity = (1 + max(-1, min(1, dot / scale))) / 2 if scale else 0
                if similarity >= min_similarity:
                    results.append(self._candidate(row, graph, similarity))
        return sorted(results, key=lambda c: (-c.similarity, c.id))[:k]

    def record(self, wid, score, latency, vector, success, cost=None):
        with self.lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.db.execute(
                "SELECT * FROM workflows WHERE dataset=? AND id=? AND active", (self.dataset, wid)
            ).fetchone()
            if not row:
                return
            n, hits = row["trials"], row["hits"]

            def average(field, value):
                return ((row[field] or 0) * n + value) / (n + 1)

            center = row["vector"]
            if success:
                center = encode([(v * hits + q) / (hits + 1)
                                 for v, q in zip(json.loads(center), vector, strict=True)])
            valid = not n or (row["profile"] == self.profile and row["avg_cost"] is not None)
            avg_cost = average("avg_cost", cost) if valid and cost is not None else None
            self.db.execute("""
                UPDATE workflows SET trials=?, hits=?, last_used=?, vector=?, avg_score=?, avg_latency=?,
                    avg_cost=?, profile=? WHERE id=?
            """, (n + 1, hits + int(success), time.time(), center, average("avg_score", score),
                  average("avg_latency", latency), avg_cost, self.profile, wid))

    def calibrate(self, trials):
        with self.lock:
            centers = {r["id"]: (json.loads(r["vector"]), r["hits"]) for r, _ in self._rows()}
        return coverage_threshold(trials, centers)

    def min_similarity(self):
        with self.lock:
            row = self.db.execute("SELECT cutoff FROM workflows WHERE dataset=? AND pinned", (self.dataset,)).fetchone()
            return row[0] if row else 0.0

    def replace_history(self, history, min_similarity=0.0):
        with self.lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            if not history or {row["id"] for row, _ in self._rows()} != set(history):
                raise ValueError("Active workflow set changed during calibration")
            for wid, stats in history.items():
                center = encode(stats["vector"]) if stats["vector"] is not None else None
                self.db.execute("""
                    UPDATE workflows SET trials=?, hits=?, avg_score=?, avg_latency=?, avg_cost=?, profile=?,
                        vector=coalesce(?,vector) WHERE id=?
                """, (stats["trials"], stats["hits"], stats["score"], stats["latency"],
                      stats.get("cost"), self.profile, center, wid))
            if not self.db.execute(
                "UPDATE workflows SET cutoff=? WHERE dataset=? AND pinned", (min_similarity, self.dataset)
            ).rowcount:
                raise ValueError("Missing default workflow")

    def delete(self, wid):
        with self.lock, self.db:
            return self.db.execute(
                "UPDATE workflows SET active=0 WHERE dataset=? AND id=? AND active AND NOT pinned",
                (self.dataset, wid),
            ).rowcount

    def _compact(self, count, protected):
        rows = self.db.execute(
            "SELECT * FROM workflows WHERE dataset=? AND active AND NOT pinned AND id<>?",
            (self.dataset, protected),
        ).fetchall()
        removed = self.db.execute("DELETE FROM workflows WHERE dataset=? AND NOT active", (self.dataset,)).rowcount
        for row in victims(rows, count):
            removed += self.db.execute("DELETE FROM workflows WHERE id=?", (row["id"],)).rowcount
        return {"workflows": removed, "nodes": 0}

    def compact(self, evict=0):
        with self.lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            return self._compact(evict, "")
