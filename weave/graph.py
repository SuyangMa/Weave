from __future__ import annotations

import hashlib
import json
from collections import Counter, deque
from dataclasses import dataclass
from typing import Mapping


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


@dataclass(frozen=True)
class Node:
    op: str
    layer: int
    params: dict
    inputs: tuple[str, ...]

    @property
    def key(self):
        return digest(dict(op_name=self.op, layer=self.layer, params=self.params, inputs=self.inputs))


class Workflow:
    def __init__(self, nodes, roots=None):
        self.nodes = {n.key: n for n in sorted(nodes, key=lambda n: n.layer)}
        parents = set()
        for n in self.nodes.values():
            for parent in n.inputs:
                if parent not in self.nodes or self.nodes[parent].layer >= n.layer:
                    raise ValueError("Inputs must refer to nodes in earlier layers")
                parents.add(parent)
        outputs = tuple(k for k in self.nodes if k not in parents)
        self.roots = tuple(roots) if roots is not None else outputs
        if not outputs or set(self.roots) != set(outputs):
            raise ValueError("Invalid workflow outputs")
        self.depth = dict.fromkeys(self.nodes, 0)
        for key, node in reversed(self.nodes.items()):
            for parent in node.inputs:
                self.depth[parent] = max(self.depth[parent], self.depth[key] + 1)

    @classmethod
    def parse(cls, jsonl, configure=None):
        rows = [json.loads(line) for line in jsonl.splitlines() if line.strip()]
        aliases = {}
        nodes = []
        for row in sorted(rows, key=lambda r: int(r["Layer"])):
            layer = int(row.pop("Layer"))
            if layer < 1 or not row:
                raise ValueError("Invalid layer")
            for op, spec in row.items():
                local_id = f"{op}@{layer}#{spec['id']}"
                if local_id in aliases:
                    raise ValueError(f"Duplicate node {local_id}")
                deps = spec.get("inputs", [])
                if not isinstance(deps, list) or any(d not in aliases for d in deps):
                    raise ValueError(f"Unknown dependency in {local_id}")
                params = {k: v for k, v in spec.items() if k not in ("id", "inputs")}
                if configure:
                    params = configure(op, params, len(deps))
                node = Node(op, layer, params, tuple(aliases[d] for d in deps))
                aliases[local_id] = node.key
                nodes.append(node)
        return cls(nodes)

    def jsonl(self):
        aliases = {}
        counts = Counter()
        lines = []
        for key, node in self.nodes.items():
            counts[node.layer, node.op] += 1
            index = str(counts[node.layer, node.op])
            aliases[key] = f"{node.op}@{node.layer}#{index}"
            spec = dict(node.params, id=index, inputs=[aliases[k] for k in node.inputs])
            lines.append(encode({"Layer": node.layer, node.op: spec}))
        return "\n".join(lines)

    def prune(self, scores: Mapping[str, float]):
        evaluable = [k for k in self.nodes if scores.get(k) is not None]
        if not evaluable:
            return self
        best = max(evaluable, key=scores.get)
        queue = deque([best])
        keep = {best}
        while queue:
            for parent in self.nodes[queue.popleft()].inputs:
                if parent not in keep:
                    keep.add(parent)
                    queue.append(parent)
        return Workflow([n for k, n in self.nodes.items() if k in keep])
