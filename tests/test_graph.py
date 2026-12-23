import unittest

from weave.graph import Node, Workflow
from weave.library import Candidate, coverage_threshold, select, victims
from weave.operators import Registry


class GraphTests(unittest.TestCase):
    def test_coverage_excludes_own_hit(self):
        centers = {"pair": ([0.5, 0.5], 2), "single": ([1, 0], 1)}
        trials = [("pair", [1, 0], True), ("pair", [-1, -1], False),
                  ("single", [1, 0], True), ("removed", [1, 0], False)]
        self.assertAlmostEqual(coverage_threshold(trials, centers), 0.25)
        self.assertEqual(coverage_threshold(trials[:1], centers), 0)

    def test_coverage_does_not_split_ties(self):
        trials = [("a", [1, 0], True), ("a", [1, 0], False)]
        self.assertEqual(coverage_threshold(trials, {"a": ([1, 0], 2)}), 0)

    def setUp(self):
        self.a = Node("CoT", 1, {"temperature": 0}, ())
        self.b = Node("CoT", 1, {"temperature": 1}, ())
        self.c = Node("ScEnsemble", 2, {}, (self.b.key, self.a.key, self.b.key))
        self.d = Node("SelfRefine", 3, {}, (self.c.key,))
        self.graph = Workflow([self.d, self.c, self.b, self.a])

    def test_ordered_edges_roundtrip(self):
        other = Workflow.parse(self.graph.jsonl())
        self.assertEqual(other.nodes, self.graph.nodes)
        self.assertEqual(other.roots, self.graph.roots)
        self.assertNotEqual(self.c.key, Node("ScEnsemble", 2, {}, (self.a.key, self.b.key, self.b.key)).key)
        self.assertEqual(other.depth[self.a.key], 2)

    def test_aliases_are_local(self):
        left = Workflow.parse('{"Layer":1,"CoT":{"id":"1"}}')
        right = Workflow.parse('{"Layer":1,"CoT":{"id":"other"}}')
        self.assertEqual(left.roots, right.roots)

    def test_prune_earliest_maximum(self):
        pruned = self.graph.prune({self.d.key: 1, self.c.key: 1, self.b.key: 0.1})
        self.assertEqual(pruned.roots, (self.c.key,))
        self.assertEqual(set(pruned.nodes), {self.a.key, self.b.key, self.c.key})

    def test_unknown_dependencies_and_operators(self):
        with self.assertRaises(ValueError):
            Workflow.parse('{"Layer":1,"CoT":{"id":1,"inputs":["CoT@1#1"]}}')
        with self.assertRaises(ValueError):
            Registry("DROP").seed("Programmer")

    def test_selection(self):
        choices = [
            Candidate(str(i), self.graph, 1, s, t)
            for i, (s, t) in enumerate([(0.90, 10), (0.87, 1), (0.88, 5)])
        ]
        self.assertEqual(select(choices).id, "2")
        self.assertIsNone(select([]))

    def test_compaction_utility(self):
        rows = [
            dict(avg_score=s, avg_latency=t, hits=h, last_used=u)
            for s, t, h, u in [(0.1, 10, 0, 2), (0.9, 2, 3, 3)]
        ]
        self.assertEqual(victims(rows, 1), rows[:1])
