import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from benchmarks import DATASETS, Example, Query
from weave.evolution import Evolution, extend, extension_name, extensions
from weave.operators import Registry, SOURCES
from weave.runtime import Result, Trace, execute


class ExtensionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.query = Query("Find the sum")
        self.backend = SimpleNamespace(generate=AsyncMock())
        self.engine = SimpleNamespace(operators=SimpleNamespace(backend=self.backend))
        self.registry = Registry("MATH")

    async def propose(self, registry, workflow, name):
        self.backend.generate.return_value = json.dumps({"extension": name, "instruction": ""})
        trace = Trace(workflow, {}, 0)
        graph = await Evolution(self.engine, registry).propose(self.query, trace, 0, [])
        schema = self.backend.generate.call_args.kwargs["schema"]
        self.assertIn(name, schema["properties"]["extension"]["enum"])
        return graph

    async def test_reuse_source_once(self):
        for dataset in ("MATH", "DROP"):
            registry = Registry(dataset)
            source = registry.seed("MultiGenerateCoT")
            pair = await self.propose(registry, source, "SelfRefine")
            graph = await self.propose(registry, pair, "Reuse 1 (MultiGenerateCoT) + ScEnsemble")
            direct = extend(registry, pair, "MultiGenerateCoT", "ScEnsemble", "")
            self.assertEqual(direct.nodes, graph.nodes)
            graph = registry.parse(graph.jsonl())
            self.assertEqual(len(graph.nodes), 3)
            self.assertEqual(graph.nodes[graph.roots[0]].inputs, source.roots + pair.roots)
            self.assertEqual(graph.prune({graph.roots[0]: 1}).nodes, graph.nodes)
            calls = []

            async def run(node, depth, query, inputs):
                calls.append((node.op, inputs))
                return node.op

            trace = await execute(graph, self.query, SimpleNamespace(run=run))
            self.assertEqual(trace.answer, "ScEnsemble")
            self.assertEqual(calls, [
                ("MultiGenerateCoT", []),
                ("SelfRefine", ["MultiGenerateCoT"]),
                ("ScEnsemble", ["MultiGenerateCoT", "SelfRefine"]),
            ])

    async def test_additive_branch_from_initial_workflows(self):
        for dataset, initial in (("MATH", "Programmer"), ("MATH", "CoT"), ("DROP", "AnswerGenerate")):
            registry = Registry(dataset)
            seed = registry.seed(initial)
            graph = await self.propose(registry, seed, "MultiGenerateCoT + SelfRefine + ScEnsemble")
            self.assertEqual(len(graph.nodes), 4)
            vote = graph.nodes[graph.roots[0]]
            original, source, refined = vote.inputs
            self.assertEqual(original, seed.roots[0])
            self.assertEqual(graph.nodes[source].op, "MultiGenerateCoT")
            self.assertEqual(graph.nodes[refined].op, "SelfRefine")
            self.assertEqual(graph.nodes[refined].inputs, (source,))
            pair = graph.prune({refined: 1})
            triangle = await self.propose(registry, pair, "Reuse 1 (MultiGenerateCoT) + ScEnsemble")
            self.assertEqual(len(triangle.nodes), 3)
            self.assertEqual(triangle.nodes[triangle.roots[0]].inputs, (source, refined))

    def test_intermediate_identity_and_order(self):
        registry = self.registry
        graph = registry.seed()
        for instruction in ("First", "Second"):
            graph = extend(registry, graph, None, "SelfRefine", instruction)
        _, middle, last = graph.nodes
        vote = extend(registry, graph, middle, "ScEnsemble", "")
        self.assertEqual(vote.nodes[vote.roots[0]].inputs, (middle, last))
        self.assertEqual(registry.parse(vote.jsonl()).nodes, vote.nodes)
        for key in (last, None, "missing"):
            with self.assertRaises(ValueError):
                extend(registry, graph, key, "ScEnsemble", "")
        with self.assertRaises(ValueError):
            extend(registry, graph, middle, "SelfRefine", "")

    def test_registered_extensions_round_trip(self):
        for dataset in DATASETS:
            registry = Registry(dataset)
            self.assertEqual("MultiGenerateCoT" in registry.prompts, dataset in ("MATH", "DROP"))
            for source in registry.prompts.keys() & SOURCES:
                seed = registry.seed(source)
                with self.assertRaises(ValueError):
                    extend(registry, seed, source, "ScEnsemble", "")
                for graph in (seed, extend(registry, seed, None, "SelfRefine", "")):
                    for name, spec in extensions(registry, graph).items():
                        with self.subTest(dataset=dataset, source=source, name=name):
                            candidate = extend(registry, graph, *spec, "")
                            self.assertEqual(extension_name(graph, candidate), name)
                            self.assertTrue(graph.nodes.keys() <= candidate.nodes.keys())
                            self.assertEqual(registry.parse(candidate.jsonl()).nodes, candidate.nodes)

    async def test_unsuccessful_reuse_is_not_offered_twice(self):
        seed = self.registry.seed()
        graph = extend(self.registry, seed, None, "SelfRefine", "")
        name = "Reuse 1 (CoT) + ScEnsemble"
        self.backend.generate.side_effect = [
            json.dumps({"extension": n, "instruction": ""}) for n in (name, "SelfRefine")
        ]
        self.engine.library = Mock()
        self.engine.operators.run = AsyncMock(return_value="0")
        evolution = Evolution(self.engine, self.registry, rounds=2)
        result = Result("id", [], Trace(graph, {graph.roots[0]: "0"}, 1), 1)
        self.assertIsNone(await evolution.refine(Example(self.query, "1"), result))
        second = self.backend.generate.call_args_list[1]
        request = json.loads(second.args[1])
        self.assertEqual(request["feedback"][0]["extension"], name)
        self.assertNotIn(name, request["available"])
        self.engine.library.insert.assert_not_called()

    async def test_refine_existing_branch(self):
        registry = Registry("DROP")
        initial = registry.seed(registry.template.INITIAL)
        joined = await self.propose(registry, initial, "MultiGenerateCoT + ScEnsemble")
        key = next(k for k, node in joined.nodes.items() if node.op == "MultiGenerateCoT")
        source = joined.prune({key: 1})
        formatted = await self.propose(registry, source, "FormatFinal")
        name = "Reuse 1 (MultiGenerateCoT) + SelfRefine + ScEnsemble"
        candidate = await self.propose(registry, formatted, name)
        self.assertEqual(extension_name(formatted, candidate), name)
        graph = registry.parse(candidate.jsonl())
        self.assertEqual(graph.nodes, candidate.nodes)
        self.assertEqual(len(graph.nodes), 4)
        vote = graph.nodes[graph.roots[0]]
        self.assertEqual(vote.inputs[:2], (key, formatted.roots[0]))
        refined = graph.nodes[vote.inputs[2]]
        self.assertEqual(refined.op, "SelfRefine")
        self.assertEqual(refined.inputs, (key,))
        self.assertEqual(graph.nodes[formatted.roots[0]].inputs, (key,))
        self.assertEqual(graph.prune({vote.key: 1}).nodes, graph.nodes)
        self.assertNotIn(name, extensions(registry, graph))
        calls = {}

        async def run(node, depth, query, inputs):
            self.assertNotIn(node.key, calls)
            calls[node.key] = inputs
            return node.op

        trace = await execute(graph, self.query, SimpleNamespace(run=run))
        self.assertEqual(trace.answer, "ScEnsemble")
        self.assertEqual(calls[refined.key], ["MultiGenerateCoT"])
        self.assertEqual(calls[formatted.roots[0]], ["MultiGenerateCoT"])
        self.assertEqual(calls[vote.key], ["MultiGenerateCoT", "FormatFinal", "SelfRefine"])

    async def test_rejected_branch_preserves_other_refinements(self):
        registry = Registry("DROP")
        graph = extend(registry, registry.seed("MultiGenerateCoT"), None, "FormatFinal", "")
        name = "Reuse 1 (MultiGenerateCoT) + SelfRefine + ScEnsemble"
        self.backend.generate.side_effect = [
            json.dumps({"extension": n, "instruction": ""}) for n in (name, "SelfRefine + ScEnsemble")
        ]
        self.engine.library = Mock()
        self.engine.operators.run = AsyncMock(return_value="0")
        evolution = Evolution(self.engine, registry, rounds=2)
        result = Result("id", [], Trace(graph, {graph.roots[0]: "0"}, 1), 1)
        self.assertIsNone(await evolution.refine(Example(self.query, "1"), result))
        second = self.backend.generate.call_args_list[1]
        request = json.loads(second.args[1])
        self.assertEqual(request["feedback"][0]["extension"], name)
        self.assertNotIn(name, request["available"])
        self.assertIn("SelfRefine + ScEnsemble", request["available"])
        self.assertIn("Reuse 1 (MultiGenerateCoT) + ScEnsemble", request["available"])
        self.engine.library.insert.assert_not_called()

    def test_refine_branch_by_identity(self):
        registry = Registry("DROP")
        graph = extend(registry, registry.seed("AnswerGenerate"), "CoT", "ScEnsemble", "")
        graph = extend(registry, graph, None, "FormatFinal", "")
        options = extensions(registry, graph)
        for index, (key, node) in enumerate(graph.nodes.items(), 1):
            name = f"Reuse {index} ({node.op}) + SelfRefine + ScEnsemble"
            if key in graph.roots:
                self.assertNotIn(name, options)
                continue
            candidate = extend(registry, graph, *options[name], "Check both answers.")
            vote = candidate.nodes[candidate.roots[0]]
            self.assertEqual(vote.inputs[:2], (key, graph.roots[0]))
            self.assertEqual(candidate.nodes[vote.inputs[2]].inputs, (key,))
            self.assertEqual(extension_name(graph, candidate), name)
            self.assertEqual(registry.parse(candidate.jsonl()).nodes, candidate.nodes)

    def test_reuse_cannot_repeat_a_refinement_chain(self):
        registry = Registry("DROP")
        graph = registry.seed("AnswerGenerate")
        for op in ("SelfRefine", "SelfRefine", "FormatFinal"):
            graph = extend(registry, graph, None, op, "")
        choices = extensions(registry, graph)
        self.assertIn("Reuse 3 (SelfRefine) + ScEnsemble", choices)
        self.assertNotIn("Reuse 3 (SelfRefine) + SelfRefine + ScEnsemble", choices)
