import asyncio
import json
import unittest
from unittest.mock import AsyncMock, Mock, patch

from benchmarks import Example, Query, score, validate
from weave.backend import messages, prefix_id
from weave.cli import build, complete_history, warmup_order
from weave.graph import Node
from weave.evolution import Evolution, check_repetition
from weave.library import Candidate
from weave.operators import Operators, Registry
from weave.arithmetic import arithmetic
from weave.runtime import Engine, Result, Trace
from weave.scheduler import Metrics, Scheduler
from workspace.M3ToolEval.workflows.template.operator import ToolAnswer, navigation, review


CHAIN = """{"Layer":1,"CoT":{"id":"1","inputs":[]}}
{"Layer":2,"SelfRefine":{"id":"1","inputs":["CoT@1#1"]}}"""


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_dispatch_batches_share_inflight_capacity(self):
        ready = asyncio.Event()
        release = asyncio.Event()
        started = []

        async def run(i):
            started.append((i, len(scheduler.running)))
            if len(started) == 23:
                ready.set()
            await release.wait()

        self.assertEqual(Scheduler().max_inflight, 1000)
        async with Scheduler(max_inflight=23) as scheduler:
            jobs = [asyncio.create_task(scheduler.submit(0, "x", lambda i=i: run(i))) for i in range(25)]
            await asyncio.wait_for(ready.wait(), 2)
            self.assertEqual([n for _, n in started], [10] * 10 + [20] * 10 + [23] * 3)
            release.set()
            await asyncio.wait_for(asyncio.gather(*jobs), 2)
            self.assertEqual([i for i, _ in started], list(range(25)))

    async def test_dispatch_and_inflight_limits(self):
        release = asyncio.Event()
        full = asyncio.Event()
        entered = []

        async def run(i):
            entered.append(i)
            if len(entered) == 5:
                full.set()
            await release.wait()

        async with Scheduler(batch_size=2, max_inflight=5) as scheduler:
            tasks = [asyncio.create_task(scheduler.submit(0, "x", lambda i=i: run(i))) for i in range(7)]
            await asyncio.wait_for(full.wait(), 1)
            self.assertEqual(entered, list(range(5)))
            release.set()
            await asyncio.wait_for(asyncio.gather(*tasks), 1)
            self.assertEqual(entered, list(range(7)))

    async def test_math_validator_budget(self):
        graph = Registry("MATH").seed("CoT")
        node = graph.nodes[graph.roots[0]]
        backend = Mock()
        backend.generate = AsyncMock(side_effect=["7", r"\boxed{7}", r"\boxed{8}"])
        async with Scheduler() as scheduler:
            ops = Operators("MATH", backend, scheduler, True, retry_max_tokens=2048)
            self.assertEqual(await ops.run(node, 0, Query("q"), []), r"\boxed{7}")
            self.assertEqual(await ops.run(node, 0, Query("q2"), []), r"\boxed{8}")
        calls = backend.generate.await_args_list
        self.assertEqual([c.kwargs["max_tokens"] for c in calls], [1024, 2048, 1024])
        self.assertIn("Validation error:", calls[1].args[1])

    async def test_programmer_budget_separates_execution_and_validation(self):
        graph = Registry("MATH").seed("Programmer")
        node = graph.nodes[graph.roots[0]]
        backend = Mock()
        backend.generate = AsyncMock(return_value="def solve():\n    return 7")
        errors = [ValueError("execution") for _ in range(3)]
        with patch("workspace.MATH.workflows.template.programmer.execute", side_effect=errors + ["7"]):
            async with Scheduler() as scheduler:
                ops = Operators("MATH", backend, scheduler, True, retry_max_tokens=2048)
                self.assertEqual(await ops.run(node, 0, Query("q"), []), "7")
        calls = backend.generate.await_args_list
        self.assertEqual([c.kwargs["max_tokens"] for c in calls], [1024, 1024, 1024, 2048])
        self.assertIn("Validation error:", calls[-1].args[1])

    async def test_complete_history_skips_observed_pairs(self):
        a, b = Mock(id="a"), Mock(id="b")
        rows = [Example(Query(q), q) for q in ["1", "2"]]
        engine, evolution = Mock(), Mock(success_threshold=0.6)
        evolution.registry.dataset = "MATH"
        engine.library.active_candidates.return_value = [a, b]
        engine.run = AsyncMock(return_value=Mock(trace=Mock(answer="2", latency=1), vector=[1]))
        with patch("weave.cli.emit"):
            trials = await complete_history(engine, evolution, rows, {(0, "a"), (0, "b"), (1, "b")}, 2, 42)
        self.assertEqual(trials, [("a", [1], True)])
        engine.run.assert_awaited_once_with(rows[1].query, initial=a)
        engine.library.record.assert_called_once_with("a", 1.0, 1, [1], True)

    def test_balanced_warmup(self):
        order = warmup_order(["CoT", "Programmer"], 30, 42)
        self.assertEqual(order.count("CoT"), 15)
        self.assertEqual(order.count("Programmer"), 15)
        self.assertEqual(order, warmup_order(["CoT", "Programmer"], 30, 42))
        self.assertNotEqual(order, warmup_order(["CoT", "Programmer"], 30, 43))
        self.assertEqual(warmup_order([], 20, 42), [])
        self.assertEqual(warmup_order(["CoT"], 20, 42), [])

    async def test_warmup_before_search(self):
        engine, evolution = Mock(), AsyncMock()
        engine.library.initial_candidates.return_value = ["CoT", "Programmer"]
        finished = []

        async def run(query, initial=None):
            if initial is None:
                self.assertGreaterEqual(len(finished), 20)
            return Mock(answer="7", latency=1.0, selected=initial or "search")

        async def refine(item, result):
            await asyncio.sleep(0)
            finished.append(result.selected)

        engine.run = run
        evolution.refine = refine
        rows = [Example(Query(str(i)), "7") for i in range(25)]
        with patch("weave.cli.emit"):
            await build(engine, evolution, "GSM8K", rows, 4, warmup=20)
        self.assertEqual(finished.count("CoT"), 10)
        self.assertEqual(finished.count("Programmer"), 10)
        self.assertEqual(finished[20:], ["search"] * 5)

    async def test_math_warmup_uses_only_initial_workflows(self):
        registry = Registry("MATH")
        engine, evolution = Mock(), Mock(registry=registry)
        evolution.refine = AsyncMock(return_value=None)
        engine.library.initial_candidates.return_value = [
            Candidate("cot", registry.seed(), 0, None, None, True),
            Candidate("programmer", registry.seed("Programmer"), 0, None, None),
            Candidate("other", registry.parse(CHAIN), 0, None, None),
        ]
        selected = {}

        async def run(query, initial=None):
            selected[int(query.text)] = initial.id if initial else "search"
            return Mock(answer="7", latency=1.0, selected=selected[int(query.text)])

        engine.run = run
        rows = [Example(Query(str(i)), "7") for i in range(32)]
        with patch("weave.cli.emit"), patch("weave.cli.score", return_value=1):
            await build(engine, evolution, "MATH", rows, 4)
        expected = warmup_order(["cot", "programmer"], 30, 42) + ["search", "search"]
        self.assertEqual([selected[i] for i in range(32)], expected)

    def test_math_initial_ids_and_override(self):
        registry = Registry("MATH")
        library = Mock()
        library.insert.side_effect = ["cot", "programmer"]
        ids = registry.initialize_workflows(library, lambda _: [0.0] * 384)
        self.assertEqual(ids, {"CoT": "cot", "Programmer": "programmer"})
        self.assertFalse(library.insert.call_args_list[0].kwargs["fallback_only"])
        library = Mock()
        registry.initialize(library, lambda _: [0.0] * 384, initial="Programmer")
        self.assertTrue(library.insert.call_args_list[0].kwargs["fallback_only"])

    def test_navigation_uses_current_page(self):
        history = (
            "[Web Page Name: /]\n[Clickable '/old']\n----------\n"
            "[Opened page: /shop]\n[Web Page Name: /shop]\n"
            "[Viewing page 1 of 2]\n[Clickable '/basket']\n----------"
        )
        actions = navigation(history)
        self.assertIn("click_url, /basket", actions)
        self.assertIn("scroll_down", actions)
        self.assertNotIn("/old", actions)
        self.assertNotIn("scroll_up", actions)

    async def test_tool_review(self):
        operators = Mock(validator=True)
        operators.generate = AsyncMock(side_effect=lambda node, depth, prompt, parse: parse("B"))
        inputs = [ToolAnswer("10", "Price: 10"), ToolAnswer("20", "Price: 20")]
        selected = await review(operators, Mock(op="ScEnsemble"), 1, "Price?", inputs)
        self.assertIs(selected, inputs[1])
        operators.generate.side_effect = lambda node, depth, prompt, parse: parse("Answer: 20")
        revised = await review(operators, Mock(op="SelfRefine"), 1, "Price?", [selected])
        self.assertIn("Price: 20", operators.generate.call_args.args[2])
        self.assertEqual(revised, "20")
        self.assertEqual(revised.evidence, "Price: 20")

    async def test_parallel_build(self):
        engine, evolution = AsyncMock(), AsyncMock()
        engine.run.return_value = Mock(answer="7", latency=1.0, selected="one")
        evolution.refine.return_value = None
        rows = [Example(Query(str(i)), "7") for i in range(17)]
        with patch("weave.cli.emit") as emit:
            await build(engine, evolution, "GSM8K", rows, 4)
        self.assertEqual(sorted(c.kwargs["index"] for c in emit.call_args_list), list(range(17)))
        self.assertEqual(evolution.refine.await_count, 17)

    def test_message_prefix(self):
        self.assertEqual(messages("A\n", "B", True), [{"role": "user", "content": "A\nB"}])
        self.assertNotEqual(prefix_id("A", True), prefix_id("A", False))

    async def test_xml_optional_thought(self):
        self.backend.generate = AsyncMock(return_value="<answer>10</answer>")
        ops = Operators("2WikiMultihopQA", self.backend, self.scheduler, True)
        graph = Registry("2WikiMultihopQA").seed("AnswerGenerate")
        query = Query("ID: 123\nContext: A")
        result = await ops.run(graph.nodes[graph.roots[0]], 0, query, [])
        self.assertEqual(result, "10")
        self.backend.generate.assert_awaited_once()
        call = self.backend.generate.call_args
        self.assertTrue(call.kwargs["single_user"])
        self.assertIn("Your task: ID: 123\nContext: A\n\n# Response format", "".join(call.args[:2]))

    async def test_drop_multi_generate(self):
        dataset = "DROP"
        self.backend.generate = AsyncMock(side_effect=[
            "<answer>red</answer>", "<answer>green</answer>", "<answer>blue</answer>",
            "<solution_letter>D</solution_letter>", "<solution_letter>b</solution_letter>",
        ])
        ops = Operators(dataset, self.backend, self.scheduler, True)
        graph = Registry(dataset).seed("MultiGenerateCoT")
        output = await ops.run(graph.nodes[graph.roots[0]], 0, self.query, [])
        self.assertEqual(output, "green")
        self.assertIn("B: \ngreen", self.backend.generate.call_args.args[1])
        self.assertEqual(self.backend.generate.await_count, 5)

    async def test_math_multi_generate(self):
        workflow = Registry("MATH").seed("MultiGenerateCoT")
        ops = Operators("MATH", self.backend, self.scheduler)
        self.backend.generate = AsyncMock(side_effect=["21", "22", "21", "21"])
        output = await ops.run(workflow.nodes[workflow.roots[0]], 0, self.query, [])
        self.assertEqual(output, "21")
        self.assertEqual(self.backend.generate.await_count, 4)
        self.assertIn("B: \n22", self.backend.generate.call_args.args[1])

    def test_multi_generate_registration(self):
        for dataset in ("MATH", "DROP"):
            registry = Registry(dataset)
            graph = registry.seed("MultiGenerateCoT")
            self.assertEqual(registry.parse(graph.jsonl()).roots, graph.roots)
        for dataset in ("GSM8K", "2WikiMultihopQA", "Mind2Web", "M3ToolEval"):
            with self.assertRaises(ValueError):
                Registry(dataset).seed("MultiGenerateCoT")

    async def test_qa_vote(self):
        for dataset in ("DROP", "2WikiMultihopQA"):
            self.backend.generate = AsyncMock(side_effect=[
                "<solution_letter>D</solution_letter>", "<solution_letter>b</solution_letter>",
            ])
            ops = Operators(dataset, self.backend, self.scheduler, True)
            node = Node("ScEnsemble", 2, Registry(dataset).configure("ScEnsemble", {}, 3), ("a", "b", "c"))
            with patch.object(self.scheduler, "submit", wraps=self.scheduler.submit) as submit:
                output = await ops.run(node, 0, self.query, ["red", "green", "blue"])
                self.assertEqual(submit.await_count, 1)
            self.assertEqual(output, "green")
            self.assertIn("B: \ngreen", self.backend.generate.call_args.args[1])
            self.assertEqual(self.backend.generate.await_count, 2)

    async def test_qa_requests(self):
        for dataset in ("DROP", "2WikiMultihopQA"):
            registry = Registry(dataset)
            ops = Operators(dataset, self.backend, self.scheduler, True)
            query = Query("ID: original\nPassage: test")
            for op in registry.prompts:
                inputs = ["one", "two"] if op in {"FormatFinal", "SelfRefine", "ScEnsemble"} else []
                node = Node(op, 2, registry.configure(op, {}, len(inputs)), tuple(inputs))
                self.backend.generate = AsyncMock(
                    side_effect=["invalid"] + ["<answer>one</answer><solution_letter>A</solution_letter>"] * 4
                )
                self.assertEqual(await ops.run(node, 0, query, inputs), "one")
                for call in self.backend.generate.call_args_list:
                    body = "".join(call.args[:2])
                    self.assertEqual(body.count("ID: original"), 1)
                    self.assertEqual(body.count("# Response format"), 1)
                    self.assertTrue(body.endswith(("</answer>", "</solution_letter>")))
                    self.assertTrue(call.kwargs["single_user"])
                    self.assertEqual(call.kwargs["max_tokens"], 512)
                    self.assertEqual(call.args[2:], (0.0, 1.0))

    async def asyncSetUp(self):
        self.registry = Registry("GSM8K")
        self.workflow = self.registry.parse(CHAIN)
        self.backend = Mock()
        self.scheduler = await Scheduler().__aenter__()
        self.library = Mock()
        self.library.search.return_value = [Candidate("candidate", self.workflow, 1, 0.9, 1)]
        self.library.default.return_value = Candidate("cot", self.registry.seed(), 1, 0.8, 1, True)
        self.ops = Operators("GSM8K", self.backend, self.scheduler, True)
        self.engine = Engine(self.library, lambda _: [1.0] * 384, self.ops)
        self.query = Query("How many?")

    async def asyncTearDown(self):
        await self.scheduler.__aexit__(None, None, None)

    async def test_retry_precedes_commit(self):
        self.backend.generate = AsyncMock(side_effect=["bad", "41", "42"])
        result = await self.engine.run(self.query)
        calls = self.backend.generate.call_args_list
        self.assertIn("No numeric answer", calls[1].args[1])
        self.assertNotIn("bad", calls[2].args[1])
        self.assertIn("41", calls[2].args[1])
        self.assertEqual(result.answer, "42")
        self.library.record.assert_not_called()
        self.library.insert.assert_not_called()

    def test_dataset_initial_workflows(self):
        for dataset, op in [
            ("GSM8K", "CoT"),
            ("MATH", "Programmer"),
            ("M3ToolEval", "Custom"),
            ("Mind2Web", "Custom"),
            ("DROP", "AnswerGenerate"),
            ("2WikiMultihopQA", "AnswerGenerate"),
        ]:
            library = Mock()
            Registry(dataset).initialize(library, lambda text: [0.0] * 384)
            default, initial = library.insert.call_args_list[0], library.insert.call_args_list[-1]
            self.assertEqual(library.insert.call_count, 1 if op == "CoT" else 2)
            self.assertEqual(default.kwargs["fallback_only"], op != "CoT" and dataset != "MATH")
            self.assertEqual(next(iter(default.args[0].nodes.values())).op, "CoT")
            self.assertEqual(next(iter(initial.args[0].nodes.values())).op, op)

    def test_math_search_only(self):
        library = Mock()
        Registry("MATH").initialize(library, lambda value: [0.0] * 384, initial="CoT")
        library.insert.assert_called_once()
        call = library.insert.call_args
        self.assertFalse(call.kwargs["fallback_only"])
        self.assertEqual([node.op for node in call.args[0].nodes.values()], ["CoT"])

    async def test_additive_math_optimization(self):
        registry = Registry("MATH")
        initial = registry.seed("Programmer")
        trace = Trace(initial, {initial.roots[0]: "0"}, 1)
        evolution = Evolution(self.engine, registry)
        self.backend.generate = AsyncMock(return_value=json.dumps({"extension": "SelfRefine", "instruction": ""}))
        graph = await evolution.propose(self.query, trace, 0, [])
        self.assertIn(initial.roots[0], graph.nodes)
        self.assertEqual(graph.nodes[graph.roots[0]].inputs, initial.roots)
        self.backend.generate.return_value = json.dumps({"extension": "CoT + ScEnsemble", "instruction": ""})
        graph = await evolution.propose(self.query, trace, 0, [])
        vote = graph.nodes[graph.roots[0]]
        self.assertEqual([graph.nodes[key].op for key in vote.inputs], ["Programmer", "CoT"])
        self.backend.generate.return_value = json.dumps({"extension": "CoT", "instruction": ""})
        with self.assertRaisesRegex(ValueError, "Unavailable extension"):
            await evolution.propose(self.query, trace, 0, [])

    async def test_navigation_vote(self):
        ops = Operators("Mind2Web", self.backend, self.scheduler, True)
        query = Query("Search", ("<input id=13 text><a id=51>",), candidates=(("13", "51"),))
        params = Registry("Mind2Web").configure("ScEnsemble", {}, 2)
        node = Node("ScEnsemble", 2, params, ("a", "b"))
        self.backend.generate = AsyncMock(side_effect=["CLICK [51]", "B"])
        actions = await ops.run(node, 0, query, [("CLICK [51]",), ("TYPE [13] [map]",)])
        self.assertEqual(actions, ("TYPE [13] [map]",))
        self.assertIn("13, 51", self.backend.generate.call_args.args[1])
        self.assertEqual(self.backend.generate.await_count, 2)

    async def test_web_history(self):
        graph = Registry("Mind2Web").seed("Custom")
        ops = Operators("Mind2Web", self.backend, self.scheduler, True)
        query = Query("Open the page", ("<a id=12>", "<a id=15>"))
        self.backend.generate = AsyncMock(side_effect=["CLICK [12]", "CLICK [15]"])
        actions = await ops.run(graph.nodes[graph.roots[0]], 0, query, [])
        self.assertEqual(actions, ("CLICK [12]", "CLICK [15]"))
        first, second = self.backend.generate.call_args_list
        self.assertNotIn("id=15", first.args[1])
        self.assertIn("Action: `CLICK [12]`", second.args[1])

    async def test_answer_generate(self):
        self.backend.generate = AsyncMock(side_effect=["missing", "<thought>x</thought><answer>9</answer>"])
        ops = Operators("DROP", self.backend, self.scheduler, True)
        graph = Registry("DROP").seed("AnswerGenerate")
        self.assertEqual(await ops.run(graph.nodes[graph.roots[0]], 0, self.query, []), "9")
        self.assertEqual(self.backend.generate.await_count, 2)

    async def test_programmer_execution(self):
        ops = Operators("MATH", self.backend, self.scheduler, True)
        graph = Registry("MATH").seed("Programmer")
        self.backend.generate = AsyncMock(return_value="def solve(): return 6 * 7")
        with patch("workspace.MATH.workflows.template.programmer.execute", return_value="42") as execute:
            self.assertEqual(await ops.run(graph.nodes[graph.roots[0]], 0, self.query, []), "42")
            execute.assert_called_once_with("def solve(): return 6 * 7")
        self.assertEqual(self.backend.generate.call_args.kwargs["max_tokens"], 1024)

    async def test_math_generation_limit(self):
        ops = Operators("MATH", self.backend, self.scheduler)
        self.backend.generate = AsyncMock(return_value="42")
        registry = Registry("MATH")
        graph = registry.seed("CoT")
        await ops.run(graph.nodes[graph.roots[0]], 0, self.query, [])
        self.assertEqual(self.backend.generate.call_args.kwargs["max_tokens"], 1024)

    def test_math_ensemble_inputs(self):
        registry = Registry("MATH")
        for inputs in (["CoT@1#1"], ["CoT@1#1", "CoT@1#1"]):
            with self.assertRaisesRegex(ValueError, "distinct candidate inputs"):
                registry.parse(
                    '{"Layer":1,"CoT":{"id":"1"}}\n'
                    + json.dumps({"Layer": 2, "ScEnsemble": {"id": "1", "inputs": inputs}})
                )
        graph = registry.parse(
            '{"Layer":1,"CoT":{"id":"1"},"Programmer":{"id":"2"}}\n'
            '{"Layer":2,"ScEnsemble":{"id":"1","inputs":["CoT@1#1","Programmer@1#2"]}}'
        )
        self.assertEqual(len(graph.nodes[graph.roots[0]].inputs), 2)

    async def test_fallback_once(self):
        self.backend.generate = AsyncMock(side_effect=["bad", "invalid", "7"])
        result = await self.engine.run(self.query)
        self.assertEqual(result.answer, "7")
        self.assertFalse(result.trace.outputs)
        self.assertTrue(result.trace.error)
        self.assertEqual(self.backend.generate.await_count, 3)

    async def test_unknown_operator_is_not_dispatched(self):
        with self.assertRaisesRegex(ValueError, "Unknown operator"):
            await self.ops.run(Node("Unknown", 1, {}, ()), 0, self.query, [])

    async def test_uncovered_default_failure_terminates(self):
        self.library.search.return_value = []
        self.backend.generate = AsyncMock(return_value="")
        result = await self.engine.run(self.query)
        self.assertTrue(result.trace.error)
        self.assertEqual(self.backend.generate.await_count, 2)

    async def test_strict_admission(self):
        seed = self.registry.seed()
        trace = Trace(seed, {seed.roots[0]: "0"}, 1)
        result = Result("cot", [1.0] * 384, trace, 1)
        example = Example(self.query, "2")
        evolution = Evolution(self.engine, self.registry, rounds=1)
        evolution.propose = AsyncMock(return_value=self.workflow)
        self.backend.generate = AsyncMock(side_effect=["1", "1", "1", "2"])
        self.assertIsNone(await evolution.refine(example, result))
        self.library.insert.assert_not_called()
        await evolution.refine(example, result)
        self.library.insert.assert_called_once()

    async def test_reject_query_specific_prompt(self):
        seed = self.registry.seed()
        trace = Trace(seed, {seed.roots[0]: "0"}, 1)
        self.backend.generate = AsyncMock(return_value=(
            '{"extension":"SelfRefine","instruction":"Alice bought 3 apples."}'
        ))
        evolution = Evolution(self.engine, self.registry)
        with self.assertRaisesRegex(ValueError, "reusable instruction"):
            await evolution.propose(self.query, trace, 0, [])
        self.library.insert.assert_not_called()

    async def test_repeated_proposal(self):
        lines = [json.dumps({"Layer": 1, "CoT": {"id": "1", "inputs": []}})]
        previous = "CoT@1#1"
        for layer, op in enumerate(["ScEnsemble", "SelfRefine"] * 3, 2):
            lines.append(json.dumps({"Layer": layer, op: {"id": "1", "inputs": [previous]}}))
            previous = f"{op}@{layer}#1"
        check_repetition(self.registry.parse("\n".join(lines[:3])))
        with self.assertRaisesRegex(ValueError, "repeated operator"):
            check_repetition(self.registry.parse("\n".join(lines)))

    async def test_schedule(self):
        seen = []

        async def run(name):
            seen.append(name)

        self.scheduler.state = Metrics(0.98, {"hit"})
        tasks = [
            asyncio.create_task(self.scheduler.submit(depth, key, lambda k=key: run(k)))
            for depth, key in [(1, "cold"), (1, "hit"), (3, "deep")]
        ]
        await asyncio.sleep(0.01)
        self.assertFalse(seen)
        self.scheduler.state.usage = 0.97
        self.scheduler.wake.set()
        await asyncio.wait_for(asyncio.gather(*tasks), 1)
        self.assertEqual(seen, ["hit", "cold", "deep"])

    def test_metrics(self):
        metrics = Metrics.parse(
            'vllm:kv_cache_usage_perc{engine="0"} 0.5\n'
            'vllm:kv_cache_usage_perc{engine="1"} 0.7\n'
            'vllm:agent_prefix_present{agent="a"} 1\n'
        )
        self.assertEqual(metrics, Metrics(0.7, {"a"}))

    def test_validation_is_independent_of_correctness(self):
        self.assertIsNone(validate("GSM8K", "12"))
        self.assertEqual(score("GSM8K", "12", "13"), 0)
        self.assertTrue(validate("Mind2Web", "CLICK [1]", "<a id=10>"))
        self.assertIsNone(validate("Mind2Web", "TYPE [10] [abc]", "<input id=10>"))
        self.assertTrue(validate("MATH", r"\boxed{a"))

    def test_arithmetic(self):
        self.assertEqual(arithmetic("2 + 3 * (4 - 1)"), "11")
        with self.assertRaises(ValueError):
            arithmetic("print(2)")
