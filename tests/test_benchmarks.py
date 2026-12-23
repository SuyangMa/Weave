import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from benchmarks import DATASETS, score, validate
from benchmarks.base import identified, partition
from benchmarks.math import boxed
from benchmarks.mind2web import extract_action
from weave.operators import InvalidOutput, Registry
from weave.answer import extract
from workspace.MATH.workflows.template.programmer import source
from workspace.M3ToolEval.workflows.template.operator import tool_context, tool_step
from workspace.Mind2Web.workflows.template.operator import action_space, ranked_actions


class BenchmarkTests(unittest.TestCase):
    def test_visible_form_controls(self):
        observation = (
            "<input id=13 checkbox/><textarea id=14/><input id=15 email/>"
            "<label id=16><select id=17><option>All</option></select></label>"
        )
        menu = action_space(observation)
        self.assertIn("TYPE ids:\n- 14, 15", menu)
        self.assertIn("SELECT fields:\n- 17: [All]", menu)
        self.assertNotIn("- 16:", menu)
        ranked = ranked_actions(observation, ["17", "14", "13", "19"])
        self.assertEqual(
            ranked.splitlines()[1:],
            ["- Choice field: SELECT [17] [value]", "- Text field: TYPE [14] [value]", "- CLICK [13]"],
        )

    def test_seed_roundtrip(self):
        for name in DATASETS:
            with self.subTest(dataset=name):
                registry = Registry(name)
                graph = registry.seed()
                self.assertEqual(registry.parse(graph.jsonl()).roots, graph.roots)

    def test_partition(self):
        for count in [5, 912]:
            rows = range(count)
            val = set(partition(rows, False))
            test = set(partition(rows, True))
            self.assertEqual(len(val), round(count / 5))
            self.assertFalse(val.intersection(test))
            self.assertEqual(val | test, set(rows))

    def test_qa(self):
        self.assertEqual(score("DROP", "1997", "1996|1997"), 1)
        self.assertEqual(score("2WikiMultihopQA", "The Blue River", "blue"), 2 / 3)
        self.assertTrue(validate("DROP", " "))
        self.assertIsNone(validate("2WikiMultihopQA", "Unknown"))

    def test_answer_span(self):
        self.assertEqual(extract("<thought>40 - 3 = 37</thought><answer>37</answer>"), "37")
        self.assertEqual(extract("<answer>10:30</answer>"), "10:30")
        self.assertEqual(extract("<answer>New York</answer>"), "New York")
        self.assertTrue(validate("DROP", "First step\nSecond step"))
        self.assertTrue(validate("2WikiMultihopQA", "The answer is London"))
        self.assertIsNone(validate("2WikiMultihopQA", "St. Louis"))

    def test_qa_identifiers(self):
        self.assertEqual(identified({"id": 0}, "Q"), "ID: 0\nQ")
        self.assertEqual(identified({"_id": "q", "answer_id": "a"}, "Q"), "ID: q\nQ")
        self.assertEqual(identified({"answer_id": "a"}, "Q"), "Q")

    def test_math(self):
        self.assertEqual(source("{'code': '```python\\ndef solve(): return 3\\n```'}"), "def solve(): return 3")
        with self.assertRaises(ValueError):
            source('{"code": null}')
        self.assertEqual(boxed(r"\boxed{5} or \boxed{\frac{1}{2}}"), r"\frac{1}{2}")
        self.assertEqual(score("MATH", r"\boxed{0.5}", r"\boxed{50\%}"), 1)
        self.assertEqual(score("GSM8K", "Final Answer: 12,312", "12312"), 1)

    def test_navigation(self):
        self.assertEqual(extract_action("click 123"), "CLICK [123]")
        self.assertEqual(extract_action('Search field\nNext action: TYPE 9 "ice cream"'), "TYPE [9] [ice cream]")
        self.assertEqual(extract_action("Next action: CLICK 960."), "CLICK [960]")
        self.assertEqual(extract_action("CLICK [42]\nCLICK [33]"), "CLICK [42]")
        self.assertTrue(validate("Mind2Web", "TYPE [12]", "<input id=12>"))
        self.assertTrue(validate("Mind2Web", "CLICK [1]\nCLICK [2]", "<a id=1><a id=2>"))
        self.assertEqual(score("Mind2Web", ("CLICK [1]", "CLICK [2]"), ("CLICK [1]", "CLICK [3]")), 0.5)

    def test_tool_contract(self):
        task = Mock()
        task.tools = {"length": SimpleNamespace(function=lambda text: len(text))}
        task.parse_generation.return_value = {"type": "action", "content": "length"}
        with self.assertRaises(InvalidOutput):
            tool_step(task, "text", "Action: length End Action")
        task.execute_action.assert_not_called()
        task.parse_generation.return_value = {"type": "action", "content": "length, abc"}
        task.execute_action.return_value = "3"
        self.assertEqual(tool_step(task, "text", "Action: length, abc End Action"), (None, "3"))
        task.execute_action.assert_called_once_with("length, abc", "text")
        task.check_answer.assert_not_called()

    def test_tool_arguments(self):
        task = Mock()
        task.tools = {
            "max": SimpleNamespace(function=max),
            "lookup": SimpleNamespace(function=lambda city: city),
            "view": SimpleNamespace(function=lambda: "page"),
        }
        task.parse_generation.return_value = {"type": "action", "content": "max, 3, 7"}
        task.execute_action.return_value = "7"
        self.assertEqual(tool_step(task, "text", "Action: max, 3, 7 End Action"), (None, "7"))
        task.parse_generation.return_value = {"type": "action", "content": "lookup, city='Rome'"}
        tool_step(task, "text", "Action: lookup, city='Rome' End Action")
        task.execute_action.assert_called_with("lookup, Rome", "text")
        task.parse_generation.return_value = {"type": "action", "content": "view()"}
        tool_step(task, "text", "Action: view() End Action")
        task.execute_action.assert_called_with("view", "text")

    def test_hotel_arguments(self):
        task = Mock()
        task.tools = {"book_hotel": SimpleNamespace(function=lambda location, *preferences: [])}
        content = 'book_hotel, destination="C", preferences="wifi", gym=True, pool=False, cheapest'
        task.parse_generation.return_value = {"type": "action", "content": content}
        task.execute_action.return_value = "[]"
        tool_step(task, "text", "Action: " + content + " End Action")
        task.execute_action.assert_called_once_with("book_hotel, C, wifi, gym", "text")

    def test_tool_signature(self):
        tool = SimpleNamespace(function=lambda origin, destination, date: None)
        task = SimpleNamespace(tools={"find_flights": tool}, instruction="Find a flight")
        context = tool_context("Signature: find_flights(destination, date)", task)
        self.assertIn("find_flights(origin, destination, date)", context)
