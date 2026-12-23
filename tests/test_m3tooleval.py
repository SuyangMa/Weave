from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from weave.operators import InvalidOutput, Operators
from workspace.M3ToolEval.workflows.template import operator
from workspace.M3ToolEval.workflows.template.policy import final_answer, next_lookup


class Browser:
    instruction = "Find the current price of Red Book.\nAnswer in the format of 'xx.xx'."
    name = "web_browsing/price"
    tools = {
        "view": SimpleNamespace(function=lambda: None),
        "click_url": SimpleNamespace(function=lambda url: None),
    }

    def reset(self):
        pass

    def parse_generation(self, text):
        if "Action:" in text and "Answer:" in text:
            return {"type": "invalid"}
        label, _, content = text.partition(":")
        return {"type": label.lower(), "content": content.partition("End Action")[0].strip()}

    def execute_action(self, action, mode):
        if action == "view":
            return "[Web Page Name: /]\n[Clickable '/red_book']"
        if action == "click_url, /red_book":
            return "[Web Page Name: /red_book]\nItem: Red Book\nPrice: $12.50"
        raise AssertionError(action)


class ToolTests(IsolatedAsyncioTestCase):
    def setUp(self):
        params = dict(system=operator.PROMPTS["Custom"], temperature=0, top_p=1)
        self.node = SimpleNamespace(op="Custom", params=params)
        self.query = SimpleNamespace(tools=(Browser(), None), text=Browser.instruction)
        self.backend = SimpleNamespace(generate=AsyncMock())

    async def execute(self, replies, validate):
        self.backend.generate.side_effect = replies
        ops = Operators("M3ToolEval", self.backend, None, validate)
        return await operator.run(ops, self.node, 1, self.query, [])

    async def test_directory_is_not_a_price_observation(self):
        result = await self.execute([
            "Action: view End Action", "Action: click_url, /red_book End Action", "Answer: 12.50"
        ], False)
        self.assertEqual(result, "12.50")
        self.assertIn("TOOL USE STEP", self.backend.generate.call_args_list[1].args[1])
        self.assertIn("REASONING STEP", self.backend.generate.call_args_list[2].args[1])

    async def test_retry_is_for_format_only(self):
        result = await self.execute([
            "Action: view End Action", "Action: click_url, /red_book End Action",
            "Answer: xx.xx", "Answer: 17.00",
        ], True)
        self.assertEqual(result, "17.00")
        self.assertIn("Validation error:", self.backend.generate.call_args.args[1])

    async def test_repeated_invalid_answer_raises(self):
        with self.assertRaises(InvalidOutput):
            await self.execute([
                "Action: view End Action", "Action: click_url, /red_book End Action",
                "Answer:\nAction: view End Action", "Answer: xxx",
            ], True)
        self.assertEqual(self.backend.generate.await_count, 4)

    async def test_answer_in_tool_step(self):
        result = await self.execute([
            "Answer: 22.22", "Action: view End Action",
            "Action: click_url, /red_book End Action", "Answer: 12.50",
        ], True)
        self.assertEqual(result, "12.50")
        self.assertIn("Validation error:", self.backend.generate.call_args_list[1].args[1])

    def test_budget_needs_both_quotes(self):
        task = SimpleNamespace(tools={"find_flights", "book_hotel"}, instruction="Give a trip budget.")
        calls = [("find_flights", "[{'price': 10}]"), ("book_hotel", "[]")]
        self.assertIn("book_hotel", next_lookup(task, calls))
        self.assertFalse(next_lookup(task, calls + [("book_hotel", "[{'price_per_night': 5}]")]))

    def test_navigation_uses_visible_links(self):
        task = Browser()
        self.assertIn("Action: view End Action", next_lookup(task, []))
        page = "[Web Page Name: /]\n[Clickable '/other']\n[Clickable '/red_book']"
        evidence = [("view", page)]
        self.assertIn("click_url, /red_book", next_lookup(task, evidence))
        evidence.append(("click_url", "[Web Page Name: /red_book]\nItem: Red Book\nPrice: $24.00"))
        self.assertFalse(next_lookup(task, evidence))

    def test_all_products_need_observations(self):
        task = Browser()
        task.instruction = "Find the total price of [Red Book, Blue Book]."
        evidence = [("view", "[Web Page Name: /red_book]\nItem: Red Book\nPrice: $24.00")]
        self.assertIn("Blue Book", next_lookup(task, evidence))

    def test_leave_unrelated_directory(self):
        task = Browser()
        task.instruction = "Find the email of Ada Green."
        observations = [
            ("view", "[Web Page Name: /]\n[Clickable '/teams']"),
            ("click_url", "[Web Page Name: /teams]\nDesign Team:\n[Clickable '/john_doe']"),
        ]
        self.assertIn("go_to_previous_page", next_lookup(task, observations))

    def test_each_trip_leg_requires_a_quote(self):
        task = SimpleNamespace(
            tools={"find_flights", "book_hotel", "budget_calculator"},
            instruction="Trip budget for 2027-03-01 and 2027-03-04.",
        )
        calls = [("find_flights", "2027-03-01"), ("book_hotel", "offer"), ("budget_calculator", "50")]
        self.assertIn("2027-03-04", next_lookup(task, calls))
        calls.append(("find_flights", "2027-03-04"))
        self.assertIn("book_hotel", next_lookup(task, calls))
        calls.extend([("book_hotel", "offer"), ("budget_calculator", "20")])
        self.assertFalse(next_lookup(task, calls))
        task.tools.add("sum")
        self.assertIn("Action: sum, 50, 20 End Action", next_lookup(task, calls))
        self.assertFalse(next_lookup(task, calls + [("sum", "70")]))

    def test_trade_alternatives_are_evaluated_separately(self):
        task = SimpleNamespace(
            instruction="Compute the minimum final cost among three options.",
            tools={"calculator", "calculate_tariff", "find_minimum"},
        )
        calls = [("calculator", "31"), ("calculator", "11")]
        self.assertIn("alternative 3 of 3", next_lookup(task, calls))
        calls.append(("calculator", "22"))
        self.assertIn("Action: find_minimum, 31, 11, 22 End Action", next_lookup(task, calls))
        self.assertFalse(next_lookup(task, calls + [("find_minimum", "11")]))
        task.instruction = "Report a list of three values."
        self.assertFalse(next_lookup(task, calls))

    def test_trade_prompt_only_mentions_applicable_discounts(self):
        task = SimpleNamespace(
            instruction="Calculate the total for a shipment with a 5% tariff.",
            tools={"calculator", "calculate_tariff"},
        )
        self.assertNotIn("discount", next_lookup(task, []))
        task.instruction += " A 3% discount applies."
        self.assertIn("(1 - d / 100)", next_lookup(task, []))

    async def test_first_action_runs_once(self):
        for validate in (False, True):
            with self.subTest(validate=validate):
                self.backend.generate.reset_mock()
                result = await self.execute([
                    "Action: view End Action\nAction: unknown End Action",
                    "Action: click_url, /red_book\nMore text",
                    "Action: view End Action\nAnswer: 12.50\nAnswer: 99.99",
                ], validate)
                self.assertEqual(result, "12.50")
                self.assertEqual(result.evidence.count("Observation:"), 2)
                self.assertNotIn("unknown", result.evidence)
                self.assertEqual(self.backend.generate.await_count, 3)

    async def test_first_invalid_action_still_retries(self):
        for invalid in ("", "Action:", "Action: unknown End Action\nAction: view End Action",
                        "Action: view, extra End Action"):
            with self.subTest(invalid=invalid):
                self.backend.generate.reset_mock()
                result = await self.execute([
                    invalid, "Action: view End Action",
                    "Action: click_url, /red_book End Action", "Answer: 12.50",
                ], True)
                self.assertEqual(result, "12.50")
                self.assertIn("Validation error:", self.backend.generate.call_args_list[1].args[1])

    async def test_missing_final_answer_retries(self):
        result = await self.execute([
            "Action: view End Action", "Action: click_url, /red_book End Action",
            "Answer:", "Answer: 12.50\nObservation: extra text",
        ], True)
        self.assertEqual(result, "12.50")
        self.assertIn("Validation error:", self.backend.generate.call_args.args[1])

    def test_bare_tool_call_is_not_an_answer(self):
        for value in ("click_url, /red_book", "click_url('/red_book')"):
            with self.assertRaises(InvalidOutput):
                final_answer("Answer: " + value, "", tools=Browser.tools)
        self.assertEqual(final_answer("Answer: New York, NY", "", tools=Browser.tools), "New York, NY")

    def test_answer_contract(self):
        for text in ["Answer:", "Answer: xxx", "Answer: final_answer",
                     "Answer:\nAction: view End Action"]:
            with self.subTest(text=text), self.assertRaises(InvalidOutput):
                final_answer(text, Browser.instruction)
        self.assertEqual(final_answer("Answer: NEED_MORE_INFO.", ""), "NEED_MORE_INFO")
        with self.assertRaises(InvalidOutput):
            final_answer("Answer: NEED_MORE_INFO", "", review=True)
        with self.assertRaises(InvalidOutput):
            final_answer("Answer: 70 + 20", "Give the total budget.")
        self.assertEqual(final_answer("Answer: [2, 3]", ""), "[2, 3]")
        self.assertEqual(final_answer("Answer: 0", ""), "0")
