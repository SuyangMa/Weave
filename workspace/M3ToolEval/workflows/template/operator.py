import contextlib
import copy
import inspect
import io
import re

from weave.arithmetic import arithmetic
from weave.operators import InvalidOutput
from .op_prompt import INSTRUCTION
from .policy import answer_line, browser_prompt, final_answer, next_lookup, response_guidance


INITIAL = "Custom"
MIN_INPUTS = {"ScEnsemble": 2}
STANDALONE = {"ScEnsemble", "SelfRefine"}
PROMPTS = {
    "Custom": INSTRUCTION,
    "CoT": INSTRUCTION,
    "SelfRefine": "Analyze the proposed solution for errors and improve it.",
    "ScEnsemble": "Identify the most consistent answer across the proposed solutions.",
    "ToolUse": "Choose the next tool using concrete arguments from the task and previous observations.",
}


def hotel_args(args):
    location, *preferences = args
    location = re.sub(r"^(?:location|destination)\s*=\s*", "", location)
    amenities = []
    for item in preferences:
        item = re.sub(r"^preferences\s*=\s*", "", item).strip("[] \"'")
        key, sep, value = item.partition("=")
        if sep and value.lower() in {"true", "false"}:
            if value.lower() == "false":
                continue
            item = key
        if item.isdigit() or item.lower() in {"high", "highest-rated", "highest_rated", "cheapest", "cheap"}:
            continue
        if item and not item.startswith("no_"):
            amenities.append(item)
    return [location, *amenities]


def tool_step(task, mode, text):
    parsed = task.parse_generation(text)
    content = parsed["content"].strip()
    if parsed["type"] == "invalid" or not content or parsed.get("extra_info"):
        raise InvalidOutput(parsed.get("extra_info") or content or "Empty tool output")
    if parsed["type"] == "answer":
        return content.splitlines()[0].strip(), None
    if "End Action" not in text:
        raise InvalidOutput("Missing End Action")
    name, *args = [s.strip() for s in content.split(",")]
    if not args and name.endswith("()"):
        name = name[:-2].strip()
    if name not in task.tools:
        raise InvalidOutput(f"Unknown tool {name}")
    try:
        function = task.tools[name].function
        if function is min or function is max:
            if not args:
                raise ValueError(f"{name} requires arguments")
        else:
            signature = inspect.signature(function)
            signature.bind(*args)
            if name == "book_hotel":
                args = hotel_args(args)
            for i, param in enumerate(signature.parameters.values()):
                if i == len(args) or param.kind == inspect.Parameter.VAR_POSITIONAL:
                    break
                key, sep, value = args[i].partition("=")
                if sep and key.strip() == param.name:
                    args[i] = value.strip()
        args = [a.strip("\"'") for a in args]
        if any(not a for a in args):
            raise ValueError("Missing tool argument")
        if name == "calculator":
            return None, arithmetic(args[0])
        if name in {"convert_currency", "estimate_final_value", "calculate_tariff"}:
            args = [arithmetic(v) for v in args]
    except (TypeError, ValueError, SyntaxError, ArithmeticError) as exc:
        raise InvalidOutput(str(exc)) from exc
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        observation = task.execute_action(", ".join([name, *args]), mode)
    errors = ("Failed to ", "Invalid action", "Cound not find", "[URL not found.]", "[Page not found.]",
              "[No previous page.]", "[Reached the bottom of the page.]", "[Reached the top of the page.]")
    if str(observation).startswith(errors):
        raise InvalidOutput(str(observation))
    return None, observation


def strategy(task_name: str) -> str:
    category = task_name.split("/", 1)[0]
    if category == "trade_calculator":
        return (
            "\nTask-specific strategy for trade_calculator:\n"
            "- Do not answer from mental arithmetic unless a calculator Observation already contains the final value.\n"
            "- Prefer calculator for complete expressions, including quantity, unit price, conversion rate, and tariff.\n"
            "- For tariffs, final value is converted_price + converted_price * tariff_rate / 100.\n"
            "- For route/list tasks, calculate each candidate completely, then use find_minimum/find_maximum only on completed final values.\n"
        )
    if category == "travel_itinerary_planning":
        return (
            "\nTask-specific strategy for travel_itinerary_planning:\n"
            "- Do not guess budgets. First call find_flights with the requested from/to locations and date.\n"
            "- Then call book_hotel with the destination and required preferences.\n"
            "- Choose cheapest or highest-rated options exactly as requested.\n"
            "- Use budget_calculator(flight_price, hotel_price_per_night, num_nights) after flight and hotel Observations are available.\n"
        )
    if category == "web_browsing":
        return (
            "\nTask-specific strategy for web_browsing:\n"
            "- Never invent emails, prices, departments, phone numbers, expertise, or names.\n"
            "- Start with view if the current page content is unknown.\n"
            "- Use click_url only for URLs shown as clickable in the current Observation.\n"
            "- Use scroll_down/scroll_up to inspect more page content before answering.\n"
            "- Answer only after the requested value appears in an Observation.\n"
        )
    return ""


def tool_context(prompt, task):
    if "find_flights" in task.tools:
        signature = inspect.signature(task.tools["find_flights"].function)
        prompt = re.sub(r"Signature: find_flights\(.*", lambda _: f"Signature: find_flights{signature}", prompt)
    if "book_hotel" in task.tools:
        prompt += (
            "\nFor book_hotel, pass the location and only explicitly required amenities. "
            "Pass the location alone when no amenities are specified. Check exclusions in the results. "
            "Compare prices and ratings in the returned list."
        )
    return prompt


def tool_prompt(context, feedback, hints):
    if feedback:
        context += f"\n\nPrevious tool calls and observations:\n{feedback}\n"
    return (
        context + hints + "\n\nTOOL USE STEP:\n"
        "Choose exactly one next tool call that can help solve the task.\n"
        "Use only tool names shown above. Arguments must be concrete literal values from the task or previous Observation.\n"
        "Do not chain tools inside arguments. Do not write multiple Action blocks.\n"
        "If the current Observations do not contain enough information for a final answer, call another relevant tool instead of guessing.\n"
        "Return only: Action: tool_name, argument_1, argument_2 End Action\n"
        "Do not output Answer in this step. Do not include explanations."
    )


def reasoning_prompt(instruction, feedback, hints):
    return (
        f"Instruction: {instruction}\n\nPrevious tool calls and observations:\n{feedback}\n"
        + hints + "\nREASONING STEP:\n"
        "Use only the task statement and tool Observations to answer. Think step by step if needed.\n"
        "Do not invent missing web/travel/table values. If the Observations are insufficient, say you need more information in your reasoning and finish with Answer: NEED_MORE_INFO.\n"
        "When you do know the result, finish with exactly one final answer line beginning with Answer: followed by the actual value, for example Answer: 42.\n"
        "Never output placeholder words such as computed_answer, final_answer, or NEED_MORE_INFO when a real value is available.\n"
        "Do not output Action in this step."
    )


class ToolAnswer(str):
    def __new__(cls, value, evidence=""):
        answer = super().__new__(cls, value)
        answer.evidence = evidence
        return answer


def navigation(feedback):
    _, found, page = feedback.rpartition("[Web Page Name: ")
    if not found:
        return ""
    page = page.split("\n----------", 1)[0]
    actions = [f"click_url, {url}" for url in re.findall(r"\[Clickable '([^']+)'\]", page)]
    position = re.search(r"\[Viewing page (\d+) of (\d+)\]", page)
    if position:
        current, total = map(int, position.groups())
        if current < total:
            actions.append("scroll_down")
        if current > 1:
            actions.append("scroll_up")
    if "[Opened page:" in feedback:
        actions.append("go_to_previous_page")
    if not actions:
        return ""
    return (
        "\nThe current view is already visible. Calling view again returns the same content. "
        "For navigation choose one of these actions:\n"
        + "\n".join(f"Action: {action} End Action" for action in dict.fromkeys(actions))
    )


async def review(operators, node, depth, instruction, inputs, tools=()):
    if node.op == "ScEnsemble":
        choices = {chr(65 + i): value for i, value in enumerate(dict.fromkeys(filter(None, inputs)))}
        if len(choices) < 2:
            return next(iter(choices.values()), "")

        def select(text):
            key = text.strip().upper()
            if key not in choices:
                if operators.validator:
                    raise InvalidOutput("Expected one of " + ", ".join(choices))
                return ""
            return choices[key]

        options = "\n".join(f"{key}: {value}" for key, value in choices.items())
        prompt = f"{instruction}\nProposed answers:\n{options}\nReturn only the letter of the best answer."
        return await operators.generate(node, depth, prompt, select)

    evidence = "\n".join(getattr(item, "evidence", "") for item in inputs)
    prompt = reasoning_prompt(instruction, evidence, "\nProposed answers:\n" + "\n".join(inputs))

    def parse(text):
        if operators.validator:
            return ToolAnswer(final_answer(text, instruction, review=True, tools=tools), evidence)
        value = answer_line(text, review=True)
        if not value or value.startswith("NEED_MORE_INFO"):
            return ""
        return ToolAnswer(value, evidence)

    return await operators.generate(node, depth, prompt, parse)


async def run(operators, node, depth, query, inputs):
    original, mode = query.tools
    if inputs:
        return await review(operators, node, depth, original.instruction, inputs, original.tools)
    task = copy.deepcopy(original)
    task.reset()
    hints = strategy(task.name)
    context = tool_context(query.text, task)
    feedback = ""
    custom = node.op == "Custom"
    observations = []

    def parse(text):
        if "Answer:" in text and (reasoning or "Action:" not in text):
            if custom and not reasoning:
                raise InvalidOutput("The tool step requires an Action, not an answer.")
            answer = answer_line(text)
            if not answer:
                raise InvalidOutput("Missing answer after Answer:")
            if operators.validator:
                parsed = task.parse_generation(f"Answer: {answer}")
                if parsed["type"] != "answer" or parsed.get("extra_info"):
                    raise InvalidOutput("Expected a final answer.")
                answer = final_answer(text, task.instruction, tools=task.tools)
            return answer, ""
        if "Action:" not in text:
            raise InvalidOutput("Expected Action: tool, arguments End Action or Answer: value")
        action = text.partition("Action:")[2].strip()
        content, end, _ = action.partition("End Action")
        if not end and content:
            content = content.splitlines()[0]
        if not content.strip():
            raise InvalidOutput("Missing tool name after Action:")
        action = f"Action: {content.strip()} End Action"
        _, observation = tool_step(task, mode, action)
        if custom:
            name = content.partition(",")[0].strip().removesuffix("()")
            observations.append((name, str(observation)))
        return None, f"{action}\nObservation: {observation}\n"

    for _ in range(10):
        for reasoning in (False, True):
            lookup = next_lookup(task, observations) if custom else ""
            if reasoning:
                if lookup:
                    break
                guidance = response_guidance(task, observations) if custom else ""
                prompt = reasoning_prompt(task.instruction, feedback, guidance or hints)
            elif lookup and "calculate_tariff" in task.tools:
                prompt = lookup
            elif lookup and "click_url" in task.tools and "Action:" in lookup:
                prompt = browser_prompt(task.instruction, observations, lookup)
            else:
                menu = navigation(feedback) if "click_url" in task.tools else ""
                prompt = tool_prompt(context, feedback, "" if menu else hints)
                if menu:
                    prompt += f"\nTask: {task.instruction}\n{menu}"
                if lookup:
                    prompt += f"\n{lookup}\nReturn exactly one Action from the available tools."
            try:
                answer, trace = await operators.generate(
                    node, depth, prompt, parse, stop=None if reasoning else ["End Action"]
                )
            except InvalidOutput as exc:
                if operators.validator:
                    raise
                feedback += f"Observation: {exc}\n"
                break
            if answer == "NEED_MORE_INFO":
                break
            if answer is not None:
                return ToolAnswer(answer, feedback)
            feedback += trace
    if operators.validator:
        raise InvalidOutput("Tool turn limit reached")
    return ToolAnswer("", feedback)
