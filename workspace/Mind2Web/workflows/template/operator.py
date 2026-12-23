import re

from benchmarks.mind2web import extract_action, validate
from weave.operators import InvalidOutput
from .op_prompt import CUSTOM, INSTRUCTION


INITIAL = "Custom"
MAX_TOKENS = 512
MIN_INPUTS = {"ScEnsemble": 2}
STANDALONE = {"ScEnsemble"}
PROMPTS = {
    "Custom": CUSTOM,
    "CoT": INSTRUCTION,
    "SelfRefine": (
        "Review the proposed action against the current observation. Check the element, action type, "
        "and value. Keep a valid action unless another choice better matches the task."
    ),
    "ScEnsemble": "Select the proposed action that best advances the task.",
    "Action": "Choose the next action using the visible elements and previous actions.",
}


def controls(observation):
    click_ids = unique(re.findall(r"id=(\d+)", observation))
    type_ids = []
    select_map = {}

    for match in re.finditer(r"<(?:textarea|input)\s+id=(\d+)([^>]*)/?>", observation, re.I):
        elem_id = match.group(1)
        attrs = match.group(2).lower()
        if not re.search(r"\b(?:checkbox|radio|submit|reset|file|hidden|button)\b", attrs):
            type_ids.append(elem_id)

    for match in re.finditer(r"<select\s+id=(\d+)\b[^>]*>", observation, re.I):
        select_map[match.group(1)] = []

    label_select_pattern = re.compile(
        r"<(?:label|div|span)\s+id=(\d+)[^>]*>\s*<select\b(?!\s+id=)[^>]*>(.*?)</select>\s*</(?:label|div|span)>",
        flags=re.DOTALL | re.IGNORECASE,
    )
    direct_select = re.compile(r"<select\s+id=(\d+)\b[^>]*>(.*?)</select>", re.I | re.S)
    for match in (*direct_select.finditer(observation), *label_select_pattern.finditer(observation)):
        elem_id, option_blob = match.groups()
        values = unique(
            [
                re.sub(r"\s+", " ", value).strip()
                for value in re.findall(
                    r"<option[^>]*>\s*(.*?)\s*</option>", option_blob, flags=re.DOTALL | re.IGNORECASE
                )
            ]
        )
        if values:
            select_map[elem_id] = values

    for match in re.finditer(r"<(?:span|div|label)\s+id=(\d+)([^>]*)>", observation, flags=re.IGNORECASE):
        elem_id = match.group(1)
        attrs = match.group(2).lower()
        if elem_id not in select_map and any(
            token in attrs for token in ["listbox", "combobox", "option", "menuitem"]
        ):
            select_map[elem_id] = []

    return click_ids, unique(type_ids), select_map


def action_space(observation):
    click_ids, type_ids, select_map = controls(observation)
    lines = ["Structured legal action space for the current observation:"]
    if click_ids:
        lines.append("CLICK ids:")
        lines.append("- " + ", ".join(click_ids))
    if type_ids:
        lines.append("TYPE ids:")
        lines.append("- " + ", ".join(type_ids))
    if select_map:
        lines.append("SELECT fields:")
        for elem_id, values in select_map.items():
            if values:
                lines.append(f"- {elem_id}: [{', '.join(values)}]")
            else:
                lines.append(f"- {elem_id}")

    lines.extend(
        [
            "Hard constraints:",
            "- The chosen id must come from the lists above.",
            "- Use TYPE only with ids under TYPE ids.",
            "- Use SELECT only with ids under SELECT fields and copy one visible value exactly when values are listed.",
            "- If an id is not listed above, do not output it.",
        ]
    )
    return "\n".join(lines)


def ranked_actions(observation, candidates):
    visible, text, selects = controls(observation)
    lines = ["Candidates in descending order of relevance:"]
    for key in candidates:
        if key not in visible:
            continue
        if key in text:
            lines.append(f"- Text field: TYPE [{key}] [value]")
        elif key in selects:
            lines.append(f"- Choice field: SELECT [{key}] [value]")
        else:
            lines.append(f"- CLICK [{key}]")
    return "\n".join(lines)


def unique(values):
    return list(dict.fromkeys(values))


def normalize(op, text):
    return extract_action(text)


async def vote(operators, node, depth, prompt, candidates, observation):
    choices = {chr(65 + i): action for i, action in enumerate(dict.fromkeys(candidates))}

    def select(text):
        letter = text.strip().upper()
        if letter not in choices:
            if operators.validator:
                raise InvalidOutput("Select one of " + ", ".join(choices))
            return ""
        action = choices[letter]
        error = action_error(action, observation)
        if operators.validator and error:
            raise InvalidOutput(error)
        return action

    if len(choices) == 1 and (not operators.validator or not action_error(choices["A"], observation)):
        return select("A")
    options = "\n".join(f"{key}: {value}" for key, value in choices.items())
    return await operators.generate(
        node, depth, f"{prompt}\nProposed actions:\n{options}\nReturn only the letter of the best action.", select
    )


def describe(observation, element):
    tag = re.search(rf"<(\w+)\s+id={re.escape(element)}\b([^>]*)>", observation)
    if not tag:
        return ""
    name, attrs = tag.groups()
    body = observation[tag.end():]
    if name in ("input", "img") or attrs.endswith("/"):
        body = ""
    else:
        body = body.partition(f"</{name}>")[0]
        body = re.sub(r"<[^>]+>", " ", body)
    return " ".join(f"{name} {attrs.rstrip('/')} {body}".split())[:125]


def options(observation, candidates):
    visible, fields, selects = controls(observation)
    result = {}
    for key in unique(candidates or visible):
        if key not in visible:
            continue
        if key in fields:
            op = "TYPE"
        elif key in selects and (selects[key] or re.search(rf"<select id={key}\b", observation)):
            op = "SELECT"
        else:
            op = "CLICK"
        result[chr(65 + len(result))] = (op, key, describe(observation, key))
    return result


def decode(text, choices, task=""):
    field = choices.get("A")
    lines = [line.strip().strip("\x60*") for line in text.splitlines() if line.strip()]
    for line in reversed(lines):
        line = re.sub(
            r"^(?:(?:final |next )?(?:option|choice|answer|action)|value for A|letter and value)\s*:\s*",
            "", line, flags=re.I,
        )
        if not line:
            continue
        click = re.fullmatch(r"([A-Z])[.):]\s*CLICK\s*\[([^\]]+)\]", line, re.I)
        if click and click[1].upper() in choices:
            op, key, description = choices[click[1].upper()]
            if op == "CLICK" and click[2].casefold() in description.casefold():
                return f"CLICK [{key}]"
        entry = re.fullmatch(r"([A-Z])[.):]\s*(TYPE|SELECT)\s*\[([^\]]+)\](?:\s+[^[]*)?", line, re.I)
        if entry and entry[1].upper() in choices:
            op, key, _ = choices[entry[1].upper()]
            if op == entry[2].upper() and entry[3] != entry[1]:
                return f"{op} [{key}] [{entry[3]}]"
        if field and field[0] != "CLICK":
            value = re.search(r"(?:\bvalue\b[^:\[\]]{0,55}:|^(?:TYPE|SELECT))\s*\[([^\]]+)\]\.?$", line, re.I)
            if value and value[1].upper() not in choices and (not value[1].isdigit() or value[1] in task):
                return f"{field[0]} [{field[1]}] [{value[1]}]"
        match = re.fullmatch(
            r"(?:([A-Z])[.):]\s*)?(?:(CLICK|TYPE|SELECT)\s*)?"
            r"(?:\[([A-Z])\]|([A-Z])\b)(?:[.): -]*(.*))?",
            line, re.I,
        )
        if match:
            prefix, op, bracket, bare, value = match.groups()
            label = (bracket or bare).upper()
            if label not in choices or prefix and prefix.upper() != label:
                continue
            default, key, _ = choices[label]
            op = op.upper() if op else default
            if op == "CLICK" and value and not (match[2] or prefix or bracket):
                continue
            if op == "CLICK" and (not value or not value.startswith("[")):
                return f"CLICK [{key}]"
            value = value or ""
        elif field and field[0] != "CLICK" and (
            re.fullmatch(r"\[[^]\n]+\]", line) or line.lower() in task.lower()
        ):
            op, key, _ = field
            value = line
        else:
            continue
        for left, right in (("[", "]"), ('"', '"'), ("'", "'")):
            if len(value) > 1 and value.startswith(left) and value.endswith(right):
                value = value[1:-1]
        return f"{op} [{key}] [{value}]"
    return extract_action(text)


def action_error(action, observation):
    error = validate(action, observation)
    if error:
        return error
    op, element = action.split()[:2]
    if op == "CLICK":
        return None
    _, fields, menus = controls(observation)
    if element[1:-1] not in (fields if op == "TYPE" else menus):
        return f"{element} does not support {op}"


def alias(action, choices):
    for label, (_, key, _) in choices.items():
        if f"[{key}]" in action:
            return action.replace(f"[{key}]", f"[{label}]", 1)
    return action


async def run(operators, node, depth, query, inputs):
    history = []
    actions = []
    for index, obs in enumerate(query.observations):
        choices = options(obs, query.candidates[index] if query.candidates else ())
        proposals = [v[index] for v in inputs if v and v[index]]
        parts = [f"Task: {query.text}", "Previous actions:", *history[-5:],
                 "Visible controls, ranked most likely first:"]
        if node.op == "ScEnsemble" and proposals:
            parts.append("Element IDs: " + ", ".join(key for _, key, _ in choices.values()))
            for op, key, description in choices.values():
                parts.append(f"id={key} {op} {description}")
            action = await vote(operators, node, depth, "\n".join(parts), proposals, obs)
        else:
            for label, (op, _, description) in choices.items():
                parts.append(f"{label}. {op} [{label}] {description}")
            if proposals:
                parts.append("Proposed actions:")
                parts.extend(alias(p, choices) for p in proposals)
            if choices and choices["A"][0] in ("TYPE", "SELECT"):
                parts.extend([
                    f"Current field A: {choices['A'][2]}",
                    f"Task: {query.text}",
                    "Extract the value to fill in A. For a search use only the main entity or keyword. "
                    "For a location use the city or zip. Preserve spelling and case. Omit units.",
                    "Return just the field value in square brackets. "
                    "If a different control is clearly needed, return its letter and any required value.",
                    "Value for A:",
                ])
            else:
                parts.extend([
                    "Choose the single next control. Prefer A unless there is strong evidence for a different control.",
                    "Use the previous actions to avoid repeating a completed step. Prefer exact task matches.",
                    "Reply with just the letter. For TYPE or SELECT append the requested value in brackets.",
                    "Choice:",
                ])

            def parse(text):
                action = decode(text, choices, query.text)
                if operators.validator:
                    error = action_error(action, obs)
                    if error:
                        if "requires a value" in error:
                            error += ". Append the requested text in brackets to the field letter, or choose a click."
                        elif choices and choices["A"][0] != "CLICK":
                            error += ". Supply the field value alone in brackets, or one complete action."
                        else:
                            error += ". Use one letter for a button or append a value in brackets for a field."
                        raise InvalidOutput(error)
                return action

            action = await operators.generate(node, depth, "\n".join(parts), parse)
        match = re.search(r"\[(\d+)\]", action)
        desc = describe(obs, match[1]) if match else ""
        if query.candidates:
            history.append(re.sub(r"\s*\[\d+\]", "", action, count=1) + " " + desc)
        else:
            history.append(f"Action: \x60{action}\x60 {desc}")
        actions.append(action)
    return tuple(actions)
