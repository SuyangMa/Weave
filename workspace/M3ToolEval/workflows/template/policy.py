import re

from weave.operators import InvalidOutput


def answer_line(text, *, review=False):
    split = text.rpartition if review else text.partition
    value = split("Answer:")[2].strip()
    return value.splitlines()[0].strip() if value else ""


def final_answer(text, instruction, *, review=False, tools=()):
    value = answer_line(text, review=review)
    if not value or "Action:" in value or "End Action" in value or "Answer:" in value:
        raise InvalidOutput("Expected a final answer value, not a tool call.")
    call = re.match(r"([\w.-]+)\s*[(,]", value)
    if call and call[1] in tools:
        raise InvalidOutput("A tool call cannot be used as the final answer.")
    token = value.strip(" \t'\"`*<>[]{}.,!").casefold()
    if re.fullmatch(r"need[ _-]+more[ _-]+info(?:rmation)?", token):
        if review:
            raise InvalidOutput("A review must return a final answer.")
        return "NEED_MORE_INFO"
    if value == "..." or re.fullmatch(r"(?:computed|final)[ _-]+answer|placeholder|xxx", token):
        raise InvalidOutput("Replace the placeholder with the requested value.")
    if "total budget" in instruction.lower() and not re.fullmatch(r"\d+(?:\.\d+)?", value):
        raise InvalidOutput("Return the total budget as one number, without a formula or units.")
    pattern = re.search(r"format of ['\"]([^'\"]+)['\"]", instruction, re.I)
    if pattern:
        template = pattern[1].lower()
        if token == template or re.fullmatch(r"x{2,}(?:[.@]x+)*", token):
            raise InvalidOutput("Do not copy the format placeholder.")
        if template == "xxx@xxx.xxx" and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value):
            raise InvalidOutput("Return an email address.")
        if template in {"xx.xx", "xx"} and not re.fullmatch(r"\d+(?:\.\d+)?" if "." in template else r"\d+", value):
            raise InvalidOutput("Return a number without a unit.")
    return value


def words(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def web_requirement(instruction, pages):
    question = instruction.splitlines()[0].rstrip(".?")
    match = re.search(r"\b(price|email|phone number|expertise|department) of (.+)", question, re.I)
    if match:
        field, subject = match.groups()
        labels = {"price": "price:", "email": "email:", "phone number": "phone:",
                  "expertise": "expertise:", "department": "team:"}
        label = labels[field.lower()]
        if subject.startswith("["):
            subject = subject[1:].partition("]")[0]
        for name in subject.split(","):
            target = words(name)
            if any(target in words(page) and (label in page.lower() or
                   (label == "team:" and " department" in page.lower())) for page in pages):
                continue
            section = "product" if label == "price:" else "team"
            return f"Browse the {section} pages for {name.strip()}. Locate the {field} before answering."
    elif "phone number is " in question:
        phone = question.split("phone number is ")[1].strip()
        if not any(phone in page for page in pages):
            return "Inspect team member profiles for the requested phone number."
    elif "how many people" in question.lower() and not any("team:" in p.lower() for p in pages):
        return "Open the requested team directory before counting its members."
    return ""


def browse(instruction, pages):
    if not pages:
        return "The page is not visible yet. Start with Action: view End Action"
    need = web_requirement(instruction, pages)
    if not need:
        return ""
    current = pages[-1]
    seen = {p.partition("[Web Page Name: ")[2].partition("]")[0] for p in pages}
    links = re.findall(r"\[Clickable '([^']+)'\]", current)
    terms = set(words(need).split()) | set(words(instruction.splitlines()[0].split("[")[0]).split())
    choices = [url for url in links if url not in seen]
    if re.search(r"\bteam:", current, re.I) and " of " in instruction:
        target = words(instruction.splitlines()[0].split(" of ")[-1])
        choices = [url for url in choices if target in words(url)]
    if choices:
        def relevance(url):
            parts = words(url.rsplit("/", 1)[-1]).split()
            return sum(word in terms or word.rstrip("s") in terms for word in parts)

        best = max(choices, key=relevance)
        action = f"click_url, {best}"
    else:
        position = re.search(r"\[Viewing page (\d+) of (\d+)\]", current)
        if position and int(position[1]) < int(position[2]):
            action = "scroll_down"
        elif len(seen) > 1:
            action = "go_to_previous_page"
        else:
            return need
    return f"{need}\nSuggested next step: Action: {action} End Action"


def trip_dates(instruction):
    return list(dict.fromkeys(re.findall(r"\b\d{4}-\d{2}-\d{2}\b", instruction)))


def trade_plan(instruction):
    text = instruction.lower()
    if "list of" in text:
        operation = "list"
    elif re.search(r"\b(least|lowest|minimum|cheapest)\b", text):
        operation = "find_minimum"
    elif re.search(r"\b(highest|maximum|most profitable|more profitable)\b", text):
        operation = "find_maximum"
    else:
        return "", 1
    counts = re.findall(r"\b(two|three|four|five)\b", text)
    count = {"two": 2, "three": 3, "four": 4, "five": 5}.get(counts[-1] if counts else "", 0)
    return operation, count or len(re.findall(r"\b(?:option|route|commodity) \d+:", text)) or 2


def trade_step(task, observations):
    operation, count = trade_plan(task.instruction)
    amounts = [body for tool, body in observations if tool == "calculator"]
    if len(amounts) < count:
        return trade_prompt(task.instruction, len(amounts), count)
    if operation in task.tools and not any(tool == operation for tool, _ in observations):
        values = ", ".join(amounts)
        return (
            f"TOOL USE STEP\nTask: {task.instruction}\nCalculated values: {values}\n"
            f"Compare these observations. Return only Action: {operation}, {values} End Action"
        )
    return ""


def next_lookup(task, observations):
    if "calculate_tariff" in task.tools and "calculator" in task.tools:
        return trade_step(task, observations)
    if "click_url" in task.tools:
        pages = [body for _, body in observations if "[Web Page Name:" in body]
        return browse(task.instruction, pages)
    if "find_flights" in task.tools and "book_hotel" in task.tools and "budget" in task.instruction.lower():
        dates = trip_dates(task.instruction)
        quotes = [(tool, body) for tool, body in observations if body.strip() not in {"", "[]", "None"}]
        if len(dates) > 1 and "budget_calculator" in task.tools:
            completed = {}
            active = None
            for tool, body in quotes:
                if tool == "find_flights":
                    active = next((day for day in dates if day in body), None)
                if tool == "budget_calculator" and active:
                    completed[active] = body.strip()
            remaining = [day for day in dates if day not in completed]
            if not remaining:
                if "sum" in task.tools and quotes[-1][0] == "budget_calculator":
                    amounts = ", ".join(completed[day] for day in dates)
                    return f"Combine the observed leg budgets. Use Action: sum, {amounts} End Action"
                return ""
            if active != remaining[0]:
                places = re.findall(r'"([^"]+)"', task.instruction)
                if len(places) == len(dates) + 1:
                    i = dates.index(remaining[0])
                    return f"Next leg: Action: find_flights, {places[i]}, {places[i + 1]}, {dates[i]} End Action"
                return f"Find the flight for the leg on {remaining[0]} using the specified departure city."
            start = max(i for i, (tool, _) in enumerate(quotes) if tool == "find_flights")
            quotes = quotes[start:]
        offers = {tool for tool, _ in quotes}
        if "find_flights" not in offers:
            return "Use find_flights with the origin, destination and date from the task."
        if "book_hotel" not in offers:
            return "Use book_hotel with the destination and requested amenities. Omit the number of nights."
        if "budget_calculator" in task.tools and "budget_calculator" not in offers:
            return (
                "Call budget_calculator with the chosen airfare, the hotel's single-night rate and "
                "the requested night count. Do not multiply the rate by the stay length yourself."
            )
    return ""


def browser_prompt(instruction, observations, lookup):
    current = observations[-1][1] if observations else "No page loaded."
    return (
        f"TOOL USE STEP\nTask: {instruction}\nCurrent browser observation:\n{current}\n"
        f"{lookup}\nReturn only the suggested Action including End Action. Do not repeat the page."
    )


def trade_prompt(instruction, index, count):
    goal = "Calculate the complete requested amount."
    if count > 1:
        goal = (
            f"Calculate only alternative {index + 1} of {count} in the order given. "
            "Use the rates for this alternative alone. Do not combine alternatives."
        )
    elif re.search(r"\bnet (?:profit|loss)\b", instruction, re.I):
        goal = "For net profit, subtract the full cost from the full revenue."
    if re.search(r"\bdiscount\b|% off", instruction, re.I):
        goal += " Apply any eligible discount d by multiplying by (1 - d / 100)."
    return (
        f"Task: {instruction}\n\nTOOL USE STEP:\n{goal}\n"
        "Write a single numeric expression for the calculator. Use +, -, *, / and parentheses. "
        "Multiply quantity by unit price and by the conversion rate. "
        "A tariff of p percent multiplies that cost by (1 + p / 100). "
        "Apply each conversion and tariff only once. Do not subtract the original price. "
        "Use numeric literals only. Return only: Action: calculator, expression End Action"
    )


def response_guidance(task, observations):
    if "calculate_tariff" in task.tools and observations:
        if trade_plan(task.instruction)[0] == "list":
            return "\nCopy the calculator observations in order as a single list of numbers in square brackets."
        return (
            "\nThe calculator has evaluated your expression. Report the last Observation exactly "
            "as a number. Do not repeat the conversion or tariff."
        )
    if "click_url" in task.tools:
        return (
            "\nRead the requested field from the displayed pages. Use spaces in names and omit currency symbols. "
            "The browser has finished. No more tools are available."
        )
    if observations and observations[-1][0] == "sum" and "budget_calculator" in task.tools:
        return "\nThe last sum observation includes all legs. Report that number only."
    if observations and observations[-1][0] == "budget_calculator":
        if len(trip_dates(task.instruction)) > 1:
            return "\nAdd the budget_calculator subtotals once per travel leg. Return the combined budget."
        return (
            "\nThe final budget_calculator observation is the total for the entire stay. "
            "Return it as a number. Do not multiply it by the night count again."
        )
    return ""
