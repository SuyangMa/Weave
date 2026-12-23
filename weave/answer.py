import re


INSTRUCTION = """
Think step by step and solve the problem.
1. In the "thought" field, explain your thinking process in detail.
2. In the "answer" field, provide the final answer concisely and clearly. The answer should be a direct response to the question, without including explanations or reasoning.
Your task: """

FORMAT = """Given the question and the best answer, format the final answer to be concise,
accurate, and directly addressing the question. Ensure the answer is a clear,
brief statement without additional explanation or reasoning. If the answer is a
name, profession, or short phrase, provide only that information without forming a
complete sentence.
For example:
- If the answer is a person's name, just provide the name.
- If the answer is a profession, state only the profession.
- If the answer is a short phrase, give only that phrase.
- If the best answer contains arithmetic like “31+21” or “31+21=52”, compute it and output only the final numeric result (e.g., “52”), not the intermediate expression.
Do not include any prefixes like "The answer is" or "The profession is". Just provide
the answer itself.
For the question described as """

VOTE = """Identify the concise answer that appears most frequently across them. This consistency in answers is crucial for determining the most reliable solution.
In the "thought" field, provide a detailed explanation of your thought process. In the "solution_letter" field, output only the single letter ID (A, B, C, etc.) corresponding to the most consistent solution. Do not include any additional text or explanation in the "solution_letter" field.
Several answers have been generated to a same question. They are as follows:
"""

XML = "# Response format (must be strictly followed) (do not include any other formats except for the given XML format):\n"

MAX_TOKENS = 512

XML_OPERATORS = {
    "AnswerGenerate": INSTRUCTION,
    "CoT": INSTRUCTION.lstrip(),
    "FormatFinal": FORMAT,
    "ScEnsemble": VOTE,
    "SelfRefine": "Analyze the proposed solution for errors and improve it.\n" + INSTRUCTION,
}


def prompt(question):
    return (
        f"{question}\n\n{XML}"
        "<thought>The step by step thinking process</thought>\n"
        "<answer>The final answer to the question</answer>"
    )


def field(text, name):
    fields = dict(re.findall(r"<(\w+)>(.*?)</\1>", text, re.DOTALL))
    if not fields.get(name, "").strip():
        raise ValueError(f"Return a nonempty <{name}> field.")
    return fields[name].strip()


def extract(text):
    return field(text, "answer")


def retry(prompt, feedback):
    body, marker, schema = prompt.rpartition("\n\n" + XML)
    if not marker:
        raise ValueError("Missing XML response format")
    return body + feedback + marker + schema


def prepare(op, question, inputs):
    if op == "ScEnsemble":
        choices = {chr(65 + i): value for i, value in enumerate(inputs)}
        identifier = question.partition("\n")[0] + "\n" if question.startswith("ID: ") else ""
        solutions = "".join(f"{key}: \n{value}\n\n\n" for key, value in choices.items())
        body = (
            f"{identifier}{solutions}\n\n{XML}"
            "<thought>The thought of the most consistent solution.</thought>\n"
            "<solution_letter>The letter of most consistent solution.</solution_letter>"
        )

        def select(text):
            letter = field(text, "solution_letter").upper()
            if letter not in choices:
                raise ValueError("Select a letter from " + ", ".join(choices))
            return choices[letter]

        return body, select
    if op == "FormatFinal":
        question += "\nBest answer:" + "\n".join(inputs)
    if op == "SelfRefine":
        question += "\nSolution:\n" + "\n".join(inputs)
    if op in ("CoT", "MultiGenerateCoT"):
        question += "\n"
    return prompt(question), extract
