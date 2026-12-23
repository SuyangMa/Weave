from weave import answer

from .op_prompt import INSTRUCTION


INITIAL = "AnswerGenerate"
XML_OPERATORS = {**answer.XML_OPERATORS, "MultiGenerateCoT": answer.XML_OPERATORS["CoT"]}
PROMPTS = {
    **XML_OPERATORS,
    "SelfRefine": INSTRUCTION + "\n" + XML_OPERATORS["SelfRefine"],
}
