import asyncio

from weave.operators import InvalidOutput
from . import programmer
from .op_prompt import ENSEMBLE, INSTRUCTION, PROGRAM_BODY, PROGRAMMER, REFINE


INITIAL = ("CoT", "Programmer")
WARMUP = 30
MAX_TOKENS = 1024
OPTIMIZER_MAX_TOKENS = MAX_TOKENS
MIN_INPUTS = {"ScEnsemble": 2}
PROMPTS = {
    "CoT": INSTRUCTION,
    "MultiGenerateCoT": INSTRUCTION,
    "SelfRefine": REFINE,
    "ScEnsemble": ENSEMBLE,
    "Programmer": PROGRAMMER,
}


def prepare(op, question, inputs):
    if op == "SelfRefine":
        return question + "\nSolution:\n" + "\n".join(inputs) + "\n"
    if op == "ScEnsemble":
        choices = "".join(f"{chr(65 + i)}: \n{value}\n\n\n" for i, value in enumerate(inputs))
        return (
            f"{question}\nSeveral solutions have been generated to address the given question. "
            f"They are as follows:\n{choices}\n"
        )
    return question + "\n"


async def run(operators, node, depth, query, inputs):
    if node.op != "Programmer":
        return await operators.standard(node, depth, query, inputs)
    feedback = ""
    retry = False
    for attempt in range(4):
        prompt = PROGRAM_BODY.format(problem=query.text, analysis="None", feedback=feedback)
        text = await operators.generate(node, depth, prompt, lambda value: value, validation_retry=retry)
        try:
            code = programmer.source(text)
        except (KeyError, TypeError, ValueError) as exc:
            error = str(exc)
        else:
            try:
                return await asyncio.to_thread(programmer.execute, code)
            except ValueError as exc:
                error = str(exc)
                if attempt < 2 and not retry:
                    feedback = (
                        "\nThe result of the error from the code you wrote in the previous round:\n"
                        f"Code: {code}\n\nStatus: Error, {error}"
                    )
                    continue
        if not operators.validator:
            return ""
        if retry:
            raise InvalidOutput(error)
        retry = True
        feedback = f"\nPrevious output:\n{text}\nValidation error: {error}\nCorrect the code."
    raise InvalidOutput("Programmer retry limit reached")
