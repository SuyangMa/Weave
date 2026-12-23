from .op_prompt import INSTRUCTION


INITIAL = "CoT"
FINAL_FORMAT = "Return one line in the format Final Answer: <number>, without units or reasoning."


PROMPTS = {
    "CoT": INSTRUCTION,
    "SelfRefine": "Analyze the proposed solution for errors and improve it.",
    "ScEnsemble": "Identify the most consistent answer across the proposed solutions.",
    "FormatFinal": "Extract a concise final answer from the proposed solution.",
}
