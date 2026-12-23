INSTRUCTION = """You are solving an M3ToolEval task inside a controlled tool loop.
Follow the step-specific instruction in the input exactly.

TOOL USE STEP rules:
- Return exactly one tool call and no explanation.
- Use only tool names shown in the input tool list.
- Do not chain tools in one Action. Do not write multiple Action blocks.
- Tool arguments must be concrete literal values from the task or previous Observation, not another tool call or a placeholder.
- If the current Observations do not contain enough information, call another relevant tool instead of guessing.
- Format: Action: tool_name, argument_1, argument_2 End Action

REASONING STEP rules:
- Use only the task statement and previous Observations to reason step by step if needed.
- Do not invent missing web/travel/table values; ground the final answer in Observations whenever the task depends on tool data.
- If the Observations are insufficient, say you need more information in your reasoning and finish with Answer: NEED_MORE_INFO.
- When you do know the result, finish with exactly one final line beginning with Answer: followed by the actual value, for example Answer: 42.
- Never output placeholder words such as computed_answer, final_answer, or NEED_MORE_INFO when a real value is available.
- Do not output Action during REASONING STEP."""
