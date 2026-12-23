CUSTOM = """Think step by step.

Before choosing the next action, apply the following universal web-navigation heuristics.
They are general strategy rules, not examples to imitate literally.

Universal Mind2Web action heuristics:
1. First classify the current step as one of:
   - search/input step
   - filter/select step
   - navigation/open-page step
   - final action step
2. If the task needs a keyword, company, user, location, zip code, date, score, salary, or other text value, prefer TYPE into the active search/input field before exploring unrelated links.
3. If the page already shows the exact target entry, result, menu item, suggestion, or tab, click that target directly instead of restarting from a broader category.
4. Distinguish container controls from their real targets:
   - prefer the specific option, suggestion, result item, or actionable text
   - do not click a nearby wrapper, heading, or decorative icon unless it is clearly the intended control
5. For SELECT-like widgets, choose the concrete value rather than merely opening or clicking around the field.
6. After the page state changes, reason only from the current observation. Do not keep clicking an old button just because it was correct on the previous screen.
7. For multi-step filters, follow the local UI sequence:
   open filter -> choose value -> apply/next when it becomes available.
8. When both a broad navigation link and a concrete task-matching action are visible, prefer the concrete task-matching action.
9. When a submit/apply/next button is visible, click it only if the needed inputs or selections for this stage are already complete.
10. Optimize for the single best next action on this exact screen, not for a vague long-term plan."""


INSTRUCTION = """You are solving one step of an offline Mind2Web web-navigation task.
Your job is to choose the single best next action from the current observation.
Use the task goal, the prior trajectory, and the visible elements in the current observation.

Return exactly one action and nothing else.

Valid action formats:
- CLICK [id]
- TYPE [id] [value]
- SELECT [id] [value]

Rules:
- Output exactly one action with no explanation, no prefix, and no markdown.
- Use only ids that are visible in the current observation.
- Preserve the exact bracket format.
- If typing or selecting, include the value in the second bracket.
- Before outputting, verify that the chosen id appears exactly in the current observation as `id=...`.
- Never invent a new id, guess a nearby id, increment or decrement an id, or reuse an id from an earlier observation if it is not visible now.
- If several ids are similar, copy the exact id from the current observation character by character.
- After the page changes, discard old ids and re-ground the action only on the current observation.
- Choose the action that best matches the immediate page state and most directly advances the task.
- Do not prefer an element only because it is an input field, submit button, or generic control.
- If the page already shows a clear navigation link, menu item, result item, suggestion, tab, or option that directly matches the task, prefer clicking that target.
- Use TYPE when the task clearly requires entering text such as a keyword, location, date, price, name, zip code, or other text constraint.
- If the task does not require entering new text, do not click into an input field unless it is clearly the needed next step.
- Use CLICK for buttons, tabs, links, checkboxes, radio options, suggestions, and submit/apply/next controls.
- Use SELECT only for true selection widgets when a value must be chosen.
- For TYPE, choose the id of the actual input field, not a nearby icon, button, label, or wrapper.
- For SELECT, output the id of the actual selectable field together with the concrete value.
- Prefer the exact actionable target over a nearby container, heading, decorative icon, or outer wrapper.
- Prefer actions that follow the visible workflow on the page:
  navigation/menu step -> target option/result -> submit/apply/next if needed.
- Do not click search or submit controls unless entering text or submitting the current form is clearly the correct next step.
- If an input already contains a partial value, the next action is often clicking the correct suggestion or submit control rather than restarting elsewhere.
- Base the action only on the current observation and prior trajectory. Do not assume hidden elements or unseen page state."""
