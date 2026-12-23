import ast
import contextlib
import copy
import importlib
import io
import sys
from pathlib import Path

from .base import Example, Query, partition


def score(output, reference):
    if reference.check_answer(output):
        return 1.0
    try:
        parsed = ast.literal_eval(output)
    except (ValueError, SyntaxError):
        return 0.0
    expected = reference.expected_output
    if isinstance(expected, list) and isinstance(parsed, list):
        return float(reference.compare_list(parsed, expected))
    return float(parsed == expected)


def examples(root, test):
    root = root / "M3ToolEval"
    sys.path.insert(0, str(root.resolve()))
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            native = importlib.import_module("tasks")
            if root.resolve() not in Path(native.__file__).resolve().parents:
                raise ImportError("Unexpected M3ToolEval tasks package")
            tasks = list(native.get_task_iterator())
    finally:
        sys.path.pop(0)
    for i in partition(tasks, test, lambda t: t.name.split("/", 1)[0]):
        task = tasks[i]
        mode = native.ActionMode.TEXT_AS_ACTION
        prompt, _ = task.get_prompt(mode)
        environment = copy.copy(task)
        del environment.expected_output
        yield Example(Query(prompt, tools=(environment, mode)), task)
