from functools import lru_cache
from importlib import import_module


DATASETS = {
    "MATH": "MATH",
    "GSM8K": "GSM8K",
    "DROP": "DROP",
    "2WikiMultihopQA": "Two_WikiMultihopQA",
    "Mind2Web": "Mind2Web",
    "M3ToolEval": "M3ToolEval",
}


@lru_cache
def operators(dataset):
    return import_module(f"workspace.{DATASETS[dataset]}.workflows.template.operator")
