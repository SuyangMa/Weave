from functools import lru_cache
from importlib import import_module
from pathlib import Path

from workspace import DATASETS

from .base import Example, Query

__all__ = ["DATASETS", "Example", "Query", "examples", "score", "validate"]


@lru_cache
def benchmark(dataset):
    return import_module("benchmarks." + DATASETS[dataset].lower())


def examples(directory, dataset, test):
    return benchmark(dataset).examples(Path(directory), test)


def score(dataset, output, reference):
    return benchmark(dataset).score(output, reference) if output else 0.0


def validate(dataset, output, observation=""):
    if not output.strip():
        return "Empty output"
    check = getattr(benchmark(dataset), "validate", None)
    return check(output, observation) if check else None
