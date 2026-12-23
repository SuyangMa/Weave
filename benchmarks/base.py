import json
import random
import re
import string
from collections import Counter, defaultdict
from dataclasses import dataclass


@dataclass
class Query:
    text: str
    observations: tuple = ()
    tools: object = None
    history_observations: tuple = ()
    candidates: tuple = ()


@dataclass
class Example:
    query: Query
    reference: object


def records(root, dataset, test):
    split = "test" if test else "validate"
    with (root / f"{dataset}_{split}.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def identified(row, text):
    for key in ("_id", "id", "question_id", "idx"):
        value = row.get(key)
        if value is not None and str(value).strip():
            return f"ID: {value}\n{text}"
    return text


def f1(left, right):
    def tokens(text):
        text = str(text).lower().translate(str.maketrans("", "", string.punctuation))
        return re.sub(r"\b(a|an|the)\b", " ", text).split()

    a, b = tokens(left), tokens(right)
    overlap = sum((Counter(a) & Counter(b)).values())
    return 2 * overlap / (len(a) + len(b)) if overlap else 0.0


def partition(items, test, group=lambda x: ""):
    grouped = defaultdict(list)
    for index, item in enumerate(items):
        grouped[group(item)].append(index)
    rng = random.Random(42)
    selected = []
    for name in sorted(grouped):
        indices = grouped[name]
        rng.shuffle(indices)
        count = max(1, round(len(indices) / 5))
        selected.extend(indices[count:] if test else indices[:count])
    return sorted(selected)
