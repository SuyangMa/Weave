import re

from .base import Example, Query, records


NUMBER = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?")
TAIL = re.compile(r"(?:=|:|-|/|\*|\bStep\b|\bTherefore\b|\bSo\b)\s*$", re.I)
REPEATED = re.compile(r"(.{12,80}?)(?:\s+\1){4,}", re.I | re.S)


def number(text):
    matches = NUMBER.findall(str(text))
    return float(matches[-1].replace(",", "")) if matches else None


def validate(output, observation=""):
    if number(output) is None:
        return "No numeric answer"
    if TAIL.search(output) or REPEATED.search(output):
        return "Incomplete or repeated answer"


def score(output, reference):
    a, b = number(output), number(reference)
    return float(a is not None and b is not None and abs(a - b) <= 1e-6)


def examples(root, test):
    for row in records(root, "gsm8k", test):
        yield Example(Query(row["question"]), row["answer"])
