from .base import Example, Query, f1, identified, records


def validate(output, observation=""):
    if len(output.strip().splitlines()) != 1:
        return "Return only the final answer span on one line."


def score(output, reference):
    return max(f1(a, b) for a in output.split("|") for b in reference.split("|"))


def examples(root, test):
    for row in records(root, "drop", test):
        yield Example(Query(identified(row, row["context"])), row["ref_text"])
