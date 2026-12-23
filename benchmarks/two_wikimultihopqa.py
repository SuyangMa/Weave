from .base import Example, Query, f1, identified, records


def validate(output, observation=""):
    text = output.strip()
    if len(text.splitlines()) != 1 or text.lower().startswith(("answer:", "the answer is ", "final answer:")):
        return "Return a single answer span without labels or explanation."


def score(output, reference):
    return f1(output, reference)


def examples(root, test):
    for row in records(root, "2WikiMultihop", test):
        context = "\n".join(" ".join(p) for _, p in row["context"] if isinstance(p, list))
        text = f"Context: {context}\n\nQuestion: {row['question']}\n\nAnswer:"
        yield Example(Query(identified(row, text)), row["answer"])
