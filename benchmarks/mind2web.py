import json
import pickle
import re

from lxml import etree

from .base import Example, partition
from .dom import get_target_act


ACTION = re.compile(r"(CLICK|TYPE|SELECT)\s*\[(\d+)\](?:\s*\[([^\]\n]*)\])?")
PLAIN_ACTION = re.compile(
    r"(?:(?:the )?(?:final |next )*action(?: is)?\s*:\s*)?"
    r"(CLICK|TYPE|SELECT)\s+(\d+)(?:\s+(.+)|\.)?",
    re.I,
)


def extract_action(text):
    match = re.search(ACTION.pattern, text, re.I)
    if match:
        return re.sub(r"\s+", " ", match.group(0)).strip()
    for line in text.strip().splitlines():
        match = PLAIN_ACTION.fullmatch(line.strip().strip("`"))
        if match:
            op, element, value = match.groups()
            if value and value[0] in {'"', "'"} and value.endswith(value[0]):
                value = value[1:-1]
            return f"{op.upper()} [{element}]" + (f" [{value}]" if value is not None else "")
    return text.strip().partition("\n")[0]


def validate(output, observation):
    match = ACTION.fullmatch(output)
    if not match:
        return "Expected CLICK [id], TYPE [id] [value] or SELECT [id] [value]"
    op, element, value = match.groups()
    if element not in re.findall(r"\bid=(\d+)\b", observation):
        return f"Element {element} is absent from the current observation"
    if op == "CLICK" and value is not None:
        return "CLICK takes only an element id"
    if op != "CLICK" and not (value or "").strip():
        return f"{op} requires a value"


def score(output, reference):
    return sum(a == b for a, b in zip(output, reference)) / len(reference)


class RankReader(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"Unexpected class {module}.{name}")


def examples(root, test):
    from .mind2web_preprocess import candidate_pages, fit_validation_rankers, prepare_query

    root = root / "Mind2Web"
    paths = sorted((root / "test_domain").glob("*.json"), key=lambda p: int(p.stem.split("_")[-1]))
    if not paths:
        raise FileNotFoundError(root / "test_domain")
    with (root / "scores_all_data.pkl").open("rb") as stream:
        table = RankReader(stream).load()
    counts = [len(json.loads(p.read_bytes())) for p in paths]
    indices = range(sum(counts))
    development = partition(indices, False)
    selected = set(partition(indices, test))

    def samples(keep):
        start = 0
        for path, size in zip(paths, counts):
            for index, sample in enumerate(json.loads(path.read_bytes()), start):
                if index in keep:
                    yield index, sample
            start += size

    def reference_id(step):
        if step["pos_candidates"]:
            return step["pos_candidates"][0]["backend_node_id"]
        tree = etree.fromstring(step["raw_html"])
        return tree.xpath("//*[@data_pw_testid_buckeye=$id]/@backend_node_id", id=step["action_uid"])[0]

    training = [
        (s["confirmed_task"], candidate_pages(s, table), [reference_id(step) for step in s["actions"]])
        for _, s in samples(set(development))
    ]
    rankers = fit_validation_rankers(training, test=test)
    for i, (_, sample) in enumerate(samples(selected)):
        steps = sample["actions"]
        pages = candidate_pages(sample, table) if test else training[i][1]
        html = (step["cleaned_html"] for step in steps)
        query = prepare_query(sample["confirmed_task"], html, pages, rankers[i % len(rankers)])
        answers = tuple(get_target_act(step, reference_id(step)) for step in steps)
        yield Example(query, answers)
