import math
import re
from collections import Counter

import numpy as np
from lxml import etree
from sklearn.ensemble import HistGradientBoostingClassifier


TOP_K = 30
TAGS = ("input", "a", "button", "select", "label", "span", "svg", "li", "div", "h3", "img", "p")
TERMS = (
    "search", "button", "submit", "previous", "home", "apply", "next", "option", "tab",
    "continue", "save", "close", "menu", "sign", "view", "all", "location", "page",
    "add", "radio", "checkbox",
)
ATTRS = (
    "type", "role", "aria_role", "aria_label", "label", "alt", "title", "name",
    "input_value", "value", "placeholder", "aria_description",
)
STOP = frozenset("a an at by to the with in of me and click text button for or".split())


def words(text):
    return set(re.findall(r"\w+", text.lower())) - STOP


def candidates(tree, raw_html, ranks, scores):
    raw = etree.fromstring(raw_html)
    nodes = {n.get("backend_node_id"): n for n in tree.iter() if n.get("backend_node_id") in ranks}
    layout = {n.get("backend_node_id"): n for n in raw.iter() if n.get("backend_node_id") in nodes}
    ordered = sorted((k for k in ranks if k in nodes), key=ranks.get)
    result = []
    for key in ordered[:TOP_K]:
        node = nodes[key]
        raw_node = layout.get(key, node)
        attrs = " ".join(node.get(a, "") for a in ATTRS)
        label = " ".join(" ".join(node.itertext()).split())[:130]
        rect = raw_node.get("bounding_box_rect", "-1,-1,-1,-1")
        result.append((key, scores[key], node.tag, rect, bool(raw_node.get("is_clickable")),
                       " ".join(attrs.split())[:130], label))
    return result


def features(task, pages):
    query = words(task)
    seen = Counter()
    previous = {}
    positions = {}
    for step, page in enumerate(pages):
        items = page[:TOP_K]
        current = {}
        locations = {}
        group = []
        for rank, (_, score, tag, rect, clickable, attrs, label) in enumerate(items):
            key = (tag, attrs, label)
            x, y, width, height = map(float, rect.split(","))
            tokens = words(label + " " + attrs)
            common = tokens & query
            best = items[0][1]
            visible = width >= 1 and height >= 1 and x < 1280 and y < 720 and x + width > 0 and y + height > 0
            group.append([
                rank, math.log1p(rank), rank == 0, score, score - best, score / (best + 1e-5),
                sum(t[1] == score for t in items), sum((t[2], t[5], t[6]) == key for t in items),
                score - previous.get(key, 0), key in seen, seen[key], key in previous, clickable, visible,
                key not in previous and step > 0, positions.get((x, y)) == key, (x, y) not in positions and step > 0,
                x / 1280, max(-1, min(y / 720, 3)), width / 1280, min(height / 100, 2),
                x < 100, x > 1050, y < 120, width < 30 or height < 12, bool(tokens),
                len(common), len(common) / max(1, len(tokens)), bool(words(label) & query),
                bool(label) and label.lower() in task.lower(), len(tokens),
                tag == "input" and not re.search(r"checkbox|radio|submit|hidden|button", attrs),
                *(tag == t for t in TAGS), *(term in tokens for term in TERMS),
            ])
            current[key] = score
            locations[(x, y)] = key
        seen.update(current.keys())
        previous = current
        positions = locations
        yield group


def fit_ranker(samples):
    matrix, labels = [], []
    for task, pages, targets in samples:
        for page, rows, target in zip(pages, features(task, pages), targets):
            matrix.extend(rows)
            labels.extend(item[0] == target for item in page[:TOP_K])
    model = HistGradientBoostingClassifier(
        max_iter=130, learning_rate=0.08, max_leaf_nodes=12,
        l2_regularization=4.0, random_state=0, early_stopping=False,
    )
    return model.fit(np.asarray(matrix, dtype=float), labels)


def rank_pages(model, task, pages):
    groups = list(features(task, pages))
    flat = [row for group in groups for row in group]
    scores = model.decision_function(np.asarray(flat, dtype=float)) if flat else []
    offset = 0
    for page, group in zip(pages, groups):
        order = sorted(range(len(group)), key=lambda i: -scores[offset + i])
        yield tuple(page[i][0] for i in order[:5])
        offset += len(group)
