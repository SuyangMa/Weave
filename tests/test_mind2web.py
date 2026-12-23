import json
import pickle

from lxml import etree
import numpy as np
import pytest

from benchmarks import mind2web_preprocess as preprocess
from benchmarks.base import partition
from benchmarks.mind2web import examples, score, validate
from benchmarks.mind2web_candidates import candidates, features, rank_pages
from workspace.Mind2Web.workflows.template.operator import action_error, alias, decode, options


PAGE = "<input id=23 search/><button id=8>Find</button><select id=99><option>Friday</option></select>"
CHOICES = options(PAGE, ("23", "8", "99"))


@pytest.mark.parametrize(("reply", "expected"), [
    ("[Seattle]", "TYPE [23] [Seattle]"),
    ("Seattle", "TYPE [23] [Seattle]"),
    ("A [Seattle]", "TYPE [23] [Seattle]"),
    ("TYPE [A] [Seattle]", "TYPE [23] [Seattle]"),
    ("The destination is Seattle.\nAction: TYPE A Seattle", "TYPE [23] [Seattle]"),
    ("B. CLICK [B] button Find", "CLICK [8]"),
    ("B. CLICK [Find]", "CLICK [8]"),
    ("A. TYPE [Seattle]", "TYPE [23] [Seattle]"),
    ("Value for A: [Seattle]", "TYPE [23] [Seattle]"),
    ("CLICK [8]", "CLICK [8]"),
    ("C [Friday]", "SELECT [99] [Friday]"),
])
def test_control_aliases(reply, expected):
    action = decode(reply, CHOICES, "Find flights to Seattle")
    assert action == expected
    assert validate(action, PAGE) is None
    assert decode(alias(action, CHOICES), CHOICES) == action


@pytest.mark.parametrize("reply", ["", "A", "C", "Z", "CLICK [57]", "B [Seattle]"])
def test_invalid_actions(reply):
    assert validate(decode(reply, CHOICES), PAGE)


def test_step_score_requires_exact_value():
    assert score(("TYPE [23] [seattle]", "CLICK [8]"), ("TYPE [23] [Seattle]", "CLICK [8]")) == 0.5


def test_observations_exclude_target_metadata():
    tree = etree.fromstring('<div><button backend_node_id="8">Find</button></div>')
    raw = '<div><button backend_node_id="8" bounding_box_rect="1,2,50,20" {}/></div>'
    def page(attrs):
        return candidates(tree, raw.format(attrs), {"8": 0}, {"8": 0.9})

    assert page('data_pw_testid_buckeye="target"') == page("")


def test_ranking_uses_only_present_and_past_views():
    first = [("92", 0.9, "button", "1,2,50,20", True, "", "Find")]
    second = [("3", 0.8, "input", "1,2,50,20", True, "search", "")]
    assert list(features("Find", [first])) == list(features("Find", [first, second]))[:1]
    assert list(features("Find", [first])) == list(features("Find", [[("1", *first[0][1:])]]))

    class Ranker:
        def decision_function(self, rows):
            return np.zeros(len(rows))

    assert list(rank_pages(Ranker(), "Find", [first + second, [], second])) == [
        ("92", "3"), (), ("3",),
    ]

def test_action_compatibility():
    assert action_error("TYPE [8] [Seattle]", PAGE)
    assert action_error("SELECT [23] [Friday]", PAGE)
    assert action_error("CLICK [23]", PAGE) is None


def test_validation_folds_exclude_the_current_task(monkeypatch):
    samples = list(range(15))
    monkeypatch.setattr(preprocess, "fit_ranker", tuple)
    rankers = preprocess.fit_validation_rankers(samples, test=False)
    assert len(rankers) == 5
    for index in samples:
        assert index not in rankers[index % 5]
        assert sum(index in rows for rows in rankers) == 4
    assert preprocess.fit_validation_rankers(samples, test=True) == [tuple(samples)]


def test_candidates_are_independent_of_test_targets(tmp_path, monkeypatch):
    root = tmp_path / "Mind2Web"
    domain = root / "test_domain"
    domain.mkdir(parents=True)
    html = '<div backend_node_id="1"><button backend_node_id="2"/><button backend_node_id="3"/></div>'
    samples = []
    table = {"ranks": {}, "scores": {}}
    for i in range(10):
        samples.append({
            "annotation_id": str(i),
            "confirmed_task": f"Open page {i}",
            "actions": [{
                "action_uid": "step", "raw_html": html, "cleaned_html": html,
                "operation": {"op": "CLICK", "value": ""}, "pos_candidates": [{"backend_node_id": "2"}],
            }],
        })
        table["ranks"][f"{i}_step"] = {"2": 0, "3": 1}
        table["scores"][f"{i}_step"] = {"2": 0.9, "3": 0.6}
    (root / "scores_all_data.pkl").write_bytes(pickle.dumps(table))
    path = domain / "test_domain_0.json"
    path.write_text(json.dumps(samples), encoding="utf-8")
    validation = partition(range(len(samples)), False)

    class Ranker:
        def decision_function(self, rows):
            return np.arange(len(rows))

    def fit(training):
        assert [task for task, _, _ in training] == [samples[i]["confirmed_task"] for i in validation]
        return Ranker()

    monkeypatch.setattr(preprocess, "fit_ranker", fit)
    before = list(examples(tmp_path, True))
    for i in partition(range(len(samples)), True):
        samples[i]["actions"][0]["pos_candidates"][0]["backend_node_id"] = "3"
    path.write_text(json.dumps(samples), encoding="utf-8")
    after = list(examples(tmp_path, True))
    assert len(before) == len(after) == 8
    for left, right in zip(before, after):
        assert left.query == right.query
        assert left.query.candidates == (("3", "2"),)
        assert left.reference == ("CLICK [2]",)
        assert right.reference == ("CLICK [3]",)
