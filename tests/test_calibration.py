import asyncio
from types import SimpleNamespace

import pytest

from weave.calibration import Trial, aggregate, measure
from weave.library import Candidate, select


def test_balanced_history():
    vectors = [[float(i == j) for j in range(384)] for i in range(3)]
    trials = [Trial(i, "a", x, i + 2) for i, x in enumerate([0.6, 0.7, 1.0])]
    trials += [Trial(i, "b", 0, 1) for i in range(3)]
    result = aggregate(["a", "b"], vectors, reversed(trials))
    assert result["a"]["vector"][:3] == [0, 0.5, 0.5]
    assert result["a"]["score"] == pytest.approx(2.3 / 3)
    assert result["a"]["latency"] == 3
    assert result["b"]["vector"] is None and result["b"]["hits"] == 0
    for bad in [trials[:-1], trials + trials[:1], trials[:-1] + [Trial(2, "b", float("nan"), 1)]]:
        with pytest.raises(ValueError):
            aggregate(["a", "b"], vectors, bad)


def test_select_by_history():
    candidates = [
        Candidate("best", None, 0.8, 0.88, 4),
        Candidate("fast", None, 0.7, 0.86, 3),
        Candidate("outside", None, 1, 0.8599, 1),
    ]
    assert select(candidates).id == "fast"


def test_measure_once_per_pair(monkeypatch):
    async def execute(workflow, query, operators):
        return SimpleNamespace(answer=query, latency=1)

    monkeypatch.setattr("weave.calibration.execute", execute)
    rows = [SimpleNamespace(query=str(i), reference=str(i)) for i in range(5)]
    candidates = [Candidate(k, None, 0, 0, 0) for k in "ab"]
    out = []
    trials = asyncio.run(measure("GSM8K", candidates, rows, SimpleNamespace(validator=False), 2, 42, out.append))
    assert len(trials) == len(out) == 10
    assert {(t.workflow, t.index) for t in trials if t.score == 1} == {(k, i) for k in "ab" for i in range(5)}

