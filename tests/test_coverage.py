import numpy as np
import pytest

from weave.calibration import Trial
from weave.coverage import fit_coverage, separation_threshold
from weave.library import coverage_threshold


def test_threshold_uses_other_hits_only():
    rng = np.random.default_rng(18)
    vectors = rng.normal(size=(23, 384))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    solved = rng.integers(0, 2, size=(23, 4))
    solved[:, 0] = 0
    solved[4, 0] = 1
    centers = {j: (vectors[y > 0].mean(0), y.sum()) for j, y in enumerate(solved.T)}
    trials = [(j, v, bool(hits[j])) for v, hits in zip(vectors, solved) for j in centers]
    assert separation_threshold(vectors, solved) == pytest.approx(coverage_threshold(trials, centers))


def test_uninformative_data_disables_filter():
    trials = [Trial(i, "x", 0.75, 3) for i in range(5)]
    result = fit_coverage(["x"], "x", np.eye(5), trials)
    assert result.evaluate(trials)["min_similarity"] == 0
    assert result.baseline == result.filtered


def test_holdout_isolation():
    x = np.random.default_rng(11).normal(size=(12, 384))
    trials = [Trial(i, k, int(i % 2 == j), i + j) for i in range(len(x)) for j, k in enumerate("ab")]
    changed = [Trial(t.index, t.workflow, 1 - t.score, 300) if t.index == 2 else t for t in trials]
    a = fit_coverage("ab", "a", x, trials)
    b = fit_coverage("ab", "a", x, changed)
    assert a.baseline[2] == b.baseline[2] and a.filtered[2] == b.filtered[2]
    with pytest.raises(ValueError):
        fit_coverage("ab", "a", x, trials[:-1])
    with pytest.raises(ValueError):
        fit_coverage("ab", "a", x, trials + trials[:1])


def test_global_mean_and_fractional_outcomes():
    from weave.coverage import Coverage

    cv = Coverage(0.65, ("a", "b"), ("b", "fallback"))
    trials = [Trial(0, "a", 0.42, 0), Trial(0, "b", 0.48, 0), Trial(1, "b", 0.8, 0)]
    assert cv.evaluate(trials + [Trial(1, "fallback", 0.9, 0)])["min_similarity"] == 0.65
    assert cv.evaluate(trials + [Trial(1, "fallback", 0.2, 0)])["min_similarity"] == 0

