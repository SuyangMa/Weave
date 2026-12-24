from dataclasses import dataclass
from statistics import fmean

import numpy as np

from .library import Candidate, select


@dataclass(frozen=True)
class Coverage:
    candidate: float
    baseline: tuple
    filtered: tuple

    def evaluate(self, trials):
        values = {(t.index, t.workflow): t.score for t in trials}

        def mean(choices):
            return fmean(values[i, wid] for i, wid in enumerate(choices))

        before = mean(self.baseline)
        after = mean(self.filtered)
        return {
            "candidate": self.candidate,
            "baseline": before,
            "filtered": after,
            "min_similarity": self.candidate if after > before else 0.0,
        }


def separation_threshold(vectors, solved):
    centers = vectors.T @ solved
    hits = solved.sum(axis=0)
    valid = hits > solved
    if not valid.any():
        return 0.0
    lengths = np.linalg.norm(centers.T[None, :, :] - vectors[:, None, :] * solved[:, :, None], axis=2)
    sim = np.einsum("ij,jk->ik", vectors, centers) - solved
    sim = (1 + np.clip(sim / np.maximum(lengths, 1e-12), -1, 1)) / 2
    scores, groups = np.unique(sim[valid], return_inverse=True)
    positives = np.bincount(groups, weights=solved[valid])
    negatives = np.bincount(groups, weights=1 - solved[valid])
    separation = np.cumsum(negatives * positives.sum() - positives * negatives.sum())
    j = int(separation.argmax())
    if separation[j] <= 0 or j + 1 == len(scores):
        return 0.0
    return float((scores[j] + scores[j + 1]) / 2)


def fit_coverage(workflow_ids, default, vectors, trials, threshold=0.6, profile=None):
    ids = sorted(workflow_ids)
    x = np.asarray(vectors, dtype=float)
    if x.ndim != 2 or len(x) < 2 or not ids or len(ids) != len(set(ids)):
        raise ValueError("Expected at least two validation items and distinct workflows")
    norms = np.linalg.norm(x, axis=1)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Invalid query embeddings")
    x = x / norms[:, None]
    columns = {wid: j for j, wid in enumerate(ids)}
    scores = np.full((len(x), len(ids)), np.nan)
    latency = np.full_like(scores, np.nan)
    costs = np.full_like(scores, np.nan)
    for t in trials:
        if t.workflow not in columns or not 0 <= t.index < len(x):
            raise ValueError("Unexpected validation trial")
        j = columns[t.workflow]
        if not np.isnan(scores[t.index, j]) or not 0 <= t.score <= 1 or t.latency < 0:
            raise ValueError("Invalid or duplicate validation trial")
        if t.cost is not None:
            costs[t.index, j] = t.cost
        scores[t.index, j], latency[t.index, j] = t.score, t.latency
    if not np.isfinite(scores).all() or not np.isfinite(latency).all():
        raise ValueError("Missing or invalid validation measurements")
    solved = (scores > threshold).astype(float)
    baseline, filtered = [], []
    for i, query in enumerate(x):
        keep = np.arange(len(x)) != i
        train, y = x[keep], solved[keep]
        centers = train.T @ y
        similarities = (1 + query @ centers / np.maximum(np.linalg.norm(centers, axis=0), 1e-12)) / 2
        means, times = scores[keep].mean(0), latency[keep].mean(0)
        prices = costs[keep].mean(0)
        hits = y.sum(0)
        candidates = [
            Candidate(ids[j], None, similarities[j], means[j], times[j],
                      avg_cost=prices[j] if np.isfinite(prices[j]) else None, profile=profile)
            for j in np.argsort(-similarities, kind="stable")[:5] if hits[j]
        ]
        cutoff = separation_threshold(train, y)
        before = select(candidates, profile)
        after = select([c for c in candidates if c.similarity >= cutoff], profile)
        baseline.append(before.id if before else default)
        filtered.append(after.id if after else default)
    return Coverage(separation_threshold(x, solved), tuple(baseline), tuple(filtered))

