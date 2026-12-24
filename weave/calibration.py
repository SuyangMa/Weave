import asyncio
import math
import random
import statistics
from dataclasses import dataclass

from benchmarks import score

from .runtime import execute


@dataclass(frozen=True)
class Trial:
    index: int
    workflow: str
    score: float
    latency: float
    cost: float | None = None


def aggregate(workflow_ids, vectors, trials, threshold=0.6):
    if not vectors or not workflow_ids or len(set(workflow_ids)) != len(workflow_ids):
        raise ValueError("Expected validation items and unique workflow IDs")
    if any(len(v) != 384 or not all(map(math.isfinite, v)) for v in vectors):
        raise ValueError("Expected finite 384-dimensional query vectors")
    count = len(vectors)
    grouped = {wid: {} for wid in workflow_ids}
    for trial in trials:
        if trial.workflow not in grouped or not 0 <= trial.index < count:
            raise ValueError("Unexpected workflow or validation item")
        records = grouped[trial.workflow]
        if trial.index in records:
            raise ValueError("Duplicate validation trial")
        if not 0 <= trial.score <= 1 or not math.isfinite(trial.latency) or trial.latency < 0:
            raise ValueError("Invalid score or latency")
        if trial.cost is not None and (not math.isfinite(trial.cost) or trial.cost < 0):
            raise ValueError("Invalid cost")
        records[trial.index] = trial
    result = {}
    for wid, records in grouped.items():
        if len(records) != count:
            raise ValueError(f"Incomplete validation history for {wid}")
        hits = [v for i, v in enumerate(vectors) if records[i].score > threshold]
        center = [statistics.fmean(axis) for axis in zip(*hits)] if hits else None
        costs = [r.cost for r in records.values()]
        result[wid] = dict(
            cost=None if None in costs else statistics.fmean(costs),
            trials=count,
            hits=len(hits),
            vector=center,
            score=statistics.fmean(r.score for r in records.values()),
            latency=statistics.fmean(r.latency for r in records.values()),
        )
    return result


async def measure(dataset, candidates, rows, operators, workers, seed, report):
    if workers < 1 or not rows or not candidates:
        raise ValueError("Expected positive concurrency, validation items and workflows")
    if operators.validator:
        raise ValueError("Calibration requires execution without validation retries")
    rng = random.Random(seed)
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    schedule = []
    for i in indices:
        order = list(candidates)
        rng.shuffle(order)
        schedule.append((i, order))
    pending = iter(schedule)
    trials = []

    async def worker():
        for i, order in pending:
            item = rows[i]
            for candidate in order:
                trace = await execute(candidate.workflow, item.query, operators)
                value = score(dataset, trace.answer, item.reference)
                trial = Trial(i, candidate.id, value, trace.latency, getattr(trace, "cost", None))
                report(trial)
                trials.append(trial)

    tasks = [asyncio.create_task(worker()) for _ in range(min(workers, len(rows)))]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return trials

