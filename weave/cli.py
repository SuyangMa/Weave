import argparse
import asyncio
import itertools
import json
import os
import random
import shutil
import statistics
from pathlib import Path
from time import perf_counter

from benchmarks import DATASETS, Query, examples, score
from workspace import operators as dataset_operators

from .backend import Encoder, VLLM
from .calibration import Trial, aggregate, measure
from .coverage import fit_coverage
from .evolution import Evolution
from .library import Library
from .operators import Operators, Registry
from .runtime import Engine
from .scheduler import DEFAULT_MAX_INFLIGHT, Scheduler


def arguments():
    parser = argparse.ArgumentParser(prog="weave")
    parser.add_argument(
        "command", choices=["init", "insert", "search", "delete", "compact", "build", "calibrate", "evaluate", "query"]
    )
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("value", nargs="?", help="Query, workflow file or workflow ID")
    parser.add_argument("--data", type=Path, default=Path("data/datasets"))
    parser.add_argument("--database", default="neo4j")
    parser.add_argument("--namespace")
    parser.add_argument("--initial")
    parser.add_argument("--agents", default=os.getenv("VLLM_AGENT_PREFIX_CONFIG"))
    parser.add_argument("--encoder", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--probe-url", default="http://127.0.0.1:8101/metrics")
    parser.add_argument("--fcfs", action="store_true")
    parser.add_argument("--max-inflight", type=int, default=DEFAULT_MAX_INFLIGHT,
                        help="Maximum number of outstanding workflow nodes")
    parser.add_argument("--validator", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--retry-max-tokens", type=int, help="MATH generation limit for a validator retry")
    parser.add_argument("--min-similarity", type=float)
    parser.add_argument("--calibrate-coverage", action="store_true",
                        help="Estimate --min-similarity from validation trials after building the library")
    parser.add_argument("--complete-history", action="store_true",
                        help="Evaluate each active workflow on the validation items missing from its history")
    parser.add_argument("--max-active", type=int, default=10000)
    parser.add_argument("--storage-path", type=Path)
    parser.add_argument("--reserve-bytes", type=int, default=0)
    parser.add_argument("--evict", type=int, default=0)
    parser.add_argument("--qps", type=float, default=3)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--build-workers", type=int, default=1)
    parser.add_argument("--warmup", type=int, help="Number of validation queries assigned to untried initial workflows")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-prune", action="store_true")
    parser.add_argument("--success-threshold", type=float, default=0.6)
    args = parser.parse_args()
    if args.max_inflight < 1:
        parser.error("--max-inflight must be positive")
    if args.retry_max_tokens is not None:
        if args.dataset != "MATH" or not args.validator:
            parser.error("--retry-max-tokens requires MATH and --validator")
        if not 0 < args.retry_max_tokens <= args.max_tokens:
            parser.error("--retry-max-tokens must be positive and at most --max-tokens")
    if args.command in {"insert", "search", "delete", "query"} and not args.value:
        parser.error("Missing query, file or workflow ID")
    if args.dataset in {"Mind2Web", "M3ToolEval"} and args.command == "query":
        parser.error("Use evaluate with the native task environment")
    if args.qps <= 0 or args.runs < 1 or args.rounds < 0 or (args.limit is not None and args.limit < 1):
        parser.error("Invalid evaluation or optimization budget")
    if args.reserve_bytes and not args.storage_path:
        parser.error("--reserve-bytes requires --storage-path on the database volume")
    if args.build_workers < 1:
        parser.error("--build-workers must be positive")
    if args.warmup is not None and (args.command != "build" or args.warmup < 0):
        parser.error("--warmup requires build and a nonnegative count")
    if args.initial and args.command != "init":
        parser.error("--initial is only available for init")
    if args.command == "calibrate" and (args.validator or args.limit is not None):
        parser.error("calibrate requires the full validation split without retries")
    if args.calibrate_coverage and args.command != "build":
        parser.error("--calibrate-coverage requires build")
    if args.complete_history and (args.command != "build" or args.validator):
        parser.error("--complete-history requires build without online validation retries")
    return args


def emit(**values):
    print(json.dumps(values, ensure_ascii=False), flush=True)


def summary(records):
    latencies = sorted(r.latency for r, _ in records)

    def percentile(p):
        i = (len(latencies) - 1) * p
        low = int(i)
        high = min(low + 1, len(latencies) - 1)
        return latencies[low] + (latencies[high] - latencies[low]) * (i - low)

    return dict(
        count=len(records),
        score=statistics.mean(v for _, v in records),
        latency=statistics.mean(latencies),
        p50=percentile(0.5),
        p95=percentile(0.95),
        p99=percentile(0.99),
    )


def warmup_order(candidates, count, seed):
    if len(candidates) < 2 or not count:
        return []
    rng = random.Random(seed)
    repeats, remainder = divmod(count, len(candidates))
    order = list(candidates) * repeats + rng.sample(candidates, remainder)
    rng.shuffle(order)
    return order


async def complete_history(engine, evolution, rows, seen, workers, seed):
    library = engine.library
    candidates = await asyncio.to_thread(library.active_candidates)
    pending = [(i, c) for c in candidates for i in range(len(rows)) if (i, c.id) not in seen]
    random.Random(seed).shuffle(pending)
    jobs = iter(pending)
    trials = []

    async def worker():
        for i, candidate in jobs:
            item = rows[i]
            result = await engine.run(item.query, initial=candidate)
            value = await asyncio.to_thread(score, evolution.registry.dataset, result.trace.answer, item.reference)
            solved = value > evolution.success_threshold
            await asyncio.to_thread(
                library.record, candidate.id, value, result.trace.latency, result.vector, solved
            )
            trials.append((candidate.id, result.vector, solved))
            emit(phase="validation", index=i, workflow=candidate.id, score=value, latency=result.trace.latency)

    tasks = [asyncio.create_task(worker()) for _ in range(min(workers, len(pending)))]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return trials


async def build(engine, evolution, dataset, rows, workers, calibrate=False, warmup=None, seed=42, complete=False):
    trials = []
    seen = set()
    if complete and not await asyncio.to_thread(engine.library.initial_candidates):
        raise ValueError("Complete validation requires a fresh library with at least two initial workflows")
    order = []
    template = dataset_operators(dataset)
    if warmup is None:
        warmup = getattr(template, "WARMUP", 0)
    if warmup:
        candidates = await asyncio.to_thread(engine.library.initial_candidates)
        if candidates and isinstance(template.INITIAL, tuple):
            roots = {evolution.registry.seed(op).roots for op in template.INITIAL}
            candidates = [c for c in candidates if c.workflow.roots in roots]
        order = warmup_order(candidates, min(warmup, len(rows)), seed)

    async def worker(indices):
        for i in indices:
            item = rows[i]
            if i < len(order):
                result = await engine.run(item.query, initial=order[i])
            else:
                result = await engine.run(item.query)
            admitted = await evolution.refine(item, result)
            if complete:
                seen.add((i, result.selected))
                if admitted:
                    seen.add((i, admitted))
            value = await asyncio.to_thread(score, dataset, result.answer, item.reference)
            if calibrate:
                original = score(dataset, result.trace.answer, item.reference) if result.fallback else value
                trials.append((result.selected, result.vector, original > evolution.success_threshold))
            emit(index=i, workflow=result.selected, admitted=admitted, score=value, latency=result.latency)

    for phase in (range(len(order)), range(len(order), len(rows))):
        indices = iter(phase)
        jobs = [asyncio.create_task(worker(indices)) for _ in range(min(workers, len(phase)))]
        try:
            await asyncio.gather(*jobs)
        finally:
            for job in jobs:
                job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)
    if complete:
        trials.extend(await complete_history(engine, evolution, rows, seen, workers, seed))
    if calibrate:
        emit(min_similarity=await asyncio.to_thread(engine.library.calibrate, trials))


async def evaluate(engine, dataset, rows, qps, run):
    async def one(index, item, arrival):
        result = await engine.run(item.query, arrival)
        value = await asyncio.to_thread(score, dataset, result.answer, item.reference)
        emit(
            run=run,
            index=index,
            workflow=result.selected,
            score=value,
            latency=result.latency,
            fallback=bool(result.fallback),
            error=(result.fallback or result.trace).error,
        )
        return result, value

    jobs = []
    start = perf_counter()
    try:
        for index, item in enumerate(rows):
            arrival = start + index / qps
            await asyncio.sleep(max(0, arrival - perf_counter()))
            jobs.append(asyncio.create_task(one(index, item, arrival)))
        return summary(await asyncio.gather(*jobs))
    finally:
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)


async def run(args, library):
    action = args.command
    if action == "delete":
        return emit(deleted=library.delete(args.value))
    if action == "compact":
        return emit(**library.compact(args.evict))
    registry = Registry(args.dataset, args.agents)
    encoder = Encoder(args.encoder)
    if action == "init":
        library.initialize()
        ids = registry.initialize_workflows(library, encoder, args.initial)
        if len(ids) == 1:
            return emit(id=next(iter(ids.values())))
        return emit(id=next(reversed(ids.values())), workflows=ids)
    if action == "insert":
        workflow = registry.parse(Path(args.value).read_text(encoding="utf-8"))
        description = "\n".join(n.params["system"] for n in workflow.nodes.values())
        return emit(id=library.insert(workflow, encoder(description)))
    minimum = args.min_similarity
    if minimum is None:
        minimum = library.min_similarity() if action in {"search", "query", "evaluate"} else 0.0
    if action == "search":
        for candidate in library.search(encoder(args.value), min_similarity=minimum):
            emit(
                id=candidate.id,
                similarity=candidate.similarity,
                avg_score=candidate.avg_score,
                avg_latency=candidate.avg_latency,
                jsonl=candidate.workflow.jsonl(),
            )
        return

    if action in {"build", "calibrate", "evaluate"}:
        rows = list(itertools.islice(examples(args.data, args.dataset, action == "evaluate"), args.limit))
        if not rows:
            raise ValueError("Empty split")
    backend = VLLM(
        args.url, args.model, None if args.fcfs else args.probe_url, args.max_tokens, max_inflight=args.max_inflight
    )
    async with backend.client, Scheduler(
        backend.metrics, fcfs=args.fcfs, max_inflight=args.max_inflight
    ) as scheduler:
        operators = Operators(args.dataset, backend, scheduler, args.validator, args.retry_max_tokens)
        engine = Engine(library, encoder, operators, minimum)
        if action == "query":
            result = await engine.run(Query(args.value))
            return emit(
                answer=result.answer,
                latency=result.latency,
                workflow=result.selected,
                fallback=bool(result.fallback),
                error=(result.fallback or result.trace).error,
            )
        if action == "calibrate":
            candidates = library.active_candidates()
            vectors = [encoder(item.query.text) for item in rows]
            trials = await measure(
                args.dataset, candidates, rows, operators, args.build_workers, args.seed,
                lambda trial: emit(phase="validation", **vars(trial)),
            )
            history = aggregate([c.id for c in candidates], vectors, trials, args.success_threshold)
            default = library.default()
            fallback = next(
                (c for c in candidates if c.workflow.roots == default.workflow.roots), default
            )
            cv = fit_coverage(history, fallback.id, vectors, trials, args.success_threshold)
            if fallback.id not in history:
                needed = [
                    i for i, pair in enumerate(zip(cv.baseline, cv.filtered)) if fallback.id in pair
                ]
                if needed:
                    extra = await measure(
                        args.dataset, [fallback], [rows[i] for i in needed], operators,
                        args.build_workers, args.seed, lambda trial: None,
                    )
                    for t in extra:
                        trial = Trial(needed[t.index], t.workflow, t.score, t.latency)
                        trials.append(trial)
                        emit(phase="fallback", **vars(trial))
            result = cv.evaluate(trials)
            library.replace_history(history, result["min_similarity"])
            return emit(workflows=len(history), items=len(rows), trials=len(trials), **result)
        if action == "build":
            evolution = Evolution(engine, registry, args.rounds, not args.no_prune, args.success_threshold)
            return await build(
                engine, evolution, args.dataset, rows, args.build_workers,
                args.calibrate_coverage, args.warmup, args.seed, args.complete_history,
            )
        results = []
        for run_id in range(1, args.runs + 1):
            stats = await evaluate(engine, args.dataset, rows, args.qps, run_id)
            results.append(stats)
            emit(run=run_id, **stats)
        if args.runs > 1:
            for metric in ("score", "latency"):
                values = [r[metric] for r in results]
                emit(metric=metric, mean=statistics.mean(values), stdev=statistics.stdev(values))


def main():
    args = arguments()
    from neo4j import GraphDatabase

    password = os.getenv("NEO4J_PASSWORD")
    auth = (os.getenv("NEO4J_USER", "neo4j"), password) if password else None
    uri = os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687")
    headroom = (lambda: shutil.disk_usage(args.storage_path).free) if args.storage_path else None
    with GraphDatabase.driver(uri, auth=auth) as driver:
        name = f"{args.namespace}.{args.dataset}" if args.namespace else args.dataset
        library = Library(driver, name, args.database, args.max_active, args.reserve_bytes, headroom)
        asyncio.run(run(args, library))
