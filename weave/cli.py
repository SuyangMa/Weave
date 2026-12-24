import argparse
import asyncio
import itertools
import json
import os
import random
import shutil
import statistics
from contextlib import asynccontextmanager, closing
from pathlib import Path
from time import perf_counter

from benchmarks import DATASETS, Query, examples, score
from workspace import operators as dataset_operators

from .api import API, UsageLimit
from .backend import Encoder, VLLM
from .calibration import Trial, aggregate, measure
from .coverage import fit_coverage
from .evolution import Evolution
from .library import Library
from .operators import Operators, Registry
from .runtime import Engine, charges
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
    parser.add_argument("--model")
    parser.add_argument("--mode", choices=["lite", "standard", "native"])
    parser.add_argument("--backend", choices=["api", "vllm"])
    parser.add_argument("--storage", choices=["sqlite", "neo4j"])
    parser.add_argument("--sqlite-path", type=Path, default=Path.home() / ".weave" / "workflows.sqlite3")
    api = parser.add_argument_group("OpenAI-compatible API")
    api.add_argument("--base-url", default=os.getenv("WEAVE_BASE_URL"))
    api.add_argument("--optimizer-model", default=os.getenv("WEAVE_OPTIMIZER_MODEL"))
    api.add_argument("--pricing", type=Path, default=os.getenv("WEAVE_PRICING"))
    api.add_argument("--max-requests", type=int, default=20, help="HTTP attempt limit across the command")
    api.add_argument("--budget-usd", type=float, help="Estimated spend limit across the command")
    api.add_argument("--rpm", type=int, help="Request attempts per rolling minute")
    api.add_argument("--tpm", type=int, help="Estimated tokens per rolling minute")
    api.add_argument("--api-retries", type=int, default=2)
    api.add_argument("--structured-output", choices=["schema", "json", "prompt"], default="schema")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--probe-url", default="http://127.0.0.1:8101/metrics")
    parser.add_argument("--fcfs", action="store_true")
    parser.add_argument("--max-inflight", type=int,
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
    modes = {"lite": ("api", "sqlite"), "standard": ("api", "neo4j"), "native": ("vllm", "neo4j")}
    if args.mode:
        backend, storage = modes[args.mode]
        if args.backend not in (None, backend) or args.storage not in (None, storage):
            parser.error("--mode conflicts with --backend or --storage")
        args.backend, args.storage = backend, storage
    else:
        args.backend = args.backend or os.getenv("WEAVE_BACKEND", "vllm")
        args.storage = args.storage or os.getenv("WEAVE_STORAGE", "neo4j")
        if (args.backend, args.storage) not in modes.values():
            parser.error("Expected api/sqlite, api/neo4j or vllm/neo4j")
    if args.storage == "sqlite" and args.reserve_bytes:
        parser.error("--reserve-bytes requires Neo4j")
    if args.backend == "api":
        args.model = args.model or os.getenv("WEAVE_MODEL")
        if args.command not in {"search", "delete", "compact"} and not args.model:
            parser.error("Set WEAVE_MODEL or --model for API mode")
        if args.command in {"query", "build", "evaluate", "calibrate"} and not args.base_url:
            parser.error("Set WEAVE_BASE_URL or --base-url including the API version path")
        if any(n is not None and n < 1 for n in (args.max_requests, args.rpm, args.tpm)):
            parser.error("Request and token limits must be positive")
        if args.budget_usd is not None and not 0 < args.budget_usd < float("inf"):
            parser.error("--budget-usd must be finite and positive")
        if not 0 <= args.api_retries <= 10:
            parser.error("--api-retries must be between 0 and 10")
    else:
        args.model = args.model or "meta-llama/Llama-3.1-8B-Instruct"
        args.optimizer_model = args.model
    if args.max_inflight is None:
        args.max_inflight = 8 if args.backend == "api" else DEFAULT_MAX_INFLIGHT
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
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
                library.record, candidate.id, value, result.trace.latency, result.vector, solved,
                **charges(result.trace),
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

    failed = asyncio.Event()

    def finished(task):
        if not task.cancelled() and task.exception() is not None:
            failed.set()

    jobs = []
    start = perf_counter()
    try:
        for index, item in enumerate(rows):
            arrival = start + index / qps
            delay = arrival - perf_counter()
            if delay > 0:
                try:
                    await asyncio.wait_for(failed.wait(), delay)
                except asyncio.TimeoutError:
                    pass
            else:
                await asyncio.sleep(0)
            if failed.is_set():
                break
            jobs.append(asyncio.create_task(one(index, item, arrival)))
            jobs[-1].add_done_callback(finished)
        return summary(await asyncio.gather(*jobs))
    finally:
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)


@asynccontextmanager
async def inference(args, library):
    if args.backend == "api":
        backend = API(args)
        library.profile = backend.profile
        emit(api_limits=backend.config)
    else:
        backend = VLLM(
            args.url, args.model, None if args.fcfs else args.probe_url, args.max_tokens,
            max_inflight=args.max_inflight,
        )
    completed = False
    try:
        async with backend.client:
            yield backend
        completed = True
    finally:
        if args.backend == "api":
            emit(completed=completed, api_usage=backend.report())


async def run(args, library):
    library.model = args.model
    library.optimizer_model = args.optimizer_model or args.model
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
                avg_cost=candidate.avg_cost, model=candidate.model, optimizer_model=candidate.optimizer_model,
                jsonl=candidate.workflow.jsonl(),
            )
        return

    if action in {"build", "calibrate", "evaluate"}:
        rows = list(itertools.islice(examples(args.data, args.dataset, action == "evaluate"), args.limit))
        if not rows:
            raise ValueError("Empty split")
    async with inference(args, library) as backend, Scheduler(
        backend.metrics, fcfs=args.fcfs, max_inflight=args.max_inflight
    ) as scheduler:
        operators = Operators(args.dataset, backend, scheduler, args.validator, args.retry_max_tokens)
        engine = Engine(library, encoder, operators, minimum)
        if args.backend == "api" and action in {"build", "evaluate"}:
            backend.check_size(len(rows) * (args.runs if action == "evaluate" else 1))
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
            if args.backend == "api":
                backend.check_size(len(rows) * len(candidates))
            for candidate in candidates:
                candidate.check_model(args.model)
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
            cv = fit_coverage(history, fallback.id, vectors, trials, args.success_threshold, library.profile)
            if fallback.id not in history:
                needed = [
                    i for i, pair in enumerate(zip(cv.baseline, cv.filtered)) if fallback.id in pair
                ]
                if needed:
                    fallback.check_model(args.model)
                    extra = await measure(
                        args.dataset, [fallback], [rows[i] for i in needed], operators,
                        args.build_workers, args.seed, lambda trial: None,
                    )
                    for t in extra:
                        trial = Trial(needed[t.index], t.workflow, t.score, t.latency, t.cost)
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
            start = perf_counter()
            stats = await evaluate(engine, args.dataset, rows, args.qps, run_id)
            if args.backend == "api":
                stats["client_tasks_per_s"] = len(rows) / (perf_counter() - start)
            results.append(stats)
            emit(run=run_id, **stats)
        if args.runs > 1:
            for metric in ("score", "latency"):
                values = [r[metric] for r in results]
                emit(metric=metric, mean=statistics.mean(values), stdev=statistics.stdev(values))


def dispatch(args):
    name = f"{args.namespace}.{args.dataset}" if args.namespace else args.dataset
    if args.storage == "sqlite":
        from .sqlite import SQLiteLibrary

        args.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(SQLiteLibrary(args.sqlite_path, name, args.max_active)) as library:
            return asyncio.run(run(args, library))

    from neo4j import GraphDatabase

    password = os.getenv("NEO4J_PASSWORD")
    auth = (os.getenv("NEO4J_USER", "neo4j"), password) if password else None
    uri = os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687")
    headroom = (lambda: shutil.disk_usage(args.storage_path).free) if args.storage_path else None
    with GraphDatabase.driver(uri, auth=auth) as driver:
        library = Library(driver, name, args.database, args.max_active, args.reserve_bytes, headroom)
        asyncio.run(run(args, library))


def main():
    try:
        dispatch(arguments())
    except UsageLimit as exc:
        raise SystemExit(f"API run stopped: {exc}") from None
