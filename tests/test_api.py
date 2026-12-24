import asyncio
import json
import sys
from contextlib import closing

import httpx
import pytest

from benchmarks import Query
from weave import cli
from weave.api import API, Limits, UsageLimit
from weave.calibration import Trial, aggregate
from weave.coverage import fit_coverage
from weave.library import Candidate, select
from weave.operators import Operators, Registry
from weave.runtime import execute
from weave.scheduler import Scheduler
from weave.sqlite import SQLiteLibrary


VECTOR = [1.0] + [0.0] * 383


@pytest.fixture
def config(tmp_path, monkeypatch):
    path = tmp_path / "prices.json"
    path.write_text(json.dumps({"first": {"input": 2, "output": 5, "cached_input": 1},
                               "second": {"input": 3, "output": 4}}))
    monkeypatch.setenv("WEAVE_API_KEY", "test-key")
    monkeypatch.setenv("WEAVE_BASE_URL", "https://test.invalid/v1/")
    monkeypatch.setenv("WEAVE_MODEL", "first")
    monkeypatch.setenv("WEAVE_OPTIMIZER_MODEL", "second")
    monkeypatch.setenv("WEAVE_PRICING", str(path))

    def parse(*args):
        monkeypatch.setattr(sys, "argv", ["weave", *args])
        return cli.arguments()

    return parse


def response(text="42", tokens=10):
    return httpx.Response(200, json={
        "choices": [{"message": {"content": text}}],
        "usage": {"prompt_tokens": tokens, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 4}},
    })


def test_modes(config, monkeypatch):
    monkeypatch.delenv("WEAVE_BACKEND", raising=False)
    monkeypatch.delenv("WEAVE_STORAGE", raising=False)
    native = config("init", "MATH")
    assert (native.backend, native.storage, native.max_inflight) == ("vllm", "neo4j", 1000)
    assert native.optimizer_model == native.model == "meta-llama/Llama-3.1-8B-Instruct"
    api = config("build", "MATH", "--mode", "standard")
    assert (api.backend, api.storage, api.max_inflight, api.max_requests) == ("api", "neo4j", 8, 20)
    assert config("build", "MATH", "--mode", "lite").storage == "sqlite"
    for options in [["--mode", "lite", "--backend", "vllm"], ["--backend", "vllm", "--storage", "sqlite"],
                    ["--mode", "lite", "--budget-usd", "nan"], ["--mode", "lite", "--max-requests", "0"]]:
        with pytest.raises(SystemExit):
            config("build", "MATH", *options)


@pytest.mark.parametrize("format_name", ["schema", "json", "prompt"])
def test_provider_protocol(config, format_name):
    sent = []

    def handler(request):
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-key"
        data = json.loads(request.content)
        sent.append(data)
        assert set(data) <= {"model", "messages", "max_tokens", "temperature", "top_p", "response_format"}
        return response("Action: x End Action Extra")

    async def test():
        args = config("build", "GSM8K", "--mode", "standard", "--structured-output", format_name)
        api = API(args, httpx.MockTransport(handler))
        async with api.client:
            assert api.metrics is None
            text = await api.generate("s", "u", max_tokens=512, stop=["End Action"])
            assert text == "Action: x End Action"
            await api.generate("s", "u", schema={"type": "object"})
        assert [p["model"] for p in sent] == ["first", "second"]
        assert sent[0]["max_tokens"] == 512
        assert sent[1].get("response_format", {}).get("type") == {"schema": "json_schema", "json": "json_object",
                                                                  "prompt": None}[format_name]
        assert api.report()["estimated_usd"] == pytest.approx(64e-6)
        assert api.report()["execution"]["cached_tokens"] == 4

    asyncio.run(test())


def test_concurrent_cost_attribution(config):
    async def handler(request):
        text = json.loads(request.content)["messages"][-1]["content"]
        await asyncio.sleep(0.01)
        if text.endswith("retry"):
            return response("invalid", 20)
        return response("42", 30 if "Validation error" in text else 10)

    async def test():
        args = config("build", "GSM8K", "--mode", "lite")
        api = API(args, httpx.MockTransport(handler))
        async with api.client, Scheduler() as scheduler:
            ops = Operators("GSM8K", api, scheduler, validator=True)
            graph = Registry("GSM8K").seed()
            a, b = await asyncio.gather(*(execute(graph, Query(q), ops) for q in ["normal", "retry"]))
            assert (a.answer, b.answer) == ("42", "42")
            assert a.cost == pytest.approx(26e-6)
            assert b.cost == pytest.approx(112e-6)
            assert api.report()["estimated_usd"] == pytest.approx(a.cost + b.cost)
            assert api.report()["peak_inflight"] == 2

    asyncio.run(test())


def test_cost_selection_and_calibration():
    a = Candidate("fast", None, 1, 0.88, 1, False, 10, "p")
    b = Candidate("cheap", None, 1, 0.86, 2, False, 1, "p")
    c = Candidate("low", None, 1, 0.8599, 0.1, False, 0, "p")
    assert select([a, b, c], "p") is b
    assert select([a, b, c]) is a
    with pytest.warns(UserWarning, match="incompatible"):
        assert select([a, b], "changed") is a
    b.avg_cost = None
    with pytest.warns(UserWarning, match="latency"):
        assert select([a, b], "p") is a
    trials = [Trial(i, w, 1, j + 1, 2 - j) for i in range(3) for j, w in enumerate(["a", "b"])]
    vectors = [VECTOR] * 3
    assert fit_coverage(["a", "b"], "a", vectors, trials, profile="p").baseline == ("b",) * 3
    assert aggregate(["a", "b"], vectors, trials)["b"]["cost"] == 1


def test_limits_and_missing_prices(config):
    async def test():
        args = config("build", "GSM8K", "--mode", "lite", "--max-requests", "1")
        args.pricing = None
        with pytest.warns(UserWarning, match="pricing") as notices:
            api = API(args, httpx.MockTransport(lambda _: response()))
        assert len(notices) == 2
        async with api.client:
            await api.generate("s", "u")
            with pytest.raises(UsageLimit, match="max-requests"):
                await api.generate("s", "u")
        assert api.profile is None and api.report()["estimated_usd"] is None
        args.budget_usd = 1
        with pytest.raises(UsageLimit, match="Pricing"):
            API(args)
        limits = Limits(10, 1, tpm=200)
        await limits.acquire(100, 0.8)
        with pytest.raises(UsageLimit, match="budget"):
            await limits.acquire(100, 0.3)
        limits.settle(0.8, 0.1)
        await limits.acquire(100, 0.3)
        with pytest.raises(UsageLimit, match="tpm"):
            await limits.acquire(201, 0)
        assert limits.attempts == 2

    asyncio.run(test())


def test_missing_usage_stops_budgeted_run(config):
    async def test():
        args = config("build", "MATH", "--mode", "lite", "--budget-usd", "1")
        api = API(args, httpx.MockTransport(lambda _: httpx.Response(200, json={})))
        async with api.client:
            with pytest.warns(UserWarning), pytest.raises(UsageLimit, match="token usage"):
                await api.generate("s", "u")
            with pytest.raises(UsageLimit):
                await api.generate("s", "u")
        assert api.report()["attempts"] == 1
        assert api.report()["estimated_usd"] is None

    asyncio.run(test())


def test_retries_share_http_limit(config):
    async def test():
        args = config("build", "MATH", "--mode", "lite", "--max-requests", "2")
        replies = iter([httpx.Response(429), response()])
        api = API(args, httpx.MockTransport(lambda _: next(replies)))
        async with api.client:
            assert await api.generate("s", "u") == "42"
            with pytest.raises(UsageLimit):
                await api.generate("s", "u")
        assert api.report()["rate_limited"] == 1
        assert api.report()["attempts"] == 2
        assert api.report()["estimated_usd"] == pytest.approx(26e-6)

    asyncio.run(test())


@pytest.mark.parametrize("error", [httpx.ConnectError, httpx.ConnectTimeout])
@pytest.mark.parametrize("order", ["AB", "BA"])
def test_concurrent_retry_deadline(config, monkeypatch, error, order):
    now = 100
    sent = []
    waiting = []
    release = {name: asyncio.Event() for name in order}
    yield_once = asyncio.sleep

    async def sleep(seconds):
        done = asyncio.get_running_loop().create_future()
        waiting.append((now + seconds, done))
        await done

    async def handler(request):
        name = json.loads(request.content)["messages"][-1]["content"]
        sent.append((name, now))
        if name in release and not release[name].is_set():
            await release[name].wait()
            if name == "A":
                return httpx.Response(429, headers={"Retry-After": "60"})
            raise error("Connection failed", request=request)
        return response()

    async def test():
        nonlocal now
        monkeypatch.setattr("weave.api.monotonic", lambda: now)
        monkeypatch.setattr("weave.api.asyncio.sleep", sleep)
        args = config("build", "GSM8K", "--mode", "standard")
        api = API(args, httpx.MockTransport(handler))
        async with api.client:
            jobs = [asyncio.create_task(api.generate("s", name)) for name in "AB"]
            await yield_once(0)
            assert sent == [("A", 100), ("B", 100)]
            for name in order:
                release[name].set()
                await yield_once(0)
            jobs.append(asyncio.create_task(api.generate("s", "C")))
            await yield_once(0)
            while waiting:
                now = min(deadline for deadline, _ in waiting)
                for deadline, done in waiting.copy():
                    if deadline == now:
                        waiting.remove((deadline, done))
                        done.set_result(None)
                await yield_once(0)
            await asyncio.gather(*jobs)
        assert sorted(sent[2:]) == [("A", 160), ("B", 160), ("C", 160)]
        assert api.report()["attempts"] == 5

    asyncio.run(test())


def test_sqlite_history_and_reuse(tmp_path):
    path = tmp_path / "workflows.db"
    registry = Registry("MATH")
    with closing(SQLiteLibrary(path, "demo.MATH")) as db:
        db.model, db.optimizer_model, db.profile = "first", "second", "p"
        ids = registry.initialize_workflows(db, lambda _: VECTOR)
        assert len(db.initial_candidates()) == 2
        for wid in ids.values():
            db.record(wid, 1, 2, VECTOR, True, 0.01)
            db.record(wid, 0, 4, VECTOR, False, 0.03)
        assert not db.initial_candidates()
    with closing(SQLiteLibrary(path, "demo.MATH")) as db:
        matches = db.search(VECTOR)
        assert matches[0].similarity == 1
        assert db.search([-x for x in VECTOR], min_similarity=0.1) == []
        assert all((c.avg_score, c.avg_latency, c.avg_cost) == (0.5, 3, 0.02) for c in matches)
        db.model = "other"
        with pytest.warns(UserWarning, match="first.*second.*other"):
            db.default().check_model(db.model)
        db.profile = "new"
        db.record(ids["CoT"], 1, 1, VECTOR, True, 0.1)
        assert db.default().avg_cost is None
        history = {wid: dict(score=0.8, latency=4, hits=1, trials=2, vector=None, cost=0.1) for wid in ids.values()}
        db.replace_history(history, 0.75)
        assert db.default().avg_cost == 0.1 and db.min_similarity() == 0.75
        assert db.default().model == "first"
        assert not db.delete(ids["CoT"])
        assert db.delete(ids["Programmer"]) == 1
        with pytest.raises(ValueError):
            db.replace_history(history)
        assert db.compact()["workflows"] == 1


@pytest.mark.parametrize("dataset", ["MATH", "GSM8K", "2WikiMultihopQA", "DROP", "M3ToolEval", "Mind2Web"])
def test_sqlite_roundtrip(dataset):
    with closing(SQLiteLibrary(":memory:", dataset)) as db:
        registry = Registry(dataset)
        ids = registry.initialize_workflows(db, lambda _: VECTOR)
        assert {c.id for c in db.search(VECTOR)} == set(ids.values())
        assert db.default().workflow.roots == registry.seed().roots
        for op, wid in ids.items():
            assert next(c.workflow.roots for c in db.search(VECTOR) if c.id == wid) == registry.seed(op).roots


def test_preflight_does_not_send_requests(config, monkeypatch, tmp_path, capsys):
    rows = [dict(question=str(i), answer="42") for i in range(3)]
    (tmp_path / "gsm8k_test.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(cli, "Encoder", lambda _: lambda text: VECTOR)
    config("evaluate", "GSM8K", "--mode", "lite", "--max-requests", "5", "--runs", "2",
           "--data", str(tmp_path), "--sqlite-path", str(tmp_path / "test.sqlite3"))
    with pytest.raises(SystemExit, match="Planned 6"):
        cli.main()
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert lines[-1]["completed"] is False and lines[-1]["api_usage"]["attempts"] == 0
    assert "test-key" not in str(lines)


def test_cap_under_parallel_load(config):
    async def handler(request):
        await asyncio.sleep(0.01)
        return response()

    async def test():
        args = config("query", "GSM8K", "question", "--mode", "lite", "--max-inflight", "2", "--max-requests", "5")
        api = API(args, httpx.MockTransport(handler))
        async with api.client:
            results = await asyncio.gather(*(api.generate("s", "u") for _ in range(20)), return_exceptions=True)
        assert results.count("42") == 5
        assert sum(isinstance(r, UsageLimit) for r in results) == 15
        assert api.report()["peak_inflight"] == 2 and api.report()["attempts"] == 5

    asyncio.run(test())


def test_rate_limits(monkeypatch):
    clock = [0]

    async def advance(seconds):
        clock[0] += seconds

    async def test():
        monkeypatch.setattr("weave.api.monotonic", lambda: clock[0])
        monkeypatch.setattr("weave.api.asyncio.sleep", advance)
        limits = Limits(4, rpm=2, tpm=12)
        await limits.acquire(7, 0)
        await limits.acquire(6, 0)
        assert clock[0] == 60
        await limits.acquire(1, 0)
        await limits.acquire(1, 0)
        assert clock[0] == 120
        assert limits.wait_seconds == 120

    asyncio.run(test())


def test_no_retry_after_ambiguous_timeout(config):
    def timeout(request):
        raise httpx.ReadTimeout("lost response")

    async def test():
        args = config("build", "GSM8K", "--mode", "standard")
        api = API(args, httpx.MockTransport(timeout))
        async with api.client:
            with pytest.raises(httpx.ReadTimeout):
                await api.generate("s", "u")
        assert api.report()["attempts"] == 1
        assert api.report()["estimated_usd"] is None

    asyncio.run(test())


def test_sqlite_shared_dependency_and_eviction():
    registry = Registry("DROP")
    graph = registry.parse("\n".join([
        '{"Layer":1,"MultiGenerateCoT":{"id":"1","inputs":[]}}',
        '{"Layer":2,"FormatFinal":{"id":"1","inputs":["MultiGenerateCoT@1#1"]}}',
        '{"Layer":2,"SelfRefine":{"id":"1","inputs":["MultiGenerateCoT@1#1"]}}',
        '{"Layer":3,"ScEnsemble":{"id":"1","inputs":["SelfRefine@2#1","MultiGenerateCoT@1#1","FormatFinal@2#1"]}}',
    ]))
    with closing(SQLiteLibrary(":memory:", "DROP", max_active=2)) as db:
        registry.initialize_workflows(db, lambda _: VECTOR)
        wid = db.insert(graph, VECTOR)
        restored = next(c.workflow for c in db.active_candidates() if c.id == wid)
        assert restored.roots == graph.roots and len(restored.nodes) == 4
        assert db.default().default and [c.id for c in db.active_candidates()] == [wid]
