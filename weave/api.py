import asyncio
import json
import math
import os
import warnings
from collections import deque
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from time import monotonic

import httpx

from .backend import messages
from .graph import digest


class UsageLimit(RuntimeError):
    pass


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cached_input: float | None = None

    def __post_init__(self):
        for rate in (self.input, self.output, self.cached):
            if type(rate) not in (float, int) or not math.isfinite(rate) or rate < 0:
                raise ValueError("Rates must be finite nonnegative numbers per million tokens")

    @property
    def cached(self):
        return self.input if self.cached_input is None else self.cached_input

    def cost(self, prompt, completion, cached=0):
        return ((prompt - cached) * self.input + cached * self.cached + completion * self.output) / 1e6


def prices(path):
    if not path:
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {model: Price(**rates) for model, rates in data.items()}


@dataclass
class Usage:
    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    known_usd: float = 0
    unknown: int = 0

    @property
    def cost(self):
        return None if self.unknown or not self.requests else self.known_usd

    def add(self, counts, cost):
        self.requests += 1
        if counts:
            prompt, completion, cached = counts
            self.prompt_tokens += prompt
            self.completion_tokens += completion
            self.cached_tokens += cached
        if cost is None:
            self.unknown += 1
        else:
            self.known_usd += cost


current_usage = ContextVar("workflow_usage", default=None)


def token_counts(data):
    try:
        usage = data["usage"]
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        counts = usage["prompt_tokens"], usage["completion_tokens"], cached
        if all(type(n) is int and n >= 0 for n in counts) and cached <= counts[0]:
            return counts
    except (KeyError, TypeError, AttributeError):
        pass
    return None


class Limits:
    def __init__(self, requests, budget=None, rpm=None, tpm=None):
        self.requests = requests
        self.budget = budget
        self.rpm = rpm
        self.tpm = tpm
        self.window = deque()
        self.tokens = 0
        self.attempts = 0
        self.committed = 0.0
        self.wait_seconds = 0.0
        self.resume = 0.0
        self.stopped = None

    def defer(self, seconds):
        self.resume = max(self.resume, monotonic() + seconds)

    async def acquire(self, tokens, reserve):
        if self.tpm and tokens > self.tpm:
            raise UsageLimit("One estimated request exceeds --tpm")
        while True:
            if self.stopped:
                raise UsageLimit(self.stopped)
            if self.attempts >= self.requests:
                raise UsageLimit("Reached --max-requests for this command")
            now = monotonic()
            while self.window and self.window[0][0] <= now - 60:
                self.tokens -= self.window.popleft()[1]
            delay = self.resume - now
            if (self.rpm and len(self.window) >= self.rpm) or (self.tpm and self.tokens + tokens > self.tpm):
                delay = max(delay, self.window[0][0] + 60 - now)
            if delay <= 0:
                break
            await asyncio.sleep(delay)
            self.wait_seconds += monotonic() - now
        if self.budget is not None and self.committed + reserve > self.budget:
            raise UsageLimit("Next request would exceed the estimated --budget-usd including in-flight calls")
        self.committed += reserve
        self.attempts += 1
        self.window.append((now, tokens))
        self.tokens += tokens

    def settle(self, reserve, cost):
        if cost is not None:
            self.committed += cost - reserve
        if self.budget is not None:
            if cost is None:
                self.stopped = "Cannot verify the budget without token usage"
            elif self.committed > self.budget:
                self.stopped = "Reported usage exceeded the estimated budget"
            if self.stopped:
                raise UsageLimit(self.stopped)


class API:
    metrics = None

    def __init__(self, args, transport=None):
        url = httpx.URL(args.base_url)
        if not url.host or url.userinfo or url.query or url.fragment or (
            url.scheme != "https" and not (url.scheme == "http" and url.host in {"localhost", "127.0.0.1", "::1"})
        ):
            raise ValueError("Use an HTTPS API base URL or a loopback HTTP endpoint without embedded credentials")
        self.url = str(url).rstrip("/") + "/chat/completions"
        self.model = args.model
        self.optimizer_model = args.optimizer_model or self.model
        self.max_tokens = args.max_tokens
        self.structured_output = args.structured_output
        self.retries = args.api_retries
        self.rates = prices(args.pricing)
        self.by_cost = self.model in self.rates
        self.profile = digest([self.model, asdict(self.rates[self.model])]) if self.by_cost else None
        models = {self.model}
        if args.command == "build" and args.rounds:
            models.add(self.optimizer_model)
        missing = models - self.rates.keys()
        if missing and args.budget_usd is not None:
            raise UsageLimit("Pricing required for --budget-usd: " + ", ".join(sorted(missing)))
        if not self.by_cost:
            warnings.warn(f"No pricing for {self.model}. Using latency for workflow selection.")
        if self.optimizer_model in missing and self.optimizer_model != self.model:
            warnings.warn(f"No pricing for optimizer {self.optimizer_model}. Total cost will be unknown.")
        self.usage = {"execution": Usage(), "optimizer": Usage()}
        self.limits = Limits(args.max_requests, args.budget_usd, args.rpm, args.tpm)
        self.pool = asyncio.Semaphore(args.max_inflight)
        self.rejected = 0
        self.unresolved = 0
        self.active = self.peak = 0
        self.start = None
        self.end = None
        self.config = dict(
            model=self.model, optimizer_model=self.optimizer_model, storage=args.storage,
            max_inflight=args.max_inflight, max_requests=args.max_requests, budget_usd=args.budget_usd,
            max_tokens=args.max_tokens, validator=args.validator, structured_output=args.structured_output,
            rpm=args.rpm, tpm=args.tpm, api_retries=self.retries, arrival_qps=args.qps if args.command == "evaluate" else None,
            build_workers=args.build_workers if args.command in {"build", "calibrate"} else None,
            scheduling="fcfs" if args.fcfs else "depth", preference="cost" if self.by_cost else "latency",
        )
        key = os.getenv("WEAVE_API_KEY")
        self.client = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {key}"} if key else {}, timeout=180, trust_env=False,
            limits=httpx.Limits(max_connections=args.max_inflight), transport=transport,
        )

    def check_size(self, executions):
        if executions > self.limits.requests:
            raise UsageLimit(
                f"Planned {executions} workflow executions for {self.limits.requests} HTTP attempts. "
                "Reduce the sample or set --max-requests explicitly. Each workflow may need multiple calls."
            )

    def report(self):
        duration = self.end - self.start if self.start and self.end else 0
        calls = sum(u.requests for u in self.usage.values())
        known = sum(u.known_usd for u in self.usage.values())
        complete = not self.unresolved and not any(u.unknown for u in self.usage.values())
        return dict(
            attempts=self.limits.attempts, rate_limited=self.rejected, unresolved=self.unresolved,
            peak_inflight=self.peak, client_elapsed_s=duration, cumulative_rate_wait_s=self.limits.wait_seconds,
            client_responses_per_s=calls / duration if duration else None,
            estimated_usd=known if complete else None, known_usd=known,
            **{role: asdict(usage) for role, usage in self.usage.items()},
        )

    async def request(self, payload, role):
        price = self.rates.get(payload["model"])
        prompt = len(json.dumps(payload, ensure_ascii=False).encode()) + 64
        limit = payload["max_tokens"]
        reserve = (prompt * max(price.input, price.cached) + limit * price.output) / 1e6 if price else 0
        for attempt in range(self.retries + 1):
            async with self.pool:
                await self.limits.acquire(prompt + limit, reserve)
                self.active += 1
                self.peak = max(self.peak, self.active)
                self.start = self.start or monotonic()
                self.unresolved += 1
                meter = current_usage.get()
                try:
                    response = await self.client.post(self.url, json=payload)
                except (httpx.ConnectError, httpx.ConnectTimeout):
                    self.unresolved -= 1
                    self.limits.settle(reserve, 0)
                    if attempt == self.retries:
                        raise
                    self.limits.defer(2 ** attempt)
                    continue
                except asyncio.CancelledError:
                    if meter is not None:
                        meter.unknown += 1
                    raise
                finally:
                    self.end = monotonic()
                    self.active -= 1
                if response.status_code == 429:
                    self.rejected += 1
                    self.unresolved -= 1
                    self.limits.settle(reserve, 0)
                    if attempt < self.retries:
                        try:
                            delay = float(response.headers.get("Retry-After", "0"))
                        except ValueError:
                            delay = 0
                        if delay > 120:
                            response.raise_for_status()
                        self.limits.defer(max(2 ** attempt, delay))
                        continue
                response.raise_for_status()
                try:
                    data = response.json()
                except ValueError as exc:
                    raise RuntimeError("Invalid chat completion response") from exc
                counts = token_counts(data)
                cost = price.cost(*counts) if price and counts else None
                self.unresolved -= 1
                self.usage[role].add(counts, cost)
                if meter is not None:
                    meter.add(counts, cost)
                if counts is None:
                    warnings.warn("Missing token usage. Cost is unknown for this request.")
                self.limits.settle(reserve, cost)
                try:
                    return (data["choices"][0]["message"]["content"] or "").strip()
                except (KeyError, IndexError, TypeError, AttributeError) as exc:
                    raise RuntimeError("Expected text in chat completion") from exc

    async def generate(
        self, system, user, temperature=0.0, top_p=1.0, schema=None, stop=None, single_user=False, max_tokens=None
    ):
        role = "optimizer" if schema else "execution"
        extra = {}
        if schema:
            if self.structured_output == "schema":
                extra["response_format"] = {"type": "json_schema", "json_schema": {"name": "workflow", "schema": schema}}
            else:
                system += "\nReturn only a JSON object matching this schema:\n" + json.dumps(schema)
                if self.structured_output == "json":
                    extra["response_format"] = {"type": "json_object"}
        payload = dict(
            model=self.optimizer_model if schema else self.model, messages=messages(system, user, single_user),
            temperature=temperature, top_p=top_p, max_tokens=min(self.max_tokens, max_tokens or self.max_tokens), **extra,
        )
        text = await self.request(payload, role)
        if stop:
            ends = [text.index(s) + len(s) for s in stop if s in text]
            if ends:
                text = text[:min(ends)]
        return text
