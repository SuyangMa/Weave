import asyncio
from contextvars import copy_context
from dataclasses import dataclass, field
from itertools import count

from prometheus_client.parser import text_string_to_metric_families


DEFAULT_MAX_INFLIGHT = 1000


@dataclass
class Metrics:
    usage: float = 0.0
    resident: set[str] = field(default_factory=set)

    @classmethod
    def parse(cls, text):
        metrics = cls()
        for family in text_string_to_metric_families(text):
            for sample in family.samples:
                if sample.name == "vllm:kv_cache_usage_perc":
                    metrics.usage = max(metrics.usage, sample.value)
                if sample.name == "vllm:agent_prefix_present" and sample.value == 1:
                    metrics.resident.add(sample.labels["agent"])
        return metrics


@dataclass
class Ready:
    sequence: int
    depth: int
    prefix: str
    run: object
    result: asyncio.Future
    context: object = field(default_factory=copy_context)


class Scheduler:
    def __init__(
        self, metrics=None, batch_size=10, threshold=0.98, interval=0.5, fcfs=False,
        max_inflight=DEFAULT_MAX_INFLIGHT,
    ):
        if batch_size < 1 or max_inflight < 1:
            raise ValueError("Dispatch size and concurrency must be positive")
        self.metrics = metrics
        self.state = Metrics()
        self.batch_size = batch_size
        self.max_inflight = max_inflight
        self.threshold = threshold
        self.interval = interval
        self.fcfs = fcfs
        self.queue = []
        self.running = set()
        self.sequence = count()
        self.wake = asyncio.Event()
        self.failure = None

    async def __aenter__(self):
        if self.metrics:
            self.state = await self.metrics()
        self.worker = asyncio.create_task(self._dispatch())
        self.poller = asyncio.create_task(self._poll()) if self.metrics else None
        return self

    async def __aexit__(self, *args):
        tasks = [self.worker, *self.running]
        if self.poller:
            tasks.append(self.poller)
        for task in tasks:
            task.cancel()
        for item in self.queue:
            item.result.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def submit(self, depth, prefix, run):
        if self.failure:
            raise self.failure
        result = asyncio.get_running_loop().create_future()
        self.queue.append(Ready(next(self.sequence), depth, prefix, run, result))
        self.wake.set()
        return await result

    def priority(self, item):
        rank = 0 if self.fcfs else item.depth - int(item.prefix in self.state.resident)
        return rank, 0 if self.fcfs else item.depth, item.sequence

    async def _poll(self):
        while True:
            await asyncio.sleep(self.interval)
            try:
                self.state = await self.metrics()
            except Exception as exc:
                self.failure = exc
                for item in self.queue:
                    if not item.result.done():
                        item.result.set_exception(exc)
                self.queue.clear()
                return
            self.wake.set()

    async def _dispatch(self):
        while True:
            await self.wake.wait()
            self.wake.clear()
            if self.state.usage >= self.threshold:
                continue
            self.queue = [item for item in self.queue if not item.result.done()]
            self.queue.sort(key=self.priority)
            size = min(self.batch_size, self.max_inflight - len(self.running), len(self.queue))
            batch, self.queue = self.queue[:size], self.queue[size:]
            for item in batch:
                task = item.context.run(asyncio.create_task, self._execute(item))
                item.result.add_done_callback(lambda result, t=task: t.cancel() if result.cancelled() else None)
                self.running.add(task)
                task.add_done_callback(self._done)
            if self.queue and len(self.running) < self.max_inflight:
                self.wake.set()
                await asyncio.sleep(0)

    def _done(self, task):
        self.running.discard(task)
        self.wake.set()

    async def _execute(self, item):
        if item.result.cancelled():
            return
        try:
            value = await item.run()
            if not item.result.done():
                item.result.set_result(value)
        except Exception as exc:
            if not item.result.done():
                item.result.set_exception(exc)
