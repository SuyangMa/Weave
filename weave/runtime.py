import asyncio
from dataclasses import dataclass
from time import perf_counter

from .api import Usage, current_usage
from .graph import Workflow
from .library import select
from .operators import InvalidOutput


@dataclass
class Trace:
    workflow: Workflow
    outputs: dict
    latency: float
    error: str = ""
    cost: float | None = None

    @property
    def answer(self):
        return self.outputs.get(self.workflow.roots[0], "")


def charges(trace):
    return {"cost": trace.cost} if isinstance(trace.cost, (float, int)) else {}


@dataclass
class Result:
    selected: str
    vector: list
    trace: Trace
    latency: float
    fallback: Trace | None = None

    @property
    def answer(self):
        return (self.fallback or self.trace).answer


async def execute(workflow, query, operators):
    start = perf_counter()
    outputs = {}
    tasks = {}

    async def run(key, node):
        inputs = [await tasks[parent] for parent in node.inputs]
        outputs[key] = await operators.run(node, workflow.depth[key], query, inputs)
        return outputs[key]

    usage = Usage()
    token = current_usage.set(usage)
    try:
        for key, node in workflow.nodes.items():
            tasks[key] = asyncio.create_task(run(key, node))
    finally:
        current_usage.reset(token)

    error = ""
    try:
        await asyncio.gather(*tasks.values())
    except InvalidOutput as exc:
        error = str(exc)
    finally:
        for task in tasks.values():
            task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)
    return Trace(workflow, outputs, perf_counter() - start, error, usage.cost)


class Engine:
    def __init__(self, library, encoder, operators, min_similarity=0):
        self.library = library
        self.encoder = encoder
        self.operators = operators
        self.min_similarity = min_similarity

    async def run(self, query, arrival=None, *, initial=None):
        start = perf_counter() if arrival is None else arrival
        vector = await asyncio.to_thread(self.encoder, query.text)
        candidate = initial
        if candidate is None:
            choices = await asyncio.to_thread(self.library.search, vector, 5, self.min_similarity)
            profile = getattr(self.library, "profile", None)
            candidate = select(choices, profile if isinstance(profile, str) else None)
            candidate = candidate or await asyncio.to_thread(self.library.default)
        model = getattr(self.library, "model", None)
        candidate.check_model(model)
        trace = await execute(candidate.workflow, query, self.operators)
        fallback = None
        if trace.error and not candidate.default:
            default = await asyncio.to_thread(self.library.default)
            default.check_model(model)
            fallback = await execute(default.workflow, query, self.operators)
        return Result(candidate.id, vector, trace, perf_counter() - start, fallback)
