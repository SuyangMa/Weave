import asyncio
from dataclasses import dataclass
from time import perf_counter

from .graph import Workflow
from .library import select
from .operators import InvalidOutput


@dataclass
class Trace:
    workflow: Workflow
    outputs: dict
    latency: float
    error: str = ""

    @property
    def answer(self):
        return self.outputs.get(self.workflow.roots[0], "")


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

    for key, node in workflow.nodes.items():
        tasks[key] = asyncio.create_task(run(key, node))

    error = ""
    try:
        await asyncio.gather(*tasks.values())
    except InvalidOutput as exc:
        error = str(exc)
    finally:
        for task in tasks.values():
            task.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)
    return Trace(workflow, outputs, perf_counter() - start, error)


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
            candidate = select(choices) or await asyncio.to_thread(self.library.default)
        trace = await execute(candidate.workflow, query, self.operators)
        fallback = None
        if trace.error and not candidate.default:
            default = await asyncio.to_thread(self.library.default)
            fallback = await execute(default.workflow, query, self.operators)
        return Result(candidate.id, vector, trace, perf_counter() - start, fallback)
