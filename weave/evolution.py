import asyncio
import json

from benchmarks import score

from .graph import Node, Workflow, encode
from .operators import SOURCES
from .runtime import charges, execute


GUIDANCE = (
    "",
    "Break the task into smaller steps and verify each step.",
    "Check all constraints before selecting the answer.",
    "Consider an alternative solution and resolve any disagreement.",
    "Use only the evidence provided and check the requested output format.",
)


def proposal_schema(choices):
    return {
        "type": "object",
        "properties": {
            "extension": {"type": "string", "enum": list(choices)},
            "instruction": {"type": "string", "enum": list(GUIDANCE)},
        },
        "required": ["extension", "instruction"],
        "additionalProperties": False,
    }


def reuse_name(index, node, refine=False):
    suffix = "SelfRefine + ScEnsemble" if refine else "ScEnsemble"
    return f"Reuse {index} ({node.op}) + {suffix}"


def extension_name(before, after):
    added = [node for key, node in after.nodes.items() if key not in before.nodes]
    if len(added) == 1 and added[0].op == "ScEnsemble":
        key = added[0].inputs[0]
        return reuse_name(list(before.nodes).index(key) + 1, before.nodes[key])
    if [node.op for node in added] == ["SelfRefine", "ScEnsemble"]:
        key = added[0].inputs[0]
        if key not in before.roots:
            return reuse_name(list(before.nodes).index(key) + 1, before.nodes[key], refine=True)
    return " + ".join(node.op for node in added)


def extensions(registry, workflow):
    used = {node.op for node in workflow.nodes.values() if not node.inputs}
    sources = sorted((set(registry.prompts) & SOURCES) - used)
    choices = {}
    for op in sorted(set(registry.prompts) - SOURCES):
        if op != "ScEnsemble":
            choices[op] = (None, op)
            continue
        for source in sources:
            choices[f"{source} + {op}"] = (source, op)
        for index, (key, node) in enumerate(workflow.nodes.items(), 1):
            if key not in workflow.roots:
                choices[reuse_name(index, node)] = (key, op)
        if "SelfRefine" in registry.prompts:
            pair = ("SelfRefine", op)
            choices["SelfRefine + ScEnsemble"] = (None, pair)
            for source in sources:
                choices[f"{source} + SelfRefine + {op}"] = (source, pair)
            refined = {key for node in workflow.nodes.values() if node.op == "SelfRefine" for key in node.inputs}
            for index, (key, node) in enumerate(workflow.nodes.items(), 1):
                if key in workflow.roots or key in refined:
                    continue
                chain = unary_chain(workflow, node)
                if len(chain) >= 2 and any(
                    repeats([("SelfRefine", registry.configure("SelfRefine", {"instruction": text}, 1)), *chain])
                    for text in GUIDANCE
                ):
                    continue
                choices[reuse_name(index, node, refine=True)] = (key, pair)
    return choices


def extend(registry, workflow, source, transform, instruction):
    if len(workflow.roots) != 1:
        raise ValueError("Expected one workflow output")
    nodes = list(workflow.nodes.values())
    root = workflow.nodes[workflow.roots[0]]
    inputs = [root.key]
    branch = root
    refine = transform == ("SelfRefine", "ScEnsemble")
    if refine:
        transform = "ScEnsemble"
    if source is not None:
        if transform != "ScEnsemble":
            raise ValueError("Only ScEnsemble accepts additional inputs")
        if source in workflow.nodes:
            branch = workflow.nodes[source]
        else:
            branch = Node(source, 1, registry.configure(source, {}, 0), ())
        if branch.key == root.key:
            raise ValueError("ScEnsemble requires distinct inputs")
        if branch.key in workflow.nodes:
            inputs.insert(0, branch.key)
        else:
            nodes.append(branch)
            inputs.append(branch.key)
    if refine:
        params = registry.configure("SelfRefine", {"instruction": instruction}, 1)
        refined = Node("SelfRefine", branch.layer + 1, params, (branch.key,))
        if refined.key in workflow.nodes:
            raise ValueError("Refinement already exists")
        nodes.append(refined)
        inputs.append(refined.key)
    if transform == "ScEnsemble" and len(inputs) < 2:
        raise ValueError("ScEnsemble requires distinct inputs")
    params = registry.configure(transform, {"instruction": "" if refine else instruction}, len(inputs))
    layer = max(node.layer for node in nodes) + 1
    nodes.append(Node(transform, layer, params, tuple(inputs)))
    candidate = Workflow(nodes)
    check_repetition(candidate)
    return candidate


def unary_chain(workflow, node):
    chain = []
    while len(node.inputs) == 1:
        chain.append((node.op, node.params))
        node = workflow.nodes[node.inputs[0]]
    return chain


def repeats(chain):
    return any(chain[:size] * 3 == chain[:3 * size] for size in range(1, len(chain) // 3 + 1))


def check_repetition(workflow):
    for node in workflow.nodes.values():
        chain = unary_chain(workflow, node)
        if len(chain) >= 2 and chain[0][0] == "FormatFinal" and chain[0] == chain[1]:
            raise ValueError("Do not repeat the same final formatting step")
        if repeats(chain):
            raise ValueError("Remove repeated operator sequences from the proposed chain")


class Evolution:
    def __init__(self, engine, registry, rounds=3, prune=True, success_threshold=0.6):
        self.engine = engine
        self.registry = registry
        self.rounds = rounds
        self.prune = prune
        self.success_threshold = success_threshold

    async def propose(self, query, trace, baseline, feedback):
        registry = self.registry
        choices = extensions(registry, trace.workflow)
        for item in feedback:
            choices.pop(item.get("extension"), None)
        if not choices:
            raise ValueError("All available extensions were evaluated")
        rows = []
        ids = {key: index for index, key in enumerate(trace.workflow.nodes, 1)}
        for key, node in trace.workflow.nodes.items():
            rows.append(dict(id=ids[key], operator=node.op, inputs=[ids[k] for k in node.inputs],
                             instruction=node.params.get("instruction", ""), output=trace.outputs.get(key)))
        system = (
            "Extend a failed workflow by selecting the best available extension. "
            "SelfRefine checks the current result against the original task. "
            "FormatFinal reformats a result. A source followed by ScEnsemble produces an independent "
            "candidate and compares it with the existing result. Reuse compares a numbered trace "
            "output with the current result without recomputing the earlier node. SelfRefine followed "
            "by ScEnsemble compares both the original and refined answers, retaining the current "
            "result if a new source is used. Choose a reusable instruction "
            "or an empty string. Use the failure evidence and previous attempts."
        )
        if any(key in trace.workflow.nodes and isinstance(op, tuple) for key, op in choices.values()):
            system += (
                " Reuse with SelfRefine refines the numbered output and compares it with both "
                "the original numbered output and the current result."
            )
        user = encode(dict(query=query.text, trace=rows, score=baseline, error=trace.error,
                           feedback=feedback, available=list(choices)))
        limit = getattr(registry.template, "OPTIMIZER_MAX_TOKENS", None)
        reply = await self.engine.operators.backend.generate(
            system, user, schema=proposal_schema(choices), max_tokens=limit
        )
        proposal = json.loads(reply)
        instruction = proposal["instruction"]
        if instruction not in GUIDANCE:
            raise ValueError("Expected a reusable instruction")
        name = proposal["extension"]
        if name not in choices:
            raise ValueError("Unavailable extension")
        return extend(registry, trace.workflow, *choices[name], instruction)

    async def refine(self, example, result):
        library = self.engine.library
        dataset = self.registry.dataset
        trace = result.trace
        baseline = score(dataset, trace.answer, example.reference)
        solved = baseline > self.success_threshold
        await asyncio.to_thread(
            library.record, result.selected, baseline, trace.latency, result.vector, solved, **charges(trace)
        )
        if result.fallback:
            fallback_score = score(dataset, result.fallback.answer, example.reference)
            default = await asyncio.to_thread(library.default)
            await asyncio.to_thread(
                library.record,
                default.id,
                fallback_score,
                result.fallback.latency,
                result.vector,
                fallback_score > self.success_threshold,
                **charges(result.fallback),
            )
        if solved:
            if not self.prune:
                return None
            scores = {key: score(dataset, output, example.reference) for key, output in trace.outputs.items()}
            workflow = trace.workflow.prune(scores)
            if workflow.roots == trace.workflow.roots:
                return None
            candidate = await execute(workflow, example.query, self.engine.operators)
            value = score(dataset, candidate.answer, example.reference)
            if value < baseline:
                return None
        else:
            feedback = []
            for _ in range(self.rounds):
                try:
                    workflow = await self.propose(example.query, trace, baseline, feedback)
                except (KeyError, IndexError, TypeError, ValueError, AttributeError) as exc:
                    feedback.append({"error": str(exc)})
                    continue
                candidate = await execute(workflow, example.query, self.engine.operators)
                value = score(dataset, candidate.answer, example.reference)
                if value > baseline:
                    break
                feedback.append(dict(extension=extension_name(trace.workflow, workflow), score=value,
                                     error=candidate.error, answer=candidate.answer))
            else:
                return None
        description = "\n".join(n.params["system"] for n in workflow.nodes.values())
        vector = await asyncio.to_thread(self.engine.encoder, description)
        wid = await asyncio.to_thread(library.insert, workflow, vector)
        await asyncio.to_thread(
            library.record, wid, value, candidate.latency, result.vector, value > self.success_threshold,
            **charges(candidate),
        )
        return wid
