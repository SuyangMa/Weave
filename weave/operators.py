import asyncio
import json
from dataclasses import replace
from pathlib import Path

from benchmarks import validate
from workspace import operators

from . import answer
from .backend import prefix_id
from .graph import Workflow


SOURCES = {"CoT", "MultiGenerateCoT", "Programmer", "ToolUse", "Action", "AnswerGenerate", "Custom"}


class Registry:
    def __init__(self, dataset, config=None):
        self.dataset = dataset
        self.template = operators(dataset)
        self.prompts = self.template.PROMPTS.copy()
        if config:
            aliases = {op.lower(): op for op in self.prompts}
            for key, value in json.loads(Path(config).read_text(encoding="utf-8")).items():
                op = aliases.get(key.lower().replace("_", ""))
                if op:
                    prompt = value.get("prompt") if isinstance(value, dict) else value
                    if not isinstance(prompt, str):
                        raise ValueError(f"Expected prompt text for {op}")
                    self.prompts[op] = prompt

    def configure(self, op, params, arity):
        if op not in self.prompts or (op in SOURCES) != (arity == 0):
            raise ValueError(f"Invalid operator or inputs for {op}")
        allowed = {"instruction", "temperature", "top_p", "system"}
        if op == "MultiGenerateCoT":
            allowed.add("ensemble")
        if set(params) - allowed:
            raise ValueError(f"Unknown parameters for {op}")
        instruction = params.get("instruction", "")
        if not isinstance(instruction, str):
            raise ValueError("Expected instruction text")
        prompt = self.prompts[op]
        formatted = op in getattr(self.template, "XML_OPERATORS", ()) or hasattr(self.template, "prepare")
        if instruction:
            prompt = instruction + "\n" + prompt if formatted else prompt + "\n" + instruction
        if not formatted and op == "FormatFinal" and hasattr(self.template, "FINAL_FORMAT"):
            prompt += "\n" + self.template.FINAL_FORMAT
        elif not formatted and op not in {"Programmer", "CoT", "AnswerGenerate", "Custom"} and (
            op not in getattr(self.template, "STANDALONE", ())
        ):
            prompt += "\n" + self.template.INSTRUCTION
        temperature = float(params.get("temperature", 0))
        top_p = float(params.get("top_p", 1))
        if not 0 <= temperature <= 2 or not 0 < top_p <= 1:
            raise ValueError("Invalid sampling parameters")
        config = dict(system=prompt, instruction=instruction, temperature=temperature, top_p=top_p)
        if op == "MultiGenerateCoT":
            config["ensemble"] = self.prompts["ScEnsemble"]
        return config

    def parse(self, text):
        workflow = Workflow.parse(text, self.configure)
        for node in workflow.nodes.values():
            minimum = getattr(self.template, "MIN_INPUTS", {}).get(node.op, 0)
            if len(set(node.inputs)) < minimum:
                raise ValueError(f"{node.op} requires at least {minimum} distinct candidate inputs")
        if len(workflow.roots) != 1:
            raise ValueError("Execution requires one final output")
        return workflow

    def seed(self, op="CoT"):
        return self.parse(json.dumps({"Layer": 1, op: {"id": "1", "inputs": []}}))

    def initialize(self, library, encoder, initial=None):
        ids = self.initialize_workflows(library, encoder, initial)
        return next(reversed(ids.values()))

    def initialize_workflows(self, library, encoder, initial=None):
        configured = self.template.INITIAL if initial is None else initial
        ops = (configured,) if isinstance(configured, str) else configured
        for op in ops:
            if op not in self.prompts or op not in SOURCES:
                raise ValueError(f"Invalid initial operator for {self.dataset}: {op}")
        default = library.insert(
            self.seed(), encoder(self.prompts["CoT"]), default=True, fallback_only="CoT" not in ops
        )
        return {
            op: default if op == "CoT" else library.insert(self.seed(op), encoder(self.prompts[op]))
            for op in ops
        }


class InvalidOutput(ValueError):
    pass


class Operators:
    def __init__(self, dataset, backend, scheduler, validator=False, retry_max_tokens=None):
        self.dataset = dataset
        self.backend = backend
        self.scheduler = scheduler
        self.validator = validator
        self.retry_max_tokens = retry_max_tokens
        self.template = operators(dataset)

    def context(self, node):
        system = node.params["system"]
        xml = node.op in getattr(self.template, "XML_OPERATORS", ())
        single_user = xml or hasattr(self.template, "prepare") or node.op in {"Custom", "Programmer"}
        if node.op == "CoT" and self.dataset == "GSM8K":
            single_user = True
            system = "\n" + system + "\n"
        elif node.op == "Custom":
            system = system.strip() + "\n\n"
        return system, single_user

    async def generate(self, node, depth, prompt, parse, *, validation_retry=False, **options):
        params = node.params
        system, single_user = self.context(node)
        if single_user:
            options["single_user"] = True
        if node.op in getattr(self.template, "XML_OPERATORS", ()):
            options["max_tokens"] = answer.MAX_TOKENS
        elif hasattr(self.template, "MAX_TOKENS"):
            options["max_tokens"] = self.template.MAX_TOKENS
        user = prompt
        for attempt in range(2 if self.validator else 1):
            if self.validator and (attempt or validation_retry) and self.retry_max_tokens is not None:
                options["max_tokens"] = self.retry_max_tokens
            output = await self.backend.generate(system, user, params["temperature"], params["top_p"], **options)
            try:
                return parse(output)
            except InvalidOutput as error:
                if not self.validator or attempt:
                    raise
                feedback = f"\nPrevious output:\n{output}\nValidation error: {error}\nCorrect the output."
                xml = node.op in getattr(self.template, "XML_OPERATORS", ())
                user = answer.retry(prompt, feedback) if xml else prompt + feedback

    async def run(self, node, depth, query, inputs):
        if node.op not in self.template.PROMPTS:
            raise ValueError(f"Unknown operator for {self.dataset}: {node.op}")

        async def dispatch():
            if hasattr(self.template, "run"):
                return await self.template.run(self, node, depth, query, inputs)
            return await self.standard(node, depth, query, inputs)

        return await self.scheduler.submit(depth, prefix_id(*self.context(node)), dispatch)

    async def standard(self, node, depth, query, inputs):
        if node.op == "MultiGenerateCoT":
            jobs = [asyncio.create_task(self.answer(node, depth, query.text, [])) for _ in range(3)]
            try:
                answers = await asyncio.gather(*jobs)
            finally:
                for job in jobs:
                    job.cancel()
                await asyncio.gather(*jobs, return_exceptions=True)
            params = dict(node.params, system=node.params["ensemble"])
            ensemble = replace(node, op="ScEnsemble", params=params)
            return await self.answer(ensemble, depth, query.text, answers)
        return await self.answer(node, depth, query.text, inputs)

    async def answer(self, node, depth, prompt, inputs, observation=""):
        extract = None
        if node.op in getattr(self.template, "XML_OPERATORS", ()):
            prompt, extract = answer.prepare(node.op, prompt, inputs)
        elif hasattr(self.template, "prepare"):
            prompt = self.template.prepare(node.op, prompt, inputs)
        elif inputs:
            prompt += "\nProposed solutions:\n" + "\n".join(inputs)

        def parse(output):
            if extract or hasattr(self.template, "normalize"):
                try:
                    if extract:
                        output = extract(output)
                    else:
                        output = self.template.normalize(node.op, output)
                except (TypeError, SyntaxError, ArithmeticError, ValueError) as exc:
                    if self.validator:
                        raise InvalidOutput(str(exc)) from exc
                    return ""
            if self.validator:
                reason = validate(self.dataset, output, observation)
                if reason:
                    raise InvalidOutput(reason)
            return output

        return await self.generate(node, depth, prompt, parse)
