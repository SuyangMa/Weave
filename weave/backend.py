import asyncio
import os
from functools import lru_cache

import httpx

from .graph import digest
from .scheduler import DEFAULT_MAX_INFLIGHT, Metrics


class Encoder:
    def __init__(self, model="sentence-transformers/all-MiniLM-L6-v2", device="cpu"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model, device=device)
        if self.model.get_sentence_embedding_dimension() != 384:
            raise ValueError("Expected a 384-dimensional embedding model")

    def __call__(self, text):
        return self.model.encode(text, normalize_embeddings=True, show_progress_bar=False).tolist()


class VLLM:
    def __init__(self, url, model, probe_url=None, max_tokens=2048, max_inflight=DEFAULT_MAX_INFLIGHT):
        self.url = url.rstrip("/")
        self.model = model
        self.probe_url = probe_url
        self.max_tokens = max_tokens
        limits = httpx.Limits(max_connections=max(100, max_inflight + 2), max_keepalive_connections=20)
        self.client = httpx.AsyncClient(timeout=3600, trust_env=False, limits=limits)
        key = os.getenv("VLLM_API_KEY")
        self.headers = {"Authorization": f"Bearer {key}"} if key else {}

    async def metrics(self):
        async def read(url, headers=None):
            response = await self.client.get(url, headers=headers, timeout=5)
            response.raise_for_status()
            return response.text

        requests = [read(self.url + "/metrics", self.headers)]
        if self.probe_url:
            requests.append(read(self.probe_url))
        texts = await asyncio.gather(*requests)
        if "vllm:kv_cache_usage_perc" not in texts[0]:
            raise RuntimeError("KV cache usage metric unavailable")
        if self.probe_url and "vllm:agent_prefix_present" not in texts[1]:
            raise RuntimeError("Prefix probe unavailable")
        return Metrics.parse("\n".join(texts))

    async def _post(self, path, messages, **params):
        payload = dict(model=self.model, messages=messages, **params)
        response = await self.client.post(self.url + path, headers=self.headers, json=payload)
        response.raise_for_status()
        return response.json()

    @lru_cache(maxsize=4096)
    def prefix_size(self, system, single_user=False):
        async def measure():
            async def tokens(user):
                data = await self._post("/tokenize", messages(system, user, single_user))
                return data["tokens"]

            left, right = await asyncio.gather(tokens("A"), tokens("0"))
            return next((i for i, pair in enumerate(zip(left, right)) if pair[0] != pair[1]), 0)

        return asyncio.create_task(measure())

    async def generate(
        self, system, user, temperature=0.0, top_p=1.0, schema=None, stop=None, single_user=False, max_tokens=None
    ):
        extra = {}
        if stop:
            extra.update(stop=stop, include_stop_str_in_output=True)
        if schema:
            extra["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "workflow", "schema": schema},
            }
        elif self.probe_url:
            size = await asyncio.shield(self.prefix_size(system, single_user))
            extra["vllm_xargs"] = dict(weave_agent=prefix_id(system, single_user), weave_prefix_tokens=size)
        result = await self._post(
            "/v1/chat/completions",
            messages(system, user, single_user),
            temperature=temperature,
            top_p=top_p,
            max_tokens=min(self.max_tokens, max_tokens) if max_tokens else self.max_tokens,
            **extra,
        )
        return (result["choices"][0]["message"]["content"] or "").strip()


def prefix_id(system, single_user=False):
    return digest(("user\0" if single_user else "system\0") + system)


def messages(system, user, single_user=False):
    if single_user:
        return [{"role": "user", "content": system + user}]
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
