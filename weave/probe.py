import os
import re
import threading
from collections import OrderedDict

from prometheus_client import CollectorRegistry, Gauge, start_http_server
from vllm.v1.core.sched.scheduler import Scheduler


class PrefixScheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        manager = self.kv_cache_manager
        if not manager.enable_caching or len(manager.kv_cache_config.kv_cache_groups) != 1:
            raise ValueError("Prefix probing requires prefix caching and a single KV cache group")
        self.prefixes = OrderedDict()
        self.lock = threading.Lock()
        self.interval = float(os.getenv("VLLM_AGENT_PREFIX_PROBE_INTERVAL", "0.5"))
        self.threshold = float(os.getenv("WEAVE_PREFIX_THRESHOLD", "0.8"))
        if self.interval <= 0 or not 0 < self.threshold <= 1:
            raise ValueError("Invalid prefix probe settings")
        self.stopped = threading.Event()
        registry = CollectorRegistry()
        self.present = Gauge(
            "vllm:agent_prefix_present", "Cached static prefix", ["agent"], registry=registry
        )
        self.server, _ = start_http_server(
            int(os.getenv("WEAVE_PROBE_PORT", "8101")), addr="127.0.0.1", registry=registry
        )
        self.thread = threading.Thread(target=self._probe, daemon=True)
        self.thread.start()

    def shutdown(self):
        self.stopped.set()
        self.thread.join()
        self.server.shutdown()
        self.server.server_close()
        super().shutdown()

    def add_request(self, request):
        extra = getattr(request.sampling_params, "extra_args", None) or {}
        agent = extra.get("weave_agent")
        length = extra.get("weave_prefix_tokens", 0)
        if isinstance(agent, str) and re.fullmatch("[a-f0-9]{64}", agent) and isinstance(length, int):
            blocks = length // self.block_size
            if 0 < blocks <= len(request.block_hashes):
                with self.lock:
                    self.prefixes[agent] = tuple(request.block_hashes[:blocks])
                    self.prefixes.move_to_end(agent)
                    if len(self.prefixes) > 4096:
                        self.prefixes.popitem(last=False)
        return super().add_request(request)

    def _probe(self):
        pool = self.kv_cache_manager.block_pool
        previous = set()
        while not self.stopped.wait(self.interval):
            with self.lock:
                prefixes = dict(self.prefixes)
            for agent in previous - prefixes.keys():
                self.present.remove(agent)
            for agent, hashes in prefixes.items():
                cached = 0
                for block in hashes:
                    if pool.get_cached_block(block, [0]) is None:
                        break
                    cached += 1
                self.present.labels(agent).set(int(cached / len(hashes) >= self.threshold))
            previous = set(prefixes)
