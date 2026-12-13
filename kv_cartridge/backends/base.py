"""BackendAdapter: what the operator proxy needs from an inference engine, and the frozen HF implementation.

The proxy owns scopes, the manifest, integrity checks and learning; a backend only has to (1) accept a verified set of
cartridges for a request and (2) generate. HF splices KV itself (CartridgeRuntime); SGLang instead serves cartridge KV
pages from a HiCache storage backend that its radix cache queries (see kv_cartridge/backends/sglang_hicache.py and
docs/v0.3-sglang-backend.md).
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Protocol, runtime_checkable

LAYOUTS = ("prefix", "suffix", "prefix0")


@runtime_checkable
class BackendAdapter(Protocol):
    name: str

    def generate_stream(self, messages: List[Dict[str, str]], cartridges: list, max_new_tokens: int,
                        layout: str) -> Iterator[str]:
        """Stream text for `messages` with exactly `cartridges` (already verified by the proxy) applied."""
        ...


class HFBackend:
    """Frozen v0.3 reference backend: Hugging Face eager forward + kv_cartridge's own splice (CartridgeRuntime).

    Not for production throughput: one request at a time, no batching, no CUDA graphs. Kept as the correctness
    reference the SGLang backend is checked against.
    """

    name = "hf"

    def __init__(self, runtime):
        self.runtime = runtime

    def generate_stream(self, messages, cartridges, max_new_tokens, layout="prefix"):
        if layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}, got {layout!r}")
        rt = self.runtime
        rt.dismount()
        if cartridges:
            rt.mount_multiple(list(cartridges))
        try:
            yield from rt.generate_stream(messages, max_new_tokens=max_new_tokens, layout=layout)
        finally:
            rt.dismount()
