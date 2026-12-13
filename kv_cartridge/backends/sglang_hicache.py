"""SCAFFOLD: serve compiled cartridges to SGLang as read-only HiCache storage pages.

Loaded by SGLang without patching it, through its dynamic storage backend:

  python -m sglang.launch_server --model-path Qwen/Qwen2.5-7B-Instruct --enable-hierarchical-cache \
    --hicache-storage-backend dynamic --hicache-storage-backend-extra-config \
    '{"backend_name": "kv_cartridge", "module_path": "kv_cartridge.backends.sglang_hicache",
      "class_name": "CartridgeHiCacheStorage", "data_dir": "/path/to/kvop"}'

How a hit happens (see docs/v0.3-sglang-backend.md): the proxy renders the system-slot layout with the cartridge's
anchor tokens (its rule text, padded to a page boundary) and sends the scope as `cache_salt`. SGLang hashes the
prompt page by page (sha256 chain seeded by the salt namespace) and asks storage for those keys; this backend
precomputes the same keys for every ACTIVE cartridge and answers with the cartridge's KV pages, so SGLang skips
prefill for them. A tampered or unknown cartridge is a miss; the proxy separately refuses it with HTTP 503.

Done here: key derivation and the key -> (cartridge, page) index, read-only set/exists semantics.
TODO(gettsw): page packing into the host pool layout (page_first / layer_first) in batch_get_v1, head-KV pages,
wiring the integrity guard (EXP-v0.3-02 stat+ctime+inotify) into every lookup, and an end-to-end GPU test.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger("kv_cartridge.sglang_hicache")

try:  # optional dependency: only importable inside an SGLang environment
    from sglang.srt.mem_cache.hicache_storage import HiCacheStorage, HiCacheStorageExtraInfo
    from sglang.srt.mem_cache.utils import get_hash_str, storage_namespace_seed
except ImportError:  # pragma: no cover - exercised only without sglang
    HiCacheStorage, HiCacheStorageExtraInfo = object, None
    get_hash_str = storage_namespace_seed = None


def page_keys(token_ids: List[int], page_size: int, namespace: Optional[str] = None, hash_fn=None) -> List[str]:
    """SGLang storage keys for the full pages of `token_ids` (sha256 chain, one key per page).

    Must stay byte-identical to sglang.srt.mem_cache.utils.get_storage_hash_str for a request whose cache_salt is
    the scope; a partial trailing page has no key and is prefilled normally.
    """
    hash_fn = hash_fn or get_hash_str
    if hash_fn is None:
        raise RuntimeError("sglang is not installed; pass hash_fn for tests")
    prior, keys = namespace, []
    for start in range(0, len(token_ids) - len(token_ids) % page_size, page_size):
        prior = hash_fn(token_ids[start:start + page_size], prior)
        keys.append(prior)
    return keys


def scope_namespace(scope: str) -> Optional[str]:
    """The proxy sends X-KV-Scope as SGLang's cache_salt, so cartridge pages are keyed per scope."""
    return storage_namespace_seed(None, scope) if storage_namespace_seed else None


class CartridgeIndex:
    """key -> (cartridge_id, page_idx) for the anchor pages of every indexed cartridge (pure, testable)."""

    def __init__(self):
        self._by_key: Dict[str, Tuple[str, int]] = {}

    def add(self, cartridge_id: str, keys: List[str]) -> None:
        for i, k in enumerate(keys):
            self._by_key[k] = (cartridge_id, i)

    def drop(self, cartridge_id: str) -> None:
        self._by_key = {k: v for k, v in self._by_key.items() if v[0] != cartridge_id}

    def lookup(self, key: str) -> Optional[Tuple[str, int]]:
        return self._by_key.get(key)

    def prefix_hits(self, keys: List[str]) -> int:
        """SGLang batch_exists contract: number of consecutive existing keys from the start."""
        n = 0
        while n < len(keys) and keys[n] in self._by_key:
            n += 1
        return n


class CartridgeHiCacheStorage(HiCacheStorage):
    """Read-only HiCache storage that serves pre-compiled cartridge KV pages (scaffold, not yet functional)."""

    def __init__(self, storage_config: Any, kwargs: Optional[dict] = None):
        cfg = (storage_config.extra_config or {}) if storage_config is not None else {}
        self.data_dir = cfg.get("data_dir")
        self.index = CartridgeIndex()
        log.info("kv_cartridge HiCache storage (scaffold) on %s", self.data_dir)

    # ---- lookups -------------------------------------------------------------------------------------------
    def exists(self, key: str) -> bool:
        return self.index.lookup(key) is not None

    def batch_exists(self, keys: List[str], extra_info: Optional[Any] = None) -> int:
        return self.index.prefix_hits(keys)

    # ---- reads (TODO) --------------------------------------------------------------------------------------
    def get(self, key, target_location=None, target_sizes=None):
        raise NotImplementedError("TODO(gettsw): return the cartridge page tensor for key")

    def batch_get(self, keys, target_locations=None, target_sizes=None):
        raise NotImplementedError("TODO(gettsw): legacy batch_get; prefer batch_get_v1 with host_indices")

    def batch_get_v1(self, keys, host_indices, extra_info=None) -> List[bool]:
        raise NotImplementedError("TODO(gettsw): copy cartridge pages into mem_pool_host at host_indices")

    # ---- writes: cartridges are compiled offline by the proxy, never by SGLang -----------------------------
    def set(self, key, value=None, target_location=None, target_sizes=None) -> bool:
        return False

    def batch_set(self, keys, values=None, target_locations=None, target_sizes=None) -> bool:
        return False

    def batch_set_v1(self, keys, host_indices, extra_info=None) -> List[bool]:
        return [False] * len(keys)
