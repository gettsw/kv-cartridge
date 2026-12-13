"""SHA-256-guarded LRU cache of verified, on-device cartridges (the proxy's hot-path mount)."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from kv_cartridge.curation.schemas import CartridgeRecord, sha256_text
from kv_cartridge.curation.store import ArtifactVerificationError, file_sha256, verify_record

CartridgeIntegrityError = ArtifactVerificationError  # the proxy maps it to HTTP 503


class CartridgeVRAMCache:
    """Key: cartridge id. Value: (payload_sha256, record scope, verified KVCartridge on `device`).

    Every lookup re-hashes the artifact on disk (whole file, never mtime/size) and compares it with the signed
    manifest's payload_sha256:
      mismatch       -> evict and raise CartridgeIntegrityError (fail closed, nothing is generated)
      match + hit    -> reuse the on-device tensors (no signature check, no deserialization, no H2D copy)
      match + miss   -> full verify_record (signature, geometry, tensor SHA, load to device), then insert
    Cached tensors are never mutated: CartridgeRuntime.splice_kv builds a fresh DynamicCache from new tensors
    (deferred RoPE + torch.cat) on every request, so no clone is needed.
    Keyed by id rather than (scope, id) because `global` cartridges mount in every scope; the record's scope is
    stored for invalidate_scope.
    """

    def __init__(self, max_entries: int = 16, device: str = "cpu", public_key=None, require_signature: bool = False):
        self.max_entries, self.device = max_entries, device
        self.public_key, self.require_signature = public_key, require_signature
        self._entries: "OrderedDict[str, Tuple[str, str, Any]]" = OrderedDict()
        self._lock = threading.Lock()
        self.misses = 0

    def __len__(self) -> int:
        return len(self._entries)

    def evict(self, cartridge_id: str) -> None:
        with self._lock:
            self._entries.pop(cartridge_id, None)

    def invalidate_scope(self, scope: str) -> None:
        with self._lock:
            for cid in [c for c, (_, s, _) in self._entries.items() if s == scope]:
                del self._entries[cid]

    def get(self, rec: CartridgeRecord, expected_geometry, timing: Optional[Dict[str, float]] = None):
        t0 = time.perf_counter()
        actual = file_sha256(rec.artifact_path) if Path(rec.artifact_path).exists() else None
        if actual != rec.payload_sha256 or sha256_text(rec.source_text) != rec.source_text_sha256:
            self.evict(rec.id)
            if actual is None:
                raise ArtifactVerificationError(f"Artifact missing: {rec.artifact_path}")
            if actual != rec.payload_sha256:
                raise ArtifactVerificationError(
                    f"payload_sha256 mismatch for {rec.artifact_path}: {actual} != {rec.payload_sha256}")
            raise ArtifactVerificationError(f"source_text_sha256 mismatch for cartridge {rec.id}")
        t1 = time.perf_counter()
        with self._lock:
            hit = self._entries.get(rec.id)
            if hit is not None and hit[0] == rec.payload_sha256:
                self._entries.move_to_end(rec.id)
        if hit is None or hit[0] != rec.payload_sha256:
            cart = verify_record(rec, expected_geometry, public_key=self.public_key,
                                 require_signature=self.require_signature, device=self.device)
            self.misses += 1
            with self._lock:
                self._entries[rec.id] = (rec.payload_sha256, rec.scope, cart)
                self._entries.move_to_end(rec.id)
                while len(self._entries) > self.max_entries:
                    self._entries.popitem(last=False)
        else:
            cart = hit[2]
        if timing is not None:
            timing["verify_ms"] = timing.get("verify_ms", 0.0) + (t1 - t0) * 1000
            timing["load_h2d_ms"] = timing.get("load_h2d_ms", 0.0) + (time.perf_counter() - t1) * 1000
        return cart

    def mount_set(self, records: List[CartridgeRecord], expected_geometry,
                  timing: Optional[Dict[str, float]] = None) -> list:
        return [(r, self.get(r, expected_geometry or r.geometry, timing)) for r in records]

