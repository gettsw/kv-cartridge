"""Attention telemetry over spliced cartridges and the session-end eviction policy (spec 5.3).

Metrics per cartridge C for one session (alpha = post-softmax attention of the LAST query row, batch 0):
    w[l, h, t]        = sum_{i in C} alpha_l[h, i] at decoding step t (one forward pass = one step)
    mean_layer_weight = mean over hooked layers l, heads h and steps t of w
    peak_head_weight  = max over (l, h) of mean_t w[l, h, t]   (+ its absolute layer / head index)
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch

from kv_cartridge.curation.schemas import CartridgeState, CurationConfig, TelemetryRollup

EAGER_HINT = ("Attention weights are None: SDPA/flash attention does not materialize them. Load the model with "
              "attn_implementation='eager' to use attention telemetry (or construct the tracker with "
              "telemetry_enabled=False).")


def cartridge_slices(cartridges_with_ids: Sequence[Tuple[str, Union[int, object]]],
                     n_prefix: int) -> Dict[str, Tuple[int, int]]:
    """{cartridge_id: (start, end)} in splice_kv order: [prefix | C_1 | C_2 | ...]."""
    out, offset = {}, n_prefix
    for cid, c in cartridges_with_ids:
        n = c if isinstance(c, int) else c.metadata.virtual_token_length
        out[cid] = (offset, offset + n)
        offset += n
    return out


class AttentionTelemetryTracker:
    """Forward hooks on the late layers' `self_attn`; accumulates per-(layer, head) cartridge mass on CPU."""

    def __init__(self, model=None, telemetry_enabled: bool = True, layer_fraction: float = 0.25,
                 layer_indices: Optional[Sequence[int]] = None):
        self.model = model
        self.enabled = telemetry_enabled
        self.layer_fraction = layer_fraction
        self.layer_indices = list(layer_indices) if layer_indices is not None else None
        self.slices: Dict[str, Tuple[int, int]] = {}
        self._handles = []
        self.reset()

    # ---- hooks --------------------------------------------------------------
    def _hooked_layers(self) -> List[int]:
        from kv_cartridge.engine import get_model_layers

        n = len(get_model_layers(self.model))
        if self.layer_indices is not None:
            return self.layer_indices
        k = max(1, math.ceil(n * self.layer_fraction))
        return list(range(n - k, n))

    def attach(self) -> "AttentionTelemetryTracker":
        if not self.enabled or self._handles:
            return self
        if self.model is None:
            raise ValueError("attach() needs a model")
        from kv_cartridge.engine import get_model_layers

        layers = get_model_layers(self.model)
        for idx in self._hooked_layers():
            self._handles.append(layers[idx].self_attn.register_forward_hook(self._make_hook(idx)))
        return self

    def _make_hook(self, layer_idx: int):
        def hook(module, args, output):
            weights = output[1] if isinstance(output, tuple) and len(output) > 1 else None
            if weights is None:
                raise RuntimeError(EAGER_HINT)
            self.record(layer_idx, weights)
        return hook

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def __enter__(self):
        return self.attach()

    def __exit__(self, *exc):
        self.detach()

    # ---- accumulation -------------------------------------------------------
    def register_slices(self, slices: Dict[str, Tuple[int, int]]) -> None:
        self.slices = dict(slices)
        self.reset()

    def reset(self) -> None:
        self._sums: Dict[int, torch.Tensor] = {}  # layer -> [n_cartridges, heads] float32, summed over steps
        self._counts: Dict[int, int] = {}  # layer -> forward passes seen

    def record(self, layer_idx: int, attn_weights: Optional[torch.Tensor]) -> None:
        if not self.enabled or not self.slices:
            return
        if attn_weights is None:
            raise RuntimeError(EAGER_HINT)
        row = attn_weights[0, :, -1, :].detach().float()  # [heads, kv_len], current decoding step
        kv_len = row.shape[-1]
        if kv_len <= min(s for s, _ in self.slices.values()):
            return  # pre-splice pass (e.g. the user-prefix prefill in generate_stream): no cartridge in cache yet
        parts = []
        for cid, (s, e) in self.slices.items():
            if e > kv_len:  # a slice that straddles kv_len means the registered offsets are wrong
                raise ValueError(f"Cartridge {cid} slice [{s},{e}) exceeds kv_len {kv_len}")
            parts.append(row[:, s:e].sum(-1))
        w = torch.stack(parts).cpu()
        self._sums[layer_idx] = self._sums[layer_idx] + w if layer_idx in self._sums else w
        self._counts[layer_idx] = self._counts.get(layer_idx, 0) + 1

    def rollups(self, session_id: str, now: Optional[float] = None) -> List[TelemetryRollup]:
        """One rollup per registered cartridge; [] when no step was recorded (no evidence either way)."""
        if not self._counts:
            return []
        now = time.time() if now is None else now
        layers = sorted(self._sums)
        means = torch.stack([self._sums[l] / self._counts[l] for l in layers])  # [L, C, H] step-averaged
        steps = max(self._counts.values())  # each hooked layer fires once per forward pass
        out = []
        for ci, cid in enumerate(self.slices):
            m = means[:, ci, :]
            flat = int(m.argmax())
            li, hi = divmod(flat, m.shape[1])
            out.append(TelemetryRollup(
                session_id=session_id, cartridge_id=cid, timestamp=now,
                mean_layer_weight=float(m.mean()), peak_head_weight=float(m.max()),
                peak_layer_idx=layers[li], peak_head_idx=hi, decoding_steps=steps))
        return out


def apply_eviction_policy(store, rollups: List[TelemetryRollup], config: Optional[CurationConfig] = None,
                          now: Optional[float] = None) -> dict:
    """Session end: persist rollups, update utility / dormancy, demote long-dormant ACTIVE -> COLD."""
    config = config or CurationConfig()
    now = time.time() if now is None else now
    summary = {"fired": [], "dormant": [], "evicted": []}
    with store.transaction():
        store.insert_telemetry(rollups)
        for r in rollups:
            rec = store.get_cartridge(r.cartridge_id)
            # shortcut: non-ACTIVE rows are left untouched (no score updates), revisit if COLD revival is added.
            if rec is None or rec.state != CartridgeState.ACTIVE:
                continue
            if r.peak_head_weight >= config.fire_threshold:
                store.update_cartridge(rec.id, dormant_sessions=0, last_fired_ts=now, utility_score=(
                    config.ema_alpha * r.peak_head_weight + (1 - config.ema_alpha) * rec.utility_score))
                summary["fired"].append(rec.id)
                continue
            dormant = rec.dormant_sessions + 1
            changes = dict(dormant_sessions=dormant, utility_score=rec.utility_score * config.decay_factor)
            if dormant >= config.evict_after_sessions:
                changes["state"] = CartridgeState.COLD
                summary["evicted"].append(rec.id)
            store.update_cartridge(rec.id, **changes)
            summary["dormant"].append(rec.id)
    return summary
