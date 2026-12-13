"""Data contracts for the curation subsystem (shared by every curation module)."""

from __future__ import annotations

import enum
import hashlib
import re
from dataclasses import dataclass, field
from typing import List, Optional

SCOPE_RE = re.compile(r"^(global|(project|domain):[a-z0-9][a-z0-9_.-]*)$")


def validate_scope(scope: str) -> str:
    """Return scope unchanged if it is `global`, `project:<slug>` or `domain:<slug>`; raise otherwise."""
    if not SCOPE_RE.match(scope):
        raise ValueError(f"Invalid scope {scope!r}; expected global, project:<slug> or domain:<slug>")
    return scope


def canonicalize(text: str) -> str:
    """Collapse whitespace and trailing punctuation. Callers strip filler before calling this."""
    return re.sub(r"\s+", " ", text).strip().rstrip(".!;, ").strip()


def text_hash(canonical_text: str) -> str:
    """Dedup key: SHA-256 of the lowercased canonical text."""
    return hashlib.sha256(canonicalize(canonical_text).lower().encode("utf-8")).hexdigest()


def rule_lines(source_text: str) -> list:
    """Individual rules in a cartridge source (compacted cartridges hold one rule per line)."""
    return [c for c in (canonicalize(line) for line in source_text.splitlines()) if c]


def sha256_text(text: str) -> str:
    """Exact SHA-256 of UTF-8 text (no normalization); used for source_text_sha256."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


_NEG = r"never|do not|don't|dont|must not|mustn't|should not|shouldn't|avoid|stop"
_POS = r"always|must|should|make sure to|be sure to|please|from now on,?"
_POLARITY_RE = re.compile(rf"^(?:(?P<neg>{_NEG})|(?P<pos>{_POS}))\s+", re.I)


def rule_core(text: str):
    """(core, negative) for a canonical rule: leading modal/negation stripped, core lowercased.

    shortcut: lexical polarity only ("always X" vs "never X"); paraphrased contradictions are missed.
    Upgrade to an LLM/NLI judge if real sessions show conflicts slipping through.
    """
    t = canonicalize(text).lower()
    negative = False
    while (m := _POLARITY_RE.match(t)):  # "from now on, never X" -> strip both prefixes
        negative = negative or m.group("neg") is not None
        t = t[m.end():]
    return t, negative


def contradicts(a: str, b: str) -> bool:
    """True when two rules share a core but have opposite polarity (e.g. "always X" / "never X")."""
    (ca, na), (cb, nb) = rule_core(a), rule_core(b)
    return ca == cb and na != nb


class RuleStatus(str, enum.Enum):
    PENDING = "PENDING"
    PROMOTED = "PROMOTED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


class CartridgeState(str, enum.Enum):
    ACTIVE = "ACTIVE"
    COLD = "COLD"
    ARCHIVED = "ARCHIVED"


class TriageKind(str, enum.Enum):
    PROCEDURAL_INVARIANT = "PROCEDURAL_INVARIANT"
    EPISODIC_FACT = "EPISODIC_FACT"


@dataclass
class CurationConfig:
    min_recurrence: int = 3
    fire_threshold: float = 0.05
    ema_alpha: float = 0.3
    decay_factor: float = 0.95
    evict_after_sessions: int = 20
    max_active_per_scope: int = 5
    max_scope_tokens: int = 512
    telemetry_layer_fraction: float = 0.25  # top fraction of layers hooked by telemetry
    require_signature: bool = False  # True in production: unsigned artifacts are refused at mount


@dataclass(frozen=True)
class ModelGeometry:
    model_id: str
    num_hidden_layers: int
    num_key_value_heads: int
    head_dim: int
    rope_theta: float


@dataclass
class StagingRule:
    id: str
    scope: str
    canonical_text: str
    text_hash: str
    recurrence_count: int = 1
    explicit_approval: bool = False
    first_seen_ts: float = 0.0
    last_seen_ts: float = 0.0
    status: RuleStatus = RuleStatus.PENDING


@dataclass
class CartridgeRecord:
    id: str
    scope: str
    artifact_path: str
    source_text: str
    source_text_sha256: str
    payload_sha256: str
    ed25519_sig: Optional[str]
    model_id: str
    num_hidden_layers: int
    num_key_value_heads: int
    head_dim: int
    rope_theta: float
    seq_len: int
    mount_priority: int
    state: CartridgeState = CartridgeState.ACTIVE
    utility_score: float = 1.0
    dormant_sessions: int = 0
    created_ts: float = 0.0
    last_fired_ts: Optional[float] = None

    @property
    def geometry(self) -> ModelGeometry:
        return ModelGeometry(self.model_id, self.num_hidden_layers, self.num_key_value_heads,
                             self.head_dim, self.rope_theta)


@dataclass
class TelemetryRollup:
    session_id: str
    cartridge_id: str
    timestamp: float
    mean_layer_weight: float
    peak_head_weight: float
    peak_layer_idx: int
    peak_head_idx: int
    decoding_steps: int


@dataclass
class TriageItem:
    kind: TriageKind
    text: str  # canonical text for PROCEDURAL_INVARIANT, raw sentence for EPISODIC_FACT
    scope: str
    rule_id: Optional[str] = None  # set when staged into L1
    recurrence_count: Optional[int] = None


@dataclass
class PromotionResult:
    rule_id: str
    promoted: bool
    reason: str
    cartridge_id: Optional[str] = None
    conflicts: List[str] = field(default_factory=list)  # ACTIVE cartridge ids flagged as contradicting


@dataclass
class CompactionResult:
    scope: str
    compacted: bool
    reason: str
    new_cartridge_id: Optional[str] = None
    archived_ids: List[str] = field(default_factory=list)
    seq_len_before: int = 0
    seq_len_after: int = 0


@dataclass
class EpisodicTurn:
    """L3: one logged chat turn, raw material for the consolidation worker."""
    id: int
    scope: str
    session_id: Optional[str]
    user_text: str
    assistant_text: str
    created_at: float
    consolidated_at: Optional[float] = None
