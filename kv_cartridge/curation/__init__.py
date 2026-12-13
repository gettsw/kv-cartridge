"""Tiered memory curation for KV-Cartridges: L1 staging -> L2 signed cartridges -> telemetry -> compaction."""

from kv_cartridge.curation.schemas import (
    CartridgeRecord,
    CartridgeState,
    CompactionResult,
    CurationConfig,
    ModelGeometry,
    PromotionResult,
    RuleStatus,
    StagingRule,
    TelemetryRollup,
    TriageItem,
    TriageKind,
)
from kv_cartridge.curation.store import ArtifactVerificationError, CurationStore, verify_record
from kv_cartridge.curation.extractor import extract_candidates
from kv_cartridge.curation.admission import AdmissionController, default_validator
from kv_cartridge.curation.telemetry import AttentionTelemetryTracker, apply_eviction_policy, cartridge_slices
from kv_cartridge.curation.compactor import Compactor, default_merge_fn
