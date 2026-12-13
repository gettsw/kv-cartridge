"""SQLite persistence (L1 staging, L2 manifest, telemetry) and the shared artifact pipeline.

Artifact pipeline (used by admission and compaction):
    build_artifact()  -> compile + write to a temp .safetensors in the artifact dir + hash + optional sign
    verify_artifact() -> file SHA-256, Ed25519 signature and exact geometry checked BEFORE tensors load
    commit_artifact() -> atomic os.replace(temp, final)
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import sqlite3
import time
import uuid
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Iterator, List, Optional, Union

from kv_cartridge.curation.schemas import (
    CartridgeRecord,
    CartridgeState,
    EpisodicTurn,
    ModelGeometry,
    RuleStatus,
    StagingRule,
    TelemetryRollup,
    CurationConfig,
    canonicalize,
    rule_lines,
    sha256_text,
    text_hash,
    validate_scope,
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS staging_rules (
    id TEXT PRIMARY KEY,
    scope TEXT NOT NULL,
    canonical_text TEXT NOT NULL,
    text_hash TEXT NOT NULL,
    recurrence_count INTEGER NOT NULL DEFAULT 1,
    explicit_approval BOOLEAN NOT NULL DEFAULT 0,
    first_seen_ts REAL NOT NULL,
    last_seen_ts REAL NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING'
        CHECK (status IN ('PENDING','PROMOTED','REJECTED','EXPIRED')),
    UNIQUE (scope, text_hash)
);
CREATE TABLE IF NOT EXISTS cartridge_manifest (
    id TEXT PRIMARY KEY,
    scope TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    source_text TEXT NOT NULL,
    source_text_sha256 TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL,
    ed25519_sig TEXT,
    model_id TEXT NOT NULL,
    num_hidden_layers INTEGER NOT NULL,
    num_key_value_heads INTEGER NOT NULL,
    head_dim INTEGER NOT NULL,
    rope_theta REAL NOT NULL,
    seq_len INTEGER NOT NULL,
    mount_priority INTEGER NOT NULL,
    state TEXT NOT NULL DEFAULT 'ACTIVE' CHECK (state IN ('ACTIVE','COLD','ARCHIVED')),
    utility_score REAL NOT NULL DEFAULT 1.0,
    dormant_sessions INTEGER NOT NULL DEFAULT 0,
    created_ts REAL NOT NULL,
    last_fired_ts REAL
);
CREATE INDEX IF NOT EXISTS idx_manifest_scope_state ON cartridge_manifest(scope, state);
CREATE TABLE IF NOT EXISTS attention_telemetry (
    session_id TEXT NOT NULL,
    cartridge_id TEXT NOT NULL,
    timestamp REAL NOT NULL,
    mean_layer_weight REAL NOT NULL,
    peak_head_weight REAL NOT NULL,
    peak_layer_idx INTEGER NOT NULL,
    peak_head_idx INTEGER NOT NULL,
    decoding_steps INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS episodic_turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    scope TEXT NOT NULL,
    session_id TEXT,
    user_text TEXT NOT NULL,
    assistant_text TEXT NOT NULL,
    created_at REAL NOT NULL,
    consolidated_at REAL DEFAULT NULL
);
CREATE INDEX IF NOT EXISTS idx_episodic_unconsolidated ON episodic_turns(scope, consolidated_at);
"""

_RECORD_FIELDS = [f.name for f in fields(CartridgeRecord)]


class ArtifactVerificationError(ValueError):
    """Raised when an artifact fails hash, signature or geometry checks; nothing is loaded."""


def new_id() -> str:
    return str(uuid.uuid4())


class CurationStore:
    """Thin SQLite wrapper. All writes go through `transaction()` (nestable; outermost commits)."""

    def __init__(self, db_path: Union[str, Path]):
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path, isolation_level=None)  # explicit BEGIN/COMMIT only
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys=ON")
        # WAL: the hot-path manifest read never waits on a background turn-log or consolidation write.
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA busy_timeout=5000")
        self.migrate_v1_to_v2()
        self.conn.executescript(SCHEMA)
        self._depth = 0

    def migrate_v1_to_v2(self) -> None:
        """One-time: rebuild pre-0.2 staging_rules (UNIQUE(text_hash)) as UNIQUE(scope, text_hash). Rows kept."""
        row = self.conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='staging_rules'").fetchone()
        if row is None or "UNIQUE (scope, text_hash)" in row[0]:
            return
        try:
            self.conn.executescript("BEGIN IMMEDIATE; ALTER TABLE staging_rules RENAME TO staging_rules_old;"
                                    + SCHEMA.split("CREATE TABLE IF NOT EXISTS cartridge_manifest")[0]
                                    + "INSERT INTO staging_rules SELECT * FROM staging_rules_old;"
                                      " DROP TABLE staging_rules_old; COMMIT;")
        except BaseException:
            if self.conn.in_transaction:
                self.conn.execute("ROLLBACK")  # old table is untouched on any failure
            raise

    def close(self) -> None:
        self.conn.close()

    @contextlib.contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        outer = self._depth == 0
        if outer:
            self.conn.execute("BEGIN IMMEDIATE")
        self._depth += 1
        try:
            yield self.conn
        except BaseException:
            self._depth -= 1
            if outer:
                self.conn.execute("ROLLBACK")
            raise
        self._depth -= 1
        if outer:
            try:
                self.conn.execute("COMMIT")
            except BaseException:  # e.g. "database is locked": never leave the connection mid-transaction
                self.conn.execute("ROLLBACK")
                raise

    # ---- L1 staging ---------------------------------------------------------
    def upsert_staging_rule(self, scope: str, canonical_text: str, explicit_approval: bool = False,
                            now: Optional[float] = None) -> StagingRule:
        """Insert a PENDING rule, or bump recurrence_count/last_seen_ts if (scope, text_hash) exists.

        Each scope learns a rule independently: the same text in two scopes is two rows.
        """
        validate_scope(scope)
        canonical_text = canonicalize(canonical_text)
        h = text_hash(canonical_text)
        now = time.time() if now is None else now
        with self.transaction() as c:
            row = c.execute("SELECT id, scope, status FROM staging_rules WHERE scope=? AND text_hash=?",
                            (scope, h)).fetchone()
            if row is not None and row["status"] in ("PROMOTED", "EXPIRED") and not self._is_live(row["scope"], h):
                # Its cartridge was superseded/evicted: the rule must earn promotion again from scratch.
                c.execute("UPDATE staging_rules SET status='PENDING', recurrence_count=1, last_seen_ts=?,"
                          " explicit_approval=? WHERE id=?", (now, bool(explicit_approval), row["id"]))
                return self.get_staging_rule(row["id"])
            if row is None:
                rid = new_id()
                c.execute(
                    "INSERT INTO staging_rules (id, scope, canonical_text, text_hash, recurrence_count,"
                    " explicit_approval, first_seen_ts, last_seen_ts, status) VALUES (?,?,?,?,1,?,?,?,'PENDING')",
                    (rid, scope, canonical_text, h, bool(explicit_approval), now, now),
                )
            else:
                rid = row["id"]
                c.execute(
                    "UPDATE staging_rules SET recurrence_count = recurrence_count + 1, last_seen_ts=?,"
                    " explicit_approval = (explicit_approval OR ?) WHERE id=?",
                    (now, bool(explicit_approval), rid),
                )
        return self.get_staging_rule(rid)

    def _is_live(self, scope: str, h: str) -> bool:
        """True if an ACTIVE cartridge in `scope` contains a rule line with text_hash `h`."""
        return any(text_hash(line) == h
                   for r in self.list_cartridges(scope=scope, state=CartridgeState.ACTIVE)
                   for line in rule_lines(r.source_text))

    def get_staging_rule(self, rule_id: str) -> Optional[StagingRule]:
        row = self.conn.execute("SELECT * FROM staging_rules WHERE id=?", (rule_id,)).fetchone()
        if row is None:
            return None
        d = dict(row)
        d["explicit_approval"] = bool(d["explicit_approval"])
        d["status"] = RuleStatus(d["status"])
        return StagingRule(**d)

    def list_staging_rules(self, scope: Optional[str] = None) -> List[StagingRule]:
        q, args = "SELECT id FROM staging_rules", ()
        if scope is not None:
            q, args = q + " WHERE scope=?", (scope,)
        return [self.get_staging_rule(r["id"]) for r in self.conn.execute(q + " ORDER BY first_seen_ts", args)]

    def set_rule_status(self, rule_id: str, status: RuleStatus) -> None:
        with self.transaction() as c:
            c.execute("UPDATE staging_rules SET status=? WHERE id=?", (RuleStatus(status).value, rule_id))

    def approve_rule(self, rule_id: str) -> None:
        """Operator approval: lets a PENDING rule pass admission's persistence gate without recurrence."""
        with self.transaction() as c:
            c.execute("UPDATE staging_rules SET explicit_approval=1 WHERE id=?", (rule_id,))

    # ---- L3 episodic turns --------------------------------------------------
    def log_turn(self, scope: str, user_text: str, assistant_text: str, session_id: Optional[str] = None,
                 now: Optional[float] = None) -> int:
        validate_scope(scope)
        with self.transaction() as c:
            return c.execute(
                "INSERT INTO episodic_turns (scope, session_id, user_text, assistant_text, created_at)"
                " VALUES (?,?,?,?,?)", (scope, session_id, user_text, assistant_text,
                                        time.time() if now is None else now)).lastrowid

    def get_unconsolidated_turns(self, scope: str, limit: int = 100) -> List[EpisodicTurn]:
        rows = self.conn.execute("SELECT * FROM episodic_turns WHERE scope=? AND consolidated_at IS NULL"
                                 " ORDER BY id LIMIT ?", (scope, limit))
        return [EpisodicTurn(**dict(r)) for r in rows]

    def mark_turns_consolidated(self, turn_ids: List[int], timestamp: float) -> None:
        with self.transaction() as c:
            c.executemany("UPDATE episodic_turns SET consolidated_at=? WHERE id=?",
                          [(timestamp, i) for i in turn_ids])

    def list_scopes_with_pending_turns(self, min_turns: int, idle_before_ts: float) -> List[str]:
        """Scopes with >= min_turns unconsolidated turns whose newest turn is older than idle_before_ts."""
        rows = self.conn.execute(
            "SELECT scope FROM episodic_turns WHERE consolidated_at IS NULL GROUP BY scope"
            " HAVING count(*) >= ? AND max(created_at) < ? ORDER BY scope", (min_turns, idle_before_ts))
        return [r["scope"] for r in rows]

    # ---- L2 manifest --------------------------------------------------------
    def insert_cartridge(self, rec: CartridgeRecord) -> None:
        validate_scope(rec.scope)
        vals = [getattr(rec, f) for f in _RECORD_FIELDS]
        vals[_RECORD_FIELDS.index("state")] = CartridgeState(rec.state).value
        with self.transaction() as c:
            c.execute(
                f"INSERT INTO cartridge_manifest ({','.join(_RECORD_FIELDS)}) VALUES ({','.join('?' * len(vals))})",
                vals,
            )

    def update_cartridge(self, cartridge_id: str, **changes) -> None:
        bad = set(changes) - set(_RECORD_FIELDS) - {"id"}
        if bad or "id" in changes:
            raise ValueError(f"Cannot update fields {sorted(bad | ({'id'} & set(changes)))}")
        if "state" in changes:
            changes["state"] = CartridgeState(changes["state"]).value
        with self.transaction() as c:
            c.execute(
                f"UPDATE cartridge_manifest SET {', '.join(f'{k}=?' for k in changes)} WHERE id=?",
                [*changes.values(), cartridge_id],
            )

    def _record(self, row: sqlite3.Row) -> CartridgeRecord:
        d = dict(row)
        d["state"] = CartridgeState(d["state"])
        return CartridgeRecord(**d)

    def get_cartridge(self, cartridge_id: str) -> Optional[CartridgeRecord]:
        row = self.conn.execute("SELECT * FROM cartridge_manifest WHERE id=?", (cartridge_id,)).fetchone()
        return None if row is None else self._record(row)

    def list_cartridges(self, scope: Optional[str] = None,
                        state: Optional[CartridgeState] = None) -> List[CartridgeRecord]:
        """Ordered ascending by mount_priority (= splice order)."""
        conds, args = [], []
        if scope is not None:
            conds.append("scope=?"), args.append(scope)
        if state is not None:
            conds.append("state=?"), args.append(CartridgeState(state).value)
        where = f" WHERE {' AND '.join(conds)}" if conds else ""
        rows = self.conn.execute(
            f"SELECT * FROM cartridge_manifest{where} ORDER BY mount_priority, created_ts", args)
        return [self._record(r) for r in rows]

    def max_priority(self, scope: str) -> int:
        """Highest mount_priority ever assigned in scope (any state), 0 if none."""
        row = self.conn.execute(
            "SELECT MAX(mount_priority) AS m FROM cartridge_manifest WHERE scope=?", (scope,)).fetchone()
        return row["m"] or 0

    def mount_manifest(self, active_scope: Optional[str] = None) -> List[CartridgeRecord]:
        """Scope isolation: ACTIVE cartridges of `global` + the active scope only.

        Order: global first, then the active scope; within each by mount_priority (higher = later).
        """
        scopes = ["global"] + ([validate_scope(active_scope)] if active_scope and active_scope != "global" else [])
        out = [r for s in scopes for r in self.list_cartridges(scope=s, state=CartridgeState.ACTIVE)]
        return out

    # ---- telemetry ----------------------------------------------------------
    def insert_telemetry(self, rollups: List[TelemetryRollup]) -> None:
        with self.transaction() as c:
            c.executemany(
                "INSERT INTO attention_telemetry VALUES (?,?,?,?,?,?,?,?)",
                [(r.session_id, r.cartridge_id, r.timestamp, r.mean_layer_weight, r.peak_head_weight,
                  r.peak_layer_idx, r.peak_head_idx, r.decoding_steps) for r in rollups],
            )

    def list_telemetry(self, cartridge_id: Optional[str] = None) -> List[TelemetryRollup]:
        q, args = "SELECT * FROM attention_telemetry", ()
        if cartridge_id is not None:
            q, args = q + " WHERE cartridge_id=?", (cartridge_id,)
        return [TelemetryRollup(**dict(r)) for r in self.conn.execute(q + " ORDER BY timestamp", args)]


# ---- artifact pipeline ------------------------------------------------------

def file_sha256(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_geometry(model) -> ModelGeometry:
    """Exact geometry of a loaded HF model (or any object with a compatible `.config`)."""
    cfg = model.config
    rope_theta = getattr(cfg, "rope_theta", None)
    if rope_theta is None:  # transformers >= 5 keeps it in rope_parameters
        rope_theta = (getattr(cfg, "rope_parameters", None) or {}).get("rope_theta")
    if rope_theta is None:
        raise ValueError("Model config has no rope_theta; cannot pin cartridge geometry")
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    return ModelGeometry(
        model_id=getattr(cfg, "_name_or_path", "unknown"),
        num_hidden_layers=int(cfg.num_hidden_layers),
        num_key_value_heads=int(cfg.num_key_value_heads),
        head_dim=int(head_dim),
        rope_theta=float(rope_theta),
    )


def sign_payload(payload_sha256: str, signing_key) -> str:
    """Ed25519 signature (hex) over the ASCII hex file digest. `signing_key`: Ed25519PrivateKey."""
    return signing_key.sign(payload_sha256.encode("ascii")).hex()


def verify_signature(payload_sha256: str, sig_hex: str, public_key) -> bool:
    from cryptography.exceptions import InvalidSignature

    try:
        public_key.verify(bytes.fromhex(sig_hex), payload_sha256.encode("ascii"))
        return True
    except (InvalidSignature, ValueError):
        return False


@dataclass
class BuiltArtifact:
    cartridge_id: str
    tmp_path: Path
    final_path: Path
    payload_sha256: str
    ed25519_sig: Optional[str]
    geometry: ModelGeometry
    seq_len: int


def build_artifact(compiler, source_text: str, artifact_dir: Union[str, Path], signing_key=None,
                   cartridge_id: Optional[str] = None) -> BuiltArtifact:
    """Compile `source_text` with `compiler` (a CartridgeCompiler) to a temp file next to its final path.

    The temp file lives in the same directory so `commit_artifact` is an atomic same-volume os.replace.
    On any failure the temp file is removed and the exception propagates.
    """
    artifact_dir = Path(artifact_dir).resolve()  # manifest paths must not depend on the caller's cwd
    artifact_dir.mkdir(parents=True, exist_ok=True)
    cid = cartridge_id or new_id()
    tmp = artifact_dir / f".{cid}.tmp.safetensors"
    final = artifact_dir / f"{cid}.safetensors"
    try:
        geom = model_geometry(compiler.model)
        cart = compiler.compile(name=cid, instruction_text=source_text)
        m = cart.metadata
        if (m.num_layers, m.num_kv_heads, m.head_dim) != (
                geom.num_hidden_layers, geom.num_key_value_heads, geom.head_dim):
            raise ArtifactVerificationError(
                f"Compiled geometry {(m.num_layers, m.num_kv_heads, m.head_dim)} != model {geom}")
        cart.save_safetensors(tmp)
        with open(tmp, "rb+") as f:  # bytes durable before the manifest commit points at them
            os.fsync(f.fileno())
        digest = file_sha256(tmp)
        sig = sign_payload(digest, signing_key) if signing_key is not None else None
        return BuiltArtifact(cid, tmp, final, digest, sig, geom, m.virtual_token_length)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def commit_artifact(built: BuiltArtifact) -> Path:
    os.replace(built.tmp_path, built.final_path)
    return built.final_path


def verify_artifact(path: Union[str, Path], payload_sha256: str, ed25519_sig: Optional[str],
                    expected: ModelGeometry, recorded: ModelGeometry, seq_len: int,
                    public_key=None, require_signature: bool = False, device: str = "cpu"):
    """Verify then load. Order: file hash -> signature -> geometry -> tensor load (engine re-checks
    its tensor SHA and shapes). Raises ArtifactVerificationError before any tensor reaches `device`.

    `recorded` is the geometry stored in the manifest; `expected` is the live model's geometry.
    """
    from kv_cartridge.engine import KVCartridge

    path = Path(path)
    if not path.exists():
        raise ArtifactVerificationError(f"Artifact missing: {path}")
    actual = file_sha256(path)
    if actual != payload_sha256:
        raise ArtifactVerificationError(f"payload_sha256 mismatch for {path}: {actual} != {payload_sha256}")
    if ed25519_sig is None:
        if require_signature:
            raise ArtifactVerificationError(f"Unsigned artifact refused (require_signature=True): {path}")
    else:
        if public_key is None:
            raise ArtifactVerificationError(f"Signed artifact but no public key supplied: {path}")
        if not verify_signature(payload_sha256, ed25519_sig, public_key):
            raise ArtifactVerificationError(f"Ed25519 signature invalid for {path}")
    if recorded != expected:
        raise ArtifactVerificationError(f"Geometry mismatch: artifact {recorded} vs model {expected}")
    try:
        cart = KVCartridge.load_safetensors(path, device="cpu")
    except ValueError as e:
        raise ArtifactVerificationError(str(e)) from e
    m = cart.metadata
    if (m.model_id, m.num_layers, m.num_kv_heads, m.head_dim, m.virtual_token_length) != (
            expected.model_id, expected.num_hidden_layers, expected.num_key_value_heads,
            expected.head_dim, seq_len):
        raise ArtifactVerificationError(f"Artifact header geometry disagrees with manifest for {path}")
    if device != "cpu":
        cart.k_raw = [k.to(device) for k in cart.k_raw]
        cart.v_slice = [v.to(device) for v in cart.v_slice]
    return cart


def verify_record(rec: CartridgeRecord, expected: ModelGeometry, public_key=None,
                  require_signature: bool = False, device: str = "cpu"):
    """verify_artifact for a manifest row, plus the canonical source pairing (row text, its hash, file header).

    shortcut: the file is hashed then reopened to load (TOCTOU vs. an attacker with write access to the
    artifact dir). Upgrade to hash-and-load from one in-memory buffer if that dir is not trusted.
    """
    if sha256_text(rec.source_text) != rec.source_text_sha256:
        raise ArtifactVerificationError(f"source_text_sha256 mismatch for cartridge {rec.id}")
    cart = verify_artifact(rec.artifact_path, rec.payload_sha256, rec.ed25519_sig, expected, rec.geometry,
                           rec.seq_len, public_key=public_key, require_signature=require_signature,
                           device=device)
    if cart.metadata.instruction_text != rec.source_text:
        raise ArtifactVerificationError(f"Artifact header text differs from manifest source for {rec.id}")
    return cart


def load_mount_set(store: "CurationStore", active_scope: Optional[str], expected: ModelGeometry,
                   config: Optional[CurationConfig] = None, public_key=None, device: str = "cpu"):
    """The runtime mount entry point: global + active scope, each verified with config.require_signature.

    Fails closed: any artifact that does not verify raises, so a tampered file never mounts silently.
    Returns [(record, KVCartridge)] in splice order; pass the cartridges to CartridgeRuntime.mount_multiple.
    """
    cfg = config or CurationConfig()
    return [(r, verify_record(r, expected, public_key=public_key, require_signature=cfg.require_signature,
                              device=device))
            for r in store.mount_manifest(active_scope)]
