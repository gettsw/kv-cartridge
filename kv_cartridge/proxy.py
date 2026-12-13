"""OpenAI-compatible operator proxy: POST /v1/chat/completions with learned operator rules applied.

Mode is chosen per request by `model`:
  cartridge:<name>  -> the local HF model; ACTIVE cartridges (global + scope) are verified and KV-spliced.
  anything else     -> forwarded verbatim to an OpenAI-compatible upstream (e.g. Ollama) with the same rules
                       injected as a system text block (the Exp 7-8c baseline cartridges must beat).
Scope comes from the `X-KV-Scope` header (default --scope).

Learning is off the hot path: each finished turn is logged to L3 (episodic_turns). A consolidation period
(POST /v1/operator/consolidate, or the idle scheduler) distills turns into L1 staged rules; with
--promotion-mode auto it also promotes and compacts each scope into one signed cartridge. Otherwise the operator
approves staged rules via /v1/operator/staging/{id}/approve.

Run:  python -m kv_cartridge.proxy --data-dir ./kvop --local-model Qwen/Qwen2.5-1.5B-Instruct \
          --upstream http://localhost:11434/v1 --consolidation-mode idle
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import httpx
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool

from kv_cartridge.curation import CartridgeState, CurationConfig, CurationStore, RuleStatus
from kv_cartridge.curation.consolidator import Consolidator
from kv_cartridge.curation.schemas import rule_lines, validate_scope
from kv_cartridge.curation.store import ArtifactVerificationError, model_geometry
from kv_cartridge.vram_cache import CartridgeVRAMCache

log = logging.getLogger("kv_cartridge.proxy")
CARTRIDGE_PREFIX = "cartridge:"
IDLE_POLL_SEC = 15.0


def load_or_create_signing_key(path: Path):
    """Ed25519 key vault: raw 32-byte private key file, created on first run.

    shortcut: unencrypted key file guarded only by filesystem permissions; move to an OS keyring/HSM
    before the proxy runs anywhere multi-user.
    """
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    if path.exists():
        return Ed25519PrivateKey.from_private_bytes(path.read_bytes())
    key = Ed25519PrivateKey.generate()
    path.parent.mkdir(parents=True, exist_ok=True)
    from cryptography.hazmat.primitives import serialization as s

    path.write_bytes(key.private_bytes(s.Encoding.Raw, s.PrivateFormat.Raw, s.NoEncryption()))
    path.chmod(0o600)
    return key


def _text(content: Any) -> str:
    """OpenAI content may be a string or a list of parts; keep the text parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


def inject_rules(messages: List[Dict[str, Any]], rules: List[str]) -> List[Dict[str, Any]]:
    """Text mode: put the rules in a system block (merged into an existing leading system message)."""
    if not rules:
        return messages
    block = "Operator rules (always follow):\n" + "\n".join(f"- {r}" for r in rules)
    if messages and messages[0].get("role") == "system":
        first = dict(messages[0], content=f"{_text(messages[0].get('content'))}\n\n{block}".strip())
        return [first, *messages[1:]]
    return [{"role": "system", "content": block}, *messages]


def _sse_text(raw: bytes) -> str:
    """Concatenate delta.content from an OpenAI SSE body (for logging a streamed upstream reply)."""
    out = []
    for line in raw.decode("utf-8", "replace").splitlines():
        if line.startswith("data: ") and line.strip() != "data: [DONE]":
            try:
                out.append(json.loads(line[6:])["choices"][0]["delta"].get("content") or "")
            except (ValueError, KeyError, IndexError):
                pass
    return "".join(out)


class Operator:
    def __init__(self, data_dir: Path, default_scope: str = "global", config: Optional[CurationConfig] = None,
                 runtime=None, compiler=None, upstream: Optional[httpx.AsyncClient] = None,
                 local_name: str = "local", signing_key=None, vram_cache_size: int = 16,
                 distiller_mode: str = "llm", promotion_mode: str = "manual", debug_timing: bool = False,
                 layout: str = "prefix"):
        self.data_dir = Path(data_dir).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "curation.db"
        self.artifact_dir = self.data_dir / "artifacts"
        self.config = config or CurationConfig()
        self.default_scope = validate_scope(default_scope)
        self._local = threading.local()
        self.store  # create (and migrate) the schema up front
        self.signing_key = signing_key or load_or_create_signing_key(self.data_dir / "operator_ed25519.key")
        self.public_key = self.signing_key.public_key()
        self.runtime, self.compiler, self.upstream, self.local_name = runtime, compiler, upstream, local_name
        # One generation/compile at a time on the single local model. A threading lock, not asyncio: generation and
        # consolidation both run in threadpool workers.
        self.model_lock = threading.Lock()
        self.vram_cache = CartridgeVRAMCache(vram_cache_size, runtime.device if runtime is not None else "cpu",
                                             self.public_key, self.config.require_signature)
        self.consolidator = Consolidator(self, distiller_mode, promotion_mode)
        self.debug_timing = debug_timing
        self.layout = self.validate_layout(layout)
        self.last_activity_ts: Dict[str, float] = {}

    @staticmethod
    def validate_layout(layout: str) -> str:
        if layout not in ("suffix", "prefix", "prefix0"):
            raise ValueError(f"X-KV-Layout must be 'suffix', 'prefix' or 'prefix0', got {layout!r}")
        return layout

    @property
    def store(self) -> CurationStore:
        """One SQLite connection per thread (event loop, threadpool workers, background tasks)."""
        s = getattr(self._local, "store", None)
        if s is None:
            s = self._local.store = CurationStore(self.db_path)
        return s

    def scope_of(self, request: Request) -> str:
        try:
            return validate_scope(request.headers.get("x-kv-scope", self.default_scope))
        except ValueError as e:
            raise HTTPException(400, str(e))

    def mounted(self, scope: str, timing: Optional[Dict[str, float]] = None):
        """Verified [(record, cartridge)] for global + scope via the SHA-256-guarded VRAM cache. Fails closed: any
        bad or missing artifact -> 503, before anything is generated."""
        timing = {} if timing is None else timing
        t0 = time.perf_counter()
        records = self.store.mount_manifest(scope)
        timing["db_lookup_ms"] = (time.perf_counter() - t0) * 1000
        try:
            geom = model_geometry(self.runtime.model) if self.runtime is not None else None
            return self.vram_cache.mount_set(records, geom, timing)
        except ArtifactVerificationError as e:
            log.error("refusing to serve scope %s: %s", scope, e)
            raise HTTPException(503, f"cartridge verification failed for scope {scope}: {e}")

    def log_turn(self, scope: str, messages: List[Dict[str, Any]], assistant_text: str) -> None:
        """Background, after the reply: one L3 insert. No extraction or promotion on the hot path."""
        user = next((_text(m.get("content")) for m in reversed(messages) if m.get("role") == "user"), "")
        self.last_activity_ts[scope] = time.time()
        if not user:
            return
        try:
            self.store.log_turn(scope, user, assistant_text)
        except Exception:
            log.exception("logging turn failed")  # never breaks the user's request

    def consolidate(self, scope: Optional[str] = None, min_turns: int = 1) -> Dict[str, Any]:
        scopes = [validate_scope(scope)] if scope else self.consolidator.pending_scopes(min_turns, 0.0)
        results = [self.consolidator.consolidate_scope(s) for s in scopes]
        done = [r for r in results if "skipped" not in r]
        return {"scopes_processed": [r["scope"] for r in done],
                "rules_staged": sum(r.get("rules_staged", 0) for r in done),
                "rules_promoted": sum(r.get("rules_promoted", 0) for r in done),
                "compacted": any(r.get("compacted") for r in done), "results": results}


def _chunk(cid: str, model: str, delta: Dict[str, Any], finish: Optional[str] = None) -> str:
    body = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    return f"data: {json.dumps(body)}\n\n"


def _timing_header(timing: Dict[str, float]) -> str:
    return ",".join(f"{k}={v:.2f}" for k, v in timing.items())


def create_app(op: Operator, consolidation_mode: str = "manual", idle_timeout_sec: float = 300.0,
               min_consolidation_turns: int = 3) -> FastAPI:
    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        task = asyncio.create_task(_idle_loop()) if consolidation_mode == "idle" else None
        yield
        if task is not None:
            task.cancel()

    async def _idle_loop():
        while True:
            await asyncio.sleep(IDLE_POLL_SEC)
            try:
                for scope in op.consolidator.pending_scopes(min_consolidation_turns, idle_timeout_sec):
                    log.info("idle consolidation %s: %s", scope,
                             await run_in_threadpool(op.consolidator.consolidate_scope, scope))
            except Exception:
                log.exception("idle consolidation failed")

    app = FastAPI(title="kv-cartridge operator proxy", lifespan=lifespan)
    app.state.operator = op

    @app.get("/v1/models")
    async def models():
        data = [{"id": f"{CARTRIDGE_PREFIX}{op.local_name}", "object": "model", "owned_by": "kv-cartridge"}] \
            if op.runtime is not None else []
        if op.upstream is not None:
            try:
                r = await op.upstream.get("/models")
                data += r.json().get("data", [])
            except Exception:
                log.warning("upstream /models unavailable")
        return {"object": "list", "data": data}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        scope = op.scope_of(request)
        messages = body.get("messages") or []
        model = str(body.get("model", ""))
        timing: Dict[str, float] = {}
        mounted = op.mounted(scope, timing)
        reply: List[str] = []
        logger = BackgroundTask(lambda: op.log_turn(scope, messages, "".join(reply)))
        headers = {"x-kv-mounted": ",".join(r.id for r, _ in mounted)}

        if model.startswith(CARTRIDGE_PREFIX):
            if op.runtime is None:
                raise HTTPException(400, "cartridge mode needs the proxy started with --local-model")
            # shortcut: greedy decoding only (engine ignores temperature/top_p); no tool calls in this mode.
            chat_msgs = [{"role": m["role"], "content": _text(m.get("content"))} for m in messages]
            max_new = int(body.get("max_tokens") or body.get("max_completion_tokens") or 512)
            carts = [c for _, c in mounted]
            try:
                layout = op.validate_layout(request.headers.get("x-kv-layout", op.layout))
            except ValueError as e:
                raise HTTPException(400, str(e))
            headers["x-kv-layout"] = layout

            def generate() -> Iterator[str]:
                with op.model_lock:
                    t0 = time.perf_counter()
                    op.runtime.dismount()
                    if carts:
                        op.runtime.mount_multiple(carts)
                    try:
                        for i, delta in enumerate(op.runtime.generate_stream(chat_msgs, max_new_tokens=max_new,
                                                                             layout=layout)):
                            if i == 0:
                                timing["forward_ms"] = (time.perf_counter() - t0) * 1000
                                log.debug("timing %s %s", scope, _timing_header(timing))
                            reply.append(delta)
                            yield delta
                    finally:
                        op.runtime.dismount()

            cid = f"chatcmpl-{uuid.uuid4().hex}"
            headers["x-kv-mode"] = "cartridge"
            if body.get("stream"):
                if op.debug_timing:  # forward_ms is not known before streaming starts; it is logged at DEBUG
                    headers["x-kv-timing"] = _timing_header(timing)

                async def sse():
                    yield _chunk(cid, model, {"role": "assistant"})
                    async for delta in iterate_in_threadpool(generate()):
                        yield _chunk(cid, model, {"content": delta})
                    yield _chunk(cid, model, {}, "stop")
                    yield "data: [DONE]\n\n"
                return StreamingResponse(sse(), media_type="text/event-stream", headers=headers, background=logger)
            text = "".join([d async for d in iterate_in_threadpool(generate())])
            if op.debug_timing:
                headers["x-kv-timing"] = _timing_header(timing)
            return JSONResponse({
                "id": cid, "object": "chat.completion", "created": int(time.time()), "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            }, headers=headers, background=logger)

        if op.upstream is None:
            raise HTTPException(400, f"no upstream configured for model {model!r}")
        rules = [line for r, _ in mounted for line in rule_lines(r.source_text)]
        payload = dict(body, messages=inject_rules(messages, rules))
        fwd = {k: v for k, v in request.headers.items() if k.lower() == "authorization"}
        headers["x-kv-mode"] = "text"
        if body.get("stream"):
            req = op.upstream.build_request("POST", "/chat/completions", json=payload, headers=fwd)
            resp = await op.upstream.send(req, stream=True)

            async def passthrough():
                raw = bytearray()
                try:
                    async for chunk in resp.aiter_bytes():  # decoded: we don't forward content-encoding
                        raw += chunk
                        yield chunk
                finally:
                    await resp.aclose()
                    reply.append(_sse_text(bytes(raw)))
            return StreamingResponse(passthrough(), status_code=resp.status_code, headers=headers,
                                     media_type=resp.headers.get("content-type", "text/event-stream"),
                                     background=logger)
        resp = await op.upstream.post("/chat/completions", json=payload, headers=fwd)
        data = resp.json()
        try:
            reply.append(_text(data["choices"][0]["message"].get("content")))
        except (KeyError, IndexError, TypeError):
            pass
        return JSONResponse(data, status_code=resp.status_code, headers=headers, background=logger)

    # ---- operator control -----------------------------------------------------
    @app.post("/v1/operator/consolidate")
    async def consolidate(body: Optional[Dict[str, Any]] = Body(default=None)):
        if consolidation_mode == "off":
            raise HTTPException(409, "consolidation is off (--consolidation-mode off)")
        scope = (body or {}).get("scope")
        try:
            return await run_in_threadpool(op.consolidate, scope)
        except ValueError as e:
            raise HTTPException(400, str(e))

    @app.get("/v1/operator/staging")
    async def staging(scope: Optional[str] = None):
        rules = op.store.list_staging_rules(validate_scope(scope) if scope else None)
        return {"rules": [{"id": r.id, "scope": r.scope, "text": r.canonical_text, "status": r.status.value,
                           "recurrence_count": r.recurrence_count, "explicit_approval": r.explicit_approval}
                          for r in rules if r.status is RuleStatus.PENDING]}

    @app.post("/v1/operator/staging/{rule_id}/approve")
    async def approve(rule_id: str):
        try:
            return await run_in_threadpool(op.consolidator.approve, rule_id)
        except KeyError:
            raise HTTPException(404, f"no staged rule {rule_id}")

    @app.post("/v1/operator/staging/{rule_id}/reject")
    async def reject(rule_id: str):
        if op.store.get_staging_rule(rule_id) is None:
            raise HTTPException(404, f"no staged rule {rule_id}")
        op.store.set_rule_status(rule_id, RuleStatus.REJECTED)  # upserts of the same (scope, text) stay REJECTED
        return {"id": rule_id, "status": "REJECTED"}

    @app.get("/v1/operator/cartridges")
    async def cartridges(scope: Optional[str] = None):
        sc = validate_scope(scope) if scope else None
        recs = [r for st in (CartridgeState.ACTIVE, CartridgeState.ARCHIVED)
                for r in op.store.list_cartridges(scope=sc, state=st)]
        return {"cartridges": [{"cartridge_id": r.id, "scope": r.scope, "state": r.state.value,
                                "payload_sha256": r.payload_sha256, "kv_tokens": r.seq_len,
                                "signed": r.ed25519_sig is not None, "rules": rule_lines(r.source_text)}
                               for r in recs]}

    return app


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="./kvop", help="holds curation.db, artifacts/, operator_ed25519.key")
    ap.add_argument("--scope", default="global", help="default scope when no X-KV-Scope header is sent")
    ap.add_argument("--local-model", help="HF model id/path for cartridge mode (also enables promotion)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--upstream", help="OpenAI-compatible base URL for text mode, e.g. http://localhost:11434/v1")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--vram-cache-size", type=int, default=16, help="max verified cartridges kept on device")
    ap.add_argument("--consolidation-mode", choices=("off", "manual", "idle"), default="manual",
                    help="idle: consolidate quiet scopes in the background; manual: only via the endpoint")
    ap.add_argument("--idle-timeout-sec", type=float, default=300.0)
    ap.add_argument("--min-consolidation-turns", type=int, default=3)
    ap.add_argument("--promotion-mode", choices=("manual", "auto"), default="manual",
                    help="manual: stage for operator approval; auto: promote + compact during consolidation")
    ap.add_argument("--distiller-mode", choices=("llm", "keyword"), default="llm")
    ap.add_argument("--debug-timing", action="store_true", help="add an X-KV-Timing header (ms per segment)")
    ap.add_argument("--layout", choices=("prefix", "suffix", "prefix0"), default="prefix",
                    help="where cartridges sit: prefix (default; system-message slot, 1 pass), suffix (v0.2, after "
                         "the last turn, 2 passes) or prefix0 (position 0, ablation); per request: X-KV-Layout header")
    ap.add_argument("--disable-mmap", action="store_true",
                    help="read weight shards into RAM instead of mmap (uses host RAM ~= model size)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.debug_timing else logging.INFO)

    runtime = compiler = None
    if args.local_model:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from kv_cartridge.engine import CartridgeCompiler, CartridgeRuntime

        tok = AutoTokenizer.from_pretrained(args.local_model)
        # device_map loads weights straight onto the device (a 32B model would otherwise need ~65 GB of host RAM).
        model = AutoModelForCausalLM.from_pretrained(args.local_model, dtype=torch.bfloat16,
                                                     device_map=args.device, disable_mmap=args.disable_mmap).eval()
        runtime = CartridgeRuntime(model, tok, device=args.device)
        compiler = CartridgeCompiler(model, tok, device=args.device)
    upstream = httpx.AsyncClient(base_url=args.upstream, timeout=600) if args.upstream else None
    op = Operator(Path(args.data_dir), args.scope, runtime=runtime, compiler=compiler, upstream=upstream,
                  local_name=(args.local_model or "local").split("/")[-1], vram_cache_size=args.vram_cache_size,
                  distiller_mode=args.distiller_mode, promotion_mode=args.promotion_mode,
                  debug_timing=args.debug_timing, layout=args.layout)

    import uvicorn

    app = create_app(op, args.consolidation_mode, args.idle_timeout_sec, args.min_consolidation_turns)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
