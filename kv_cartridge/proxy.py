"""OpenAI-compatible operator proxy: POST /v1/chat/completions with learned operator rules applied.

Mode is chosen per request by `model`:
  cartridge:<name>  -> the local HF model; ACTIVE cartridges (global + scope) are verified and KV-spliced.
  anything else     -> forwarded verbatim to an OpenAI-compatible upstream (e.g. Ollama) with the same rules
                       injected as a system text block (the Exp 7-8c baseline cartridges must beat).
Scope comes from the `X-KV-Scope` header (default --scope). After each turn, the last user message is
triaged in the background (extract -> admit). Promotion needs the local compiler; without a local model,
rules wait in L1 staging for the operator.

Run:  python -m kv_cartridge.proxy --data-dir ./kvop --local-model Qwen/Qwen2.5-1.5B-Instruct \
          --upstream http://localhost:11434/v1
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask
from starlette.concurrency import iterate_in_threadpool

from kv_cartridge.curation import (
    AdmissionController, CurationConfig, CurationStore, TriageKind, extract_candidates, verify_record,
)
from kv_cartridge.curation.schemas import rule_lines, validate_scope
from kv_cartridge.curation.store import ArtifactVerificationError, load_mount_set, model_geometry

log = logging.getLogger("kv_cartridge.proxy")
CARTRIDGE_PREFIX = "cartridge:"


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


class Operator:
    def __init__(self, data_dir: Path, default_scope: str = "global", config: Optional[CurationConfig] = None,
                 runtime=None, compiler=None, upstream: Optional[httpx.AsyncClient] = None,
                 local_name: str = "local", signing_key=None):
        self.data_dir = Path(data_dir).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "curation.db"
        self.artifact_dir = self.data_dir / "artifacts"
        self.config = config or CurationConfig()
        self.default_scope = validate_scope(default_scope)
        self._local = threading.local()
        self.store  # create the schema up front
        self.signing_key = signing_key or load_or_create_signing_key(self.data_dir / "operator_ed25519.key")
        self.public_key = self.signing_key.public_key()
        self.runtime, self.compiler, self.upstream, self.local_name = runtime, compiler, upstream, local_name
        self.model_lock = threading.Lock()  # one generation/compile at a time on the single local model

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

    def mounted(self, scope: str):
        """Verified [(record, cartridge)] for global + scope. Fails closed (any bad artifact -> 500).

        shortcut: re-verifies (hash, signature, tensor load) on every request; cache by payload_sha256
        when request rates make this show up in latency.
        """
        try:
            if self.runtime is not None:
                return load_mount_set(self.store, scope, model_geometry(self.runtime.model), self.config,
                                      public_key=self.public_key, device=self.runtime.device)
            return [(r, verify_record(r, r.geometry, public_key=self.public_key,
                                      require_signature=self.config.require_signature))
                    for r in self.store.mount_manifest(scope)]
        except ArtifactVerificationError as e:
            log.error("refusing to serve scope %s: %s", scope, e)
            raise HTTPException(503, f"cartridge verification failed for scope {scope}: {e}")

    def learn(self, messages: List[Dict[str, Any]], scope: str) -> None:
        """Background: triage the last user turn into L1; promote what passes the gates (needs the compiler)."""
        user = next((_text(m.get("content")) for m in reversed(messages) if m.get("role") == "user"), "")
        if not user:
            return
        store = self.store  # this worker thread's own connection
        try:
            items = extract_candidates(user, scope, store=store)
            if self.compiler is None:
                return
            admission = AdmissionController(store, self.artifact_dir, self.config, public_key=self.public_key)
            for it in items:
                if it.kind is TriageKind.PROCEDURAL_INVARIANT and it.rule_id:
                    with self.model_lock:
                        res = admission.evaluate_and_promote(it.rule_id, self.compiler, signing_key=self.signing_key)
                    log.info("admission %s: %s", it.text, res.reason)
        except Exception:
            log.exception("background learning failed")  # never breaks the user's request


def _chunk(cid: str, model: str, delta: Dict[str, Any], finish: Optional[str] = None) -> str:
    body = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    return f"data: {json.dumps(body)}\n\n"


def create_app(op: Operator) -> FastAPI:
    app = FastAPI(title="kv-cartridge operator proxy")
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
        mounted = op.mounted(scope)
        learn = BackgroundTask(op.learn, messages, scope)

        if model.startswith(CARTRIDGE_PREFIX):
            if op.runtime is None:
                raise HTTPException(400, "cartridge mode needs the proxy started with --local-model")
            # shortcut: greedy decoding only (engine ignores temperature/top_p); no tool calls in this mode.
            chat_msgs = [{"role": m["role"], "content": _text(m.get("content"))} for m in messages]
            max_new = int(body.get("max_tokens") or body.get("max_completion_tokens") or 512)
            carts = [c for _, c in mounted]

            def generate() -> Iterator[str]:
                with op.model_lock:
                    op.runtime.dismount()
                    if carts:
                        op.runtime.mount_multiple(carts)
                    try:
                        yield from op.runtime.generate_stream(chat_msgs, max_new_tokens=max_new)
                    finally:
                        op.runtime.dismount()

            cid = f"chatcmpl-{uuid.uuid4().hex}"
            headers = {"x-kv-mounted": ",".join(r.id for r, _ in mounted), "x-kv-mode": "cartridge"}
            if body.get("stream"):
                async def sse():
                    yield _chunk(cid, model, {"role": "assistant"})
                    async for delta in iterate_in_threadpool(generate()):
                        yield _chunk(cid, model, {"content": delta})
                    yield _chunk(cid, model, {}, "stop")
                    yield "data: [DONE]\n\n"
                return StreamingResponse(sse(), media_type="text/event-stream", headers=headers, background=learn)
            text = "".join([d async for d in iterate_in_threadpool(generate())])
            return JSONResponse({
                "id": cid, "object": "chat.completion", "created": int(time.time()), "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            }, headers=headers, background=learn)

        if op.upstream is None:
            raise HTTPException(400, f"no upstream configured for model {model!r}")
        rules = [line for r, _ in mounted for line in rule_lines(r.source_text)]
        payload = dict(body, messages=inject_rules(messages, rules))
        fwd = {k: v for k, v in request.headers.items() if k.lower() == "authorization"}
        headers = {"x-kv-mounted": ",".join(r.id for r, _ in mounted), "x-kv-mode": "text"}
        if body.get("stream"):
            req = op.upstream.build_request("POST", "/chat/completions", json=payload, headers=fwd)
            resp = await op.upstream.send(req, stream=True)

            async def passthrough():
                try:
                    async for chunk in resp.aiter_bytes():  # decoded: we don't forward content-encoding
                        yield chunk
                finally:
                    await resp.aclose()
            return StreamingResponse(passthrough(), status_code=resp.status_code, headers=headers,
                                     media_type=resp.headers.get("content-type", "text/event-stream"),
                                     background=learn)
        resp = await op.upstream.post("/chat/completions", json=payload, headers=fwd)
        return JSONResponse(resp.json(), status_code=resp.status_code, headers=headers, background=learn)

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
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO)

    runtime = compiler = None
    if args.local_model:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from kv_cartridge.engine import CartridgeCompiler, CartridgeRuntime

        tok = AutoTokenizer.from_pretrained(args.local_model)
        model = AutoModelForCausalLM.from_pretrained(args.local_model, dtype=torch.bfloat16).to(args.device).eval()
        runtime = CartridgeRuntime(model, tok, device=args.device)
        compiler = CartridgeCompiler(model, tok, device=args.device)
    upstream = httpx.AsyncClient(base_url=args.upstream, timeout=600) if args.upstream else None
    op = Operator(Path(args.data_dir), args.scope, runtime=runtime, compiler=compiler, upstream=upstream,
                  local_name=(args.local_model or "local").split("/")[-1])

    import uvicorn

    uvicorn.run(create_app(op), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
