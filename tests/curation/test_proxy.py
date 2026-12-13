"""Operator proxy on CPU: fake upstream (httpx MockTransport) and a fake local runtime."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from kv_cartridge.curation import AdmissionController
from kv_cartridge.proxy import Operator, create_app, inject_rules

UPSTREAM_REPLY = {"id": "x", "object": "chat.completion",
                  "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}
SSE = b'data: {"choices":[{"delta":{"content":"o"}}]}\n\ndata: {"choices":[{"delta":{"content":"k"}}]}\n\ndata: [DONE]\n\n'


class Upstream:
    def __init__(self):
        self.payloads = []
        self.client = httpx.AsyncClient(transport=httpx.MockTransport(self.handle), base_url="http://up/v1")

    def handle(self, request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "llama3", "object": "model"}]})
        body = json.loads(request.content)
        self.payloads.append(body)
        if body.get("stream"):
            return httpx.Response(200, content=SSE, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=UPSTREAM_REPLY)


class FakeRuntime:
    """Records what was mounted; 'generates' the mounted rule texts so tests can see the splice."""

    def __init__(self, model):
        self.model, self.device, self.mounted, self.seen = model, "cpu", [], []
        self.distill_reply = '{"rules": []}'

    def generate(self, messages, max_new_tokens=512):  # the consolidator's LLM distiller
        self.distill_calls = getattr(self, "distill_calls", 0) + 1
        return self.distill_reply

    def mount_multiple(self, carts):
        self.mounted = list(carts)

    def dismount(self):
        self.mounted = []

    def generate_stream(self, messages, max_new_tokens=512, layout="suffix"):
        self.seen.append(messages)
        self.layouts = getattr(self, "layouts", []) + [layout]
        yield "rules:"
        for c in self.mounted:
            yield f" [{c.metadata.instruction_text}]"


@pytest.fixture
def setup(tmp_path, compiler, signing_key):
    up = Upstream()
    runtime = FakeRuntime(compiler.model)
    op = Operator(tmp_path / "kvop", "global", runtime=runtime, compiler=compiler, upstream=up.client,
                  signing_key=signing_key, distiller_mode="keyword")
    return op, TestClient(create_app(op)), up, runtime


def _promote(op, compiler, scope, text):
    rule = op.store.upsert_staging_rule(scope, text, explicit_approval=True)
    adm = AdmissionController(op.store, op.artifact_dir, op.config, public_key=op.public_key)
    assert adm.evaluate_and_promote(rule.id, compiler, signing_key=op.signing_key).promoted


def test_inject_rules_merges_into_existing_system():
    msgs = inject_rules([{"role": "system", "content": "be terse"}, {"role": "user", "content": "hi"}], ["use tabs"])
    assert msgs[0]["role"] == "system" and "be terse" in msgs[0]["content"] and "- use tabs" in msgs[0]["content"]
    assert len(msgs) == 2
    assert inject_rules([{"role": "user", "content": "hi"}], []) == [{"role": "user", "content": "hi"}]


def test_text_mode_injects_scoped_rules(setup, compiler):
    op, client, up, _ = setup
    _promote(op, compiler, "global", "always answer in English")
    _promote(op, compiler, "project:a", "never use tabs")
    r = client.post("/v1/chat/completions", headers={"X-KV-Scope": "project:b"},
                    json={"model": "llama3", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200 and r.json() == UPSTREAM_REPLY and r.headers["x-kv-mode"] == "text"
    sys = up.payloads[-1]["messages"][0]
    assert sys["role"] == "system" and "always answer in English" in sys["content"]
    assert "never use tabs" not in sys["content"]  # project:a rule must not leak into project:b
    client.post("/v1/chat/completions", headers={"X-KV-Scope": "project:a"},
                json={"model": "llama3", "messages": [{"role": "user", "content": "hi"}]})
    assert "never use tabs" in up.payloads[-1]["messages"][0]["content"]


def test_text_mode_stream_passthrough(setup):
    _, client, up, _ = setup
    r = client.post("/v1/chat/completions", json={"model": "llama3", "stream": True,
                                                  "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200 and r.content == SSE


TABS = {"model": "llama3", "messages": [{"role": "user", "content": "From now on, always use tabs."}]}


def test_chat_logs_turns_without_inline_promotion(setup):
    op, client, _, _ = setup
    for _ in range(3):  # TestClient runs the background logger after each response
        client.post("/v1/chat/completions", json=TABS)
    turns = op.store.get_unconsolidated_turns("global")
    assert [t.user_text for t in turns] == ["From now on, always use tabs."] * 3 and turns[0].assistant_text == "ok"
    assert op.store.list_staging_rules() == [] and op.store.mount_manifest("global") == []
    assert "global" in op.last_activity_ts


def test_manual_consolidation_stages_then_approve_compacts(setup):
    op, client, up, _ = setup
    for content in ("From now on, always use tabs.", "Never use print. Always use tabs."):
        for _ in range(3):
            client.post("/v1/chat/completions", json={"model": "llama3", "messages": [{"role": "user", "content": content}]})
    r = client.post("/v1/operator/consolidate", json={"scope": "global"}).json()
    assert r["scopes_processed"] == ["global"] and r["rules_staged"] == 2 and r["rules_promoted"] == 0
    assert op.store.get_unconsolidated_turns("global") == []  # checkpointed
    staged = client.get("/v1/operator/staging", params={"scope": "global"}).json()["rules"]
    ids = {x["text"].lower(): x["id"] for x in staged}
    assert set(ids) == {"always use tabs", "never use print"}
    for rid in ids.values():
        assert client.post(f"/v1/operator/staging/{rid}/approve").status_code == 200
    [rec] = op.store.mount_manifest("global")  # one compacted cartridge
    assert sorted(rec.source_text.lower().splitlines()) == ["always use tabs", "never use print"]
    carts = client.get("/v1/operator/cartridges").json()["cartridges"]
    assert [c["state"] for c in carts].count("ACTIVE") == 1 and all(c["signed"] for c in carts)
    client.post("/v1/chat/completions", json={"model": "llama3", "messages": [{"role": "user", "content": "hi"}]})
    assert "use tabs" in up.payloads[-1]["messages"][0]["content"].lower()


def test_reject_blocks_restaging(setup):
    op, client, _, _ = setup
    client.post("/v1/chat/completions", json=TABS)
    client.post("/v1/operator/consolidate", json={"scope": "global"})
    [rule] = client.get("/v1/operator/staging").json()["rules"]
    assert client.post(f"/v1/operator/staging/{rule['id']}/reject").json()["status"] == "REJECTED"
    client.post("/v1/chat/completions", json=TABS)
    client.post("/v1/operator/consolidate", json={"scope": "global"})
    assert client.get("/v1/operator/staging").json()["rules"] == []
    assert client.post("/v1/operator/staging/nope/approve").status_code == 404


def test_auto_mode_promotes_and_compacts(setup):
    op, client, _, _ = setup
    op.consolidator.promotion_mode = "auto"
    turn = {"model": "llama3", "messages": [{"role": "user", "content": "Always use tabs. Never use print."}]}
    for _ in range(2):
        client.post("/v1/chat/completions", json=turn)
    r = client.post("/v1/operator/consolidate", json={"scope": "global"}).json()
    assert r["rules_promoted"] == 0  # keyword distiller keeps the recurrence gate (2 < 3)
    client.post("/v1/chat/completions", json=turn)
    r = client.post("/v1/operator/consolidate", json={}).json()  # no scope: every scope with pending turns
    assert r["scopes_processed"] == ["global"] and r["rules_promoted"] == 2 and r["compacted"]
    [rec] = op.store.mount_manifest("global")
    assert sorted(rec.source_text.lower().splitlines()) == ["always use tabs", "never use print"]


def test_llm_distiller_parses_fenced_json(setup):
    op, client, _, runtime = setup
    op.consolidator.distiller_mode, op.consolidator.promotion_mode = "llm", "auto"
    runtime.distill_reply = '```json\n{"rules": ["Always answer in French.", 7, ""]}\n```'
    client.post("/v1/chat/completions", json={"model": "llama3", "messages": [{"role": "user", "content": "en français"}]})
    r = client.post("/v1/operator/consolidate", json={"scope": "global"}).json()
    assert r["rules_staged"] == 1 and r["rules_promoted"] == 1  # LLM-distilled rules skip recurrence in auto
    runtime.distill_calls = 0
    for _ in range(3):  # the same instruction in 3 turns: distilled one turn at a time, staged once
        client.post("/v1/chat/completions", json={"model": "llama3", "messages": [{"role": "user", "content": "fr"}]})
    runtime.distill_reply = '{"rules": ["Always cite sources."]}'
    r = client.post("/v1/operator/consolidate", json={"scope": "global"}).json()
    assert runtime.distill_calls == 3 and r["rules_staged"] == 1
    runtime.distill_reply = "sorry, no JSON here"
    client.post("/v1/chat/completions", json={"model": "llama3", "messages": [{"role": "user", "content": "x"}]})
    assert client.post("/v1/operator/consolidate", json={"scope": "global"}).json()["rules_staged"] == 0


def test_consolidation_failure_leaves_turns_for_retry(setup, compiler):
    op, client, _, _ = setup
    op.consolidator.promotion_mode = "auto"
    for _ in range(3):
        client.post("/v1/chat/completions", json=TABS)
    store_get = op.store.get_staging_rule
    op.store.get_staging_rule = lambda rid: (_ for _ in ()).throw(RuntimeError("db hiccup"))
    with pytest.raises(RuntimeError):
        op.consolidate("global")
    op.store.get_staging_rule = store_get
    assert len(op.store.get_unconsolidated_turns("global")) == 3
    assert op.consolidate("global")["rules_promoted"] == 1


def test_cartridge_mode_splices_verified_cartridges(setup, compiler):
    op, client, up, runtime = setup
    _promote(op, compiler, "global", "always answer in English")
    msgs = [{"role": "system", "content": "be terse"}, {"role": "user", "content": [{"type": "text", "text": "hi"}]}]
    r = client.post("/v1/chat/completions", json={"model": "cartridge:local", "messages": msgs})
    assert r.status_code == 200 and r.headers["x-kv-mode"] == "cartridge"
    assert r.json()["choices"][0]["message"]["content"] == "rules: [always answer in English]"
    assert runtime.seen[-1][1] == {"role": "user", "content": "hi"} and runtime.mounted == []  # dismounted after
    assert up.payloads == []  # never forwarded upstream

    s = client.post("/v1/chat/completions", json={"model": "cartridge:local", "stream": True, "messages": msgs})
    events = [json.loads(l[6:]) for l in s.text.split("\n\n") if l.startswith("data: {")]
    assert "".join(e["choices"][0]["delta"].get("content", "") for e in events) == "rules: [always answer in English]"
    assert events[-1]["choices"][0]["finish_reason"] == "stop" and s.text.rstrip().endswith("data: [DONE]")


def test_tampered_artifact_fails_closed(setup, compiler):
    op, client, _, _ = setup
    _promote(op, compiler, "global", "always answer in English")
    path = op.store.mount_manifest("global")[0].artifact_path
    data = bytearray(open(path, "rb").read())
    data[-1] ^= 0xFF
    open(path, "wb").write(bytes(data))
    for model in ("llama3", "cartridge:local"):
        r = client.post("/v1/chat/completions", json={"model": model, "messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 503 and "verification failed" in r.json()["detail"]


def test_cache_hit_then_tamper_evicts_and_fails_closed(setup, compiler):
    op, client, _, runtime = setup
    _promote(op, compiler, "global", "always answer in English")
    body = {"model": "cartridge:local", "messages": [{"role": "user", "content": "hi"}]}
    for _ in range(2):
        assert client.post("/v1/chat/completions", json=body).status_code == 200
    assert op.vram_cache.misses == 1 and len(op.vram_cache) == 1  # deserialized once, second request hit
    path = op.store.mount_manifest("global")[0].artifact_path
    original = open(path, "rb").read()
    data = bytearray(original)
    data[len(data) // 2] ^= 0x01
    open(path, "wb").write(bytes(data))
    n_gen = len(runtime.seen)
    r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == 503 and "payload_sha256 mismatch" in r.json()["detail"]
    assert len(op.vram_cache) == 0 and len(runtime.seen) == n_gen  # evicted, nothing generated
    open(path, "wb").write(original)
    assert client.post("/v1/chat/completions", json=body).status_code == 200 and op.vram_cache.misses == 2


def test_cache_lru_and_scope_invalidation(setup, compiler):
    op, client, _, _ = setup
    op.vram_cache.max_entries = 1
    _promote(op, compiler, "project:a", "always answer in English")
    _promote(op, compiler, "project:b", "never use print")
    for scope in ("project:a", "project:b"):
        client.post("/v1/chat/completions", headers={"X-KV-Scope": scope},
                    json={"model": "cartridge:local", "messages": [{"role": "user", "content": "hi"}]})
    assert len(op.vram_cache) == 1  # LRU evicted project:a's cartridge
    op.vram_cache.invalidate_scope("project:b")
    assert len(op.vram_cache) == 0


def test_debug_timing_header(setup, compiler):
    op, client, _, _ = setup
    op.debug_timing = True
    _promote(op, compiler, "global", "always answer in English")
    r = client.post("/v1/chat/completions", json={"model": "cartridge:local",
                                                  "messages": [{"role": "user", "content": "hi"}]})
    keys = {kv.split("=")[0] for kv in r.headers["x-kv-timing"].split(",")}
    assert keys == {"db_lookup_ms", "verify_ms", "load_h2d_ms", "forward_ms"}


def test_layout_header_routes_and_validates(setup, compiler):
    op, client, _, runtime = setup
    _promote(op, compiler, "global", "always answer in English")
    body = {"model": "cartridge:local", "messages": [{"role": "user", "content": "hi"}]}
    assert client.post("/v1/chat/completions", json=body).headers["x-kv-layout"] == "prefix"  # default since v0.3
    r = client.post("/v1/chat/completions", json=body, headers={"X-KV-Layout": "suffix"})
    assert r.status_code == 200 and r.headers["x-kv-layout"] == "suffix" and runtime.layouts == ["prefix", "suffix"]
    assert client.post("/v1/chat/completions", json=body, headers={"X-KV-Layout": "prefix0"}).status_code == 200
    assert client.post("/v1/chat/completions", json=body, headers={"X-KV-Layout": "middle"}).status_code == 400


def test_bad_scope_and_models(setup):
    _, client, _, _ = setup
    r = client.post("/v1/chat/completions", headers={"X-KV-Scope": "project:"},
                    json={"model": "llama3", "messages": []})
    assert r.status_code == 400
    ids = [m["id"] for m in client.get("/v1/models").json()["data"]]
    assert ids == ["cartridge:local", "llama3"]


def test_key_vault_created_and_reused(tmp_path):
    from kv_cartridge.proxy import load_or_create_signing_key

    k1 = load_or_create_signing_key(tmp_path / "k")
    k2 = load_or_create_signing_key(tmp_path / "k")
    assert k1.public_key().public_bytes_raw() == k2.public_key().public_bytes_raw()
