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

    def mount_multiple(self, carts):
        self.mounted = list(carts)

    def dismount(self):
        self.mounted = []

    def generate_stream(self, messages, max_new_tokens=512):
        self.seen.append(messages)
        yield "rules:"
        for c in self.mounted:
            yield f" [{c.metadata.instruction_text}]"


@pytest.fixture
def setup(tmp_path, compiler, signing_key):
    up = Upstream()
    runtime = FakeRuntime(compiler.model)
    op = Operator(tmp_path / "kvop", "global", runtime=runtime, compiler=compiler, upstream=up.client,
                  signing_key=signing_key)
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


def test_background_learning_promotes_after_recurrence(setup):
    op, client, up, _ = setup
    turn = {"model": "llama3", "messages": [{"role": "user", "content": "From now on, always use tabs."}]}
    for _ in range(3):  # min_recurrence = 3; TestClient runs the background task after each response
        client.post("/v1/chat/completions", json=turn)
    assert [r.source_text for r in op.store.mount_manifest("global")] == ["always use tabs"]
    client.post("/v1/chat/completions", json={"model": "llama3", "messages": [{"role": "user", "content": "hi"}]})
    assert "always use tabs" in up.payloads[-1]["messages"][0]["content"]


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
