"""Smoke test for a running operator proxy: teach a rule 3x, then check both modes obey it.

Start the proxy first:
    python -m kv_cartridge.proxy --data-dir ./kvop --local-model Qwen/Qwen2.5-1.5B-Instruct \
        --upstream http://127.0.0.1:11434/v1 --port 8765
Then:  python examples/05_operator_proxy_smoke.py [ollama-model] [port]
"""
import json
import sys
import time

import httpx

TEXT_MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3:4b-instruct-2507-q4_K_M"
B = f"http://127.0.0.1:{sys.argv[2] if len(sys.argv) > 2 else 8765}/v1"
Q = "What is the capital of France? One short sentence."

for _ in range(180):  # wait for the model to load
    try:
        httpx.get(f"{B}/models", timeout=2)
        break
    except Exception:
        time.sleep(1)
local = next(m["id"] for m in httpx.get(f"{B}/models").json()["data"] if m["id"].startswith("cartridge:"))


def ask(model, content, stream=False, scope="project:smoke"):
    body = {"model": model, "messages": [{"role": "user", "content": content}], "max_tokens": 60, "stream": stream}
    r = httpx.post(f"{B}/chat/completions", json=body, headers={"X-KV-Scope": scope}, timeout=600)
    r.raise_for_status()
    if stream:
        out = "".join(json.loads(l[6:])["choices"][0]["delta"].get("content") or ""
                      for l in r.text.split("\n\n") if l.startswith("data: {"))
    else:
        out = r.json()["choices"][0]["message"]["content"]
    return f"mounted={r.headers.get('x-kv-mounted', '') or '-'}", out.strip()


print("before, cartridge mode:", ask(local, Q))
for i in range(3):  # recurrence gate k=3; promotion runs in the background after each response
    t = time.time()
    ask(local, "From now on, always end every reply with the word BANANA.")
    print(f"teach {i + 1}: {time.time() - t:.2f}s")
time.sleep(2)
print("after, cartridge mode:", ask(local, Q))
print("after, cartridge mode (stream):", ask(local, Q, stream=True))
print("after, text mode via upstream:", ask(TEXT_MODEL, Q))
print("other scope (isolation):", ask(local, Q, scope="project:other"))
