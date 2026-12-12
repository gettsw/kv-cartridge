"""Terminal chat through the operator proxy (streams, keeps history).

    python -m kv_cartridge.proxy --data-dir ./kvop --upstream http://127.0.0.1:11434/v1
    python examples/07_terminal_chat.py --model qwen3:8b [--scope project:x] [--port 8000]

Commands: /reset (clear history), /quit.  Rules you repeat ("from now on, always ...") are learned by
the proxy in the background and applied to later turns.
"""
import argparse
import json
import sys

import httpx

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen3:8b", help="Ollama model, or cartridge:<name> for the local model")
ap.add_argument("--scope", default=None, help="X-KV-Scope header (default: the proxy's --scope)")
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--system", default=None)
args = ap.parse_args()

url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
headers = {"X-KV-Scope": args.scope} if args.scope else {}
base = [{"role": "system", "content": args.system}] if args.system else []
history = list(base)
print(f"chatting with {args.model} via :{args.port} (/reset, /quit)")

while True:
    try:
        line = input("\nyou> ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if line in ("/quit", "/exit"):
        break
    if line == "/reset":
        history = list(base)
        print("(history cleared)")
        continue
    if not line:
        continue
    history.append({"role": "user", "content": line})
    reply = ""
    print("bot> ", end="", flush=True)
    try:
        with httpx.stream("POST", url, headers=headers, timeout=600,
                          json={"model": args.model, "messages": history, "stream": True}) as r:
            if r.status_code != 200:
                r.read()
                print(f"[HTTP {r.status_code}] {r.text}")
                history.pop()
                continue
            for ev in r.iter_lines():
                if ev.startswith("data: {"):
                    piece = json.loads(ev[6:])["choices"][0]["delta"].get("content") or ""
                    reply += piece
                    print(piece, end="", flush=True)
            mounted = r.headers.get("x-kv-mounted", "")
    except httpx.HTTPError as e:
        print(f"[proxy unreachable: {e}]")
        history.pop()
        continue
    print(f"\n   [rules mounted: {len(mounted.split(',')) if mounted else 0}]", file=sys.stderr)
    history.append({"role": "assistant", "content": reply})
