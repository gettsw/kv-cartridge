"""Replay an agent-style (Goose-like) 3-turn tool-calling session through the proxy in text mode.

Checks what an agent client depends on: `tools` reach the upstream, streamed tool-call deltas come back
intact, and multi-turn history with assistant `tool_calls` + `tool` results round-trips.

    python -m kv_cartridge.proxy --data-dir ./kvop --upstream http://127.0.0.1:11434/v1 --port 8766
    python examples/06_agent_toolcall_replay.py [ollama-model] [port]
"""
import json
import sys
import time

import httpx

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3:4b-instruct-2507-q4_K_M"
B = f"http://127.0.0.1:{sys.argv[2] if len(sys.argv) > 2 else 8766}/v1"
TOOLS = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a text file from the project",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]

for _ in range(60):
    try:
        httpx.get(f"{B}/models", timeout=2)
        break
    except Exception:
        time.sleep(1)


def stream_turn(messages):
    """POST with stream=True; rebuild content and tool calls from SSE deltas like an agent client does."""
    body = {"model": MODEL, "messages": messages, "tools": TOOLS, "stream": True, "max_tokens": 300}
    content, calls = "", {}
    with httpx.stream("POST", f"{B}/chat/completions", json=body, timeout=600) as r:
        r.raise_for_status()
        mounted = r.headers.get("x-kv-mounted", "")
        for line in r.iter_lines():
            if not line.startswith("data: {"):
                continue
            delta = json.loads(line[6:])["choices"][0]["delta"]
            content += delta.get("content") or ""
            for tc in delta.get("tool_calls") or []:
                c = calls.setdefault(tc["index"], {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                c["id"] = tc.get("id") or c["id"]
                c["function"]["name"] += tc.get("function", {}).get("name") or ""
                c["function"]["arguments"] += tc.get("function", {}).get("arguments") or ""
    return mounted, content, [calls[i] for i in sorted(calls)]


msgs = [{"role": "system", "content": "You are a coding agent. Use tools when you need file contents."},
        {"role": "user", "content": "Read the file README.md and tell me its title."}]
mounted, content, calls = stream_turn(msgs)
print(f"turn 1  mounted={mounted or '-'}  tool_calls={[(c['function']['name'], c['function']['arguments']) for c in calls]}")
assert calls and calls[0]["function"]["name"] == "read_file", "no tool call came back through the proxy"
json.loads(calls[0]["function"]["arguments"])  # arguments must reassemble into valid JSON

msgs += [{"role": "assistant", "content": content or None, "tool_calls": calls},
         {"role": "tool", "tool_call_id": calls[0]["id"], "content": "# KV-Cartridge\nCompile AGENTS.md into tensors."}]
mounted, content, calls = stream_turn(msgs)
print(f"turn 2  answer={content.strip()[:120]!r}")
assert "KV-Cartridge" in content, "tool result did not round-trip"

msgs += [{"role": "assistant", "content": content},
         {"role": "user", "content": "What did I ask you to read in my first message? Answer briefly."}]
mounted, content, calls = stream_turn(msgs)
print(f"turn 3  answer={content.strip()[:120]!r}")
assert "readme" in content.lower(), "multi-turn history lost"
print("OK: tools, streamed tool-call deltas, tool results and multi-turn history all pass through")
