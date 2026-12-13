"""Terminal chat through the operator proxy (streams, keeps history).

    python -m kv_cartridge.proxy --data-dir ./kvop --upstream http://127.0.0.1:11434/v1 --consolidation-mode idle
    python examples/07_terminal_chat.py --model qwen3:8b [--scope project:x] [--port 8000]

Commands: /reset (clear history), /quit.  Needs `pip install rich`. Rules you state ("from now on, always ...") are
logged; once the scope is idle the proxy distills them into staged rules (approve them via
POST /v1/operator/staging/{id}/approve, or run the proxy with --promotion-mode auto).
"""
import argparse
import json

import httpx
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen3:8b", help="Ollama model, or cartridge:<name> for the local model")
ap.add_argument("--scope", default=None, help="X-KV-Scope header (default: the proxy's --scope)")
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--system", default=None)
args = ap.parse_args()

con = Console()
url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
headers = {"X-KV-Scope": args.scope} if args.scope else {}
base = [{"role": "system", "content": args.system}] if args.system else []
history = list(base)
con.print(Panel(f"[bold]Continuous-learning agent[/]  ·  {args.model} via :{args.port}"
                f"{'  ·  scope ' + args.scope if args.scope else ''}\n"
                "[dim]/reset clears history · /quit exits · say \"from now on, always …\" to teach a rule (learned once idle)[/]",
                border_style="cyan"))


def box(text: str, footer: str = "", style: str = "blue") -> Panel:
    return Panel(Markdown(text or "…"), title="agent", title_align="left", subtitle=footer,
                 subtitle_align="right", border_style=style, padding=(1, 2))


while True:
    try:
        line = con.input("\n[bold green]you ›[/] ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if line in ("/quit", "/exit"):
        break
    if line == "/reset":
        history = list(base)
        con.print("[dim](history cleared)[/]")
        continue
    if not line:
        continue
    history.append({"role": "user", "content": line})
    reply = ""
    try:
        with Live(box(""), console=con, refresh_per_second=12) as live, \
                httpx.stream("POST", url, headers=headers, timeout=600,
                             json={"model": args.model, "messages": history, "stream": True}) as r:
            if r.status_code != 200:
                r.read()
                live.update(box(f"HTTP {r.status_code}: {r.text}", style="red"))
                history.pop()
                continue
            for ev in r.iter_lines():
                if ev.startswith("data: {"):
                    reply += json.loads(ev[6:])["choices"][0]["delta"].get("content") or ""
                    live.update(box(reply))
            mounted = r.headers.get("x-kv-mounted", "")
            n = len(mounted.split(",")) if mounted else 0
            live.update(box(reply, f"[dim]rules mounted: {n}[/]"))
    except httpx.HTTPError as e:
        con.print(Panel(f"proxy unreachable: {e}", border_style="red"))
        history.pop()
        continue
    history.append({"role": "assistant", "content": reply})
