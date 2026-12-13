"""Why does Qwen2.5-32B fail to load on JARVIS? Samples this process's VMA count / RSS while loading, two ways."""
import os, sys, threading, time

import torch
from transformers import AutoModelForCausalLM

M = "Qwen/Qwen2.5-32B-Instruct"
peak = {"maps": 0, "rss_gb": 0.0}


def sample(stop):
    while not stop.is_set():
        try:
            maps = sum(1 for _ in open("/proc/self/maps"))
            rss = int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
            peak["maps"], peak["rss_gb"] = max(peak["maps"], maps), max(peak["rss_gb"], rss)
        except OSError:
            pass
        time.sleep(0.2)


def attempt(name, **kw):
    stop = threading.Event(); peak.update(maps=0, rss_gb=0.0)
    t = threading.Thread(target=sample, args=(stop,), daemon=True); t.start()
    t0 = time.time()
    try:
        m = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16, **kw)
        if kw.get("device_map") == "cpu":
            m = m.to("cuda")
        ok = f"OK, GPU mem {torch.cuda.memory_allocated() / 2**30:.1f} GB"
        del m
    except BaseException as e:  # pyo3 PanicException derives from BaseException
        ok = f"FAILED: {type(e).__name__}: {str(e)[:160]}"
    stop.set(); t.join()
    now_maps = sum(1 for _ in open("/proc/self/maps"))
    print(f"[{name}] {time.time() - t0:.0f}s {ok} | peak maps {peak['maps']} (now {now_maps}) | peak RSS {peak['rss_gb']:.1f} GB",
          flush=True)
    torch.cuda.empty_cache()


print("max_map_count", open("/proc/sys/vm/max_map_count").read().strip(), "| limits:",
      [l.strip() for l in open("/proc/self/limits") if any(k in l for k in ("address", "locked", "resident"))], flush=True)
for f in ("/sys/fs/cgroup/memory.max", f"/sys/fs/cgroup/memory/slurm/uid_{os.getuid()}/job_{os.environ.get('SLURM_JOB_ID')}/memory.limit_in_bytes"):
    if os.path.exists(f):
        print("cgroup", f, open(f).read().strip(), flush=True)
which = sys.argv[1:] or ["cuda_mmap", "cpu_then_cuda"]
if "cuda_mmap" in which:
    attempt("device_map=cuda, mmap (what failed)", device_map="cuda")
if "cpu_then_cuda" in which:
    attempt("device_map=cpu, mmap, then .to(cuda)", device_map="cpu")
if "cuda_nommap" in which:
    attempt("device_map=cuda, disable_mmap", device_map="cuda", disable_mmap=True)
