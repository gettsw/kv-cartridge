#!/usr/bin/env bash
#SBATCH --job-name=kvc-bigmodels
#SBATCH --partition=gpu-h100
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=kvc_bigmodels_%j.log
# kv-cartridge v0.2 on larger models, one H100. Per model, in order:
#   1. 4-gate eval (eval_operator_runtime.py; keyword distiller + auto promotion = pre-registered rule texts)
#   2. strict/lenient report
#   3. end-to-end learning loop with the LLM distiller (e2e_llm_smoke.py)
#   4. TTFT segment profile at K=15 (profile_ttft.py)
# Resumable: each finished step leaves a marker in results_big/<model>/; resubmitting skips it.
# Env: MODELS (space-separated HF ids), PORT_BASE.

# JARVIS python3 is 3.9; load 3.11 and unset PYTHONHOME BEFORE set -u
module load python/3.11.10
unset PYTHONHOME
set -euo pipefail

PY=/apps/python/3.11.10/bin/python3.11
VENV="$HOME/exp7-env"   # torch 2.11 + transformers 5.24.1 (Exp 7/8 env); proxy deps added below
[ -d "$VENV" ] || "$PY" -m venv "$VENV"
source "$VENV/bin/activate"
pip install -q --upgrade pip
pip install -q torch==2.11.0 transformers==5.24.1 accelerate safetensors \
    "cryptography>=42" "fastapi>=0.110" "uvicorn>=0.29" "httpx>=0.27" pytest pysqlite3-binary
# JARVIS python 3.11 is built without _sqlite3 (the curation store needs it): alias sqlite3 -> pysqlite3 at startup
cat > "$(python -c 'import site; print(site.getsitepackages()[0])')/sitecustomize.py" <<'EOF'
import sys
try:
    import _sqlite3  # noqa: F401
except ImportError:
    import pysqlite3, pysqlite3.dbapi2
    sys.modules["sqlite3"], sys.modules["sqlite3.dbapi2"] = pysqlite3, pysqlite3.dbapi2
EOF
python -c "import sqlite3; c = sqlite3.connect(':memory:'); print('sqlite', sqlite3.sqlite_version, c.execute('PRAGMA journal_mode=WAL').fetchone())"

MODELS="${MODELS:-Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-14B-Instruct Qwen/Qwen2.5-32B-Instruct}"
PORT=$(( ${PORT_BASE:-8000} + ${SLURM_JOB_ID:-0} % 1000 ))   # shared nodes: never a fixed port
API="http://127.0.0.1:${PORT}/v1"
echo "Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) | port ${PORT}"
echo "Commit: $(cat COMMIT.txt 2>/dev/null || echo unknown)"
# CPU suite on the cluster's stack; a failure is logged but must not waste the GPU allocation
python -m pytest tests -q -p no:cacheprovider > pytest.log 2>&1 && tail -1 pytest.log || { echo "TESTS FAILED:"; tail -5 pytest.log; }

# JARVIS limits.conf sets "* hard data 65000000" (~62 GB RLIMIT_DATA) and Slurm propagates login limits into jobs.
# Private (copy-on-write) shard mmaps and heap both count, so 32B (~65 GB) failed with ENOMEM whichever way it was
# loaded. Submit with  sbatch --propagate=NONE  and lift the soft limit here; the log shows what the job really has.
ulimit -d unlimited 2>/dev/null || true
echo "mem: RLIMIT_DATA=$(ulimit -d)KB (hard $(ulimit -Hd)) MemTotal=$(grep MemTotal /proc/meminfo | tr -s ' ' | cut -d' ' -f2)kB"

PROXY_PID=""
start_proxy() {  # $1 data dir, rest = extra proxy flags; model is $M
    local dir="$1"; shift
    python -m kv_cartridge.proxy --data-dir "$dir" --local-model "$M" --device cuda --port "$PORT" "$@" \
        > "$dir.proxy.log" 2>&1 &
    PROXY_PID=$!
    for _ in $(seq 1 720); do  # first start downloads the weights (32B ~ 65 GB)
        curl -s -m 3 "$API/models" | grep -q cartridge && return 0
        kill -0 "$PROXY_PID" 2>/dev/null || { echo "proxy died; tail of $dir.proxy.log:"; tail -5 "$dir.proxy.log"; return 1; }
        sleep 5
    done
    echo "proxy not ready after 60 min"; return 1
}
stop_proxy() { [ -n "$PROXY_PID" ] && kill "$PROXY_PID" 2>/dev/null; wait "$PROXY_PID" 2>/dev/null || true; PROXY_PID=""; }
trap stop_proxy EXIT

for M in $MODELS; do
    TAG=$(basename "$M"); OUT="results_big/$TAG"; mkdir -p "$OUT"
    echo "=================== $M ==================="
    if [ ! -f "$OUT/eval.done" ]; then
        rm -rf "$OUT/eval"; mkdir -p "$OUT/eval"
        start_proxy "$OUT/eval" --consolidation-mode manual --promotion-mode auto --distiller-mode keyword \
            --debug-timing
        python benchmarks/eval_operator_runtime.py --base-url "$API" --data-dir "$OUT/eval" --tokenizer "$M" \
            | tee "$OUT/eval.log"
        stop_proxy
        python benchmarks/report_operator_runtime.py --g123 "$OUT/eval/results.jsonl" --g4 "$OUT/eval/results.jsonl" \
            --out "$OUT/eval_report_split.md" > /dev/null
        touch "$OUT/eval.done"
    fi
    if [ ! -f "$OUT/smoke.done" ]; then
        rm -rf "$OUT/smoke"; mkdir -p "$OUT/smoke"
        start_proxy "$OUT/smoke" --consolidation-mode manual --promotion-mode manual --distiller-mode llm
        python benchmarks/e2e_llm_smoke.py --base-url "$API" --data-dir "$OUT/smoke" --out "$OUT/smoke.json" \
            | tee "$OUT/smoke.log" || true   # a failed check is a result, not a job failure
        stop_proxy
        touch "$OUT/smoke.done"
    fi
    if [ ! -f "$OUT/profile.done" ]; then
        python benchmarks/profile_ttft.py --data-dir "$OUT/eval" --scope domain:eval-k15 --model "$M" \
            > "$OUT/profile_k15.md" 2> "$OUT/profile.err"
        touch "$OUT/profile.done"
    fi
done

tar -czf "$HOME/kvc_bigmodels_results.tgz" results_big
sha256sum "$HOME/kvc_bigmodels_results.tgz"
echo "ALL DONE"
