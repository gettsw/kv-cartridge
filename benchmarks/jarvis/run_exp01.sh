#!/usr/bin/env bash
#SBATCH --job-name=kvc-exp01
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH --output=kvc_exp01_%j.log
# EXP-v0.3-01 prefix vs suffix layout on Qwen2.5 7B + 14B (one GPU). Submit with  sbatch --propagate=NONE
# (JARVIS limits.conf caps RLIMIT_DATA at ~62 GB). Per model: proxy -> exp_v03_layout.py run -> stop proxy ->
# profile_ttft.py --json -> exp_v03_layout.py report. Resumable per model and step.
module load python/3.11.10
unset PYTHONHOME
set -euo pipefail
ulimit -d unlimited 2>/dev/null || true
source "$HOME/exp7-env/bin/activate"
python -c "import sqlite3" || { echo "sqlite3 shim missing in exp7-env (see run_bigmodels.sh)"; exit 1; }

MODELS="${MODELS:-Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-14B-Instruct}"
PORT=$(( ${PORT_BASE:-8000} + ${SLURM_JOB_ID:-0} % 1000 ))
API="http://127.0.0.1:${PORT}/v1"
echo "Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) | port ${PORT}"
echo "Commit: $(cat COMMIT.txt 2>/dev/null || echo unknown) | RLIMIT_DATA=$(ulimit -d)"
python -m pytest tests -q -p no:cacheprovider > pytest.log 2>&1 && tail -1 pytest.log || { echo "TESTS FAILED:"; tail -5 pytest.log; }

PROXY_PID=""
stop_proxy() { [ -n "$PROXY_PID" ] && kill "$PROXY_PID" 2>/dev/null; wait "$PROXY_PID" 2>/dev/null || true; PROXY_PID=""; }
trap stop_proxy EXIT

for M in $MODELS; do
    OUT="results_v03/exp01/$(basename "$M")"; mkdir -p "$OUT"
    echo "=================== $M ==================="
    if [ ! -f "$OUT/run.done" ]; then
        rm -rf "$OUT/kvop" "$OUT/results.jsonl"
        python -m kv_cartridge.proxy --data-dir "$OUT/kvop" --local-model "$M" --device cuda --port "$PORT" \
            --consolidation-mode manual --promotion-mode auto --distiller-mode keyword > "$OUT/proxy.log" 2>&1 &
        PROXY_PID=$!
        for _ in $(seq 1 720); do
            curl -s -m 3 "$API/models" | grep -q cartridge && break
            kill -0 "$PROXY_PID" 2>/dev/null || { echo "proxy died:"; tail -5 "$OUT/proxy.log"; exit 1; }
            sleep 5
        done
        python benchmarks/exp_v03_layout.py run --base-url "$API" --data-dir "$OUT/kvop" --tokenizer "$M" --out "$OUT"
        stop_proxy
        touch "$OUT/run.done"
    fi
    if [ ! -f "$OUT/profile.done" ]; then
        python benchmarks/profile_ttft.py --data-dir "$OUT/kvop" --scope domain:x01-k15 --model "$M" --reps 25 \
            --warmup 3 --json "$OUT/profile.json" | tee "$OUT/profile.md"
        touch "$OUT/profile.done"
    fi
    python benchmarks/exp_v03_layout.py report --out "$OUT" --profile "$OUT/profile.json" | tail -12
done
tar -czf "$HOME/kvc_exp01_results.tgz" results_v03
sha256sum "$HOME/kvc_exp01_results.tgz"
echo "ALL DONE"
