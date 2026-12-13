#!/usr/bin/env bash
#SBATCH --job-name=kvc-exp01-prof
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=00:45:00
#SBATCH --output=kvc_exp01_prof_%j.log
# Re-profile EXP-v0.3-01 latency only (adherence results unchanged). The first profile alternated prefix and prefix0
# while the engine kept ONE prefix cache, so every prefix call recomputed head KV + RoPE (inflated cache_ms).
# Uses the cartridges already compiled by job 1336756. Submit with  sbatch --propagate=NONE
module load python/3.11.10
unset PYTHONHOME
set -euo pipefail
ulimit -d unlimited 2>/dev/null || true
source "$HOME/exp7-env/bin/activate"
echo "Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "Commit: $(cat COMMIT.txt 2>/dev/null || echo unknown)"
python -m pytest tests/curation/test_consolidation_store.py -q -p no:cacheprovider 2>&1 | tail -1
for M in Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-14B-Instruct; do
    OUT="results_v03/exp01/$(basename "$M")"
    echo "=================== $M ==================="
    [ -f "$OUT/profile.json" ] && mv "$OUT/profile.json" "$OUT/profile_v1_recompute_bug.json"
    python benchmarks/profile_ttft.py --data-dir "$OUT/kvop" --scope domain:x01-k15 --model "$M" --reps 25 \
        --warmup 3 --json "$OUT/profile.json" | tee "$OUT/profile.md"
    python benchmarks/exp_v03_layout.py report --out "$OUT" --profile "$OUT/profile.json" | tail -14
done
tar -czf "$HOME/kvc_exp01_results.tgz" results_v03
sha256sum "$HOME/kvc_exp01_results.tgz"
echo "ALL DONE"
