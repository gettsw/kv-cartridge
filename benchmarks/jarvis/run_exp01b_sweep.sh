#!/usr/bin/env bash
#SBATCH --job-name=kvc-sweep
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=01:30:00
#SBATCH --output=kvc_sweep_%j.log
# EXP-v0.3-01b latency-only crossover sweep (K15/K40/K100/MCP4k) on Qwen2.5 7B, 14B, 32B. Submit with
#   sbatch --propagate=NONE   (JARVIS limits.conf caps RLIMIT_DATA at ~62 GB; 32B needs more)
module load python/3.11.10
unset PYTHONHOME
set -euo pipefail
ulimit -d unlimited 2>/dev/null || true
source "$HOME/exp7-env/bin/activate"
echo "Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "Commit: $(cat COMMIT.txt 2>/dev/null || echo unknown) | RLIMIT_DATA=$(ulimit -d)"
python -c "import torch; print('sdpa backends: flash', torch.backends.cuda.flash_sdp_enabled(), 'mem_eff', torch.backends.cuda.mem_efficient_sdp_enabled())"
mkdir -p results_v03/sweep
for M in ${MODELS:-Qwen/Qwen2.5-7B-Instruct Qwen/Qwen2.5-14B-Instruct Qwen/Qwen2.5-32B-Instruct}; do
    T=$(basename "$M")
    echo "=================== $M ==================="
    [ -f "results_v03/sweep/$T.json" ] && continue
    python benchmarks/exp_v03_sweep.py --model "$M" --reps 25 --warmup 3 --json "results_v03/sweep/$T.json" \
        2>&1 | grep -vE "Loading weights|warn" | tee "results_v03/sweep/$T.md"
done
tar -czf "$HOME/kvc_sweep_results.tgz" results_v03/sweep
sha256sum "$HOME/kvc_sweep_results.tgz"
echo "ALL DONE"
