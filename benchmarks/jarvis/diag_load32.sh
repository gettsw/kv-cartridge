#!/usr/bin/env bash
#SBATCH --job-name=kvc-diag32
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=00:30:00
#SBATCH --output=kvc_diag32_%j.log
module load python/3.11.10
unset PYTHONHOME
set -uo pipefail
source "$HOME/exp7-env/bin/activate"
echo "Node: $(hostname) | GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
# each variant in its own process so one failure cannot poison the next
for v in cuda_mmap cpu_then_cuda cuda_nommap; do
    python benchmarks/jarvis/diag_load32.py "$v" 2>&1 | grep -E "^\[|max_map_count|cgroup" || echo "[$v] process died"
done
