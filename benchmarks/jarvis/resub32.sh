set -e
cd ~/kvc-bigmodels
mv /tmp/kvc_up/diag_load32.py /tmp/kvc_up/diag_load32.sh benchmarks/jarvis/
J=$(sbatch --parsable --partition=gpu-h200,gpu-h100sxm,gpu-h100 --mail-type=END,FAIL \
    --mail-user=wgetts@stevens.edu benchmarks/jarvis/diag_load32.sh)
echo "submitted diag job $J"
sleep 5
squeue --start -j "$J" -o "%i %P %T %S %R"
