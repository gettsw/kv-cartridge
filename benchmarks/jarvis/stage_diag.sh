set -e
cd "/mnt/d/Continous Learning/kv_cartridge_repo"
C=$(git rev-parse --short HEAD 2>/dev/null || echo "$1")
rm -rf /tmp/kvc_up && mkdir -p /tmp/kvc_up
for f in benchmarks/jarvis/run_bigmodels.sh benchmarks/profile_ttft.py kv_cartridge/proxy.py; do
  tr -d '\r' < "$f" > "/tmp/kvc_up/$(basename "$f")"
done
bash -n /tmp/kvc_up/run_bigmodels.sh
echo "$C RLIMIT_DATA fix: --propagate=NONE" > /tmp/kvc_up/COMMIT.txt
cat > /tmp/kvc_up/go.sh <<'EOF'
set -e
cd ~/kvc-bigmodels
mv /tmp/kvc_up/run_bigmodels.sh benchmarks/jarvis/; mv /tmp/kvc_up/profile_ttft.py benchmarks/
mv /tmp/kvc_up/proxy.py kv_cartridge/; mv /tmp/kvc_up/COMMIT.txt .
cat COMMIT.txt
rm -rf results_big/Qwen2.5-32B-Instruct
J=$(sbatch --parsable --propagate=NONE --partition=gpu-h200,gpu-h100sxm,gpu-h100 --mem=200G \
    --export=ALL,MODELS=Qwen/Qwen2.5-32B-Instruct --mail-type=BEGIN,END,FAIL --mail-user=wgetts@stevens.edu \
    benchmarks/jarvis/run_bigmodels.sh)
echo "submitted job $J"
sleep 5
squeue --start -j "$J" -o "%i %P %T %S %R"
EOF
ssh -n jarvis-mux 'rm -rf /tmp/kvc_up; mkdir -p /tmp/kvc_up'
scp -q /tmp/kvc_up/run_bigmodels.sh /tmp/kvc_up/profile_ttft.py /tmp/kvc_up/proxy.py /tmp/kvc_up/COMMIT.txt jarvis-mux:/tmp/kvc_up/
ssh jarvis-mux bash -s < /tmp/kvc_up/go.sh
