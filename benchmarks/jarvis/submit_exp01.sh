#!/usr/bin/env bash
# Build an LF bundle of HEAD in WSL, upload to ~/kvc-v03 on JARVIS (fresh dir), submit EXP-v0.3-01.
set -euo pipefail
cd "/mnt/d/Continous Learning/kv_cartridge_repo"
C=$(git -c safe.directory='*' rev-parse --short HEAD)
B=/tmp/kvc_v03.tgz; rm -rf /tmp/kvcb && mkdir -p /tmp/kvcb
git -c safe.directory='*' -c core.autocrlf=false archive HEAD | tar -x -C /tmp/kvcb
echo "$C $(git -c safe.directory='*' log -1 --format=%s)" > /tmp/kvcb/COMMIT.txt
grep -c $'\r' /tmp/kvcb/benchmarks/jarvis/run_exp01.sh && { echo "CRLF in bundle"; exit 1; } || true
tar -czf "$B" -C /tmp/kvcb . && S=$(sha256sum "$B" | cut -c1-64) && echo "bundle $C $S"
scp -q "$B" jarvis-mux:~/kvc_v03.tgz
ssh jarvis-mux bash -s <<EOF
set -e
echo "$S  \$HOME/kvc_v03.tgz" | sha256sum -c -
rm -rf ~/kvc-v03 && mkdir -p ~/kvc-v03 && tar xzf ~/kvc_v03.tgz -C ~/kvc-v03 && cd ~/kvc-v03 && cat COMMIT.txt
J=\$(sbatch --parsable --propagate=NONE --partition=gpu-h200,gpu-h100sxm,gpu-h100 \
    --mail-type=BEGIN,END,FAIL --mail-user=wgetts@stevens.edu benchmarks/jarvis/run_exp01.sh)
echo "submitted job \$J"; sleep 5; squeue --start -j \$J -o "%i %P %T %S %R"
EOF
