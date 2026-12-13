#!/usr/bin/env bash
# EXP-v0.3-02 on WSL's native ext4 (Linux inotify + memfd). Copies the largest K=15 cartridge per model first.
set -euo pipefail
REPO="/mnt/d/Continous Learning/kv_cartridge_repo"
V=~/.venvs/kvc-exp02   # system python has no venv/pip; uv is installed in ~/.local/bin
[ -x "$V/bin/python" ] || ~/.local/bin/uv venv -q "$V"
VIRTUAL_ENV="$V" ~/.local/bin/uv pip install -q blake3
"$V/bin/python" -c "import blake3; print('blake3', blake3.__version__)"
W=~/kvc-exp02; mkdir -p "$W"
for m in 7B 14B 32B; do
  f=$(ls -S "$REPO"/results_big_dl/results_big/Qwen2.5-$m-Instruct/eval/artifacts/*.safetensors | head -1)
  cp "$f" "$W/$m.safetensors"
done
echo "fs: $(df -T "$W" | tail -1 | awk '{print $2}') | cpu: $(nproc) cores | $(uname -r)"
tr -d '\r' < "$REPO/benchmarks/exp_v03_integrity.py" > "$W/exp_v03_integrity.py"
cd "$W"   # TMPDIR for the fault matrix stays on ext4 too
TMPDIR="$W" "$V/bin/python" exp_v03_integrity.py --reqs 100 --json "$W/exp02_wsl.json" \
  --files 7B="$W/7B.safetensors" 14B="$W/14B.safetensors" 32B="$W/32B.safetensors"
cp "$W/exp02_wsl.json" "$REPO/results_big_dl/exp02_wsl.json"
