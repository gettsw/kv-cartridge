#!/usr/bin/env bash
# GPU smoke test for the docker compose deployment (run from the repo root after `docker compose up -d`).
# Checks: CUDA inside the container, teach -> consolidate -> approve -> signed cartridge, cartridge-mode chat,
# 1-byte tamper on the /data volume -> 503, restore -> 200.
set -euo pipefail
API=http://127.0.0.1:8000/v1
SCOPE=project:docker-smoke
for _ in $(seq 1 120); do curl -s -m 3 $API/models | grep -q cartridge && break; sleep 5; done  # model load
MODEL=$(curl -s $API/models | python3 -c 'import json,sys; print([m["id"] for m in json.load(sys.stdin)["data"] if m["id"].startswith("cartridge:")][0])')
ex() { docker compose exec -T kvop "$@"; }
chat() {  # prints HTTP status and the first 100 chars of the reply
  curl -s -o /tmp/r.json -w '%{http_code}' $API/chat/completions -H 'content-type: application/json' -H "X-KV-Scope: $SCOPE" \
    -d "{\"model\":\"$MODEL\",\"max_tokens\":40,\"messages\":[{\"role\":\"user\",\"content\":\"$1\"}]}"
  echo " $(head -c 160 /tmp/r.json)"
}

echo "== CUDA in container"
ex python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))'
echo "== model: $MODEL"
echo "== teach (3 turns)"
for i in 1 2 3; do chat "From now on, always answer in exactly three bullet points. What is $i plus $i?"; done
sleep 2
echo "== consolidate"
curl -s -X POST $API/operator/consolidate -H 'content-type: application/json' -d "{\"scope\":\"$SCOPE\"}"; echo
RID=$(curl -s "$API/operator/staging?scope=$SCOPE" | python3 -c 'import json,sys; r=json.load(sys.stdin)["rules"]; print(r[0]["id"] if r else ""); [print(x["text"], file=sys.stderr) for x in r]')
[ -n "$RID" ] || { echo "FAIL: nothing staged"; exit 1; }
echo "== approve $RID"
curl -s -X POST "$API/operator/staging/$RID/approve"; echo
CID=$(curl -s "$API/operator/cartridges?scope=$SCOPE" | python3 -c 'import json,sys; c=[x for x in json.load(sys.stdin)["cartridges"] if x["state"]=="ACTIVE"]; print(c[0]["cartridge_id"]); print(c[0], file=sys.stderr)')
echo "== chat with cartridge (expect 200)"
chat "Name a fruit."
echo "== tamper 1 byte of /data/artifacts/$CID.safetensors (expect 503)"
ex python - "$CID" <<'EOF'
import shutil, sys
p = f"/data/artifacts/{sys.argv[1]}.safetensors"
shutil.copy(p, p + ".bak")
b = bytearray(open(p, "rb").read()); b[len(b) // 2] ^= 1; open(p, "wb").write(bytes(b))
EOF
chat "Name a fruit."
echo "== restore (expect 200)"
ex python -c "import shutil,sys; p='/data/artifacts/$CID.safetensors'; shutil.move(p+'.bak', p)"
chat "Name a fruit."
