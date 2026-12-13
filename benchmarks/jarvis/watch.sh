#!/usr/bin/env bash
# Poll job $1 on JARVIS via jarvis-mux; print only new state changes and new milestone/error log lines.
J=$1; last=""; seen=0
PAT='^Node:|^mem:|^local disk|^=+ .* =+$|## Gate|passed|failed|Traceback|Error|mmap|copying|proxy died|not ready|e2e smoke|ALL DONE|timeout:'
while true; do
    st=$(ssh -o BatchMode=yes jarvis-mux "squeue -h -j $J -o '%T %M %R' 2>/dev/null" 2>/dev/null)
    [ -z "$st" ] && st="FINISHED"
    s1=${st%% *}
    [ "$s1" != "$last" ] && { echo "job $J: $st"; last=$s1; }
    lines=$(ssh -o BatchMode=yes jarvis-mux "grep -nE '$PAT' ~/kvc-bigmodels/kvc_bigmodels_${J}.log 2>/dev/null" 2>/dev/null)
    n=$(printf '%s\n' "$lines" | grep -c . )
    if [ "$n" -gt "$seen" ]; then printf '%s\n' "$lines" | tail -n $((n - seen)); seen=$n; fi
    [ "$s1" = "FINISHED" ] && exit 0
    sleep 120
done
