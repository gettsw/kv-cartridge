#!/usr/bin/env bash
# Poll job $1 on JARVIS via jarvis-mux; print only new state changes and new milestone/error log lines.
J=$1; LOG=${2:-"~/kvc-bigmodels/kvc_bigmodels_${J}.log"}; last=""; seen=0
PAT='^Node:|^Commit:|^mem:|^=+ .* =+$|## Gate|passed|failed|Traceback|Error|mmap|proxy died|not ready|e2e smoke|ALL DONE|timeout:|^- \*\*|^done:'
while true; do
    st=$(ssh -o BatchMode=yes jarvis-mux "squeue -h -j $J -o '%T %M %R' 2>/dev/null" 2>/dev/null)
    [ -z "$st" ] && st="FINISHED"
    s1=${st%% *}
    [ "$s1" != "$last" ] && { echo "job $J: $st"; last=$s1; }
    lines=$(ssh -n -o BatchMode=yes jarvis-mux "grep -nE '$PAT' $LOG 2>/dev/null" 2>/dev/null)
    n=$(printf '%s\n' "$lines" | grep -c . )
    if [ "$n" -gt "$seen" ]; then printf '%s\n' "$lines" | tail -n $((n - seen)); seen=$n; fi
    [ "$s1" = "FINISHED" ] && exit 0
    sleep 120
done
