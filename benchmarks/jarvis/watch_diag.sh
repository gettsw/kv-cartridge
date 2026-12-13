#!/usr/bin/env bash
# Wait for diag job $1 to finish, then print its log once.
J=$1; last=""
while true; do
    st=$(ssh -n -o BatchMode=yes jarvis-mux "squeue -h -j $J -o '%T %M %N' 2>/dev/null" 2>/dev/null)
    s1=${st%% *}; [ -z "$st" ] && s1=FINISHED
    [ "$s1" != "$last" ] && { echo "diag job $J: ${st:-FINISHED}"; last=$s1; }
    if [ "$s1" = FINISHED ]; then
        ssh -n jarvis-mux "cat ~/kvc-bigmodels/kvc_diag32_${J}.log" 2>/dev/null | grep -vE "Loading weights|DEBUG"
        exit 0
    fi
    sleep 60
done
