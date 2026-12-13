set -e
J=1336328
ssh -n jarvis-mux "sacct -j $J -n -P -o JobID,State,Elapsed,MaxRSS | head -2; grep -E 'ALL DONE|e2e smoke|Traceback|proxy died' ~/kvc-bigmodels/kvc_bigmodels_$J.log; ls ~/kvc-bigmodels/results_big/Qwen2.5-32B-Instruct/; sha256sum ~/kvc_bigmodels_results.tgz"
D="/mnt/d/Continous Learning/kv_cartridge_repo/results_big_dl"
mkdir -p "$D" && scp -q jarvis-mux:~/kvc_bigmodels_results.tgz "$D/" && cd "$D" && sha256sum kvc_bigmodels_results.tgz && tar xzf kvc_bigmodels_results.tgz && ls results_big
