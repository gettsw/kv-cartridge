set -e
D="/mnt/d/Continous Learning/kv_cartridge_repo/results_v03_dl"
S=$(ssh -n jarvis-mux "sha256sum ~/kvc_sweep_results.tgz | cut -c1-64")
scp -q jarvis-mux:~/kvc_sweep_results.tgz "$D/"
cd "$D" && echo "$S  kvc_sweep_results.tgz" | sha256sum -c - && tar xzf kvc_sweep_results.tgz && ls results_v03/sweep
