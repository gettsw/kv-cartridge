J=${1:-1336267}
echo "== slurm estimate"; squeue --start -j "$J" -o "%i %T %S %R"
echo "== h100 partition jobs by state"; squeue -p gpu-h100 -h -o "%T" | sort | uniq -c
echo "== running h100 jobs: time left, gres"; squeue -p gpu-h100 -h -t R -o "%L %b %N" | sort
echo "== pending ahead (priority)"; squeue -p gpu-h100 -h -t PD -o "%Q %i %b %R" | sort -rn | head -10
echo "== my priority / fairshare"; sprio -j "$J" 2>/dev/null | tail -1; sshare -u "$(whoami)" -o FairShare -n 2>/dev/null | tail -1
