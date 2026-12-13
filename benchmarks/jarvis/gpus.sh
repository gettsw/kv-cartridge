echo "== GPU partitions: limit, nodes, state, gres"
sinfo -h -o "%P|%l|%D|%t|%G" | grep -i gpu | sort
echo "== per partition: idle GPUs now (node: total gres / allocated)"
for p in $(sinfo -h -o "%P" | grep -i gpu | tr -d '*' | sort -u); do
  printf '%s: ' "$p"
  sinfo -h -p "$p" -N -O "NodeList:12,Gres:30,GresUsed:40,StateCompact:8" 2>/dev/null | awk '{printf "[%s %s used=%s %s] ", $1, $2, $3, $4}'
  echo
done
echo "== pending / running jobs per GPU partition"
for p in $(sinfo -h -o "%P" | grep -i gpu | tr -d '*' | sort -u); do
  echo "$p pending=$(squeue -h -p $p -t PD | wc -l) running=$(squeue -h -p $p -t R | wc -l)"
done
echo "== can I submit there (test-only start estimates, 1 GPU, 8h, 96G)"
for p in $(sinfo -h -o "%P" | grep -i gpu | tr -d '*' | sort -u); do
  printf '%s: ' "$p"
  sbatch --test-only -p "$p" --gres=gpu:1 --cpus-per-task=8 --mem=96G --time=08:00:00 --wrap=hostname 2>&1 | tail -1
done
