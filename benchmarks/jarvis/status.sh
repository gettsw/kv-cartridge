J=${1:-1336278}
squeue -j "$J" -h -o "%T %M %N %P" 2>/dev/null || true
sacct -j "$J" -n -o State,ExitCode,Elapsed | head -1
echo "--- job log"; tail -15 ~/kvc-bigmodels/kvc_bigmodels_${J}.log 2>/dev/null
for f in ~/kvc-bigmodels/results_big/*/*.proxy.log; do [ -f "$f" ] && { echo "--- $f"; tail -4 "$f"; }; done
