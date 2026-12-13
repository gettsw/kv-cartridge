sinfo -h -p gpu-h200,gpu-h100,gpu-h100sxm -N -o "%P %N %m %G" | sort -u
sacct -j 1336278 -n -o JobID,MaxRSS,MaxVMSize,ReqMem,State | head -4
ls ~/kvc-bigmodels/results_big/*/ ; du -sh ~/.cache/huggingface/hub/models--Qwen--Qwen2.5-32B-Instruct 2>/dev/null
