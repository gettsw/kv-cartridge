echo "== quota"; (quota -s 2>/dev/null || true) | tail -4
echo "== home df"; df -h "$HOME" | tail -1
echo "== HF cache"; du -sh "${HF_HOME:-$HOME/.cache/huggingface}" 2>/dev/null; ls "${HF_HOME:-$HOME/.cache/huggingface}/hub" 2>/dev/null | grep -i qwen
echo "== scratch"; ls -d /scratch/$(whoami) /mmfs1/scratch/$(whoami) 2>/dev/null
echo "== queue"; squeue -u $(whoami) -o "%i %j %T %M %L %R"
echo "== h100"; sinfo -p gpu-h100 -o "%P %l %D %t %G" 2>/dev/null
echo "== existing"; ls -d ~/kvc-bigmodels 2>/dev/null || echo none; ls -d ~/exp7-env && ~/exp7-env/bin/python -c "import torch, transformers; print(torch.__version__, transformers.__version__)" 2>&1 | tail -1
