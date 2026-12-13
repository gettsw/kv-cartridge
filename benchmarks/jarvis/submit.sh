set -e
echo "314c94906d25dff519fbcf63e44cea02f52a4342f3d3eac68fa72b049ce160d0  $HOME/kvc_bigmodels.tgz" | sha256sum -c -
rm -rf ~/kvc-bigmodels && mkdir -p ~/kvc-bigmodels && tar xzf ~/kvc_bigmodels.tgz -C ~/kvc-bigmodels && cd ~/kvc-bigmodels
cat COMMIT.txt
J=$(sbatch --parsable --partition=gpu-h200,gpu-h100,gpu-h100sxm --mail-type=BEGIN,END,FAIL \
    --mail-user=wgetts@stevens.edu benchmarks/jarvis/run_bigmodels.sh)
echo "submitted job $J"
sleep 5
squeue -j "$J" -o "%i %P %T %M %R"
