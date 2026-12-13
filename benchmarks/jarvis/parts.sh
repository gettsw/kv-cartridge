J=1336267
scontrol update JobId=$J Partition=gpu-h200,gpu-h100,gpu-h100sxm
scontrol show job $J | grep -oE "Partition=[^ ]+|JobState=[^ ]+|Reason=[^ ]+|Priority=[^ ]+"
sleep 3
squeue --start -j $J -o "%i %P %T %S %R"
