#!/bin/bash
# §24 readout then §25/§26 launch. One scheduler at a time.
cd /home/eric/workspace/icl2-mqar
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while kill -0 3773693 2>/dev/null; do sleep 60; done
echo "$(date +%T) §24 scheduler done"
pick() { nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | awk -F', ' '($1==6||$1==0)&&$2>12000{print $1; exit}'; }
for i in 1 2 3 4 5 6; do G=$(pick); [ -n "$G" ] && break; sleep 300; done
[ -z "$G" ] && { echo "no GPU free"; exit 1; }
~/.local/bin/eric-headroom >/dev/null || { echo "headroom check failed"; exit 1; }
RUN="systemd-run --user --scope -q -p MemoryMax=8G -p TasksMax=128 env CUDA_VISIBLE_DEVICES=$G"
$RUN .venv/bin/python scripts/probe_attention.py --runs checkpoints/rec_R_conv_k8_10k/* checkpoints/rec_G_conv_k8_10k_freeze/* checkpoints/rec_G64_conv_k64_freeze/* --out results/probe/rec3.csv > logs/probe_rec3.log 2>&1
echo "$(date +%T) probe rc=$?"
$RUN .venv/bin/python /tmp/claude-1013/-home-eric-workspace-icl2/4140b5f2-b7c0-4d64-935d-dc23c153bcbf/scratchpad/freeze_attn_check.py > logs/freeze_attn_check.log 2>&1
cat logs/freeze_attn_check.log
grep -q "ATTN unchanged: True" logs/freeze_attn_check.log && grep -q "GDN changed: True" logs/freeze_attn_check.log || { echo "freeze check FAILED; not launching"; exit 1; }
~/.local/bin/eric-headroom >/dev/null || { echo "headroom check failed"; exit 1; }
echo "$(date +%T) launching rec4 scheduler"
exec .venv/bin/python scripts/run_experiments.py --jobs-json configs/rec4_jobs.json --max-gpus 2 --jobs-per-gpu 3 --max-jobs 6 --mem-max 6G --tasks-max 128 --min-free-mib 20000 > logs/sched_rec4.log 2>&1
