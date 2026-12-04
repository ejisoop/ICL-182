#!/bin/bash
cd /home/eric/workspace/icl2-mqar
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for pass in 1 2 3; do
  [ $(ls checkpoints/rec_V3_ew/*/final.pt 2>/dev/null | wc -l) -ge 20 ] && break
  ~/.local/bin/eric-headroom >/dev/null || { echo "headroom fail"; exit 1; }
  echo "$(date +%T) pass $pass"
  .venv/bin/python scripts/run_experiments.py --jobs-json configs/rec11_jobs.json --max-gpus 1 --jobs-per-gpu 3 --max-jobs 3 --mem-max 6G --tasks-max 128 --min-free-mib 20000 >> logs/sched_rec11.log 2>&1
done
pick() { nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '$2>10000&&$3<50{print $1; exit}'; }
for i in $(seq 60); do G=$(pick); [ -n "$G" ] && break; sleep 120; done
[ -z "$G" ] && { echo "no GPU for probe"; exit 1; }
CAP="systemd-run --user --scope -q -p MemoryMax=8G -p TasksMax=128 env CUDA_VISIBLE_DEVICES=$G"
$CAP .venv/bin/python scripts/probe_attention.py --runs checkpoints/rec_V3_ew/* --out results/probe/rec11.csv > logs/probe_rec11.log 2>&1; echo "probe rc=$?"
$CAP .venv/bin/python scripts/probe_snapshots.py --runs checkpoints/rec_V3_ew/* --out results/probe/rec11_snap.csv > logs/probe_rec11_snap.log 2>&1; echo "snap rc=$?"
.venv/bin/python scripts/analyze_rec11.py
