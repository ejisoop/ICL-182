#!/bin/bash
# Wait for >=20 GB free on GPU 2 or 6 (eric's), run the 3 missing §20 test evals there, then restart one scheduler.
cd /home/eric/workspace/icl2-mqar
for s in 1 2 4; do
  while :; do
    for g in 2 6; do
      free=$(nvidia-smi -i $g --query-gpu=memory.free --format=csv,noheader,nounits)
      [ "$free" -gt 20000 ] && break 2
    done
    sleep 30
  done
  ~/.local/bin/eric-headroom >/dev/null || { echo "headroom fail"; exit 1; }
  echo "$(date +%T) eval s$s on GPU $g (free $free)"
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=1 systemd-run --user --scope -q -p MemoryMax=6G -p TasksMax=128 \
    .venv/bin/python scripts/evaluate_mqar.py --run checkpoints/mqar_conf_k8_aconv/hybrid_middle_s$s --raw-dir results/raw_mqar_conf_k8_aconv 2>&1 | grep -v Warn | tail -1
done
~/.local/bin/eric-headroom >/dev/null || { echo "headroom fail"; exit 1; }
echo "$(date +%T) starting scheduler"
exec .venv/bin/python scripts/run_experiments.py --jobs-json configs/rec_plus_aconv6_jobs.json --max-gpus 2 --jobs-per-gpu 3 --max-jobs 6 --mem-max 6G --tasks-max 128 --min-free-mib 20000
