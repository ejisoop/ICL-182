#!/bin/bash
# §34 stage 1: shift seeds 11-19 (class failed the pilot gate); probe V8 runs + re-probe the 30-run recall arm for acc_gdn3_off.
cd /home/eric/workspace/icl2-mqar
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for pass in 1 2 3; do
  [ $(ls checkpoints/rec_V8_shift/*/final.pt 2>/dev/null | wc -l) -ge 10 ] && break
  ~/.local/bin/eric-headroom >/dev/null || { echo "headroom fail"; exit 1; }
  echo "$(date +%T) pass $pass"
  .venv/bin/python scripts/run_experiments.py --jobs-json configs/rec12_jobs.json --max-gpus 1 --jobs-per-gpu 3 --max-jobs 3 --mem-max 6G --tasks-max 128 --min-free-mib 20000 >> logs/sched_rec12.log 2>&1
done
for i in $(seq 90); do G=$(scripts/idle_gpu.sh); [ -n "$G" ] && break; sleep 120; done
[ -z "$G" ] && { echo "no idle GPU for probe"; exit 1; }
echo "probe on idle GPU $G"
CAP="systemd-run --user --scope -q -p MemoryMax=8G -p TasksMax=128 env CUDA_VISIBLE_DEVICES=$G"
$CAP .venv/bin/python scripts/probe_attention.py --runs checkpoints/rec_V8_shift/* checkpoints/rec_V8_class/* --out results/probe/rec12.csv > logs/probe_rec12.log 2>&1; echo "probe v8 rc=$?"
$CAP .venv/bin/python scripts/probe_attention.py --runs checkpoints/rec_A_conv_k8/* checkpoints/rec_V3_ew/* --out results/probe/rec12_recall.csv > logs/probe_rec12_recall.log 2>&1; echo "probe recall rc=$?"
.venv/bin/python scripts/analyze_rec12.py
