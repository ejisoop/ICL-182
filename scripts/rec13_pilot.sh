#!/bin/bash
# §34b stage 0: 3 seeds x {class, shift} at 20k steps; gate = all 3 >= 0.50 at primary load (class N32, shift N8).
cd /home/eric/workspace/icl2-mqar
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for pass in 1 2 3; do
  [ $(ls checkpoints/rec_V8b_*/hybrid_middle_s1[012]/final.pt 2>/dev/null | wc -l) -ge 6 ] && break
  ~/.local/bin/eric-headroom >/dev/null || { echo "headroom fail"; exit 1; }
  echo "$(date +%T) pass $pass"
  .venv/bin/python scripts/run_experiments.py --jobs-json configs/rec13_pilot_jobs.json --max-gpus 1 --jobs-per-gpu 3 --max-jobs 3 --mem-max 6G --tasks-max 128 --min-free-mib 20000 >> logs/sched_rec13.log 2>&1
done
.venv/bin/python - <<'PY'
import json
from pathlib import Path
for v, n in {"class": 32, "shift": 8}.items():
    accs = []
    for s in (10, 11, 12):
        f = Path(f"checkpoints/rec_V8b_{v}/hybrid_middle_s{s}/train_log.jsonl")
        ev = [json.loads(l) for l in open(f) if f'"val_acc_n{n}"' in l] if f.exists() else []
        a = ev[-1][f"val_acc_n{n}"] if ev else float("nan"); accs.append(a)
        print(f"{v} s{s}: " + " ".join(f"{e['step']//1000}k:{e[f'val_acc_n{n}']:.2f}" for e in ev[3::4]))
    print(f"{v}: final val acc @N{n} = {[round(a, 3) for a in accs]} -> gate {'PASS' if all(a >= 0.5 for a in accs) else 'FAIL'}")
PY
