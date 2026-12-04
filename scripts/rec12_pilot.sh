#!/bin/bash
# §34 stage 0: V8 pilot (class, shift; seed 10). Fully idle GPUs only (run_experiments refuses occupied GPUs).
cd /home/eric/workspace/icl2-mqar
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for pass in 1 2 3; do
  [ $(ls checkpoints/rec_V8_*/hybrid_middle_s10/final.pt 2>/dev/null | wc -l) -ge 2 ] && break
  ~/.local/bin/eric-headroom >/dev/null || { echo "headroom fail"; exit 1; }
  echo "$(date +%T) pass $pass"
  .venv/bin/python scripts/run_experiments.py --jobs-json configs/rec12_pilot_jobs.json --max-gpus 1 --jobs-per-gpu 2 --max-jobs 2 --mem-max 6G --tasks-max 128 --min-free-mib 20000 >> logs/sched_rec12.log 2>&1
done
.venv/bin/python - <<'PY'
import json
from pathlib import Path
primary = {"class": 64, "shift": 8}
for v, n in primary.items():
    f = Path(f"checkpoints/rec_V8_{v}/hybrid_middle_s10/train_log.jsonl")
    if not f.exists(): print(f"{v}: MISSING"); continue
    ev = [json.loads(l) for l in open(f) if "val_acc_n4" in l or f"val_acc_n{n}" in l]
    last = ev[-1]; acc = last[f"val_acc_n{n}"]
    curve = " ".join(f"{e['step']}:{e[f'val_acc_n{n}']:.2f}" for e in ev)
    print(f"{v}: val acc @N{n} step {last['step']} = {acc:.3f} -> gate {'PASS' if acc >= 0.5 else 'FAIL'}\n   curve {curve}")
    print("   all loads:", {k: round(x, 3) for k, x in last.items() if k.startswith("val_acc")})
PY
