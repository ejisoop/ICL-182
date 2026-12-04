#!/bin/bash
cd /home/eric/workspace/icl2-mqar
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while pgrep -f "rec7_after6.sh|rec6_finish.sh|rec7_jobs.json|rec6_jobs.json" >/dev/null; do sleep 60; done
for pass in 1 2 3; do
  [ $(ls checkpoints/rec_V4_*/*/final.pt 2>/dev/null | wc -l) -ge 16 ] && break
  ~/.local/bin/eric-headroom >/dev/null || { echo "headroom fail"; exit 1; }
  echo "$(date +%T) pass $pass"
  .venv/bin/python scripts/run_experiments.py --jobs-json configs/rec8_jobs.json --max-gpus 1 --jobs-per-gpu 3 --max-jobs 3 --mem-max 6G --tasks-max 128 --min-free-mib 20000 >> logs/sched_rec8.log 2>&1
done
pick() { nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '$2>10000&&$3<50{print $1; exit}'; }
for i in $(seq 60); do G=$(pick); [ -n "$G" ] && break; sleep 120; done
[ -z "$G" ] && { echo "no GPU for probe"; exit 1; }
systemd-run --user --scope -q -p MemoryMax=8G -p TasksMax=128 env CUDA_VISIBLE_DEVICES=$G .venv/bin/python scripts/probe_attention.py --runs checkpoints/rec_V4_*/* --out results/probe/rec8.csv > logs/probe_rec8.log 2>&1; echo "probe rc=$?"
.venv/bin/python - <<'PY'
import numpy as np, pandas as pd
d = pd.read_csv("results/probe/rec8.csv"); d = d[d.n == 128].copy(); d["drop"] = (d.acc - d.acc_attn_off) * 100
d["mixer"] = d.run_dir.str.extract(r"rec_V4_(\w+)/")[0]
L = ["# §30 stage 1: race beyond GDN", ""]
for m, g in d.groupby("mixer"):
    k, n = int((g["drop"] >= 20).sum()), len(g); bi = ((g["drop"] <= 5) | (g["drop"] >= 50)).mean()
    race = k >= 1 and k <= n - 1 and bi >= 0.8
    L += [f"{m}: recruited {k}/{n}; bimodal {bi:.0%}; race-like: {race}; stage 2: {'yes' if (race or k == 0) else 'no'}",
          g[["seed", "acc", "drop"]].round(2).to_string(index=False), ""]
open("results/rec8_summary.md", "w").write("\n".join(L)); print("\n".join(L))
PY
