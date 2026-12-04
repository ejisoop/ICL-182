#!/bin/bash
# after §28 finishes (its finish chain exits), run §29 on one GPU, then probe + summary
cd /home/eric/workspace/icl2-mqar
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while pgrep -f "rec6_finish.sh|rec6_jobs.json|probe_attention.py --runs checkpoints/rec_V5" >/dev/null; do sleep 60; done
for pass in 1 2 3; do
  [ $(ls checkpoints/rec_V9_k64_gdn_off/*/final.pt 2>/dev/null | wc -l) -ge 5 ] && break
  ~/.local/bin/eric-headroom >/dev/null || { echo "headroom fail"; exit 1; }
  echo "$(date +%T) pass $pass"
  .venv/bin/python scripts/run_experiments.py --jobs-json configs/rec7_jobs.json --max-gpus 1 --jobs-per-gpu 3 --max-jobs 3 --mem-max 6G --tasks-max 128 --min-free-mib 20000 >> logs/sched_rec7.log 2>&1
done
pick() { nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '$2>10000&&$3<50{print $1; exit}'; }
for i in $(seq 60); do G=$(pick); [ -n "$G" ] && break; sleep 120; done
[ -z "$G" ] && { echo "no GPU for probe"; exit 1; }
systemd-run --user --scope -q -p MemoryMax=8G -p TasksMax=128 env CUDA_VISIBLE_DEVICES=$G .venv/bin/python scripts/probe_attention.py --runs checkpoints/rec_V9_k64_gdn_off/* --out results/probe/rec7.csv > logs/probe_rec7.log 2>&1; echo "probe rc=$?"
.venv/bin/python - <<'PY'
import pandas as pd, scipy.stats as st
d = pd.read_csv("results/probe/rec7.csv"); d = d[d.n == 128]; d["drop"] = (d.acc - d.acc_attn_off) * 100
k = int((d["drop"] >= 20).sum()); n = len(d)
p = st.fisher_exact([[5, 0], [k, n - k]], alternative="greater")[1]
v = "untrained wide GDN suppresses" if (p < 0.05 or k <= 2) else "needs a training GDN" if k >= 4 else "inconclusive"
s = f"§29 k64 GDN-off: {k}/{n} recruited (k8 GDN-off 5/5); S1 Fisher one-sided p = {p:.4f} -> {v}\n" + d[["seed", "acc", "drop"]].round(2).to_string(index=False)
open("results/rec7_summary.md", "w").write(s + "\n"); print(s)
PY
