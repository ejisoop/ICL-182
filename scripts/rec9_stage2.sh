#!/bin/bash
cd /home/eric/workspace/icl2-mqar
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
while pgrep -f "rec8_after7.sh|rec8_jobs.json" >/dev/null; do sleep 60; done
for pass in 1 2 3; do
  [ $(ls checkpoints/rec_V4s2_*/*/final.pt 2>/dev/null | wc -l) -ge 16 ] && break
  ~/.local/bin/eric-headroom >/dev/null || { echo "headroom fail"; exit 1; }
  echo "$(date +%T) pass $pass"
  .venv/bin/python scripts/run_experiments.py --jobs-json configs/rec9_jobs.json --max-gpus 1 --jobs-per-gpu 3 --max-jobs 3 --mem-max 6G --tasks-max 128 --min-free-mib 20000 >> logs/sched_rec9.log 2>&1
done
pick() { nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '$2>10000&&$3<50{print $1; exit}'; }
for i in $(seq 60); do G=$(pick); [ -n "$G" ] && break; sleep 120; done
[ -z "$G" ] && { echo "no GPU for probe"; exit 1; }
systemd-run --user --scope -q -p MemoryMax=8G -p TasksMax=128 env CUDA_VISIBLE_DEVICES=$G .venv/bin/python scripts/probe_attention.py --runs checkpoints/rec_V4s2_*/* --out results/probe/rec9.csv > logs/probe_rec9.log 2>&1; echo "probe rc=$?"
.venv/bin/python - <<'PY'
import pandas as pd, scipy.stats as st, numpy as np
def load(p):
    d = pd.read_csv(p); d = d[d.n == 128].copy(); d["drop"] = (d.acc - d.acc_attn_off) * 100; d["rec"] = d["drop"] >= 20
    d["mixer"] = d.run_dir.str.extract(r"rec_V4s?2?_(deltanet_k8|gla_k16)")[0]; return d
F, C = load("results/probe/rec9.csv"), load("results/probe/rec8.csv")
L = ["# §30 stage 2: recurrent mixer frozen for 2k of 5k steps", ""]; ps = {}
for m in ("deltanet_k8", "gla_k16"):
    f = F[F.mixer == m].set_index("seed"); c = C[C.mixer == m].set_index("seed"); s = f.index.intersection(c.index)
    b = int((f.loc[s, "rec"] & ~c.loc[s, "rec"]).sum()); cc = int((~f.loc[s, "rec"] & c.loc[s, "rec"]).sum())
    ps[m] = st.binomtest(b, b + cc, 0.5, alternative="greater").pvalue if b + cc else 1.0
    L += [f"{m}: freeze recruited {int(f.rec.sum())}/{len(f)} vs control {int(c.loc[s,'rec'].sum())}/{len(s)}; discordant {b}:{cc}; McNemar one-sided p = {ps[m]:.4f}",
          f.reset_index()[["seed", "acc", "acc_attn_off", "drop"]].round(2).to_string(index=False), ""]
o = np.argsort(list(ps.values())); k = list(ps); adj = {}; run = 0
for i, j in enumerate(o): run = max(run, min(1, (2 - i) * ps[k[j]])); adj[k[j]] = run
L += [f"Holm: " + ", ".join(f"{m} {adj[m]:.4f} -> {'SUPPORTED' if adj[m] < 0.05 else 'NOT SUPPORTED'}" for m in k)]
open("results/rec9_summary.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
PY
