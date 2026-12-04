#!/bin/bash
cd /home/eric/workspace/icl2-mqar
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for pass in 1 2 3; do
  [ $(ls checkpoints/rec_V10_*/*/final.pt 2>/dev/null | wc -l) -ge 16 ] && break
  ~/.local/bin/eric-headroom >/dev/null || { echo "headroom fail"; exit 1; }
  echo "$(date +%T) pass $pass"
  .venv/bin/python scripts/run_experiments.py --jobs-json configs/rec10_jobs.json --max-gpus 1 --jobs-per-gpu 3 --max-jobs 3 --mem-max 6G --tasks-max 128 --min-free-mib 20000 >> logs/sched_rec10.log 2>&1
done
pick() { nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits | awk -F', ' '$2>10000&&$3<50{print $1; exit}'; }
for i in $(seq 60); do G=$(pick); [ -n "$G" ] && break; sleep 120; done
[ -z "$G" ] && { echo "no GPU for probe"; exit 1; }
systemd-run --user --scope -q -p MemoryMax=8G -p TasksMax=128 env CUDA_VISIBLE_DEVICES=$G .venv/bin/python scripts/probe_attention.py --runs checkpoints/rec_V10_*/* --out results/probe/rec10.csv > logs/probe_rec10.log 2>&1; echo "probe rc=$?"
.venv/bin/python - <<'PY'
import pandas as pd, scipy.stats as st
def load(p):
    d = pd.read_csv(p); d = d[d.n == 128].copy(); d["drop"] = (d.acc - d.acc_attn_off) * 100; d["rec"] = d["drop"] >= 20; return d
N = load("results/probe/rec10.csv"); O = pd.concat([load("results/probe/rec8.csv"), load("results/probe/rec9.csv")])
arms = {"U1 S-F vs DeltaNet freeze": ("rec_V10_deltanet_k8_os015_freeze/", "rec_V4s2_deltanet_k8_freeze/"),
        "U2 S vs DeltaNet no-freeze": ("rec_V10_deltanet_k8_os015/", "rec_V4_deltanet_k8/")}
L = ["# §31 DeltaNet with output scale 0.15", ""]; ps = {}
for k, (a, b) in arms.items():
    f = N[N.run_dir.str.contains(a, regex=False)].set_index("seed"); c = O[O.run_dir.str.contains(b, regex=False)].set_index("seed")
    s = f.index.intersection(c.index); x = int((f.loc[s, "rec"] & ~c.loc[s, "rec"]).sum()); y = int((~f.loc[s, "rec"] & c.loc[s, "rec"]).sum())
    ps[k] = st.binomtest(x, x + y, 0.5, alternative="greater").pvalue if x + y else 1.0
    L += [f"{k}: {int(f.rec.sum())}/{len(f)} vs {int(c.loc[s,'rec'].sum())}/{len(s)}; discordant {x}:{y}; p = {ps[k]:.4f}",
          f.reset_index()[["seed", "acc", "acc_attn_off", "drop"]].round(2).to_string(index=False), ""]
ks = sorted(ps, key=ps.get); run = 0; adj = {}
for i, k in enumerate(ks): run = max(run, min(1, (2 - i) * ps[k])); adj[k] = run
L += ["Holm: " + "; ".join(f"{k} {adj[k]:.4f} -> {'SUPPORTED' if adj[k] < 0.05 else 'NOT SUPPORTED'}" for k in ps)]
open("results/rec10_summary.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
PY
