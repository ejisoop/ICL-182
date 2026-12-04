#!/bin/bash
# §18: step 1 (capacity sweep + conv-transformer gate) -> width rule -> step 2 (pure vs hybrid_middle, 3 seeds, test).
# One GPU; at most 3 jobs on it; a stacked launch needs >= 14 GB free (conv-transformer needs ~21 GB).
cd "$(dirname "$0")/.."
PY=.venv/bin/python
COMMON="--max-gpus 1 --jobs-per-gpu 3 --max-jobs 3 --mem-max 6G --tasks-max 128 --min-free-mib 14000"
echo "[sweep $(date +%T)] step 1: sweep k32/k16/k8 + conv-transformer gate"
$PY scripts/run_experiments.py --jobs-json configs/mqar_sweep_jobs.json $COMMON
W=$($PY - <<'PYEOF'
import json, pathlib
def last(run):
    p = pathlib.Path(run) / "train_log.jsonl"
    v = [json.loads(l) for l in open(p) if "val_acc_n8" in l] if p.exists() else []
    return v[-1] if v and v[-1].get("step") == 5000 and (pathlib.Path(run) / "final.pt").exists() else None
chosen = None
for k in (32, 16, 8):
    r = last(f"checkpoints/mqar_sweep_k{k}/pure_s0")
    if r is None:
        print(f"[rule] k{k}: missing/incomplete", flush=True, file=__import__('sys').stderr); continue
    elig = r["val_acc_n8"] >= 0.90 and r["val_acc_n256"] < 0.90 * r["val_acc_n8"]
    print(f"[rule] k{k}: " + " ".join(f"{x[8:]}={r[x]:.4f}" for x in r if x.startswith("val_acc")) +
          f" eligible={elig}", file=__import__('sys').stderr)
    if elig and chosen is None:
        chosen = k
t = last("checkpoints/mqar_gate_tconv/transformer_s0")
print(f"[rule] conv-transformer gate: " + ("missing" if t is None else f"n16={t['val_acc_n16']:.4f} {'PASS' if t['val_acc_n16'] >= 0.9 else 'FAIL'}"),
      file=__import__('sys').stderr)
print(chosen or "")
PYEOF
)
if [ -z "$W" ]; then echo "[sweep $(date +%T)] no eligible width: STOP (report, propose N > 256)"; exit 0; fi
echo "[sweep $(date +%T)] chosen width k$W: step 2"
$PY - "$W" <<'PYEOF'
import json, sys
w = sys.argv[1]
jobs = [{"config": f"configs/mqar_sweep_k{w}.yaml", "group": f"mqar_cmp_k{w}", "arch": a, "seed": s, "eval": True}
        for s in (0, 1, 2) for a in ("pure", "hybrid_middle")]
json.dump(jobs, open("configs/mqar_cmp_jobs.json", "w"), indent=1)
PYEOF
$PY scripts/run_experiments.py --jobs-json configs/mqar_cmp_jobs.json $COMMON
echo "[sweep $(date +%T)] step 2 done"
