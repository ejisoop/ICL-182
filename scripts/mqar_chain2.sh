#!/bin/bash
# §17: conv-transformer gate takes the next free slot on GPU 5; then the pilot resumes
# (with 2 conv-transformer seeds appended iff the gate passes).  Max 2 jobs on GPU 5 in total.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
COMMON="--max-gpus 1 --jobs-per-gpu 2 --max-jobs 2 --mem-max 6G --tasks-max 128 --gpus 5 --min-free-mib 25000"
echo "[chain2 $(date +%T)] conv-transformer gate (waits for a free slot)"
$PY scripts/run_experiments.py --jobs-json configs/mqar_tconv_gate_jobs.json $COMMON
R=checkpoints/mqar_gate_tconv/transformer_s0
if $PY - "$R" <<'PYEOF'
import json, sys, pathlib
r = pathlib.Path(sys.argv[1])
v = [json.loads(l) for l in open(r / "train_log.jsonl") if "val_acc_n16" in l] if (r / "train_log.jsonl").exists() else []
last = v[-1] if v else {}
ok = (r / "final.pt").exists() and last.get("step") == 5000 and last["val_acc_n16"] >= 0.90
print(f"[tconv gate] step={last.get('step')} " + " ".join(f"{k[8:]}={last[k]:.4f}" for k in last if k.startswith("val_acc")) + f" -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PYEOF
then JOBS=configs/mqar_pilot_jobs_tconv.json; echo "[chain2 $(date +%T)] tconv gate PASSED: pilot + 2 conv-transformer seeds"
else JOBS=configs/mqar_pilot_jobs.json; echo "[chain2 $(date +%T)] tconv gate FAILED: pilot without transformer"; fi
$PY scripts/run_experiments.py --jobs-json $JOBS $COMMON
echo "[chain2 $(date +%T)] pilot scheduler exited"
