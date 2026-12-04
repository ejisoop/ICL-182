#!/bin/bash
# §15: pure gate -> (if pass) 12-run pilot, one GPU, two jobs at a time.
cd "$(dirname "$0")/.."
PY=.venv/bin/python
COMMON="--max-gpus 1 --jobs-per-gpu 2 --max-jobs 2 --mem-max 6G --tasks-max 128"
echo "[chain $(date +%T)] pure gate"
$PY scripts/run_experiments.py --jobs-json configs/mqar_pure_gate_jobs.json $COMMON
R=checkpoints/mqar_gate/pure_s0
if ! $PY - "$R" <<'PYEOF'
import json, sys, pathlib
r = pathlib.Path(sys.argv[1])
meta = json.loads((r / "metadata.json").read_text()) if (r / "metadata.json").exists() else {}
v = [json.loads(l) for l in open(r / "train_log.jsonl") if "val_acc_n8" in l] if (r / "train_log.jsonl").exists() else []
last = v[-1] if v else {}
ok = (r / "final.pt").exists() and "aborted_step" not in meta and last.get("step") == 5000 and last["val_acc_n8"] >= 0.90
print(f"[gate] step={last.get('step')} " + " ".join(f"{k[8:]}={last[k]:.4f}" for k in last if k.startswith("val_acc")) + f" -> {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
PYEOF
then echo "[chain $(date +%T)] PURE GATE FAILED: stopping"; exit 1; fi
echo "[chain $(date +%T)] pure gate PASSED: launching pilot"
$PY scripts/run_experiments.py --jobs-json configs/mqar_pilot_jobs.json $COMMON
echo "[chain $(date +%T)] pilot scheduler exited"
