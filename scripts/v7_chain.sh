#!/bin/bash
# §35 (V7) chain. Runs on one fully idle GPU only (scripts/idle_gpu.sh); waits (up to 24 h per step) otherwise.
# Order: smoke test on LFM2 (gate) -> 6 models, smallest first -> analysis.
cd /home/eric/workspace/icl2-mqar
PY=/home/eric/workspace/icl2/.venv/bin/python
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ts() { date +%H:%M:%S; }

wait_gpu() {  # sets G to an idle GPU index; respects headroom and the 1-GPU cap
  for _ in $(seq 288); do
    ~/.local/bin/eric-headroom >/dev/null 2>&1 || { echo "$(ts) headroom low, waiting"; sleep 300; continue; }
    n=$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | while IFS=', ' read -r pid uuid; do
          [ "$(ps -o user= -p "$pid" 2>/dev/null | tr -d ' ')" = eric ] && echo "$uuid"; done | sort -u | wc -l)
    G=$(scripts/idle_gpu.sh)
    [ "$n" -eq 0 ] && [ -n "$G" ] && return 0
    sleep 300
  done
  echo "$(ts) no idle GPU for 24 h, giving up"; exit 1
}

probe() {  # model, extra args
  for budget in 16384 4096; do
    wait_gpu
    echo "$(ts) $1 on GPU $G (budget $budget)"
    CUDA_VISIBLE_DEVICES=$G systemd-run --user --scope -q -p MemoryMax=40G -p TasksMax=256 \
      $PY scripts/v7_audit.py --model "$1" --budget $budget "${@:2}" 2>&1 | grep -v -i warn
    rc=${PIPESTATUS[0]}
    [ "$rc" -eq 0 ] && return 0
    echo "$(ts) $1 failed rc=$rc"
  done
  return 1
}

echo "$(ts) smoke"
probe LiquidAI/LFM2-1.2B --smoke || { echo "SMOKE FAILED, stopping"; exit 1; }
$PY - <<'EOF' || { echo "SMOKE GATE FAILED, stopping"; exit 1; }
import pandas as pd
d = pd.read_csv("results/v7/LFM2-1.2B_smoke.csv"); print(d.to_string())
i = d[d.intervention == "intact"].acc.iloc[0]
assert i >= 0.5, f"intact acc {i} < 0.5 at N16: prompt or scoring problem"
EOF

for m in LiquidAI/LFM2-1.2B Zyphra/Zamba2-1.2B ibm-granite/granite-4.0-h-1b-base \
         tiiuae/Falcon-H1-1.5B-Base nvidia/Nemotron-H-4B-Base-8K allenai/Olmo-Hybrid-7B; do
  tag=${m#*/}
  [ -f "results/v7/$tag.csv" ] && { echo "skip $tag"; continue; }
  probe "$m"
done
$PY scripts/analyze_v7.py
echo "$(ts) chain done"
