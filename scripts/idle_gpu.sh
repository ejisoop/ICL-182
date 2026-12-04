#!/bin/bash
# Print the index of one fully idle GPU (no compute processes from anyone, < 2 GB used, util < 20%), or nothing.
# User rule (2026-12-02): do not run processes on GPUs that are already occupied.
busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | sort -u)
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits | \
while IFS=', ' read -r i uuid mem util; do
  echo "$busy" | grep -q "$uuid" && continue
  [ "$mem" -lt 2000 ] && [ "$util" -lt 20 ] && { echo "$i"; break; }
done
