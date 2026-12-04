#!/bin/bash
# Runs Tasks 1-4 sequentially, committing raw telemetry right after each
# task, then the verifier, then pushes.
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p logs
for t in task1_gil task2_ipc task3_shm task4_granularity; do
  num=${t:4:1}
  echo "[$(date '+%H:%M:%S')] ===== Starting Task $num ($t.py) ====="
  python3 -u "$t.py" 2>&1 | tee "logs/task${num}_console.txt"
  git add "logs/task${num}.jsonl" "logs/task${num}_console.txt"
  git commit -m "Task $num: Karp-Flatt telemetry ($t)"
  git push -u origin main || echo "push failed - will retry at the end"
done
echo "[$(date '+%H:%M:%S')] ===== Verification ====="
python3 verify_lab.py | tee RESULTS.txt || true
git add RESULTS.txt
git commit -m "Add verification results (RESULTS.txt)"
git push -u origin main
echo "[$(date '+%H:%M:%S')] ALL DONE"
