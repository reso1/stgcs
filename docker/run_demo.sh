#!/usr/bin/env bash
# Part of the paper's benchmark (Fig. 4, PBS+ST-GCS): the 12 instances of every
# map with 1, 2 and 3 robots, checked and compared with the authors' results.
set -euo pipefail
out="${OUT_DIR:-$(mktemp -d)}"
cd "$(dirname "$0")/.."
python docker/run_benchmark.py --robots "${ROBOTS:-1-3}" --seeds "${SEEDS:-0-11}" \
  --jobs "${JOBS:-2}" --timeout "${TIMEOUT:-750}" --out "$out/demo.jsonl"
python docker/check_solutions.py "$out/demo.jsonl"
python docker/compare.py "$out/demo.jsonl"
