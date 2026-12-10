#!/usr/bin/env bash
set -eu
date -Is > started.txt
seq 42 61 | xargs -P 4 -I '{}' bash -c '"$HAR_PY" -u -m src.run_clean --seeds "$1" > "logs/seed_$1.log" 2>&1' _ '{}'
date -Is > trained.txt
"$HAR_PY" -c 'from src.summarize import summarize; summarize()' > logs/summary.log 2>&1
"$HAR_PY" verify.py > verification.log 2>&1
date -Is > finished.txt
