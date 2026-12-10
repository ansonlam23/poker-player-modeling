#!/bin/bash
# Train the heads-up blueprint one batch at a time, so each batch reads the
# previous checkpoint and old checkpoints can be deleted as we go (each one is
# about 1.5 GB). Checkpoints listed in KEEP stay, for convergence checks.
#   scripts/train_blueprint.sh FIRST LAST [ITERATIONS_PER_THREAD] [THREADS]
set -euo pipefail
cd "$(dirname "$0")/../data/solver"

FIRST=$1
LAST=$2
PER_THREAD=${3:-7000000}
THREADS=${4:-7}
KEEP=" 1 5 11 23 "
RUN=hu100.2.k2000otf.13.4.3.sizes3.ecfr
BIN=../../third_party/slumbot2019/bin

for ((b = FIRST; b <= LAST; b++)); do
    echo "$(date '+%H:%M:%S') batch $b"
    caffeinate -i "$BIN/run_ecfr" hu100_params k2000otf_params sizes3_params ecfr_params \
        "$THREADS" "$b" $((b + 1)) "$PER_THREAD" 1 2>&1 | grep -E "Checkpointed|rror" || true
    if [ ! -f "$RUN/sumprobs.x.0.0.3.$b.p0.i" ]; then
        echo "batch $b wrote no checkpoint, stopping"
        exit 1
    fi
    prev=$((b - 1))
    if [ "$prev" -ge 0 ] && [[ "$KEEP" != *" $prev "* ]]; then
        rm -f "$RUN"/*.x.0.0.*."$prev".p*
    fi
done
echo "$(date '+%H:%M:%S') done"
