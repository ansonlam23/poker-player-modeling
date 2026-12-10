#!/bin/bash
# Wait for scripts/train_blueprint.sh to finish, then run Experiment 3 on the
# final blueprint. Usage: scripts/after_training.sh [extra pokermodel exp3 args]
set -euo pipefail
cd "$(dirname "$0")/.."
until grep -q "done\|stopping" data/solver/train.log; do
    sleep 60
done
if grep -q "stopping" data/solver/train.log; then
    echo "training stopped early, not running the experiment"
    exit 1
fi
caffeinate -i uv run pokermodel exp3 "$@"
