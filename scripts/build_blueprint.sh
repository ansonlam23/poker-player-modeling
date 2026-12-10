#!/bin/bash
# Build the heads-up 100bb blueprint from scratch: card abstraction, betting
# tree and the files blueprint.py reads, then training. Everything lands in
# data/solver (gitignored). Needs scripts/get_solver.sh first, about 20 GB of
# free disk while the river buckets are built, and 6 to 8 hours.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
BIN=$ROOT/third_party/slumbot2019/bin
mkdir -p data/solver
cp solver/params/* data/solver/
cd data/solver

[ -f hand_value_tree.hu100.13.4.7 ] || "$BIN/build_hand_value_tree" hu100_params
[ -f buckets.hu100.13.4.3.null.0 ] || "$BIN/build_null_buckets" hu100_params 0

# flop and turn: 2,000 k-means buckets over five rollout features
for street in 1 2; do
    if [ ! -f "buckets.hu100.13.4.3.k2000.$street" ]; then
        "$BIN/build_rollout_features" hu100_params $street p5 1.0 wmls 0.1 0.3 0.5 0.7 0.9
        (cd "$ROOT" && uv run python -c "from pokermodel.abstraction import kmeans_buckets; kmeans_buckets('data/solver/features.hu100.13.p5.$street', 'data/solver', 'hu100', 'k2000', $street, 2000)")
        rm "features.hu100.13.p5.$street"
    fi
done

# river: one bucket per hand strength; also writes the table the trainer uses to do this itself
if [ ! -f buckets.hu100.13.4.3.uhs.3 ]; then
    "$BIN/build_rollout_features" hu100_params 3 hs 1.0 wmls 0.5
    (cd "$ROOT" && uv run python -c "from pokermodel.abstraction import unique_buckets; unique_buckets('data/solver/features.hu100.13.hs.3', 'data/solver', 'hu100', 'uhs', 3)")
    rm features.hu100.13.hs.3
fi

"$BIN/build_betting_tree" hu100_params sizes3_params
"$BIN/show_betting_tree" hu100_params sizes3_params > tree_sizes3.txt
for street in 1 2 3; do
    "$BIN/show_boards" hu100_params $street > "boards_$street.txt"
done

cd "$ROOT"
scripts/train_blueprint.sh 0 23
