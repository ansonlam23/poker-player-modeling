#!/bin/bash
# Fetch and build the CFR solver (Eric Jackson's slumbot2019, MIT) into
# third_party/, which git ignores. Our changes are in solver/slumbot2019.patch:
# every training thread and batch gets its own seed, all-in nodes with a
# single action don't crash external sampling, and river buckets can be
# computed on the fly instead of read from a 5.5 GB table.
set -euo pipefail
cd "$(dirname "$0")/.."

COMMIT=a74c99dd5e6e2fb50118e3990a25210e9dd0f6b3
DIR=third_party/slumbot2019

if [ ! -d "$DIR" ]; then
    git clone -q https://github.com/ericgjackson/slumbot2019.git "$DIR"
    git -C "$DIR" checkout -q "$COMMIT"
    git -C "$DIR" apply "$PWD/solver/slumbot2019.patch"
fi

# The Makefile is written for gcc on Linux. On macOS, clang needs a stand-in
# for glibc's drand48_r and no GNU linker flags.
FLAGS="-std=c++17 -O3 -ffast-math -w -include $PWD/solver/drand48_compat.h"
if [ "$(uname -m)" = "arm64" ]; then
    FLAGS="$FLAGS -mcpu=native"
else
    FLAGS="$FLAGS -march=native"
fi
mkdir -p "$DIR/obj" "$DIR/bin"
make -C "$DIR" -j8 CFLAGS="$FLAGS" LIBRARIES="-pthread" \
    bin/build_hand_value_tree bin/build_null_buckets bin/build_rollout_features \
    bin/build_kmeans_buckets bin/build_betting_tree bin/show_betting_tree \
    bin/show_boards bin/show_num_boards bin/run_ecfr bin/head_to_head

# two small checkers the tests use to compare our Python with the solver
OBJECTS=$(ls "$DIR"/obj/*.o | grep -v -E "/(build_|run_|show_|solve_|play|head_to_head|assemble|combine|crossproduct|dump_file|estimate_ram|eval_node|find_gaps|keep_backups|mc_node|prify|progressively|quantize|sampled_br|test_|disk_size|hand_samples|cfrp_subgame|mp_vcfr|vcfr2|vcfr_thread|old_)")
for name in check_index check_river; do
    clang++ $FLAGS -I"$DIR/src" -o "$DIR/bin/$name" "solver/$name.cpp" $OBJECTS -pthread
done
