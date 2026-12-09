# Progress

Running log of the overnight build. Newest state at the top of each section.

Last updated: 2026-12-09 02:45 PST

## Done
- Repo skeleton: MIT license, `.gitignore` with `data/` from the first commit, hooks that block private data, uv + Python 3.12, pytest.

## In progress
- HandHQ download script (partial download of the Zenodo zip with range requests).

## Next
1. Parse one site's HandHQ subset with PokerKit, then answer "are the anonymized player IDs consistent?" in FINDINGS.md.
2. PokerNow CSV parser into the same internal format.
3. Leak-free features: replay hands in time order, update each player's history only after a hand ends.
4. Experiment 1: population vs player-aware models, learning curve by hands seen.
5. Baseline bot, exploit layer, clone bots, simulation.
6. PokerNow replay tool.

## Broke / blocked
- Nothing yet.
