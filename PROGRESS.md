# Progress

Running log of the overnight build. Newest state first in each section.

Last updated: 2026-12-09 04:05 PST

## Done
- Repo skeleton, private-data hooks (block `data/`, csv/phh files, and any PokerNow name or id in tracked text).
- HandHQ download straight from the Zenodo zip with HTTP range requests. All 27 HandHQ folders downloaded (1.4 GB).
- PHH parsing (PokerKit) -> `Hand` -> walker -> decision rows plus per-player hand summaries. The walker matches PokerKit's replay on 82k real decisions.
- Leak-free history (hand end bound = next hand at that table), with tests: showdown timing, same-second hands at two tables, future-invariance on random sessions, truncated hands, and a mutant check showing the tests catch a leaky end bound.
- First look at IDs (ABS 50NL): 13.7k IDs, 371 with 1,000+ hands, regulars seen at a median of 30 tables over 10 days. IDs look consistent.
- Experiment 1 code (population vs player-aware, GBM + logistic regression, learning curve with player-cluster bootstrap CIs). A smoke test on ABS 50NL found an artifact (first hand after sitting down) and fixed it with a public `table_hands` feature (see DECISIONS.md).

## In progress
- Rebuilding all 27 HandHQ folders with `table_hands` (~20 min).
- PokerNow CSV parser (being written in parallel; it emits the same `Hand` format).

## Next
1. `pokermodel ids` across all sites -> FINDINGS.md section 1.
2. Experiment 1 on PS 25NL (primary), then a replication on other folders -> FINDINGS.md section 2, figures, notebook.
3. Baseline bot, exploit layer, clone bots, simulation.
4. PokerNow replay tool.

## Broke / blocked
- Homebrew's `libomp` (needed by LightGBM) compiles from source on macOS 14. I switched to scikit-learn's HistGradientBoosting instead.
- The first download hit an unhandled `IncompleteRead`. It's now retried and the download resumed fine.
