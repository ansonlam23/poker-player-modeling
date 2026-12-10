# Progress

Log of the overnight build, then Experiment 3 (heads-up). **Status: finished.** Everything in both plans is done. Ideas for what to do next are at the bottom.

Last updated: 2026-12-10 01:40 PST

## Done
1. **Repo.** Public, MIT, uv + pytest: 55 fast tests, plus 7 slow ones (`-m slow`) on real data and the trained blueprint. Git hooks block any data file and any PokerNow name or ID from being committed, and run the tests before every push.
2. **Data.**
   - HandHQ downloaded straight from the 20 GB Zenodo zip with HTTP range requests (only the 27 HandHQ folders, 1.4 GB), parsed with PokerKit, and all 27 folders built.
   - The ID question was answered first (FINDINGS 1): IDs are consistent within a site.
   - PokerNow CSV parser with the same output format. Every parsed hand replays cleanly in PokerKit.
3. **Leak-free features.** A hand enters a player's history only once it's over: at the next hand at that table, capped at 10 minutes. Plus a public `table_hands` feature. Tests cover showdown timing, same-second hands at two tables, unnamed tables, future-invariance and truncated hands, and a deliberately leaky version fails them.
4. **Experiment 1** on PS 25NL (FINDINGS 2), replicated on PartyPoker 25NL and Ongame 400NL.
   - Population vs player-aware, GBM and logistic regression.
   - Held-out players plus a time split.
   - Log loss, accuracy, calibration, and the learning curve with player-bootstrap CIs.
   - `notebooks/experiment1.ipynb`; `make data && make exp1` reproduces it.
5. **Decision layer and simulation** (FINDINGS 3).
   - Table engine (tested against PokerKit), hand strength and range tracking.
   - Clone bots, a baseline, and a capped DBBR-style exploit layer.
   - Paired 30,000-hand comparison with CIs and significance flags.
6. **PokerNow replay tool** (`pokermodel replay`): predicted vs actual for each player, written only under `data/`. The README covers what a live test would take. Nothing plays automatically.
7. **Experiment 3: heads-up GTO vs GTO + reads** (FINDINGS 5).
   - slumbot2019 pinned and patched; card abstraction in Python; a heads-up 100bb blueprint trained for 1.13B iterations.
   - Strategy reader checked against the solver's own card indexing and buckets, and every tree move checked legal on the table.
   - Tilted-blueprint reads (population and learned per player), a reads bot, local best response, and a C equity evaluator.
   - 5 cartoons and 12 clones of HandHQ heads-up regulars, 20,000 duplicate hands per opponent per hero, then a follow-up with reads kept inside the blueprint's support.

## Results in brief
- Knowing a player's history cuts next-action log loss by **9.8%** on players the model never trained on (PS 25NL, GBM). It's 10.2% on both PartyPoker 25NL and Ongame 400NL.
- Half of that gain comes within 25 to 50 hands and 80% within 100 to 250. It's still growing past 1,000 hands. Most of it is preflop.
- Exploiting a population model's predictions wins +13.9 bb/100 over the baseline (CI +1.7 to +26.1). Using the player model instead adds nothing measurable (-2.5, CI -11.6 to +6.7). The clones copy postflop individuality poorly, so that comparison is weak.
- On private PokerNow logs, the PS models transfer: 4.9% lower log loss with player history.
- Heads-up, reading the opponent beats the GTO blueprint against bots with a simple leak (+27 bb/100) but not against clones of real players: -38 bb/100 for reads that may leave the blueprint, +0.2 (CI -5.0 to +5.4) for reads that only reweight its own moves. Plain GTO beats the clones by about 40 bb/100. Local best response beats the blueprint by about 100 bb/100 at every checkpoint.

## Broke along the way (all fixed)
- Homebrew's `libomp`, needed for LightGBM, built from source on macOS 14. Switched to scikit-learn's HistGradientBoosting.
- The first download hit an `IncompleteRead`. Added retries, and the download resumed.
- The smoke test showed a fake 6% "gain" at 0 hands seen. It came from first hands after sitting down; fixed with the `table_hands` feature, and now that bucket is 0.
- PS 25NL only covers July 1 to 9, so the July 15 cutoff left no test period. The cutoff is now a per-folder percentile.
- IPN has no table names, so its hands could leak into other tables' history. Each IPN hand is now its own table and waits the full cap.
- sklearn took 26 ms to predict one row, which made the simulation crawl. A numpy tree walker (`fastgbm.py`) does it in 0.36 ms, with identical output.
- The first exploit layer deviated 60 to 75% of the time and lost money because it overvalued raises. Fixed with re-raise risk, a realization factor, the one-step cap and a margin. It now deviates at 11 to 12% of decisions.
- Clones ranked hands against random hands rather than against their own range, so they folded strong-looking hands too rarely. Fixed with range tracking (`ranges.py`).
- slumbot2019 gave every thread and batch the same card seed, and crashed on nodes where both players are all-in. Both patched.
- Training stalled on one core: under memory pressure the 5.5 GB river bucket table got swapped out. River buckets are now computed during training, which made it about 8x faster.
- Tree and table disagreed about all-in hands that check down to the river. The tree walk now steps through the one-action nodes.
- The first reads bot deviated even with a read equal to the blueprint, because its baseline included actions the blueprint doesn't play. It now compares against the blueprint's own mix.
- The population read put small raises at the clip, since real players min-raise and the tree has no min-raise. Bet sizes are pooled now.
- Equity against every opponent hand took 750 ms per flop decision in numpy. A small C evaluator does it in 24 ms.
- Not a bug but worth recording: the planned reads bot lost badly to the clones (FINDINGS 5). The follow-up is the fix that's sound in theory; it stopped the losses and didn't find an edge.

## Next steps (ideas, not started)
1. **Learn players instead of hand-building stats.** Learned player embeddings with a population prior, or a small sequence model over a player's recent actions, compared against the stats here. That would show whether the learning curve flattens because the features run out or because the player does.
2. **Use the cards when they're known.** Showdowns reveal hole cards for some decisions. A per-player model of "what they do with what" (range construction) is what an exploit really needs, and it would also make the clones' postflop play individual (fold to c-bet fidelity is only 0.11 now).
3. **A 6-max hero that learns opponents during the session,** starting from 0 hands. Experiment 3 does this heads-up; in 6-max it would tie the Experiment 1 learning curve directly to win rate.
4. **A sharper exploit test:**
   - about 10 times more hands, to resolve a 3 bb/100 difference
   - an uncapped best response to the clone model, as an upper bound
   - an exploitation vs exploitability curve in the spirit of restricted Nash responses (Johanson et al. 2007)
5. **Find out why clones 3-bet twice as often as the real players** (7.1% vs 3.2%). Not diagnosed. Candidates:
   - the sim table is always full and 100bb deep
   - the baseline hero may open wider than real players do
   - the model is sampled in spots it rarely saw
6. **A pre-registered live prediction test on PokerNow** (see the README): freeze the models, collect new sessions with everyone's consent, and compare log loss. The replay tool already computes it.
7. **Fine-tune on home-game hands** before trusting anything live. 2009 online 25NL is a different population from friends' home games.
8. **More replications** (higher stakes, other sites), to see whether player history matters less where the regulars are more balanced.
9. **Experiment 3, a better opponent model.** The tilted-blueprint read has one weight per situation and action class, so it can't say *which* hands a player bets more with. Learn that from showdowns, or fit the clone model's action probabilities per hand strength, and model the range directly.
10. **Experiment 3, a deeper look-ahead.** Re-solve the rest of the hand against the modeled opponent (depth-limited search) instead of assuming a check-down after one reply, and limit how far to trust the model the way restricted Nash and data-biased responses do (Johanson et al. 2007, 2009).
11. **Experiment 3, fewer hands for the same answer.** AIVAT (Burch et al. 2018) removes the luck of the cards and of both players' random choices, reportedly cutting the hands needed in no-limit by 10x or more. Moving the reads bot's look-ahead into C would make each hand about as fast as plain GTO.
12. **A better blueprint.** Split preflop "facing a raise" into facing an open vs facing a 3-bet (one context now), use finer card buckets (needs more RAM), and try a CFR variant that weights later iterations more. Re-check with local best response, and with a Slumbot match once there's a 200bb tree.
