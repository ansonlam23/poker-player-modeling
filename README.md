# poker-player-modeling

Can a model predict a poker player's next action better if it knows that
player's history, compared to a model that treats everyone as the average
player? And does exploiting those predictions win more than a bot that
doesn't model anyone?

**Short answer from 4.36 million real PokerStars 25NL hands (2009):** yes for prediction. A gradient-boosted model that also sees a player's earlier hands has **9.8% lower log loss on players it never trained on** than the same model without history. Most of that benefit arrives within 50 to 100 hands of a player, and it is still growing past 1,000. The winnings question is answered only in simulation, against clones of real players, so treat it as a first look. A bot that exploits a population model's predictions wins **13.9 bb/100 more** than the same bot without them (95% CI +1.7 to +26.1). Feeding the exploit each opponent's own history **adds nothing measurable** on top of that (-2.5 bb/100, CI -11.6 to +6.7), partly because the simulated opponents copy real players' preflop style much better than their postflop style.

More detail: [FINDINGS.md](FINDINGS.md) (results), [DECISIONS.md](DECISIONS.md) (every judgment call, one line each), [PROGRESS.md](PROGRESS.md) (build log and next steps), [notebooks/experiment1.ipynb](notebooks/experiment1.ipynb) (the analysis).

## Data

**HandHQ** is part of Juho Kim's *A Dataset of Poker Hand Histories* (Zenodo, CC BY 4.0, [10.5281/zenodo.17136841](https://doi.org/10.5281/zenodo.17136841)). It has about 21.6M anonymized real-money no-limit hold'em hands from July 2009 in the PHH format, parsed here with [PokerKit](https://github.com/uoftcprg/pokerkit). The full archive is 20 GB, mostly bot logs, so `pokermodel download` reads the zip's directory over HTTP range requests and fetches only the 27 HandHQ folders (6 sites, 25NL to 1000NL, about 1.4 GB). The main experiment uses PokerStars 25NL: 4.36M hands, 92,390 players, July 1 to 9.

**Are the anonymized IDs usable?** Yes, within a site. The 278,149 IDs include 19,359 with 1,000+ hands, and regulars show up at dozens of tables over many days. A regular's style in the first half of their hands predicts the second half (VPIP correlation 0.89 to 0.96 across five folders, about 0 for random pairs). Details in [FINDINGS.md](FINDINGS.md#1-are-handhq-player-ids-usable-for-per-player-modeling).

![IDs with at least N hands](results/figures/hands_per_player.png)

**PokerNow logs** from real home games are supported too (`pokernow.py` parses them into the same format), but they hold friends' names and play. They stay on the machine that has them: `data/` is gitignored, and git hooks block any staged data file and any text containing a name or ID from the local logs.

## Method

**What gets predicted.** Every decision becomes one row: the player's next action, as one of fold, check, call, or bet/raise small (< half pot), medium (half to full pot) or large (pot or more, all-ins included). Sizes are the raise increment over the current bet, as a share of the pot after calling.

**What the models see** is only what anyone at the table could see: street, situation, table size, position, pot, amount to call, stacks, pot odds, number of raises and callers, who was the aggressor, board texture, and how many hands in a row the player has been dealt at this table.

**The player-aware model** also gets the actor's history, built from their earlier hands:

- rates like VPIP, PFR, 3-bet, fold to 3-bet, steal, c-bet, fold to c-bet, went to showdown, won at showdown, postflop aggression, river bluffs seen at showdown, and showdown hand strength
- how often they fold, check/call or bet each size in the current situation (8 situations: preflop unopened or raised, and each later street with or without a bet to face)

Rates are shrunk toward the population (a prior of 10 observations), so a 3-hand history doesn't look like a maniac.

**Keeping the future out.** HandHQ only records when a hand *started*, and regulars play 10+ tables at once, so "earlier hands" isn't enough. A hand enters a player's history only once it's over: at the start of the next hand at the same table, at most 10 minutes later. That includes cards shown at showdown. IPN records no table names, so its hands always wait the full 10 minutes. `tests/test_leakage.py` checks:

- showdown timing
- same-second hands at two tables
- unnamed tables
- features that don't change when future hands are deleted
- truncated hands

A deliberately leaky version fails those tests.

**Models.** scikit-learn's histogram gradient boosting and multinomial logistic regression, each fit with and without the history features, on CPU. **Split:** players are hashed 80/20 into "known" and "strangers". Models train on known players' decisions before a cutoff time (the 70th percentile of decision times). They are tested on known players' later decisions, and on every decision of strangers, whose decisions the models never trained on. **Metrics:** log loss (main), accuracy, calibration. Learning-curve CIs come from resampling whole players, 300 times.

## Results

### Player history helps, and keeps helping

| test set | model | log loss | accuracy | ECE |
|---|---|---|---|---|
| strangers | GBM, population | 0.7865 | 0.720 | 0.0033 |
| strangers | GBM, player-aware | **0.7098** | **0.733** | 0.0023 |
| strangers | logistic, population | 0.8354 | 0.706 | 0.0101 |
| strangers | logistic, player-aware | 0.7607 | 0.719 | 0.0096 |
| known players, later hands | GBM, population | 0.7531 | 0.737 | 0.0016 |
| known players, later hands | GBM, player-aware | **0.6759** | **0.750** | 0.0021 |

![learning curve](results/figures/exp1_ps25_learning_curve.png)

- With no history, both models tie (-0.2%, CI includes 0), as they should.
- The gain is 5% after 1 to 24 hands, 8 to 10% after 25 to 250 hands, and 11.3% for players seen 1,000+ times.
- Following the *same* players (strangers who end up with 1,000+ hands, green line), it takes 25 to 50 hands to get half the benefit and 100 to 250 to get 80% of it, and the gain is still rising at 1,000+.
- Strangers gain as much as known players. The model learned how to use history in general, not who the training players were.
- Most of the gain is preflop (13.1%) rather than on the river (2.2%). Postflop actions depend on cards, which no model here sees.

### It replicates on another site and at higher stakes

| folder | decisions | GBM gain on strangers | logistic gain | known players, later |
|---|---|---|---|---|
| PokerStars 25NL (main) | 9.0M | **9.8%** | 8.9% | 10.3% |
| PartyPoker 25NL | 2.8M | **10.2%** | 9.3% | 10.8% |
| Ongame 400NL | 1.4M | **10.2%** | 8.2% | 10.4% |

On all three, following the same regulars, 25 to 50 hands of history buy about half of the gain they end up with, and 100 to 250 hands buy 80% or more. Tables per folder are in [FINDINGS.md](FINDINGS.md#replications-another-site-and-higher-stakes).

### Does exploiting the predictions win? (simulation)

A 6-max no-limit table (engine checked against PokerKit) seats a hero and 5 **clones** of real PS 25NL players. The clones are 120 randomly chosen strangers with 1,000+ hands. A clone samples its action from the player-aware GBM given its own real history, then picks which hands take that action by strength within the range it has shown so far. Three heroes play the same 30,000 hands (300 sessions of 100, same cards, same seats):

- **baseline**: position-based opening ranges, value bets and pot-odds calls. Ignores who it's playing.
- **exploit, population model**: the baseline plus a capped DBBR-style layer. It predicts how opponents will respond to each nearby action (fold, call or raise) and estimates the EV. It moves at most one step from the baseline, and only for a clear gain.
- **exploit, player model**: the same, using the player-aware model with each clone's full history (best case). Its probabilities are clipped to within 0.2 of the population model's.

![simulation results](results/figures/sim_ps25.png)

| paired difference (30,000 hands each) | bb/100 | 95% CI | |
|---|---|---|---|
| population exploit − baseline | **+13.9** | [+1.7, +26.1] | significant (barely) |
| player exploit − baseline | +11.4 | [-1.7, +24.6] | not significant |
| player exploit − population exploit | -2.5 | [-11.6, +6.7] | not significant |

So the predictions are worth money against these opponents. In this setup, though, the per-player part of them isn't. The clones reproduce each player's VPIP and PFR closely (correlation with the real player 0.97 and 0.94 across clones), but not their postflop tendencies (fold to c-bet 0.11). Postflop is where exploits earn, so the clones are less different from each other than real people are. Treat this as a weak test of per-player exploitation, not a negative result. Details, clone fidelity and caveats: [FINDINGS.md](FINDINGS.md#3-does-exploiting-the-predictions-win-more-than-a-bot-without-a-model).

On a small set of private PokerNow home games (747 hands, not in the repo), the PS 25NL models still transfer: the player-aware model has 4.9% lower log loss than the population model.

## Reproduce

Needs [uv](https://docs.astral.sh/uv/). Python 3.12 and every package version are pinned in `uv.lock`.

```
uv sync
make test        # fast tests (uv run pytest -m slow for the real-data check)
make data        # download and build PokerStars 25NL (about 1 GB, about 10 min)
make exp1        # train + evaluate + figures + run the notebook (about 12 min)
```

Results land in `results/exp1_ps25.json` and `results/figures/`. Other targets:

- `make data-all`: all 27 folders
- `make ids`: the ID analysis
- `make replications`
- `make sim`: Experiment 2, needs `make exp1` first
- `make replay`: PokerNow, local logs only

It runs on a 16 GB laptop: decision rows are sampled from 20% of hands, and training and test sets are capped at 1.5M rows each.

## PokerNow: replay, and what a live test would take

Drop PokerNow CSV logs into `data/pokernow/` and add `data/pokernow/players.json` (`{"hero": "<your name>", "aliases": {}}`). Then:

- `uv run python -m pokermodel.pokernow --check` parses every log and replays each hand in PokerKit. It prints counts only.
- `uv run pokermodel replay` runs both models over every decision in the logs. Each friend's history comes only from earlier hands. It writes a per-player scoreboard (population vs player-aware log loss and accuracy) and a hand-by-hand "predicted vs actual" replay to `data/pokernow/replay/`, which never leaves the machine.

There is deliberately **no auto-play**. A live test would need:

1. **Consent and a legitimate setup.** Everyone at the table agrees to a bot (or an advisor) being in the game, and the platform's rules allow it. Otherwise the test is human-in-the-loop: the model suggests and a person decides.
2. **A pre-registered metric.** The honest live test is prediction: log loss on friends' actions in *new* sessions, player-aware vs population, which the replay tool already measures. Win-rate tests are far harder.
3. **A lot of hands.** No-limit win rates have a standard deviation around 80 to 100 bb/100. Telling a 5 bb/100 edge from zero takes on the order of 100,000 hands, which is years of home games. A live money test would be anecdote, not evidence.
4. **Distribution shift.** The models learned from 2009 online play. Home games are looser and deeper-stacked. Before trusting any exploit, retrain or fine-tune on the group's own hands, and re-check calibration.

## Limitations

- **One site-month of data, from 2009.** 2009 online 25NL isn't today's game. Replications on other sites and stakes help, but it's all the same era.
- **The models never see cards.** That's correct for predicting from the table's point of view, but it means postflop predictions are mostly about the situation, not the hand.
- **Coarse sizing.** Bets are three size buckets, not exact amounts.
- **The hand-end rule is an approximation.** Hands only have start times. It's conservative (a hand waits for the next one at its table), but a long hand at a table nobody returns to can wait up to 10 minutes longer than it needed to.
- **The simulation is a sandbox.** Clones act in strength order within their range, and the hero's range reading assumes exactly that, so it's a best case for range reading. Clones don't adapt, so nobody counter-exploits the exploiter. Equities use a random-hand model. See the caveats in the simulation section.
- **No sequence model.** Running stats plus gradient boosting are already strong here. An embedding or sequence model of each player (ideas in PROGRESS.md) is the natural next step.

## Related work

- Davidson, Billings, Schaeffer, Szafron (2000), *Improved Opponent Modeling in Poker*: Poki's learned opponent model. The closest ancestor of these predictors.
- Billings, Davidson, Schaeffer, Szafron (2002), *The Challenge of Poker*, AIJ 134.
- Southey et al. (2005), *Bayes' Bluff: Opponent Modelling in Poker*, UAI. The population prior plus per-player evidence idea, in Bayesian form.
- Johanson, Zinkevich, Bowling (2007), *Computing Robust Counter-Strategies*, NIPS; Johanson & Bowling (2009), *Data Biased Robust Counter Strategies*, AISTATS. Exploit a model only as far as the data supports.
- Ganzfried & Sandholm (2011), *Game Theory-Based Opponent Modeling in Large Imperfect-Information Games* (DBBR), AAMAS. The inspiration for the capped exploit layer.
- Wu et al. (2021), *L2E: Learning to Exploit Your Opponent*, arXiv:2102.09381.
- Caen, Winands, Soemers (2026), *StratFormer*, arXiv:2604.25796.
- Kim (2024), *Recording and Describing Poker Hands* (PHH), IEEE CoG; Kim, *PokerKit*, IEEE Transactions on Games.

Full citations with links and notes: [docs/references.md](docs/references.md).

## Layout

```
src/pokermodel/
  download.py   partial download of the Zenodo zip (HandHQ only)
  handhq.py     PHH -> Hand          pokernow.py  PokerNow CSV -> Hand
  walk.py       replay a hand: decision rows + per-player summaries
  history.py    leak-free running history       build.py  folders -> parquet tables
  features.py   model inputs        exp1.py  Experiment 1      report.py  tables, figures
  ids.py        ID consistency      replay.py  PokerNow predicted vs actual
  table.py      simulation table    cards.py  evaluator, equity   strength.py, ranges.py
  bots.py       clone, baseline and exploit bots     sim.py  Experiment 2
  fastgbm.py    fast one-row GBM predictions
tests/          pytest (fast by default; -m slow for real data)
notebooks/      experiment1.ipynb
results/        JSON results and figures (models and logs are not committed)
```

MIT licensed.
