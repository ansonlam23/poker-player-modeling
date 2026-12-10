# poker-player-modeling

Can a model predict a poker player's next action better if it knows that
player's history, compared to a model that treats everyone as the average
player? Does exploiting those predictions win more than a bot that
doesn't model anyone? And heads-up, does a GTO bot gain anything by reading
its opponent?

**Short answer from 4.36 million real PokerStars 25NL hands (2009):** yes for prediction. A gradient-boosted model that also sees a player's earlier hands has **9.8% lower log loss on players it never trained on** than the same model without history. Most of that benefit arrives within 50 to 100 hands of a player, and it is still growing past 1,000. The winnings question is answered only in simulation, against clones of real players, so treat it as a first look. A bot that exploits a population model's predictions wins **13.9 bb/100 more** than the same bot without them (95% CI +1.7 to +26.1). Feeding the exploit each opponent's own history **adds nothing measurable** on top of that (-2.5 bb/100, CI -11.6 to +6.7), partly because the simulated opponents copy real players' preflop style much better than their postflop style.

**Heads-up (Experiment 3):** a GTO bot trained here (a heads-up 100bb blueprint, 1.1B iterations of MCCFR) plays bots with one leak each and clones of 12 real heads-up regulars, 20,000 hands per matchup. Adding a read of the opponent wins **+27 bb/100** against the leaky bots and costs nothing measurable against a GTO opponent. Against the clones it doesn't help: the version that leaves the blueprint lost **38 bb/100** to plain GTO, and the version that only reweights the blueprint's own moves tied it (+0.2, CI -5.0 to +5.4). Plain GTO beat every clone by 29 to 54 bb/100 by itself.

**Heads-up with ranges (Experiment 4):** a range model learned from 1.97M heads-up hands, including the cards people showed, lets the hero put an opponent on a range the way a player would. Against the same 12 clones, the range read of this player beats plain GTO by **+29 bb/100** (CI +21 to +37), and by +27 when it only reweights the blueprint's own moves. But it's a model of how people pick their hands, and against bots that pick them like the blueprint it's badly wrong: against a GTO opponent it loses **145 bb/100** to plain GTO (50 when it stays within the blueprint's moves).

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

### Heads-up: GTO vs GTO plus reads

**The GTO bot** is a heads-up 100bb blueprint trained here with [slumbot2019](https://github.com/ericgjackson/slumbot2019) (patched): all 169 preflop hand classes, 2,000 buckets on the flop and turn, exact river strength, a handful of bet sizes plus all-in, and 1.13B iterations of external-sampling MCCFR (7 hours on a laptop). Local best response, a fast lower bound on exploitability, beats it by about 100 bb/100 at every checkpoint, so it's a decent approximation of GTO, not a perfect one.

**Opponents:** 4 *cartoons* (the blueprint with one leak: calls too much, folds too much, too aggressive, too passive), the blueprint itself as a safety check, and *clones* of 12 HandHQ heads-up regulars the model never trained on (a player-aware GBM; their action frequencies match the real players' with correlation 0.97). **Heroes:** the blueprint; the blueprint plus a read of the average HandHQ player; and the blueprint plus a read of this opponent, learned during the match. A read is the blueprint tilted per situation toward what the opponent does more or less often, and the hero leaves the blueprint only where a one-step look-ahead says the read changes the answer by more than 3% of the pot. Each hero plays 20,000 hands against each opponent on the same duplicate deals, so every reads hero is compared with GTO hand by hand.

![reads minus GTO per opponent](results/figures/exp3_hu100.png)

| reads minus GTO, same deals (bb/100, 95% CI) | population read | read of this player |
|---|---|---|
| vs a GTO opponent (safety check) | -2.3 [-20.0, +15.4] | +5.5 [-12.8, +23.9] |
| vs the 4 leaky cartoons, pooled | +1.0 [-8.0, +10.1] | **+27.1 [+16.8, +37.4]** |
| vs the 12 clones, pooled | **-14.8 [-19.9, -9.7]** | **-38.0 [-45.4, -30.7]** |
| *follow-up, reads only reweight the blueprint's own moves:* | | |
| vs a GTO opponent | +5.5 [-10.4, +21.4] | +6.1 [-9.9, +22.1] |
| vs the 4 leaky cartoons, pooled | -0.5 [-8.6, +7.6] | +3.9 [-4.4, +12.3] |
| vs the 12 clones, pooled | **-8.2 [-12.7, -3.7]** | +0.2 [-5.0, +5.4] |

Against the cartoons the per-player read is ahead after about 500 hands and stays ahead (+68 against the maniac). Against the clones it lost, mostly by making moves the blueprint never makes with that hand (3-betting K3o, say) on small differences in the read that a one-step look-ahead can't price. The follow-up, decided after seeing that and run on fresh deals, allows only moves the blueprint itself plays with the hand. That stops the losses, and the edge against the cartoons goes with it. The read model here (one weight per situation and action class) is the weak link: real players' deviations from GTO aren't a uniform tilt of it. Details, the exploitability check and caveats: [FINDINGS.md](FINDINGS.md#5-heads-up-does-gto-plus-reads-beat-gto).

### Heads-up with ranges learned from showdowns

Experiment 3's read couldn't say *which* hands a player bets more with. Experiment 4 learns that. **The range model** is a logistic regression per situation over every one of the 1,326 hands, on the public state and features of the hand (made-hand rank, draws, starting-hand strength). It's fit with EM on HandHQ heads-up hands, with the cards people showed, so the 87% of hands that never reach showdown count too. Tested on players it never saw, it's roughly calibrated: the hand a player shows lands in each tenth of the predicted range 8 to 12% of the time (10% would be perfect), and the range gives it 1.65 times the chance of a uniform guess.

![range calibration](results/figures/range_calibration.png)

**Heroes:** GTO; GTO plus the population range read; GTO plus a range read of this player, which shifts the model per situation and hand strength from every hand the opponent plays, using their cards when shown; and the same within the blueprint's support. The range is narrowed at each of the opponent's actions, and the look-ahead takes their replies from the model. **Opponents:** Experiment 3's cartoons and clones, plus *range clones*: the same 12 players, with hands picked by a range model fit on the other half of the players. 20,000 duplicate hands per matchup again.

![range read minus GTO per opponent](results/figures/exp4_hu100.png)

| range read minus GTO, same deals (bb/100, 95% CI) | population range read | range read of this player | same, within the blueprint's support |
|---|---|---|---|
| vs a GTO opponent (safety check) | -183.2 [-214.4, -151.9] | -144.8 [-169.6, -119.9] | -49.9 [-68.6, -31.2] |
| vs the 4 leaky cartoons, pooled | -179.5 [-195.0, -163.9] | -125.5 [-138.1, -112.9] | -36.6 [-45.9, -27.3] |
| vs the 12 clones, pooled | -18.2 [-27.0, -9.5] | **+28.7 [+20.8, +36.6]** | **+27.1 [+22.0, +32.2]** |
| vs the 12 range clones, pooled | +73.6 [+65.6, +81.7] | +78.1 [+70.2, +86.0] | +42.9 [+37.8, +48.0] |

The per-player range read is the first read here to beat GTO against the clones, and within the support it's ahead against all 12. Against bots that pick hands like the blueprint it loses heavily: it raises and bets far more often than the blueprint, expecting the answers the HandHQ population gives, and the blueprint doesn't give them. The clones are a friendly test, since they pick hands in strength order, roughly the shape the model learned, and the range clones use the model's own form. So these gains are a best case, and the hero isn't safe against an opponent who doesn't play like the people it learned from. Details: [FINDINGS.md](FINDINGS.md#6-heads-up-reading-ranges-learned-from-showdowns).

## Reproduce

Needs [uv](https://docs.astral.sh/uv/). Python 3.12 and every package version are pinned in `uv.lock`.

```
uv sync
make test        # fast tests (uv run pytest -m slow for the real-data check)
make data        # download and build PokerStars 25NL (0.8 GB, about 10 min)
make exp1        # train + evaluate + figures + run the notebook (about 12 min)
```

Results land in `results/exp1_ps25.json` and `results/figures/`. Other targets:

- `make data-all`: all 27 folders
- `make ids`: the ID analysis
- `make replications`
- `make sim`: Experiment 2, needs `make exp1` first
- `make replay`: PokerNow, local logs only

It runs on a 16 GB laptop: decision rows are sampled from 20% of hands, and training and test sets are capped at 1.5M rows each.

Experiment 3 needs a C++ compiler and about 17 GB of disk:

```
make solver      # clone slumbot2019 at a pinned commit, apply solver/slumbot2019.patch, build
make blueprint   # card abstraction, betting tree, then 23 training batches (about 7.5 hours on 7 cores, mostly training)
make exp3        # fit the clone model (needs make data-all), local best response and both runs (about 3 hours)
```

Training keeps checkpoints 1, 5, 11 and 23 under `data/solver/` and can be resumed with `scripts/train_blueprint.sh FIRST LAST`. Results land in `results/exp3_hu100.json` and `results/exp3_hu100_safe.json`.

Experiment 4 needs the blueprint, `make data-all` and the Experiment 3 clone model:

```
make ranges      # heads-up hands with shown cards (a few minutes), a range model per half of the players (about 25 minutes each), then the check
make exp4        # 4 heroes x 29 opponents x 20,000 hands (about 4 hours on 7 cores)
```

Results land in `results/range_check.json` and `results/exp4_hu100.json`.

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
- **The prediction models never see cards.** That's correct for predicting from the table's point of view, but it means postflop predictions are mostly about the situation, not the hand. Only Experiment 4's range model uses cards, from heads-up showdowns.
- **Coarse sizing.** Bets are three size buckets, not exact amounts.
- **The hand-end rule is an approximation.** Hands only have start times. It's conservative (a hand waits for the next one at its table), but a long hand at a table nobody returns to can wait up to 10 minutes longer than it needed to.
- **The simulation is a sandbox.** Clones act in strength order within their range, and the hero's range reading assumes exactly that, so it's a best case for range reading. Clones don't adapt, so nobody counter-exploits the exploiter. Equities use a random-hand model. See the caveats in the simulation section.
- **No sequence model.** Running stats plus gradient boosting are already strong here. An embedding or sequence model of each player (ideas in PROGRESS.md) is the natural next step.
- **Experiment 3's GTO is approximate and its reads are simple.** The blueprint loses about 100 bb/100 to local best response. The reads see only action frequencies (no showdown cards) and look one action ahead. Clones are models of real players and don't adapt, and every bet is a size the tree has, so nothing tests how the blueprint handles off-tree bets.
- **Experiment 4's range read is only tested against models.** Its gains come against clones that pick hands in a way close to what the range model assumes, and it loses heavily to bots that don't. Its calibration on real showdowns is the only evidence about real players, and it's decent, not perfect. The range model also has one shape per situation for everyone, shifted per player by two numbers per situation and action class.

## Related work

- Davidson, Billings, Schaeffer, Szafron (2000), *Improved Opponent Modeling in Poker*: Poki's learned opponent model. The closest ancestor of these predictors.
- Billings, Davidson, Schaeffer, Szafron (2002), *The Challenge of Poker*, AIJ 134.
- Southey et al. (2005), *Bayes' Bluff: Opponent Modelling in Poker*, UAI. The population prior plus per-player evidence idea, in Bayesian form.
- Johanson, Zinkevich, Bowling (2007), *Computing Robust Counter-Strategies*, NIPS; Johanson & Bowling (2009), *Data Biased Robust Counter Strategies*, AISTATS. Exploit a model only as far as the data supports.
- Ganzfried & Sandholm (2011), *Game Theory-Based Opponent Modeling in Large Imperfect-Information Games* (DBBR), AAMAS. The inspiration for the capped exploit layer.
- Wu et al. (2021), *L2E: Learning to Exploit Your Opponent*, arXiv:2102.09381.
- Lanctot, Waugh, Zinkevich, Bowling (2009), *Monte Carlo Sampling for Regret Minimization in Extensive Games*, NIPS. External-sampling MCCFR, which trains the blueprint, via Eric Jackson's slumbot2019.
- Lisý & Bowling (2017), *Equilibrium Approximation Quality of Current No-Limit Poker Bots*, arXiv:1612.07547. Local best response.
- Ganzfried & Sandholm (2015), *Safe Opponent Exploitation*, ACM TEAC. Exploiting without giving up the equilibrium's guarantee.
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
  abstraction.py  card abstraction files for the solver   blueprint.py  read the trained strategy
  headsup.py    heads-up matches on the solver's tree     reads.py  tilted-blueprint reads, reads bot, LBR
  equity.py, fasteval.c  equity against all 1,326 hands (C, with a numpy fallback)
  exp3.py       Experiment 3
  showdowns.py  heads-up hands with shown cards     handfeatures.py  made-hand rank and draws for all 1,326 hands
  rangemodel.py the range model and its EM fit      rangefit.py  fit each half, and the check on unseen players
  rangereads.py range reads bot, per-player range read, range clones     exp4.py  Experiment 4
solver/         slumbot2019 patch, parameter files, two small C++ checkers used by the tests
scripts/        solver setup, blueprint build and training, git hooks, privacy check
tests/          pytest (fast by default; -m slow for real data)
notebooks/      experiment1.ipynb
results/        JSON results and figures (models and logs are not committed)
```

MIT licensed.
