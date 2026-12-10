# Findings

Questions this repo answers, with the evidence. Updated as results come in.

## 1. Are HandHQ player IDs usable for per-player modeling?

**Yes, within a site.** Each anonymized ID behaves like one person with a stable style, and plenty of IDs have enough hands to model. The IRC fallback isn't needed.

All 27 HandHQ folders (6 sites, 25NL to 1000NL, July 2009) hold 278,149 distinct IDs and 116.9M player-hands (`uv run pokermodel ids`, figures from `results/ids_summary.json`):

| site | stakes | IDs | player-hands | median hands/ID | IDs with 100+ | IDs with 1,000+ | share of hands from 1,000+ IDs | IDs seen at 2+ stakes |
|---|---|---|---|---|---|---|---|---|
| PS | 6 | 145,343 | 48,428,578 | 59 | 54,200 | 8,228 | 66% | 27,542 (19%) |
| IPN | 5 | 30,604 | 30,405,206 | 103 | 15,550 | 4,352 | 86% | 12,424 (41%) |
| PTY | 4 | 36,634 | 16,781,116 | 60 | 14,078 | 2,902 | 75% | 3,135 (9%) |
| ONG | 3 | 9,196 | 7,602,085 | 100 | 4,620 | 1,200 | 83% | 3,033 (33%) |
| FTP | 3 | 36,812 | 6,861,172 | 36 | 9,605 | 1,353 | 53% | 2,988 (8%) |
| ABS | 6 | 21,800 | 6,783,808 | 72 | 9,113 | 1,324 | 59% | 6,974 (32%) |

![IDs with at least N hands](results/figures/hands_per_player.png)

Why I believe the IDs are consistent:

1. **Regulars show up everywhere.** In PS 25NL (the main experiment's folder: 4.36M hands, 92,390 IDs, July 1 to 9), the 4,930 IDs with 1,000+ hands each appear at a median of 46 different tables on 5 different days. ONG 400NL regulars: 37 tables over 9 days. If IDs were reset per table or per session, nobody would accumulate that.
2. **Style is stable within an ID.** Split each regular's hands in half by time and compare their stats in the two halves (`results/ids_split_half.json`):

   | folder | regulars | VPIP r | PFR r | 3-bet r |
   |---|---|---|---|---|
   | PS 25NL | 4,907 | 0.96 | 0.92 | 0.74 |
   | PTY 25NL | 1,794 | 0.95 | 0.90 | 0.67 |
   | ONG 400NL | 748 | 0.96 | 0.93 | 0.84 |
   | ABS 50NL | 366 | 0.91 | 0.90 | 0.72 |
   | FTP 50NL | 583 | 0.89 | 0.89 | 0.66 |

   Pairing halves from two random regulars instead gives correlations near 0. Mixed-up IDs would look like the random pairing.
3. **IDs carry across stakes on the same site** (19 to 41% of IDs appear at two or more stakes), as you'd expect from a per-site hash of the screen name.
4. **History predicts behavior.** Experiment 1 (below) finds a player's earlier hands improve predictions of their later ones, including for players the model never trained on.

Caveats:

- IDs look site-specific. Only 2,187 IDs appear on two or more sites (identical screen names, or hash collisions), so I never merge players across sites. Every analysis is per folder.
- **IPN records no table names** (every hand says "HandHQ"). Hands there can't be ordered by table, so the hand-end rule falls back to its 10-minute cap for IPN (`handhq.table_name`, test `test_hands_without_a_table_wait_the_full_cap`). Their tables-per-player counts are meaningless.
- PS 25NL only covers July 1 to 9. Most other folders cover July 1 to 23.
- Hands per ID are heavy-tailed: the median ID has 36 to 103 hands, but 19,359 IDs have 1,000+ and they account for 53 to 86% of all player-hands.

## 2. Does player history beat the population baseline? By how much, and after how many hands?

**Yes: about 10% lower log loss on the next action, most of it after 50 to 100 hands of a player, still creeping up past 1,000.**

Setup (details in the README and `exp1.py`): PokerStars 25NL, 4.36M hands, 9.0M decisions sampled from 20% of hands (every hand still feeds history). Six action classes (fold, check, call, bet/raise small, medium or large). Both models see the same public game state. The player-aware one also sees the actor's history from hands that were already over. Players are split 80/20 by a hash of their ID. Models train on 1.5M decisions of the 80% from before the cutoff (July 6, 10:42, the 70th percentile of decision times) and are tested on:

- **strangers**: 1.5M decisions of 17,444 players whose decisions the model never trained on. It only sees their history, as it builds up, through the features.
- **known players, later hands**: 1.5M decisions of 30,303 training players after the cutoff.

| test set | model | log loss | accuracy | ECE |
|---|---|---|---|---|
| strangers | GBM, population | 0.7865 | 0.720 | 0.0033 |
| strangers | GBM, player-aware | **0.7098** | **0.733** | 0.0023 |
| strangers | logistic, population | 0.8354 | 0.706 | 0.0101 |
| strangers | logistic, player-aware | 0.7607 | 0.719 | 0.0096 |
| known, later | GBM, population | 0.7531 | 0.737 | 0.0016 |
| known, later | GBM, player-aware | **0.6759** | **0.750** | 0.0021 |
| known, later | logistic, population | 0.8031 | 0.723 | 0.0124 |
| known, later | logistic, player-aware | 0.7268 | 0.736 | 0.0128 |

So: 9.8% lower log loss on strangers (GBM), 10.3% on known players' later hands. Logistic regression gains 8.9% and 9.5%. Accuracy moves less (72.0% to 73.3%) because the top pick is often obvious (half of all decisions are folds). The improvement is mostly in *how confident* the model is, and both models stay well calibrated (`results/figures/exp1_ps25_calibration.png`).

![learning curve](results/figures/exp1_ps25_learning_curve.png)

Gain by hands of that player already seen when the decision was made (GBM, 95% CIs from resampling players):

| hands already seen | strangers: decisions | strangers: players | strangers: gain | known, later: gain |
|---|---|---|---|---|
| 0 | 8,286 | 3,617 | -0.2% [-0.7, 0.3] | 0.7% [0.1, 1.3] |
| 1-24 | 124,710 | 17,027 | 5.0% [4.8, 5.3] | 5.6% [5.3, 5.9] |
| 25-49 | 88,536 | 11,872 | 8.4% [8.0, 8.8] | 8.8% [8.4, 9.2] |
| 50-99 | 125,182 | 9,184 | 9.7% [9.3, 10.0] | 9.9% [9.5, 10.3] |
| 100-249 | 209,447 | 6,360 | 10.0% [9.7, 10.4] | 10.4% [10.0, 10.8] |
| 250-499 | 172,820 | 3,307 | 10.1% [9.6, 10.5] | 10.2% [9.8, 10.6] |
| 500-999 | 169,551 | 1,814 | 10.1% [9.6, 10.6] | 9.6% [9.2, 10.0] |
| 1000+ | 601,468 | 975 | 11.3% [10.8, 11.8] | 11.5% [11.1, 11.9] |

How to read it:

- **No history, no gain.** At 0 hands the two models tie (-0.2%, CI includes 0). This is also a leakage check: the first smoke test showed a fake 6% "gain" here, which turned out to come from first hands after sitting down (see `table_hands` in DECISIONS.md). Fixing it made this bucket go to zero.
- **The buckets hold different people.** Someone with 1 to 24 hands seen is often a short-lived account, and "this player is new" is itself informative. To follow the *same* players as their history grows, the green line keeps only strangers who end up with 1,000+ hands: about 0 at 1 to 24 hands, 5.1% at 25 to 49, 7.4% at 50 to 99, 9.1% at 100 to 249, 9.8% at 500 to 999 and 11.3% at 1,000+. **Half the benefit takes about 25 to 50 hands, 80% takes about 100 to 250, and it's still growing past 1,000.**
- **Regulars seen for the first time get worse predictions** from the player-aware model (-5.9% [-9.1, -3.3] at 0 hands, 248 players). With no history it guesses "new player", and new players are mostly recreational. The penalty is gone by 25 hands.
- **Strangers and known players gain the same.** So the model isn't memorizing the training players. It learned how to use history features, and that carries over to people it never trained on.
- **The gain is mostly preflop:** 13.1% preflop, 5.6% flop, 3.2% turn, 2.2% river (strangers). Preflop style (how loose, how aggressive) is very individual and shows up fast. Later streets depend more on the cards, which neither model sees.

### Replications: another site, and higher stakes

The same pipeline, unchanged, on two more folders: PartyPoker 25NL (a different site) and Ongame 400NL (16 times the stakes). Training was capped at 1M decisions.

| folder | decisions | strangers | GBM log loss on strangers, population → player-aware | GBM gain | logistic gain | known players, later (GBM) |
|---|---|---|---|---|---|---|
| PokerStars 25NL (main) | 9.0M | 17,444 | 0.7865 → 0.7098 | **9.8%** | 8.9% | 10.3% |
| PartyPoker 25NL | 2.8M | 5,832 | 0.8012 → 0.7192 | **10.2%** | 9.3% | 10.8% |
| Ongame 400NL | 1.4M | 1,526 | 0.8637 → 0.7752 | **10.2%** | 8.2% | 10.4% |

Following the same players (strangers who end up with 1,000+ hands), gain by hands already seen:

| hands already seen | PS 25NL | PTY 25NL | ONG 400NL |
|---|---|---|---|
| 1-24 | 0.4% | 0.2% | 0.8% |
| 25-49 | 5.1% | 6.9% | 5.7% |
| 50-99 | 7.4% | 8.7% | 6.8% |
| 100-249 | 9.1% | 9.0% | 9.8% |
| 250-499 | 9.4% | 10.2% | 9.2% |
| 500-999 | 9.8% | 10.6% | 10.3% |
| 1000+ | 11.3% | 11.0% | 10.1% |

The size of the gain, the shape of the curve and the preflop-heavy split all carry over. Two differences:

- **At 400NL the postflop gain is larger** (river 3.2% vs 2.2%). Bigger pots and more regulars leave more individual postflop style to learn.
- **There's a small gain at 0 hands on Ongame 400NL** (+2.0% [0.7, 3.4], 419 strangers). With no history, the player-aware model still knows the player is new to the data, and at a table full of regulars a new face plays differently. That's public knowledge (any tracker would know it), not leakage. The leakage tests check what history contains, and they pass.

Reproduce with `make replications`. Results are in `results/exp1_pty25.json` and `results/exp1_ong400.json`.

## 3. Does exploiting the predictions win more than a bot without a model?

**In simulation: exploiting the population model wins significantly more than the baseline. Knowing each individual player adds nothing measurable on top of that.**

Setup (`table.py`, `bots.py`, `sim.py`). A 6-max no-limit hold'em table, blinds 0.5/1, 100bb stacks reset each hand. The engine is checked against PokerKit on random hands. Each table has the hero plus 5 clones drawn from 120 randomly chosen PS 25NL **strangers** with 1,000+ hands. Clones were never in any model's training data.

- **A clone** picks its next action from the player-aware GBM's predicted distribution, given its own real history. It then decides *which* hands take that action by strength within the range it has represented so far: the best hands bet big, the weakest bet as bluffs at that player's river-bluff rate, and the middle checks or calls.
- **baseline**: position-based opening ranges, then value bets and pot-odds calls against a default range. It ignores who it's playing.
- **exploit, population model**: the baseline plus a DBBR-style exploit layer (Ganzfried & Sandholm 2011). The layer uses the population logistic regression to predict each opponent's response (fold, call or raise), reads their range from what they've done, and estimates the EV of moving one step from the baseline action: calling instead of folding, betting instead of checking, a different size, or raising for value. It switches only when the gain beats 10% of the pot plus 0.3bb.
- **exploit, player model**: the same layer, with the player-aware logistic regression fed each clone's full real history (best case). Its probabilities are clipped to within 0.2 of the population model's.

300 sessions × 100 hands = **30,000 hands per hero**. All three heroes play the same cards from the same seats against the same clones, so the differences are paired. CIs are 95% from session-level means. "Significant" means the CI excludes 0.

![simulation results](results/figures/sim_ps25.png)

| hero | bb/100 | 95% CI | |
|---|---|---|---|
| baseline (no model) | +7.4 | [-4.1, +18.9] | not significant |
| exploit, population model | +21.3 | [+5.7, +36.9] | significant |
| exploit, player model | +18.9 | [+2.9, +34.8] | significant |

| paired difference | bb/100 | 95% CI | |
|---|---|---|---|
| population exploit − baseline | **+13.9** | [+1.7, +26.1] | significant (barely) |
| player exploit − baseline | +11.4 | [-1.7, +24.6] | not significant |
| player exploit − population exploit | -2.5 | [-11.6, +6.7] | not significant |

The exploit layer changed the baseline's action at 10.8% (population) and 12.4% (player) of the hero's decisions.

What this does and doesn't say:

- **Predictions turn into money**, at least against these opponents. The capped exploit layer wins about 14 bb/100 more than the same bot without it.
- **Player-specific predictions don't add to that here.** The CI on player vs population exploit (-11.6 to +6.7) rules out a gain much above 7 bb/100 in this setup. A few bb/100 could hide in the noise. Telling 3 bb/100 apart from zero would take roughly 10 times as many hands.
- **The clones are only partly individual.** Each clone's simulated stats were compared against the real player's stats across the 120 clones:

  | stat | real players | clones | correlation across players |
  |---|---|---|---|
  | VPIP | 21.1% | 23.1% | 0.97 |
  | PFR | 10.0% | 12.2% | 0.94 |
  | 3-bet | 3.2% | 7.1% | 0.64 |
  | c-bet | 69.4% | 67.1% | 0.61 |
  | fold to c-bet | 54.3% | 49.2% | 0.11 |

  Preflop style carries over well. Postflop individuality mostly doesn't, partly because each clone plays only about 1,250 simulated hands, so its postflop stats are noisy. Clones also 3-bet twice as often as the people they copy. Postflop is where an exploit makes its money, and that's where the clones look most alike. So this sim is a weak test of per-player exploitation, not evidence against it.
- **Other reasons the player model may not pay off here:** the exploit layer is deliberately cautious (one step from baseline, a margin, the 0.2 clip). The hero's models are logistic regressions, weaker than the GBM. And most of the edge at these tables may come from leaks the whole population shares.
- **This is a best case in other ways.** Clones act in strength order within their range, and the hero's range reading assumes exactly that. Clones never adapt to the hero. In a real game, the population-exploit gain would likely be smaller.

## 4. PokerNow home games (aggregate only)

The PS 25NL models were also run over a small set of private PokerNow logs, which are not in the repo: 747 hands, 6,584 decisions, 146 players. Each player's history came only from earlier hands. **The player-aware model had 4.9% lower log loss** (0.989 to 0.941), even though the models were trained on 2009 online play. For 6 of the 7 players with 100+ decisions, it did better than the population model. The per-player breakdown stays on the local machine (`pokermodel replay`).

## 5. Heads-up: does GTO plus reads beat GTO?

**Not against realistic opponents, with the reads built here.** Reads beat the blueprint clearly against bots that have a simple leak (+27 bb/100), and cost nothing measurable against a GTO opponent. Against clones of real heads-up players, the version that may leave the blueprint lost 38 bb/100 to plain GTO. The version that stays within the blueprint's support tied it (+0.2 bb/100, CI -5.0 to +5.4). Plain GTO beat every clone by 29 to 54 bb/100 on its own.

### The GTO bot

`scripts/build_blueprint.sh` builds a heads-up 100bb blueprint with slumbot2019 (patched, see DECISIONS.md):

- **Abstraction.** All 169 preflop hand classes; 2,000 k-means buckets on the flop and on the turn; one bucket per distinct river hand strength (1,950). Bets: 2bb or 3bb opens, a pot-sized 3-bet, a 0.75-pot 4-bet, then all-in; on later streets 0.33, 0.75 or 1.25 pot, a 0.75-pot raise, then all-in. All-in is always allowed. 56,458 betting nodes.
- **Training.** External-sampling MCCFR, 23 batches of 49M iterations (about 1.13B in all), 6 h 54 min on 7 threads of an M1 Pro with 16 GB.
- **How good is it?** Local best response (Lisý & Bowling 2017) plays against it inside the same betting tree, looking one action ahead with exact equity against the blueprint's range. What it wins is a lower bound on how exploitable the blueprint is.

![local best response](results/figures/exp3_hu100_lbr.png)

| checkpoint | iterations | LBR win rate (bb/100) | 95% CI |
|---|---|---|---|
| batch 1 | 51M | +104 | [+77, +130] |
| batch 5 | 247M | +109 | [+79, +138] |
| batch 11 | 541M | +85 | [+55, +114] |
| batch 23 | 1.13B | +105 | [+75, +135] |

16,000 hands per checkpoint. The blueprint is quite exploitable, and more training didn't change that. A tally of 1,200 LBR hands shows how it wins: it almost never folds preflop (25 folds, in spots where the blueprint's own top choice was a fold 247 times), and it bets the flop in 535 spots where the blueprint's top choice was a bet in 290. The likely reason it doesn't improve: MCCFR trains the answer to a line about as often as the line comes up, and the blueprint rarely takes these aggressive lines itself, so its answers to them stay weak. Card abstraction adds error that no amount of training removes. Lisý & Bowling found the abstraction-based bots of 2016 very exploitable by the same method, and put most of it down to card abstraction. So "GTO" here means a decent, beatable approximation, and every reads hero sits on top of the same one.

### Opponents and heroes

- **Cartoons**: the blueprint with one leak each, as a weight on an action class (applied to each hand's probabilities, then renormalized). *station*: folding x0.3 when facing a bet. *nit*: folding x3 when facing a bet, betting x0.6 when nobody has bet. *maniac*: betting and raising x3. *passive*: betting and raising x0.3. *gto* is the blueprint itself (the safety check).
- **Clones**: 12 heads-up regulars from HandHQ (strangers to the model, 800+ sampled heads-up decisions each), driven by a player-aware GBM trained on 1M of the 2.27M heads-up decisions (log loss on strangers 0.874). Their simulated action frequencies match the real players' (correlation 0.97 over 480 situation × action cells, mean absolute difference 0.04). Their bets snap to the nearest tree size in the class they chose.
- **Heroes**: the blueprint (**GTO**); **GTO + population read**, which assumes every opponent plays like the average HandHQ heads-up player; and **GTO + read of this player**, which starts from the population read and learns the opponent as the match goes, counting the prior as 20 decisions per situation.

Both reads model the opponent as the blueprint tilted by a weight per situation and action class, track the opponent's range under that model and under the blueprint, and score each action with a one-step look-ahead under each. They deviate only where the read changes the answer by more than 3% of the pot. Each hero plays 4 matches of 2,500 deals against each opponent; every deal is played twice with seats swapped, all-ins are scored by equity, and all heroes see the same deals, so each reads hero is compared with GTO hand by hand. That's **20,000 hands per opponent per hero**, and the heroes never play each other.

### Main run

![reads minus GTO per opponent](results/figures/exp3_hu100.png)

| reads minus GTO, same deals (bb/100) | population read | read of this player |
|---|---|---|
| vs gto (safety check) | -2.3 [-20.0, +15.4] | +5.5 [-12.8, +23.9] |
| vs the 4 leaky cartoons, pooled | +1.0 [-8.0, +10.1] | **+27.1 [+16.8, +37.4]** |
| vs the 12 clones, pooled | **-14.8 [-19.9, -9.7]** | **-38.0 [-45.4, -30.7]** |

Against the cartoons the per-player read wins most against the maniac (+68.0, CI +41.4 to +94.7), then nit (+17.5) and passive (+16.6), both just short of significance on their own. The population read doesn't help there, as expected: the cartoons don't play like the HandHQ population.

How many hands until the edge shows? Against the cartoons, the per-player read is behind over the first 500 hands of a match (-23, CI -58 to +12) and ahead on average in every 500-hand stretch after that. Against the clones it never gets ahead.

![reads minus GTO by hands into the match](results/figures/exp3_hu100_curve.png)

**Why it lost to the clones.** The read of this player deviated at 29% of its decisions against the clones, against 7% against the cartoons. Replaying 600 hands against one clone (clone_07) showed where: most deviations were preflop 3-bets in place of a call or a fold, and about half of all deviations went to an action the blueprint plays under 5% of the time with that hand, such as a 3-bet with K3o that the blueprint folds every time. The trigger was a small difference in the read (the opponent 4-bets 7% of the time instead of 9%), which makes a 3-bet look good when the look-ahead assumes the hand checks down after one reply. Comparing against the blueprint's own look-ahead values cancels that blind spot for actions the blueprint plays, but not for actions it never plays with that hand, where the look-ahead is far too optimistic. Against a cartoon the read is exactly right, so this rarely hurts. Against a clone, whose deviations don't follow the tilted-blueprint pattern, it hurts a lot.

### Follow-up: reads that stay within the blueprint's support

Decided after seeing the main run (DECISIONS.md), and played on fresh deals: both reads heroes may only shift between actions the blueprint plays at least 5% of the time with this hand. At equilibrium those actions are all worth the same against the blueprint, so in theory this costs nothing against a GTO opponent.

![follow-up, reads within support](results/figures/exp3_hu100_safe.png)

| reads minus GTO, same deals (bb/100) | population read | read of this player |
|---|---|---|
| vs gto (safety check) | +5.5 [-10.4, +21.4] | +6.1 [-9.9, +22.1] |
| vs the 4 leaky cartoons, pooled | -0.5 [-8.6, +7.6] | +3.9 [-4.4, +12.3] |
| vs the 12 clones, pooled | **-8.2 [-12.7, -3.7]** | +0.2 [-5.0, +5.4] |

The per-player read now deviates at 13% of decisions against clones (2.6% against cartoons) and no longer loses, but the edge against the cartoons is gone too: the maniac result fell from +68 to +0.9. That edge came from actions outside the blueprint's support, mostly calling down with hands the blueprint folds. Against the clones, the per-player read does better than the population read in 11 of 12 matchups, but its difference from GTO is significant for only one clone (clone_03, +20.7, CI +2.7 to +38.7), about what chance alone gives across 12 tests. Even within the support, the population read still loses 8 bb/100.

### What this does and doesn't say

- **Reads pay when the opponent model is right.** Against cartoons, which are exactly the tilted blueprint the reads assume, the per-player read found the leak within about 500 hands and won 27 bb/100 more than GTO.
- **When the model is wrong, leaving the blueprint is expensive, and staying inside it buys nothing here.** Real players' deviations from GTO aren't a uniform tilt of the blueprint: a clone that bets more doesn't add the blueprint's bluffs and value hands in proportion. So the read's picture of their range is off, and the look-ahead acts on that wrong picture.
- **Plain GTO is the bar to beat, and it's high.** It beats these clones by about 40 bb/100 without looking at them.
- **It doesn't show that reads can't beat GTO against real players.** It shows that this opponent model (one weight per situation and action class) plus a one-step look-ahead isn't enough. The obvious improvements are a range model learned from showdowns, a look-ahead that plays out later streets (re-solving the subgame against the modeled opponent), and robust counter-strategies in the spirit of Johanson et al. (2007), which limit how far the hero trusts the model.
- **Limits.** The clones are models of real players, not the people, and they don't adapt. The blueprint is exploitable (above). With 20,000 hands per matchup each clone's result is only good to about ±15 to ±30 bb/100; pooled over 12 clones it's about ±5 to ±7.
