# References

Checked against arXiv, PMLR, NeurIPS, Zenodo and the Alberta CPRG pages (December 2026).
Where a detail couldn't be confirmed on a primary page it says so.

## Opponent modeling in poker

- **Davidson, Billings, Schaeffer, Szafron (2000).** "Improved Opponent Modeling in Poker." Proc. International Conference on Artificial Intelligence (ICAI 2000), Las Vegas, pp. 1467–1473. https://webdocs.cs.ualberta.ca/~games/poker/publications/ICAI00.pdf
  Poki's opponent model: a neural net over ~19 context features predicting fold/call/raise, used to improve on simple frequency counts. The closest ancestor of this repo's population vs player-aware predictors.
- **Billings, Davidson, Schaeffer, Szafron (2002).** "The Challenge of Poker." *Artificial Intelligence* 134(1–2):201–240. https://doi.org/10.1016/S0004-3702(01)00130-8
  The Poki architecture: hand strength / potential based betting plus per-opponent statistical models, and why opponent modeling is central to strong play.
- **Southey, Bowling, Larson, Piccione, Burch, Billings, Rayner (2005).** "Bayes' Bluff: Opponent Modelling in Poker." UAI 2005. https://arxiv.org/abs/1207.1411
  Posterior over opponent strategies from observed play (including partially observed hands), starting from a prior and responding to the posterior. The "population prior + per-player evidence" idea in Bayesian form.
- **Johanson, Zinkevich, Bowling (2007).** "Computing Robust Counter-Strategies." NIPS 20, pp. 721–728. https://proceedings.neurips.cc/paper/2007/hash/6e7b33fdea3adc80ebd648fffb665bb8-Abstract.html
  Restricted Nash response: trade off exploiting a model against being exploitable if the model is wrong.
- **Johanson, Bowling (2009).** "Data Biased Robust Counter Strategies." AISTATS 2009, PMLR 5:264–271. https://proceedings.mlr.press/v5/johanson09a.html
  Same idea when the opponent model comes from limited observations: trust the data only where there is enough of it.
- **Ganzfried, Sandholm (2011).** "Game Theory-Based Opponent Modeling in Large Imperfect-Information Games." AAMAS 2011, pp. 533–540. https://www.cs.huji.ac.il/~jeff/aamas11/papers/B4_R56.pdf
  DBBR: compare the opponent's observed action frequencies to an approximate equilibrium, model their deviations, and best-respond to that.
- **Wu, Li, Zhao, Xu, Zhang, Fu, An, Xing (2021).** "L2E: Learning to Exploit Your Opponent." arXiv:2102.09381 (preprint). https://arxiv.org/abs/2102.09381
  Implicit opponent modeling: meta-learn a policy that adapts to a new opponent in a few interactions.
- **Caen, Winands, Soemers (2026).** "StratFormer: Adaptive Opponent Modeling and Exploitation in Imperfect-Information Games." arXiv:2604.25796, accepted at Computers and Games 2026. https://arxiv.org/abs/2604.25796
  Transformer that first learns an opponent-modeling head while playing GTO, then shifts toward best response. Leduc hold'em only; beats GTO's winnings against exploitable archetypes and gives up a little against GTO itself.

## Data and tools

- **Kim (2025).** "A Dataset of Poker Hand Histories." Zenodo, CC BY 4.0. Version used here: https://doi.org/10.5281/zenodo.17136841 (all versions: 10.5281/zenodo.10796885). Includes ~21.6M anonymized real-money NLHE hands from July 2009 ("HandHQ"), plus ACPC logs, WSOP 2023 and Pluribus hands.
- **Kim (2024).** "Recording and Describing Poker Hands." IEEE Conference on Games (CoG) 2024. https://doi.org/10.1109/CoG60054.2024.10645611 (arXiv:2312.11753). The PHH format.
- **Kim.** "PokerKit: A Comprehensive Python Library for Fine-Grained Multi-Variant Poker Game Simulations." *IEEE Transactions on Games*. https://doi.org/10.1109/TG.2023.3325637 (arXiv:2308.07327). Volume/pages not checked.
- **Maurer.** IRC Poker Database, Computer Poker Research Group, University of Alberta, 1995–2001. https://poker.cs.ualberta.ca/irc_poker_database.html (fallback dataset, not needed in the end if HandHQ IDs are usable).

## Also relevant

- **Teófilo, Reis (2013).** "Identifying Player's Strategies in No Limit Texas Hold'em Poker through the Analysis of Individual Moves." arXiv:1301.5943. Clusters real players' moves into styles from a hand database.
