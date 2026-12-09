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

Not answered yet.
