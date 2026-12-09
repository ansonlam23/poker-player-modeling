"""What a player's actions say about their hand.

Every model-driven bot acts in strength order within its current range: if
the model says 40% fold here, the weakest 40% of the hands it could still
hold fold, the next slice checks or calls, the strongest bet, and a bluff
slice at the very bottom bets too. A range is a set of samples (random hands
on random boards with their strength percentile on each street). Each action
keeps the samples that would have taken it. Using random boards instead of
the real one is an approximation that keeps this cheap.

The hero reads opponents the same way, with its own model's predictions, so
"top 30% of what they could have here" means the same thing on both sides.
"""

import numpy as np

from pokermodel.walk import CALL, CHECK, FOLD, LARGE, SMALL

MIN_SAMPLES = 60
SIZES = [SMALL, SMALL + 1, LARGE]


def action_regions(p, facing, can_raise, bluff):
    """Within-range percentile intervals for each choice: "f", "cc", and each bet size."""
    bets = np.array(p[SMALL:], dtype=float)
    fold = float(p[FOLD])
    passive = float(p[CHECK] + p[CALL])
    if not facing:
        passive += fold
        fold = 0.0
    if not can_raise:
        passive += bets.sum()
        bets[:] = 0.0
    total = fold + passive + bets.sum()
    bets /= total
    fold /= total
    passive /= total
    regions = {"f": [], "cc": []}
    for size in SIZES:
        regions[size] = []
    edge = 0.0
    for k, size in enumerate(SIZES):
        regions[size].append((edge, edge + bluff * bets[k]))
        edge += bluff * bets[k]
    regions["f"].append((edge, edge + fold))
    edge += fold
    regions["cc"].append((edge, edge + passive))
    edge += passive
    # value bets: bigger sizes for stronger hands
    for k, size in enumerate(SIZES):
        regions[size].append((edge, edge + (1 - bluff) * bets[k]))
        edge += (1 - bluff) * bets[k]
    for key in regions:
        regions[key] = [(lo, hi) for lo, hi in regions[key] if hi > lo]
    return regions


def region_of(regions, v):
    best = None
    for key, intervals in regions.items():
        for lo, hi in intervals:
            if lo <= v < hi:
                return key
            if best is None or hi > best[1]:
                best = (key, hi)
    # rounding left v just past the top edge
    return best[0]


def choice_of_label(label):
    if label == FOLD:
        return "f"
    if label in (CHECK, CALL):
        return "cc"
    return label


class Ranges:
    def __init__(self, paths):
        self.paths = paths

    def everything(self):
        return np.ones(len(self.paths), dtype=bool)

    def position(self, street, u, mask):
        """Percentile of raw strength u among the hands still in the range."""
        return float((self.paths[mask, street] < u).mean())

    def positions(self, street, mask):
        """Within-range percentile of every sample in the range (others get -1)."""
        values = self.paths[mask, street]
        ranks = np.empty(len(values))
        ranks[np.argsort(values, kind="stable")] = np.arange(len(values)) / len(values)
        out = np.full(len(self.paths), -1.0)
        out[mask] = ranks
        return out

    def select(self, street, mask, intervals):
        """The part of the range whose within-range percentile falls in `intervals`."""
        v = self.positions(street, mask)
        keep = np.zeros(len(self.paths), dtype=bool)
        for lo, hi in intervals:
            keep |= (v >= lo) & (v < hi)
        if hi_reaches_top(intervals):
            keep |= v >= 1.0 - 1e-12
        return mask & keep

    def narrow(self, street, mask, intervals):
        """Range after an action; if too few samples would be left, keep the old range."""
        kept = self.select(street, mask, intervals)
        if kept.sum() < MIN_SAMPLES:
            return mask
        return kept


def hi_reaches_top(intervals):
    return any(hi >= 1.0 - 1e-9 for _, hi in intervals)
