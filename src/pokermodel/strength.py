"""Hand strength as a percentile, and how a hand fares against part of a range.

Bots act in strength order: if a player's model says 40% fold here, the
weakest 40% of holdings fold. Preflop strength comes from the 169 starting
hands' equity against a random hand. After the flop it's equity against a
random hand, mapped through that street's distribution so it reads as a
percentile over random holdings.

`win[street, i, j]` is the chance a hand in percentile bucket i beats one in
bucket j, estimated once by simulation. From it, `vs_top(u, q)` is the chance
of beating a hand from the top q of a range, which is what you face when a
strength-ordered opponent continues with probability q.
"""

from pathlib import Path

import numpy as np

from pokermodel.cards import equity, preflop_key, preflop_table, score7

TABLES = Path("results/models/strength_tables.npz")
GRID = 20
EQUITY_SAMPLES = 120
BOARD_SIZES = [0, 3, 4, 5]


def combos(hi, lo, suited):
    if hi == lo:
        return 6
    if suited:
        return 4
    return 12


def preflop_percentiles(rng):
    eq = preflop_table(rng)
    keys = list(eq)
    weights = np.array([combos(*k) for k in keys], dtype=float)
    values = np.array([eq[k] for k in keys])
    table = np.zeros((13, 13, 2))
    for k, e in zip(keys, values):
        below = weights[values < e].sum() + 0.5 * weights[values == e].sum()
        table[k[0], k[1], int(k[2])] = below / weights.sum()
    return table


def random_spot(rng, board_size):
    cards = rng.permutation(52)
    return list(cards[:2]), list(cards[2 : 2 + board_size]), cards


def street_cdfs(rng, samples):
    cdf = np.zeros((4, samples))
    for street in (1, 2, 3):
        values = []
        for _ in range(samples):
            hole, board, _ = random_spot(rng, BOARD_SIZES[street])
            values.append(equity(hole, board, rng, EQUITY_SAMPLES))
        cdf[street] = np.sort(values)
    return cdf


def bucket(u):
    return min(int(u * GRID), GRID - 1)


class Strength:
    def __init__(self, preflop, cdf, win):
        self.preflop = preflop
        self.cdf = cdf
        self.win = win

    @classmethod
    def load(cls, path=TABLES):
        data = np.load(path)
        return cls(data["preflop"], data["cdf"], data["win"])

    def percentile(self, hole, board, rng):
        if not board:
            hi, lo, suited = preflop_key(hole)
            return float(self.preflop[hi, lo, int(suited)])
        street = BOARD_SIZES.index(len(board))
        e = equity(hole, board, rng, EQUITY_SAMPLES)
        return float(np.searchsorted(self.cdf[street], e) / self.cdf.shape[1])

    def vs_top(self, street, u, q):
        """Chance of beating a hand drawn from the top q (0..1) of a range."""
        k = int(np.clip(round(q * GRID), 1, GRID))
        return float(self.win[street, bucket(u), GRID - k :].mean())

    def vs_bottom(self, street, u, q):
        k = int(np.clip(round(q * GRID), 1, GRID))
        return float(self.win[street, bucket(u), :k].mean())

    def win_against(self, street, u, values):
        """Chance of beating a hand whose strength percentile is drawn from `values`."""
        if len(values) == 0:
            return 0.5
        columns = np.minimum((np.asarray(values) * GRID).astype(int), GRID - 1)
        return float(self.win[street, bucket(u), columns].mean())


def win_grid(strength, rng, samples):
    """Smoothed P(bucket i beats bucket j) per street, from random heads-up runouts."""
    grid = np.zeros((4, GRID, GRID))
    for street in range(4):
        wins = np.full((GRID, GRID), 0.5)
        counts = np.ones((GRID, GRID))
        for _ in range(samples):
            cards = rng.permutation(52)
            a, b = list(cards[:2]), list(cards[2:4])
            board = list(cards[4 : 4 + BOARD_SIZES[street]])
            full = list(cards[4:9])
            ua = bucket(strength.percentile(a, board, rng))
            ub = bucket(strength.percentile(b, board, rng))
            sa, sb = score7(np.array([a + full, b + full]))
            result = 0.5
            if sa > sb:
                result = 1.0
            elif sa < sb:
                result = 0.0
            wins[ua, ub] += result
            counts[ua, ub] += 1
            wins[ub, ua] += 1.0 - result
            counts[ub, ua] += 1
        grid[street] = wins / counts
    return grid


def strength_paths(strength, rng, samples):
    """Percentile on every street for random hands on random boards (for range tracking)."""
    paths = np.zeros((samples, 4))
    for k in range(samples):
        cards = rng.permutation(52)
        hole, board = list(cards[:2]), list(cards[2:7])
        for street in range(4):
            paths[k, street] = strength.percentile(hole, board[: BOARD_SIZES[street]], rng)
    return paths


def build(seed=0, cdf_samples=3000, grid_samples=8000, path_samples=5000, path=TABLES):
    rng = np.random.default_rng(seed)
    preflop = preflop_percentiles(rng)
    cdf = street_cdfs(rng, cdf_samples)
    strength = Strength(preflop, cdf, None)
    win = win_grid(strength, rng, grid_samples)
    paths = strength_paths(strength, rng, path_samples)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, preflop=preflop, cdf=cdf, win=win, paths=paths)
    return Strength(preflop, cdf, win), paths


def load_or_build():
    """(Strength, strength paths), building and caching the tables the first time."""
    if TABLES.exists():
        data = np.load(TABLES)
        if "paths" in data:
            return Strength(data["preflop"], data["cdf"], data["win"]), data["paths"]
    return build()
