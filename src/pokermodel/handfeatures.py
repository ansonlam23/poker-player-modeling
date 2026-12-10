"""What every possible hole-card pair looks like on a board, all 1,326 at once.

The range model scores all pairs together, so these are arrays with one row
per pair in blueprint.PAIRS order. Preflop a hand is its starting-hand
strength and shape. After the flop it's how its made hand ranks against every
other live pair on this board, plus whether it has a flush or straight draw.
"""

from collections import OrderedDict

import numpy as np

from pokermodel.blueprint import PAIRS
from pokermodel.equity import scores
from pokermodel.strength import Strength

PREFLOP = ["pf", "pf2", "pair", "suited", "connected", "high"]
POSTFLOP = ["made", "made2", "flush_draw", "open_ender", "gutshot", "pf"]
N_FEATURES = 6
CACHE_SIZE = 256

RANK_HI = np.maximum(PAIRS[:, 0] // 4, PAIRS[:, 1] // 4)
RANK_LO = np.minimum(PAIRS[:, 0] // 4, PAIRS[:, 1] // 4)
SAME_SUIT = (PAIRS[:, 0] % 4) == (PAIRS[:, 1] % 4)


def straight_table():
    """has_straight[mask] for every 13-bit rank mask (the ace also plays low)."""
    masks = np.arange(1 << 13)
    extended = (masks << 1) | ((masks >> 12) & 1)
    out = np.zeros(len(masks), dtype=bool)
    for top in range(4, 14):
        need = 0x1F << (top - 4)
        out |= (extended & need) == need
    return out


HAS_STRAIGHT = straight_table()
_preflop_pct = None
_cache = OrderedDict()


def preflop_percentiles():
    """Each pair's starting-hand strength as a percentile over random hands."""
    global _preflop_pct
    if _preflop_pct is None:
        table = Strength.load().preflop
        suited = (SAME_SUIT & (RANK_HI != RANK_LO)).astype(int)
        _preflop_pct = table[RANK_HI, RANK_LO, suited].astype(np.float32)
    return _preflop_pct


def preflop_features():
    pf = preflop_percentiles()
    out = np.zeros((len(PAIRS), N_FEATURES), dtype=np.float32)
    out[:, 0] = pf
    out[:, 1] = pf * pf
    out[:, 2] = RANK_HI == RANK_LO
    out[:, 3] = SAME_SUIT
    out[:, 4] = (RANK_HI - RANK_LO) == 1
    out[:, 5] = RANK_HI / 12.0
    return out


def live_pairs(cards):
    live = np.ones(len(PAIRS), dtype=bool)
    for card in cards:
        live &= (PAIRS[:, 0] != card) & (PAIRS[:, 1] != card)
    return live


def made_percentile(board, live):
    """Rank of each live pair's best hand among all live pairs, 0 (worst) to 1."""
    rows = np.concatenate([PAIRS[live], np.tile(np.asarray(board), (live.sum(), 1))], axis=1)
    s = scores(rows)
    order = np.sort(s)
    below = np.searchsorted(order, s, side="left")
    above = np.searchsorted(order, s, side="right")
    out = np.zeros(len(PAIRS), dtype=np.float32)
    out[live] = (below + above) / (2.0 * len(s))
    return out


def draws(board, live):
    """Flush draw, open-ender and gutshot flags, only where the hole cards help."""
    board = np.asarray(board)
    flush = np.zeros(len(PAIRS), dtype=bool)
    if len(board) < 5:
        board_suits = np.bincount(board % 4, minlength=4)
        for suit in range(4):
            in_hole = (PAIRS[:, 0] % 4 == suit).astype(int) + (PAIRS[:, 1] % 4 == suit)
            flush |= (board_suits[suit] + in_hole == 4) & (in_hole > 0)
    outs = np.zeros(len(PAIRS), dtype=int)
    if len(board) < 5:
        board_mask = int(np.bitwise_or.reduce(1 << (board // 4)))
        mask = board_mask | (1 << RANK_HI) | (1 << RANK_LO)
        for r in range(13):
            makes = HAS_STRAIGHT[mask | (1 << r)] & ~HAS_STRAIGHT[mask]
            board_alone = HAS_STRAIGHT[board_mask | (1 << r)]
            outs += makes & ~board_alone
    return flush & live, (outs >= 2) & live, (outs == 1) & live


def postflop_features(board):
    live = live_pairs(board)
    made = made_percentile(board, live)
    flush, open_ender, gutshot = draws(board, live)
    out = np.zeros((len(PAIRS), N_FEATURES), dtype=np.float32)
    out[:, 0] = made
    out[:, 1] = made * made
    out[:, 2] = flush
    out[:, 3] = open_ender
    out[:, 4] = gutshot
    out[:, 5] = preflop_percentiles()
    return out


def features(board):
    """(1326, 6) features of every pair on this board (preflop if the board is empty), cached."""
    key = tuple(int(c) for c in board)
    found = _cache.get(key)
    if found is not None:
        _cache.move_to_end(key)
        return found
    if key:
        found = postflop_features(key)
    else:
        found = preflop_features()
    _cache[key] = found
    if len(_cache) > CACHE_SIZE:
        _cache.popitem(last=False)
    return found


def strength(board):
    """The one number per pair the per-player read leans on: preflop or made-hand percentile."""
    return features(board)[:, 0]
