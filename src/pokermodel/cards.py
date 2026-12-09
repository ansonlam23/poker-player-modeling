"""Cards, a vectorized 7-card evaluator, and Monte Carlo equity.

Cards are ints 0..51: rank = card // 4 (0 is a deuce, 12 an ace), suit = card % 4.
`score7` rates many 7-card hands at once with numpy, so equity estimates
over a few hundred random runouts cost well under a millisecond. Tests check
it against PokerKit's evaluator.
"""

import numpy as np

RANKS = "23456789TJQKA"
SUITS = "cdhs"
R = np.arange(13)
BASE = 13


def card_from_str(text):
    return RANKS.index(text[0]) * 4 + SUITS.index(text[1])


def card_to_str(card):
    return RANKS[card // 4] + SUITS[card % 4]


def top_ranks(mask, k):
    """Highest k ranks where mask is true, descending, padded with -1. mask is (N, 13)."""
    values = np.where(mask, R, -1)
    return -np.sort(-values, axis=1)[:, :k]


def straight_top(present):
    """Top rank of the best straight in each row of a (N, 13) presence mask, or -1."""
    # put the ace below the deuce too, so A-2-3-4-5 counts
    extended = np.concatenate([present[:, 12:13], present], axis=1)
    top = np.full(len(present), -1)
    for t in range(13, 3, -1):
        found = extended[:, t - 4 : t + 1].all(axis=1)
        top = np.where((top < 0) & found, t - 1, top)
    return top


def encode(category, kickers):
    score = category.astype(np.int64)
    for j in range(5):
        k = np.zeros(len(category), dtype=np.int64)
        if j < kickers.shape[1]:
            k = np.maximum(kickers[:, j], 0)
        score = score * BASE + k
    return score


def pad(columns):
    return np.stack(columns, axis=1)


def score7(cards):
    """Comparable score for each row of 7 cards (higher wins)."""
    cards = np.asarray(cards)
    ranks = cards // 4
    suits = cards % 4
    counts = (ranks[..., None] == R).sum(axis=1)
    suit_counts = (suits[..., None] == np.arange(4)).sum(axis=1)
    present = counts > 0

    flush_suit = suit_counts.argmax(axis=1)
    has_flush = suit_counts.max(axis=1) >= 5
    in_flush = suits == flush_suit[:, None]
    flush_present = ((ranks[..., None] == R) & in_flush[..., None]).any(axis=1)
    sf_top = np.where(has_flush, straight_top(flush_present), -1)
    st_top = straight_top(present)

    quads = top_ranks(counts == 4, 1)[:, 0]
    trips = top_ranks(counts == 3, 2)
    pairs = top_ranks(counts == 2, 3)
    singles = top_ranks(counts == 1, 5)

    def best_other(exclude):
        mask = present.copy()
        for col in exclude:
            hit = col >= 0
            mask[hit, col[hit]] = False
        return top_ranks(mask, 1)[:, 0]

    options = [
        (has_flush & (sf_top >= 0), 8, pad([sf_top])),
        (quads >= 0, 7, pad([quads, best_other([quads])])),
        ((trips[:, 0] >= 0) & ((trips[:, 1] >= 0) | (pairs[:, 0] >= 0)), 6, pad([trips[:, 0], np.maximum(trips[:, 1], pairs[:, 0])])),
        (has_flush, 5, top_ranks(flush_present, 5)),
        (st_top >= 0, 4, pad([st_top])),
        (trips[:, 0] >= 0, 3, pad([trips[:, 0], singles[:, 0], singles[:, 1]])),
        (pairs[:, 1] >= 0, 2, pad([pairs[:, 0], pairs[:, 1], best_other([pairs[:, 0], pairs[:, 1]])])),
        (pairs[:, 0] >= 0, 1, pad([pairs[:, 0], singles[:, 0], singles[:, 1], singles[:, 2]])),
    ]
    score = encode(np.zeros(len(cards), dtype=np.int64), singles)
    decided = np.zeros(len(cards), dtype=bool)
    for condition, category, kickers in options:
        take = condition & ~decided
        if take.any():
            score = np.where(take, encode(np.full(len(cards), category), kickers), score)
        decided |= condition
    return score


def equity(hole, board, rng, samples=300):
    """Chance `hole` beats one random hand by the river (ties count half)."""
    hole = list(hole)
    board = list(board)
    used = np.zeros(52, dtype=bool)
    used[hole + board] = True
    deck = np.flatnonzero(~used)
    need = 2 + 5 - len(board)
    picks = np.argsort(rng.random((samples, len(deck))), axis=1)[:, :need]
    drawn = deck[picks]
    runout = drawn[:, 2:]
    board_rows = np.concatenate([np.tile(board, (samples, 1)).astype(int), runout], axis=1)
    mine = score7(np.concatenate([np.tile(hole, (samples, 1)), board_rows], axis=1))
    theirs = score7(np.concatenate([drawn[:, :2], board_rows], axis=1))
    return float(((mine > theirs) + 0.5 * (mine == theirs)).mean())


def preflop_table(rng, samples=4000):
    """Heads-up equity vs a random hand for each of the 169 starting hands, keyed (hi, lo, suited)."""
    table = {}
    for hi in range(13):
        for lo in range(hi + 1):
            for suited in (True, False):
                if hi == lo and suited:
                    continue
                first = hi * 4
                if suited:
                    second = lo * 4
                else:
                    second = lo * 4 + 1
                table[(hi, lo, suited)] = equity([first, second], [], rng, samples)
    return table


def preflop_key(hole):
    a, b = hole
    hi = max(a // 4, b // 4)
    lo = min(a // 4, b // 4)
    return hi, lo, (a % 4 == b % 4) and hi != lo
