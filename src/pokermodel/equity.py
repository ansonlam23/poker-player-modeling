"""Hero's equity against every possible opponent hand.

The heads-up reads bot asks this at each decision, so the work happens in a
small C file (fasteval.c) built on first use. Without a C compiler it falls
back to cards.score7, which gives the same answer much more slowly.
"""

import ctypes
import itertools
import subprocess
from pathlib import Path

import numpy as np

from pokermodel.blueprint import PAIRS
from pokermodel.cards import score7

SOURCE = Path(__file__).with_name("fasteval.c")
LIBRARY = SOURCE.with_suffix(".so")
# runouts sampled before the turn; from the turn on every runout is used
SAMPLES = 250

_lib = None


def library():
    """The compiled evaluator, or None if it can't be built."""
    global _lib
    if _lib is not None:
        return _lib
    stale = not LIBRARY.exists() or LIBRARY.stat().st_mtime < SOURCE.stat().st_mtime
    if stale:
        try:
            subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-o", str(LIBRARY), str(SOURCE)], check=True, capture_output=True)
        except (OSError, subprocess.CalledProcessError):
            return None
    lib = ctypes.CDLL(str(LIBRARY))
    ints = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    floats = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    longs = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
    lib.score_rows.argtypes = [ints, ctypes.c_int, longs]
    lib.score_rows_n.argtypes = [ints, ctypes.c_int, ctypes.c_int, longs]
    lib.equity_vs_all.argtypes = [ctypes.c_int, ctypes.c_int, ints, ctypes.c_int, ints, ctypes.c_int, ctypes.c_int, floats, floats]
    _lib = lib
    return lib


def scores(rows):
    """Score of each row of 5, 6 or 7 cards (best five; higher wins)."""
    rows = np.ascontiguousarray(rows, dtype=np.int32)
    lib = library()
    if lib is None:
        return score7(rows)
    out = np.empty(len(rows), dtype=np.int64)
    lib.score_rows_n(rows, len(rows), rows.shape[1], out)
    return out


def runouts(hole, board, rng, samples=SAMPLES):
    """(runs, cards) array of cards that finish the board."""
    used = np.zeros(52, dtype=bool)
    used[list(hole) + list(board)] = True
    deck = np.flatnonzero(~used)
    need = 5 - len(board)
    if need == 0:
        return np.zeros((1, 0), dtype=np.int32)
    if need == 1:
        return deck.reshape(-1, 1).astype(np.int32)
    picks = np.argsort(rng.random((samples, len(deck))), axis=1)[:, :need]
    return deck[picks].astype(np.int32)


def equity_vs_all(hole, board, rng, samples=SAMPLES):
    """Chance hole beats each of the 1326 pairs (in blueprint.PAIRS order) by the river; 0 for blocked pairs."""
    finish = runouts(hole, board, rng, samples)
    lib = library()
    wins = np.zeros(len(PAIRS))
    counts = np.zeros(len(PAIRS))
    if lib is not None:
        board_array = np.ascontiguousarray(board, dtype=np.int32)
        flat = np.ascontiguousarray(finish.reshape(-1), dtype=np.int32)
        lib.equity_vs_all(int(hole[0]), int(hole[1]), board_array, len(board), flat, len(finish), finish.shape[1], wins, counts)
    else:
        for run in finish:
            full = list(board) + [int(c) for c in run]
            live = np.ones(len(PAIRS), dtype=bool)
            for card in list(hole) + full:
                live &= (PAIRS[:, 0] != card) & (PAIRS[:, 1] != card)
            mine = score7(np.array([list(hole) + full]))[0]
            rows = np.concatenate([PAIRS[live], np.tile(full, (int(live.sum()), 1))], axis=1)
            theirs = score7(rows)
            wins[live] += (mine > theirs) + 0.5 * (mine == theirs)
            counts[live] += 1
    out = np.zeros(len(PAIRS))
    seen = counts > 0
    out[seen] = wins[seen] / counts[seen]
    return out


def versus(a, b, board, rng, samples=3000):
    """Chance hand a beats hand b by the river, ties half: every runout from the flop on, a sample preflop."""
    used = set(a) | set(b) | set(board)
    deck = [c for c in range(52) if c not in used]
    need = 5 - len(board)
    if need == 0:
        runs = np.zeros((1, 0), dtype=np.int64)
    elif need <= 2:
        runs = np.array(list(itertools.combinations(deck, need)))
    else:
        picks = np.argsort(rng.random((samples, len(deck))), axis=1)[:, :need]
        runs = np.array(deck)[picks]
    full = np.concatenate([np.tile(np.array(board, dtype=np.int64), (len(runs), 1)), runs], axis=1)
    mine = scores(np.concatenate([np.tile(a, (len(runs), 1)), full], axis=1))
    theirs = scores(np.concatenate([np.tile(b, (len(runs), 1)), full], axis=1))
    return float(((mine > theirs) + 0.5 * (mine == theirs)).mean())
