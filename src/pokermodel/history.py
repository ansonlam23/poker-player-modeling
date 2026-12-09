"""Each player's running history, built only from hands that are over.

Hands are processed in start-time order. A finished hand's per-player
summaries are held back until the hand's end bound has passed, and only then
added to each player's totals. Every decision in a hand sees the totals as
they stood when that hand started, so neither the hand itself nor a hand the
same player is still playing at another table can leak in. That matters
here: HandHQ regulars play many tables at once.

We only know when hands start. A hand must be over by the time the next hand
at the same table starts, so that's the end bound, capped at MAX_HAND_SECONDS
(no online hand in this data takes ten minutes).
"""

import heapq

import numpy as np

MAX_HAND_SECONDS = 600
MIN_HAND_SECONDS = 1


def end_bounds(starts, tables):
    """starts: int seconds; tables: int codes. Returns each hand's end bound in seconds."""
    starts = np.asarray(starts, dtype=np.int64)
    tables = np.asarray(tables)
    order = np.lexsort((starts, tables))
    s = starts[order]
    t = tables[order]
    ends = s + MAX_HAND_SECONDS
    next_same_table = t[1:] == t[:-1]
    ends[:-1] = np.where(next_same_table, np.minimum(s[1:], ends[:-1]), ends[:-1])
    ends = np.maximum(ends, s + MIN_HAND_SECONDS)
    out = np.empty_like(ends)
    out[order] = ends
    return out


class HistoryBook:
    """Totals per player, fed only once a hand's end bound has passed."""

    def __init__(self, width):
        self.width = width
        self.totals = {}
        self.pending = []
        self.pushed = 0
        self.zero = np.zeros(width, dtype=np.int64)

    def release_until(self, t):
        pending = self.pending
        while pending and pending[0][0] <= t:
            _, _, player, vector = heapq.heappop(pending)
            total = self.totals.get(player)
            if total is None:
                self.totals[player] = vector.astype(np.int64)
            else:
                total += vector

    def hold(self, end, player, vector):
        # the counter breaks ties so numpy arrays never get compared
        self.pushed += 1
        heapq.heappush(self.pending, (end, self.pushed, player, vector))

    def get(self, player):
        total = self.totals.get(player)
        if total is None:
            return self.zero
        return total
