"""Putting a heads-up opponent on a range with the range model, like a player would.

RangeReadsBot is ReadsBot with a different read. It never sees the
opponent's cards. It starts them on every hand, and after each of their
actions keeps each pair in proportion to how likely the range model
(rangemodel.py) says they'd play that pair that way, from the table as it
stood. Its look-ahead asks the same model how they'd reply to each bet. The
GTO side of the comparison is unchanged: the blueprint's own range and
replies, so a read that matches the blueprint never moves it.

PlayerRead adjusts the population model to one opponent as hands go by:
for each situation and action class it adds b + g * (strength - 0.5) to the
model's logits, so a player can bet more often overall (b) and with a
different kind of hand (g). It learns from every hand, with the cards
unknown unless they were shown at showdown.

RangeClone is the other side: an opponent that acts as often as a real
player did (the Experiment 3 action model with that player's history) but
picks which hands to do it with from a range model fitted on other players.
"""

from dataclasses import replace

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from pokermodel import handfeatures
from pokermodel.blueprint import PAIRS
from pokermodel.headsup import sample, to_table
from pokermodel.rangemodel import (
    FOLD,
    N_CLASSES,
    PASSIVE,
    boards_by_street,
    label_class,
    pair_index,
    situation,
)
from pokermodel.reads import FixedReads, ReadsBot, live_pairs, ones
from pokermodel.walk import CALL, CHECK, CONTEXTS, LARGE, MEDIUM, SMALL, walk

N_CONTEXTS = len(CONTEXTS)
SIGMA_B = 0.5
SIGMA_G = 1.0
BUCKETS = 16
# refit after this many new hands, or a tenth of the hands seen, whichever is more
REFIT_EVERY = 10
NEG = -30.0
AGGRESSIVE = [2, 3, 4]
CLASS_LABEL = {2: SMALL, 3: MEDIUM, 4: LARGE}


class PlayerRead:
    """How one opponent differs from the population, as logit offsets per situation and class."""

    def __init__(self, sigma_b=SIGMA_B, sigma_g=SIGMA_G):
        self.sigma_b = sigma_b
        self.sigma_g = sigma_g
        self.b = np.zeros((N_CONTEXTS, N_CLASSES))
        self.g = np.zeros((N_CONTEXTS, N_CLASSES))
        self.parts = []
        self.hands = 0
        self.next_fit = REFIT_EVERY

    def extra(self, context, board):
        s = handfeatures.strength(board) - 0.5
        return self.b[context][None, :] + s[:, None] * self.g[context][None, :]

    def add_hand(self, decisions, posterior):
        """decisions: (context, class, board, population log probs) for each of their actions; posterior over pairs."""
        for context, label, board, log_probs in decisions:
            self.parts.append(compress(context, label, handfeatures.strength(board), log_probs, posterior))
        self.hands += 1
        if self.hands >= self.next_fit and self.parts:
            self.fit()
            self.next_fit = self.hands + max(REFIT_EVERY, self.hands // 10)

    def fit(self):
        data = [np.concatenate(column) for column in zip(*self.parts)]
        data.append(np.eye(N_CONTEXTS)[data[0]])
        start = np.concatenate([self.b.ravel(), self.g.ravel()])
        result = minimize(objective, start, args=(data, self.sigma_b, self.sigma_g), jac=True, method="L-BFGS-B", options={"maxiter": 40})
        half = N_CONTEXTS * N_CLASSES
        self.b = result.x[:half].reshape(N_CONTEXTS, N_CLASSES)
        self.g = result.x[half:].reshape(N_CONTEXTS, N_CLASSES)


def compress(context, label, strength, log_probs, posterior):
    """One decision as up to BUCKETS rows: hands grouped by strength, weighted by the posterior."""
    w = np.asarray(posterior, dtype=float)
    keep = w > 1e-9
    bins = np.minimum((strength[keep] * BUCKETS).astype(int), BUCKETS - 1)
    lp = np.maximum(log_probs[keep], NEG)
    weight = np.bincount(bins, weights=w[keep], minlength=BUCKETS)
    used = weight > 0
    mean_s = np.bincount(bins, weights=w[keep] * strength[keep], minlength=BUCKETS)[used] / weight[used]
    mean_lp = np.stack([np.bincount(bins, weights=w[keep] * lp[:, a], minlength=BUCKETS) for a in range(N_CLASSES)], axis=1)
    mean_lp = mean_lp[used] / weight[used][:, None]
    n = used.sum()
    total = weight[used].sum()
    return (
        np.full(n, context),
        np.full(n, label),
        weight[used] / total,
        mean_s,
        mean_lp,
    )


def objective(x, data, sigma_b, sigma_g):
    """Minus the expected log likelihood plus the Gaussian prior, and its gradient."""
    contexts, labels, weights, strength, base, onehot = data
    half = N_CONTEXTS * N_CLASSES
    b = x[:half].reshape(N_CONTEXTS, N_CLASSES)
    g = x[half:].reshape(N_CONTEXTS, N_CLASSES)
    s = strength - 0.5
    logits = base + b[contexts] + s[:, None] * g[contexts]
    # classes the model rules out stay ruled out
    logits = np.where(base <= NEG, NEG, logits)
    log_p = logits - logsumexp(logits, axis=1, keepdims=True)
    rows = np.arange(len(labels))
    ll = weights @ log_p[rows, labels]
    d = -np.exp(log_p) * weights[:, None]
    d[rows, labels] += weights
    d = np.where(base <= NEG, 0.0, d)
    grad_b = onehot.T @ d
    grad_g = onehot.T @ (d * s[:, None])
    penalty = (b**2).sum() / (2 * sigma_b**2) + (g**2).sum() / (2 * sigma_g**2)
    grad = np.concatenate([(-grad_b + b / sigma_b**2).ravel(), (-grad_g + g / sigma_g**2).ravel()])
    return -ll + penalty, grad


def renormalized(weights, board):
    w = weights * live_pairs(board)
    if w.sum() <= 0:
        w = live_pairs(board).astype(float)
    return w / w.sum()


class RangeReadsBot(ReadsBot):
    """The blueprint, plus deviations where the range model's read of the opponent says they pay."""

    def __init__(self, blueprint, model, player_read=None, margin=0.03, support=0.05, within_support=False):
        super().__init__(blueprint, FixedReads(ones()), margin, support, within_support)
        self.model = model
        self.player_read = player_read

    def reset(self, rng):
        super().reset(rng)
        self.rows_seen = 0
        self.mine = []
        self.spot = None
        self.start = 0
        self.reply_cache = {}

    def opponent_moved(self, index, k, board):
        # only the blueprint's range here; the model's range follows walk rows in read_rows
        if len(self.bp.nodes[index].children) < 2:
            return
        probs = self.bp.all_probs(index, board)
        self.gto_range = renormalized(self.gto_range * probs[:, k], board)

    def extra(self, context, board):
        if self.player_read is None:
            return None
        return self.player_read.extra(context, board)

    def read_rows(self, hand, rows, seat):
        """Narrow the opponent's range with each of their actions we haven't counted yet."""
        name = hand.players[1 - seat]
        theirs = [r for r in rows if r["player"] == name]
        boards = boards_by_street(hand.actions)
        for row in theirs[self.rows_seen :]:
            board = boards[min(row["street"], len(boards) - 1)]
            context = row["context"]
            facing = row["to_call"] > 1e-9
            label = label_class(row)
            log_probs = self.model.log_probs(context, situation(row), board, facing)
            self.mine.append((context, label, board, log_probs))
            narrowed = log_probs
            extra = self.extra(context, board)
            if extra is not None:
                narrowed = self.model.log_probs(context, situation(row), board, facing, extra)
            self.range = renormalized(self.range * np.exp(narrowed[:, label]), board)
        self.rows_seen = len(theirs)

    def act(self, spot):
        moves, index, start, _ = self.bp.walk(spot.hand.actions)
        self.catch_up(moves, spot.seat)
        probe = replace(spot.hand, actions=spot.hand.actions + [f"p{spot.seat + 1} f"])
        rows, _ = walk(probe)
        self.read_rows(spot.hand, rows[:-1], spot.seat)
        self.spot = spot
        self.start = start
        self.reply_cache = {}
        gto = self.bp.probs(index, spot.hole, spot.board)
        k = self.choose(index, spot, gto)
        return to_table(self.bp.nodes, index, k, start)

    def observe(self, hand, seat):
        super().observe(hand, seat)
        if self.player_read is None:
            return
        rows, _ = walk(hand)
        self.read_rows(hand, rows, seat)
        if not self.mine:
            return
        shown = hand.extra.get("shown", {}).get(1 - seat)
        posterior = self.range
        if self.spot is not None:
            posterior = renormalized(self.range, list(self.spot.hole) + list(boards_by_street(hand.actions)[-1]))
        if shown is not None:
            posterior = np.zeros(len(PAIRS))
            posterior[pair_index(shown)] = 1.0
        self.player_read.add_hand(self.mine, posterior)

    def replies(self, index, board, use_read):
        """The opponent's replies after our bet: the model's class chances, split within a class like the blueprint."""
        probs = self.bp.all_probs(index, board)
        node = self.bp.nodes[index]
        if not use_read or len(node.children) < 2:
            return probs
        found = self.reply_cache.get(index)
        if found is not None:
            return found
        spot = self.spot
        bet = f"p{spot.seat + 1} cbr {node.bet_to - self.start}"
        row = spot.probe([bet], 1 - spot.seat)
        context = row["context"]
        p = np.exp(self.model.log_probs(context, situation(row), board, True, self.extra(context, board)))
        found = spread(p, probs, self.classes(index))
        self.reply_cache[index] = found
        return found


def spread(class_probs, blueprint_probs, classes):
    """(1326, children) from per-class chances: a class with no child goes to the nearest one that exists."""
    present = sorted(set(classes.tolist()))
    out = np.zeros_like(blueprint_probs)
    for c in range(N_CLASSES):
        if class_probs[:, c].max() <= 0:
            continue
        target = nearest(c, present)
        idx = np.flatnonzero(classes == target)
        within = blueprint_probs[:, idx]
        total = within.sum(axis=1, keepdims=True)
        even = np.full_like(within, 1.0 / len(idx))
        share = np.where(total > 0, within / np.where(total > 0, total, 1.0), even)
        out[:, idx] += class_probs[:, c][:, None] * share
    return out


def nearest(c, present):
    if c in present:
        return c
    if c in AGGRESSIVE:
        bets = [x for x in present if x in AGGRESSIVE]
        if bets:
            return min(bets, key=lambda x: abs(x - c))
    return PASSIVE


class RangeClone:
    """Acts as often as a real player (the action model), with hands chosen by a range model."""

    def __init__(self, profile, action_model, range_model, iterations=30):
        self.profile = profile
        self.action_model = action_model
        self.range_model = range_model
        self.iterations = iterations
        self.reset(np.random.default_rng(0))

    def reset(self, rng):
        self.rng = rng
        # what someone watching would think we hold
        self.range = np.ones(len(PAIRS))

    def target(self, row, facing, can_raise):
        """The action model's chances, folded into the range model's five classes."""
        p = self.action_model.predict([row], [self.profile])[0]
        q = np.zeros(N_CLASSES)
        q[PASSIVE] = p[CHECK] + p[CALL]
        if facing:
            q[FOLD] = p[0]
        else:
            q[PASSIVE] += p[0]
        q[2:] = p[3:]
        if not can_raise:
            q[PASSIVE] += q[2:].sum()
            q[2:] = 0.0
        return q / q.sum()

    def choose(self, spot):
        row = spot.features()
        facing = spot.facing()
        q = self.target(row, facing, spot.can_raise)
        p = np.exp(self.range_model.log_probs(row["context"], situation(row), spot.board, facing))
        # every class the action model wants has to be reachable
        p = np.where(q[None, :] > 0, np.maximum(p, 1e-4), 0.0)
        tilted = matched(p, renormalized(self.range, spot.board), q, self.iterations)
        mine = tilted[pair_index(spot.hole)]
        c = sample(mine, self.rng)
        self.range = self.range * tilted[:, c]
        if c == FOLD:
            return "f"
        if c == PASSIVE:
            return "cc"
        return CLASS_LABEL[c]


def matched(p, weights, q, iterations):
    """Per-pair class chances p, reweighted per class so that over `weights` they average to q."""
    scale = np.ones(N_CLASSES)
    tilted = p
    for _ in range(iterations):
        tilted = p * scale[None, :]
        tilted = tilted / tilted.sum(axis=1, keepdims=True)
        got = weights @ tilted
        ok = (got > 1e-12) & (q > 0)
        scale[ok] *= q[ok] / got[ok]
        scale[q <= 0] = 0.0
    return tilted
