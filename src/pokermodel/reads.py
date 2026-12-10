"""Opponent reads for heads-up: the blueprint, tilted toward how a player acts.

An opponent is modeled as the blueprint with each action class (fold,
passive, small, medium or large bet) made more or less likely by a weight per
situation (walk.CONTEXTS). All weights 1 is the blueprint itself. For each
hand the blueprint's probabilities are multiplied by the weights and
renormalized, so a player who calls too much is modeled as calling more with
every hand, not just some.

ReadsBot keeps two ranges for the opponent, one under this model and one
under the plain blueprint. At each decision it scores every action with a
one-step look-ahead (the opponent replies, then the hand checks down), once
with each range and model, and acts only on the difference. When the model
says the opponent is the blueprint, the bot plays the blueprint.
"""

import numpy as np

from pokermodel.blueprint import CALL, FOLD, PAIRS
from pokermodel.equity import equity_vs_all
from pokermodel.headsup import bet_fraction, chips_in, sample, to_table
from pokermodel.table import BB
from pokermodel.walk import CONTEXT_ACTIONS, CONTEXTS, SMALL, size_bucket

FOLDS, PASSIVE = 0, 1
AGGRESSIVE = [2, 3, 4]
# how many decisions' worth of evidence the prior counts for, per context
PRIOR_STRENGTH = 20.0
WEIGHT_RANGE = (0.05, 20.0)


def context_of(node):
    """Index into walk.CONTEXTS. Preflop "facing" means someone raised; the blinds don't count."""
    facing = FOLD in node.kinds
    if node.street == 0:
        facing = node.bet_to > BB
    return 2 * node.street + int(facing)


def ones():
    return np.ones((len(CONTEXTS), len(CONTEXT_ACTIONS)))


def tilt(probs, classes, weights):
    """Per-hand probabilities times the class weights, renormalized."""
    p = probs * weights[classes][None, :]
    total = p.sum(axis=1, keepdims=True)
    out = np.zeros_like(p)
    ok = total[:, 0] > 0
    out[ok] = p[ok] / total[ok]
    return out


def live_pairs(cards):
    live = np.ones(len(PAIRS), dtype=bool)
    for card in cards:
        live &= (PAIRS[:, 0] != card) & (PAIRS[:, 1] != card)
    return live


class Classes:
    """Action class of every child of a node, cached."""

    def __init__(self, blueprint):
        self.bp = blueprint
        self.cache = {}

    def __call__(self, index):
        found = self.cache.get(index)
        if found is not None:
            return found
        node = self.bp.nodes[index]
        out = []
        for k, kind in enumerate(node.kinds):
            if kind == FOLD:
                out.append(FOLDS)
            elif kind == CALL:
                out.append(PASSIVE)
            else:
                frac = bet_fraction(self.bp.nodes, index, node.children[k])
                out.append(2 + size_bucket(frac) - SMALL)
        found = np.array(out)
        self.cache[index] = found
        return found


class FixedReads:
    """The same weights for every opponent, never updated (the population read)."""

    def __init__(self, weights):
        self.fixed = np.asarray(weights, dtype=float)

    def weights(self):
        return self.fixed

    def learn(self, context, classes, expected, chosen):
        pass


class OnlineReads:
    """Weights learned from one opponent's actions, starting from a prior.

    For each context we count what the player did and what the blueprint
    would have done from the same spots (its class probabilities over the
    range the player had there). The weight is their ratio, with the prior
    worth PRIOR_STRENGTH decisions.
    """

    def __init__(self, prior, gto_freq, strength=PRIOR_STRENGTH):
        self.prior = np.asarray(prior, dtype=float)
        self.prior_mass = strength * np.asarray(gto_freq, dtype=float)
        self.counts = np.zeros_like(self.prior)
        self.expected = np.zeros_like(self.prior)

    def weights(self):
        top = self.counts + self.prior_mass * self.prior
        bottom = self.expected + self.prior_mass
        out = self.prior.copy()
        ok = bottom > 1e-9
        out[ok] = top[ok] / bottom[ok]
        return np.clip(out, *WEIGHT_RANGE)

    def learn(self, context, classes, expected, chosen):
        self.counts[context, chosen] += 1
        np.add.at(self.expected[context], classes, expected)


class TiltedBot:
    """Plays the blueprint with fixed tilt weights: the cartoon opponents, and the blueprint itself at weight 1."""

    def __init__(self, blueprint, weights):
        self.bp = blueprint
        self.weights = np.asarray(weights, dtype=float)
        self.classes = Classes(blueprint)
        self.reset(np.random.default_rng(0))

    def reset(self, rng):
        self.rng = rng

    def observe(self, hand, seat):
        pass

    def act(self, spot):
        index, start = self.bp.follow(spot.hand.actions)
        p = self.bp.probs(index, spot.hole, spot.board)
        if len(p) > 1:
            p = p * self.weights[context_of(self.bp.nodes[index])][self.classes(index)]
        return to_table(self.bp.nodes, index, sample(p, self.rng), start)


def cartoon(name):
    """Tilt weights for the made-up opponents, each with one leak."""
    w = ones()
    facing = [c for c in range(len(CONTEXTS)) if c % 2 == 1]
    unopened = [c for c in range(len(CONTEXTS)) if c % 2 == 0]
    if name == "station":
        w[facing, FOLDS] = 0.3
    elif name == "nit":
        w[facing, FOLDS] = 3.0
        for c in unopened:
            w[c, AGGRESSIVE] = 0.6
    elif name == "maniac":
        w[:, AGGRESSIVE] = 3.0
    elif name == "passive":
        w[:, AGGRESSIVE] = 0.3
    elif name != "gto":
        raise ValueError(f"unknown cartoon {name!r}")
    return w


CARTOONS = ["gto", "station", "nit", "maniac", "passive"]


class ReadsBot:
    """The blueprint, plus deviations where the read says they pay.

    margin: how much better (as a share of the pot) the best action has to
    look than the blueprint's mix before we leave the blueprint.
    support: blueprint probability below which an action counts as one the
    blueprint doesn't play with this hand; for those we also charge the
    look-ahead's own estimate of what they lose against the blueprint.
    within_support: never take those actions at all, only shift between
    the ones the blueprint plays. At equilibrium those are all worth the
    same against the blueprint, so this can't cost anything against a GTO
    opponent, while the look-ahead is badly optimistic about the others.
    """

    def __init__(self, blueprint, reads, margin=0.03, support=0.05, within_support=False):
        self.bp = blueprint
        self.reads = reads
        self.margin = margin
        self.support = support
        self.within_support = within_support
        self.classes = Classes(blueprint)
        self.deviations = 0
        self.decisions = 0
        self.reset(np.random.default_rng(0))

    def reset(self, rng):
        self.rng = rng
        self.seen = 0
        self.range = np.ones(len(PAIRS))
        self.gto_range = np.ones(len(PAIRS))
        self.equity_key = None
        self.equity = None

    def observe(self, hand, seat):
        moves, _, _, _ = self.bp.walk(hand.actions)
        self.catch_up(moves, seat)

    def catch_up(self, moves, seat):
        for index, k, board in moves[self.seen :]:
            if self.bp.nodes[index].player != seat:
                self.opponent_moved(index, k, board)
        self.seen = len(moves)

    def opponent_moved(self, index, k, board):
        node = self.bp.nodes[index]
        if len(node.children) < 2:
            return
        probs = self.bp.all_probs(index, board)
        classes = self.classes(index)
        weights = self.reads.weights()
        modeled = tilt(probs, classes, weights[context_of(node)])
        r = self.gto_range * live_pairs(board)
        if r.sum() > 0:
            self.reads.learn(context_of(node), classes, (r / r.sum()) @ probs, classes[k])
        self.range = self.range * modeled[:, k]
        self.gto_range = self.gto_range * probs[:, k]
        # the opponent can't have done this under the model: fall back to anything live
        if self.range.sum() <= 0:
            self.range = live_pairs(board).astype(float)
        if self.gto_range.sum() <= 0:
            self.gto_range = live_pairs(board).astype(float)
        self.range /= self.range.sum()
        self.gto_range /= self.gto_range.sum()

    def act(self, spot):
        moves, index, start, board = self.bp.walk(spot.hand.actions)
        self.catch_up(moves, spot.seat)
        gto = self.bp.probs(index, spot.hole, spot.board)
        k = self.choose(index, spot, gto)
        return to_table(self.bp.nodes, index, k, start)

    def choose(self, index, spot, gto):
        if len(gto) < 2:
            return 0
        self.decisions += 1
        node = self.bp.nodes[index]
        live = live_pairs(list(spot.hole) + list(spot.board))
        mine = self.range * live
        theirs = self.gto_range * live
        if mine.sum() <= 0 or theirs.sum() <= 0:
            return sample(gto, self.rng)
        eq = self.equity_for(spot.hole, spot.board)
        hero_in = chips_in(node, spot)
        read_values = self.values(index, eq, mine / mine.sum(), hero_in, spot.board, True)
        gto_values = self.values(index, eq, theirs / theirs.sum(), hero_in, spot.board, False)

        played = gto >= self.support
        best_played = gto_values[played].max()
        score = read_values - gto_values
        unplayed = ~played
        if self.within_support:
            score[unplayed] = -np.inf
        else:
            score[unplayed] = read_values[unplayed] - np.maximum(gto_values[unplayed], best_played)
        # measured against the actions the blueprint really plays here, so a
        # read that matches the blueprint never moves us
        base = (gto[played] @ score[played]) / gto[played].sum()
        gain = score.max() - base
        pot = hero_in + node.bet_to
        if gain > self.margin * pot:
            self.deviations += 1
            return int(np.argmax(score))
        return sample(gto, self.rng)

    def equity_for(self, hole, board):
        key = (tuple(hole), tuple(board))
        if key != self.equity_key:
            self.equity = equity_vs_all(list(hole), list(board), self.rng)
            self.equity_key = key
        return self.equity

    def replies(self, index, board, use_read):
        """(1326, children) chance of each reply at node `index`, under the read or the plain blueprint."""
        probs = self.bp.all_probs(index, board)
        if not use_read or len(self.bp.nodes[index].children) < 2:
            return probs
        weights = self.reads.weights()
        return tilt(probs, self.classes(index), weights[context_of(self.bp.nodes[index])])

    def values(self, index, eq, w, hero_in, board, use_read):
        """Chips each action wins from here on, if the hand checks down after the opponent's reply."""
        nodes = self.bp.nodes
        node = nodes[index]
        their_in = node.bet_to
        pot = hero_in + their_in
        to_call = their_in - hero_in
        win = w @ eq
        out = np.zeros(len(node.kinds))
        for k, kind in enumerate(node.kinds):
            if kind == FOLD:
                continue
            if kind == CALL:
                out[k] = win * (pot + to_call) - to_call
                continue
            child = node.children[k]
            bet_to = nodes[child].bet_to
            put = bet_to - hero_in
            replies = self.replies(child, board, use_read)
            value = 0.0
            for j, reply in enumerate(nodes[child].kinds):
                share = w * replies[:, j]
                mass = share.sum()
                if mass <= 0:
                    continue
                if reply == FOLD:
                    value += mass * pot
                elif reply == CALL:
                    value += (share @ eq) * 2 * bet_to - mass * put
                else:
                    raise_to = nodes[nodes[child].children[j]].bet_to
                    call = (share @ eq) * 2 * raise_to - mass * (raise_to - hero_in)
                    value += max(-mass * put, call)
            out[k] = value
        return out


class LocalBestResponse(ReadsBot):
    """Local best response (Lisy and Bowling, 2017) to the blueprint.

    Always takes the action the one-step look-ahead likes best against the
    blueprint's exact range. What it wins against the blueprint is a lower
    bound on how exploitable the blueprint is.
    """

    def __init__(self, blueprint):
        super().__init__(blueprint, FixedReads(ones()))

    def choose(self, index, spot, gto):
        if len(gto) < 2:
            return 0
        node = self.bp.nodes[index]
        theirs = self.gto_range * live_pairs(list(spot.hole) + list(spot.board))
        if theirs.sum() <= 0:
            return sample(gto, self.rng)
        eq = self.equity_for(spot.hole, spot.board)
        hero_in = chips_in(node, spot)
        values = self.values(index, eq, theirs / theirs.sum(), hero_in, spot.board, False)
        return int(np.argmax(values))
