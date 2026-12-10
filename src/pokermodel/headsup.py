"""Heads-up play on the solver's betting tree.

Every bet in these matches is one the tree has, so the blueprint never has to
guess where an off-tree bet belongs. The GTO bot plays the blueprint as is.
Opponents that come from a model (clones) choose fold / check-call / a bet
size class, and `snap` turns that into the tree's matching move.

A match plays each deal twice with the seats swapped (duplicate poker), so
the card luck mostly cancels.
"""

import numpy as np

from pokermodel.blueprint import BET, CALL, FOLD
from pokermodel.equity import versus
from pokermodel.table import BB, play_hand
from pokermodel.walk import LARGE, MEDIUM, SMALL, size_bucket

# middle of each bet size class (raise over the current bet / pot after calling)
CLASS_SIZE = {SMALL: 0.33, MEDIUM: 0.75, LARGE: 1.25}


def bet_fraction(nodes, index, child):
    """A bet child's size the way walk.py measures it: raise over the current bet / pot after calling."""
    before = nodes[index].bet_to
    return (nodes[child].bet_to - before) / (2.0 * before)


def to_table(nodes, index, k, street_start):
    """The table move for child k of a node."""
    kind = nodes[index].kinds[k]
    if kind == FOLD:
        return "f", 0
    if kind == CALL:
        return "cc", 0
    return "cbr", nodes[nodes[index].children[k]].bet_to - street_start


def snap(nodes, index, choice):
    """Child index for a model's choice: "f", "cc" or a bet size class."""
    node = nodes[index]
    if choice == "f":
        if FOLD in node.kinds:
            return node.kinds.index(FOLD)
        return node.kinds.index(CALL)
    if choice == "cc":
        return node.kinds.index(CALL)
    bets = [k for k, kind in enumerate(node.kinds) if kind == BET]
    if not bets:
        return node.kinds.index(CALL)
    target = np.log1p(CLASS_SIZE[choice])
    best = bets[0]
    best_gap = None
    for k in bets:
        frac = bet_fraction(nodes, index, node.children[k])
        # a size inside the class always beats one outside it
        gap = abs(np.log1p(frac) - target) + int(size_bucket(frac) != choice)
        if best_gap is None or gap < best_gap:
            best, best_gap = k, gap
    return best


def sample(p, rng):
    """A child index drawn with probabilities p (which needn't sum to 1)."""
    k = int(np.searchsorted(np.cumsum(p), rng.random() * p.sum(), side="right"))
    return min(k, len(p) - 1)


def chips_in(node, spot):
    """What the player to act has put in over the whole hand so far."""
    street_start = node.bet_to - spot.max_bet
    return street_start + spot.bet


class GtoBot:
    """Plays the blueprint's average strategy."""

    def __init__(self, blueprint):
        self.bp = blueprint
        self.reset(np.random.default_rng(0))

    def reset(self, rng):
        self.rng = rng

    def observe(self, hand, seat):
        pass

    def act(self, spot):
        index, start = self.bp.follow(spot.hand.actions)
        if self.bp.nodes[index].player != spot.seat:
            raise RuntimeError("table and tree disagree about who acts")
        k = sample(self.bp.probs(index, spot.hole, spot.board), self.rng)
        return to_table(self.bp.nodes, index, k, start)


class TreeClone:
    """A model-driven clone (bots.CloneBot) whose bets are snapped onto the tree."""

    def __init__(self, clone, blueprint):
        self.clone = clone
        self.bp = blueprint

    def reset(self, rng):
        self.clone.reset(rng)

    def observe(self, hand, seat):
        pass

    def act(self, spot):
        choice = self.clone.choose(spot)
        index, start = self.bp.follow(spot.hand.actions)
        return to_table(self.bp.nodes, index, snap(self.bp.nodes, index, choice), start)


def deal_rng(seed, k, *more):
    return np.random.default_rng([seed, k, *more])


def cards_out_at_all_in(hand):
    """How many board cards were out when the last bet went in."""
    out = 0
    seen = 0
    for action in hand.actions:
        if action.startswith("d db"):
            seen += (len(action) - 5) // 2
        else:
            out = seen
    return out


def all_in_net(deal, seat, rng):
    """Chips won, but a hand that was all-in before the river is scored by its equity, not its runout."""
    net = deal.settle()[seat]
    if len(deal.live()) < 2 or min(deal.stacks) > 0:
        return net
    shown = cards_out_at_all_in(deal.hand)
    if shown == 5:
        return net
    eq = versus(deal.holes[seat], deal.holes[1 - seat], deal.board[:shown], rng)
    return eq * sum(deal.paid) - deal.paid[seat]


def play_match(hero, villain, deals, seed, villain_name="villain"):
    """Hero's results in big blinds for each hand, in the order played (two per deal).

    Returns (all-in adjusted, as dealt). The adjusted numbers have the same
    expectation and much less luck in them.
    """
    adjusted = []
    dealt = []
    for k in range(deals):
        deck = deal_rng(seed, k, 0).permutation(52)
        for hero_seat in (0, 1):
            hero.reset(deal_rng(seed, k, hero_seat, 1))
            villain.reset(deal_rng(seed, k, hero_seat, 2))
            bots = [villain, hero]
            names = [villain_name, "hero"]
            if hero_seat == 0:
                bots = [hero, villain]
                names = ["hero", villain_name]
            net, hand, deal = play_hand(bots, names, deck, uid=f"{seed}-{k}-{hero_seat}")
            hero.observe(hand, hero_seat)
            villain.observe(hand, 1 - hero_seat)
            dealt.append(net[hero_seat] / BB)
            adjusted.append(all_in_net(deal, hero_seat, deal_rng(seed, k, hero_seat, 3)) / BB)
    return np.array(adjusted), np.array(dealt)
