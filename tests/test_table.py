import warnings

import numpy as np
import pytest
from pokerkit import Automation, NoLimitTexasHoldem

from pokermodel.cards import card_to_str
from pokermodel.table import BB, START_STACK, play_hand
from pokermodel.walk import walk

AUTOMATIONS = (
    Automation.ANTE_POSTING,
    Automation.BET_COLLECTION,
    Automation.BLIND_OR_STRADDLE_POSTING,
    Automation.CARD_BURNING,
    Automation.HOLE_CARDS_SHOWING_OR_MUCKING,
    Automation.HAND_KILLING,
    Automation.CHIPS_PUSHING,
    Automation.CHIPS_PULLING,
)


class RandomBot:
    """Folds, calls and raises at random, with random sizes up to all-in."""

    def __init__(self, rng):
        self.rng = rng

    def act(self, spot):
        roll = self.rng.random()
        if roll < 0.2:
            return "f", 0
        if roll < 0.65 or not spot.can_raise:
            return "cc", 0
        if roll < 0.75:
            return "cbr", spot.all_in_to
        target = spot.min_raise_to + self.rng.integers(0, 4) * BB
        return "cbr", int(target)


def pokerkit_stacks(hand, holes, n, stacks):
    # PokerKit burns a random card from its own deck and warns when we deal that one
    warnings.filterwarnings("ignore", "A card being dealt")
    state = NoLimitTexasHoldem.create_state(AUTOMATIONS, True, 0, (50, 100), BB, tuple(stacks), n)
    for cards in holes:
        state.deal_hole("".join(card_to_str(c) for c in cards))
    for action in hand.actions:
        parts = action.split()
        if parts[0] == "d":
            state.deal_board(parts[2])
        elif parts[1] == "f":
            state.fold()
        elif parts[1] == "cc":
            state.check_or_call()
        else:
            state.complete_bet_or_raise_to(int(parts[2]))
    assert not state.status
    return list(state.stacks)


@pytest.mark.parametrize("n", [2, 3, 6])
def test_matches_pokerkit(n):
    rng = np.random.default_rng(n)
    for k in range(150):
        stacks = [START_STACK] * n
        if k % 2:
            stacks = [int(s) for s in rng.integers(5, 150, n) * BB]
        deck = rng.permutation(52)
        bots = [RandomBot(rng) for _ in range(n)]
        net, hand, deal = play_hand(bots, [f"s{i}" for i in range(n)], deck, stacks=stacks)
        assert sum(net) == 0
        expected = pokerkit_stacks(hand, deal.holes, n, stacks)
        ours = [s + d for s, d in zip(stacks, net)]
        # odd chips from three-way splits can land on different seats
        assert np.abs(np.array(ours) - np.array(expected)).max() <= 2, hand.actions


def test_features_come_from_the_walker():
    rng = np.random.default_rng(0)
    seen = []

    class Recorder(RandomBot):
        def act(self, spot):
            seen.append((spot.seat, spot.features()))
            return super().act(spot)

    bots = [Recorder(rng) for _ in range(6)]
    _, hand, _ = play_hand(bots, [f"s{i}" for i in range(6)], rng.permutation(52))
    rows, _ = walk(hand)
    assert len(rows) == len(seen)
    for row, (seat, probe) in zip(rows, seen):
        assert row["player"] == f"s{seat}"
        for key in ("pot", "to_call", "stack", "n_active", "n_behind", "raises_street", "street"):
            assert row[key] == pytest.approx(probe[key])
