"""A small no-limit hold'em table for the simulations.

Seats use the PHH order (0 small blind, 1 big blind, ..., last is the
button). Heads-up, seat 0 is the big blind and seat 1 the button, which
posts the small blind, as PokerKit does it. The action list goes straight
into `walk`, so every bot sees exactly the features the models were
trained on. Chips are ints, 100 to a big blind. Tests replay hands through
PokerKit's engine and compare stacks.
"""

from dataclasses import dataclass, replace
from datetime import datetime

import numpy as np

from pokermodel.cards import card_to_str, score7
from pokermodel.hands import Hand
from pokermodel.walk import walk

BB = 100
SB = 50
START_STACK = 100 * BB
SIM_START = datetime(2026, 1, 1)
BOARD_SLICES = [(0, 3), (3, 4), (4, 5)]


@dataclass
class Spot:
    """What the player to act knows, plus the legal moves."""

    seat: int
    hole: list
    board: list
    street: int
    pot: int
    to_call: int
    bet: int
    stack: int
    max_bet: int
    min_raise_to: int
    all_in_to: int
    can_raise: bool
    hand: Hand
    live: list
    stacks: list

    def facing(self):
        return self.to_call > 0

    def probe(self, extra, seat):
        """Walker row for `seat` deciding after `extra` actions (state only, the label is a dummy fold)."""
        probe = replace(self.hand, actions=self.hand.actions + list(extra) + [f"p{seat + 1} f"])
        rows, _ = walk(probe)
        return rows[-1]

    def features(self):
        return self.probe([], self.seat)


class Deal:
    def __init__(self, bots, names, deck, uid="sim", stacks=None):
        n = len(bots)
        if n < 2:
            raise ValueError("the table needs at least 2 seats")
        self.n = n
        self.bots = bots
        start = [START_STACK] * n
        if stacks is not None:
            start = list(stacks)
        self.stacks = list(start)
        self.bets = [0] * n
        self.paid = [0] * n
        self.folded = [False] * n
        self.holes = [list(deck[2 * i : 2 * i + 2]) for i in range(n)]
        self.runout = list(deck[2 * n : 2 * n + 5])
        self.board = []
        self.street = 0
        self.max_bet = 0
        self.last_increment = BB
        self.actions = []
        blinds = [SB, BB] + [0] * (n - 2)
        self.hand = Hand(
            uid=uid,
            source="sim",
            group="sim",
            table="sim",
            start=SIM_START,
            players=list(names),
            stacks=list(start),
            blinds=blinds,
            antes=[0] * n,
            big_blind=BB,
            actions=self.actions,
            min_bet=BB,
        )

    def live(self):
        return [s for s in range(self.n) if not self.folded[s]]

    def put_in(self, seat, amount):
        amount = min(amount, self.stacks[seat])
        self.stacks[seat] -= amount
        self.bets[seat] += amount
        self.paid[seat] += amount

    def post_blinds(self):
        if self.n == 2:
            # heads-up the button (seat 1) posts the small blind, as in PokerKit
            self.put_in(1, SB)
            self.put_in(0, BB)
        else:
            self.put_in(0, SB)
            self.put_in(1, BB)
        self.max_bet = max(self.bets)
        self.last_increment = BB

    def others_can_act(self, seat):
        return any(self.stacks[j] > 0 for j in self.live() if j != seat)

    def others_can_call_more(self, seat):
        # raising is pointless if nobody else could put in more than the current bet
        return any(self.bets[j] + self.stacks[j] > self.max_bet for j in self.live() if j != seat)

    def needs_action(self, seat, acted):
        if self.folded[seat] or self.stacks[seat] == 0:
            return False
        if self.bets[seat] < self.max_bet:
            return True
        if acted[seat]:
            return False
        return self.others_can_act(seat)

    def spot(self, seat, acted):
        to_call = min(self.max_bet - self.bets[seat], self.stacks[seat])
        all_in_to = self.bets[seat] + self.stacks[seat]
        can_raise = not acted[seat] and all_in_to > self.max_bet and self.others_can_call_more(seat)
        return Spot(
            seat=seat,
            hole=self.holes[seat],
            board=list(self.board),
            street=self.street,
            pot=sum(self.paid),
            to_call=to_call,
            bet=self.bets[seat],
            stack=self.stacks[seat],
            max_bet=self.max_bet,
            min_raise_to=min(self.max_bet + self.last_increment, all_in_to),
            all_in_to=all_in_to,
            can_raise=can_raise,
            hand=self.hand,
            live=self.live(),
            stacks=list(self.stacks),
        )

    def apply(self, spot, verb, amount, acted):
        seat = spot.seat
        if verb == "cbr" and not spot.can_raise:
            verb = "cc"
        if verb == "f" and spot.to_call == 0:
            verb = "cc"
        if verb == "f":
            self.folded[seat] = True
            self.actions.append(f"p{seat + 1} f")
        elif verb == "cc":
            self.put_in(seat, spot.to_call)
            self.actions.append(f"p{seat + 1} cc")
        elif verb == "cbr":
            target = int(min(max(amount, spot.min_raise_to), spot.all_in_to))
            self.put_in(seat, target - self.bets[seat])
            increment = target - self.max_bet
            if increment >= self.last_increment:
                self.last_increment = increment
                # a full raise reopens the betting for everyone else
                for j in range(self.n):
                    acted[j] = False
            self.max_bet = target
            self.actions.append(f"p{seat + 1} cbr {target}")
        else:
            raise ValueError(f"unknown verb {verb!r}")
        acted[seat] = True

    def betting_round(self, first):
        acted = [False] * self.n
        seat = first
        idle = 0
        while idle < self.n and len(self.live()) > 1:
            if self.needs_action(seat, acted):
                idle = 0
                spot = self.spot(seat, acted)
                verb, amount = self.bots[seat].act(spot)
                self.apply(spot, verb, amount, acted)
            else:
                idle += 1
            seat = (seat + 1) % self.n

    def next_street(self):
        lo, hi = BOARD_SLICES[self.street]
        cards = self.runout[lo:hi]
        self.board += cards
        self.street += 1
        self.bets = [0] * self.n
        self.max_bet = 0
        self.last_increment = BB
        self.actions.append("d db " + "".join(card_to_str(c) for c in cards))

    def play(self):
        self.post_blinds()
        first = 2
        if self.n == 2:
            first = 1
        self.betting_round(first % self.n)
        while self.street < 3 and len(self.live()) > 1:
            self.next_street()
            self.betting_round(0)
        if len(self.live()) > 1:
            # everyone left shows at showdown; bots that learn from shown hands read this
            self.hand.extra["shown"] = {s: list(self.holes[s]) for s in self.live()}
        return self.settle()

    def settle(self):
        """Net chips per seat. Side pots are built from what each live player put in."""
        live = self.live()
        won = [0] * self.n
        if len(live) == 1:
            won[live[0]] = sum(self.paid)
        else:
            rows = np.array([self.holes[s] + self.board for s in live])
            scores = dict(zip(live, score7(rows).tolist()))
            previous = 0
            for level in sorted(set(self.paid[s] for s in live)):
                layer = sum(min(p, level) - min(p, previous) for p in self.paid)
                eligible = [s for s in live if self.paid[s] >= level]
                best = max(scores[s] for s in eligible)
                winners = [s for s in eligible if scores[s] == best]
                share, odd = divmod(layer, len(winners))
                for s in winners:
                    won[s] += share
                for s in winners[:odd]:
                    won[s] += 1
                previous = level
        if sum(won) != sum(self.paid):
            raise RuntimeError("pot didn't add up")
        return [won[s] - self.paid[s] for s in range(self.n)]


def play_hand(bots, names, deck, uid="sim", stacks=None):
    """Play one hand with bots in seat order. Returns (net chips per seat, the Hand)."""
    deal = Deal(bots, names, deck, uid, stacks)
    net = deal.play()
    return net, deal.hand, deal
