"""The one hand format everything downstream reads.

Both data sources (HandHQ via PHH, and PokerNow CSV logs) are turned into
`Hand` objects whose actions are PHH action strings, so the replay, features
and models never care where a hand came from.

Seat order is PHH/PokerKit order: index 0 is the small blind, index 1 the big
blind, and the last index is the button. Heads-up is the exception: index 0
is the big blind and index 1 is the button, who posts the small blind.

Action strings (see the PHH spec):
    'd dh p3 ????'    deal hole cards to p3 (cards unknown)
    'd dh p3 AhKd'    deal hole cards we do know (only the PokerNow downloader's own)
    'd db 7h8s9c'     deal board cards (flop, then turn, then river)
    'p3 f'            fold
    'p3 cc'           check or call
    'p3 cbr 6'        bet or raise to a total of 6 on this street
    'p3 sm AhKd'      show at showdown ('p3 sm ????' when mucked/unknown)
Players are p1..pn, i.e. one more than their index.
"""

import warnings
from dataclasses import dataclass, field
from datetime import datetime

from pokerkit import HandHistory


@dataclass
class Hand:
    uid: str
    source: str
    group: str
    table: str
    start: datetime
    players: list[str]
    stacks: list[float]
    blinds: list[float]
    antes: list[float]
    big_blind: float
    actions: list[str]
    min_bet: float = 0.0
    winnings: list[float] | None = None
    extra: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(self.players)


def parse_action(action):
    """'p3 cbr 6' -> ('cbr', 2, '6'); 'd db AhKd2c' -> ('db', None, 'AhKd2c')."""
    parts = action.split()
    if parts[0] == "d":
        verb = parts[1]
        if verb == "dh":
            return verb, int(parts[2][1:]) - 1, parts[3]
        return verb, None, parts[2]
    actor = int(parts[0][1:]) - 1
    verb = parts[1]
    arg = None
    if len(parts) > 2:
        arg = parts[2]
    return verb, actor, arg


def split_cards(text):
    """'AhKd2c' -> ['Ah', 'Kd', '2c']; unknown cards come back as '??'."""
    return [text[i : i + 2] for i in range(0, len(text), 2)]


def blind_seats(hand):
    """(small blind seat or None, big blind seat), from what each seat posts.

    Usually (0, 1), or (1, 0) heads-up. PokerNow hands with a dead small blind
    put the big blind first and nobody posts a small one.
    """
    posted = [posted_blind(hand, i) for i in range(hand.n)]
    big = posted.index(max(posted))
    small = None
    for i, amount in enumerate(posted):
        if 0 < amount < posted[big] and small is None:
            small = i
    return small, big


def posted_blind(hand, i):
    """What player i puts in before the cards, as PokerKit would post it."""
    if hand.n == 2:
        # PokerKit reverses the blinds heads-up: the button (index 1) posts the small one
        return hand.blinds[1 - i]
    return hand.blinds[i]


def number_text(x):
    if float(x) == int(x):
        return str(int(x))
    return repr(round(float(x), 6))


def to_phh_text(hand):
    """The hand as a PHH (TOML) document PokerKit can load."""
    def numbers(values):
        return "[" + ", ".join(number_text(v) for v in values) + "]"

    actions = ", ".join(repr(a) for a in hand.actions)
    lines = [
        "variant = 'NT'",
        "ante_trimming_status = false",
        f"antes = {numbers(hand.antes)}",
        f"blinds_or_straddles = {numbers(hand.blinds)}",
        f"min_bet = {number_text(hand.min_bet or hand.big_blind)}",
        f"starting_stacks = {numbers(hand.stacks)}",
        f"actions = [{actions}]",
    ]
    # player names stay out: PokerKit doesn't need them and PokerNow names
    # can contain characters that would need TOML escaping
    return "\n".join(lines) + "\n"


def to_pokerkit(hand):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return HandHistory.loads(to_phh_text(hand))
