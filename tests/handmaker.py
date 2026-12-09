"""Small helpers for writing synthetic hands in tests."""

from datetime import datetime, timedelta

from pokermodel.hands import Hand

T0 = datetime(2009, 7, 1, 12, 0, 0)


def deal(n):
    return [f"d dh p{i + 1} ????" for i in range(n)]


def make_hand(uid, players, actions, table="T1", seconds=0, stacks=None, blinds=None, winnings=None):
    n = len(players)
    if stacks is None:
        stacks = [100.0] * n
    if blinds is None:
        blinds = [1.0, 2.0] + [0.0] * (n - 2)
    return Hand(
        uid=uid,
        source="test",
        group="test",
        table=table,
        start=T0 + timedelta(seconds=seconds),
        players=list(players),
        stacks=list(stacks),
        blinds=list(blinds),
        antes=[0.0] * n,
        big_blind=max(blinds),
        actions=deal(n) + list(actions),
        min_bet=max(blinds),
        winnings=winnings,
    )


def showdown_hand(uid, players, table, seconds, shower, cards, loser_cards="????"):
    """Three-handed hand where the BB checks it down against the button and `shower` shows."""
    actions = [
        "p3 cc", "p1 f", "p2 cc",
        "d db 2c7d9h", "p2 cc", "p3 cc",
        "d db Js", "p2 cc", "p3 cc",
        "d db Kd", "p2 cc", "p3 cc",
    ]
    index = players.index(shower)
    other = 2
    if index == 2:
        other = 1
    actions.append(f"p{index + 1} sm {cards}")
    actions.append(f"p{other + 1} sm {loser_cards}")
    winnings = [0.0, 0.0, 0.0]
    winnings[index] = 5.0
    return make_hand(uid, players, actions, table=table, seconds=seconds, winnings=winnings)
