"""Tests that try hard to catch information from the future leaking into features."""

import math
import random

import numpy as np
import pytest

from handmaker import make_hand, showdown_hand
from pokermodel.build import table_from_hands
from pokermodel.history import end_bounds


def rows_for(dec, uid, player):
    return dec[(dec["uid"] == uid) & (dec["player"] == player)]


def test_showdown_only_counts_after_the_hand_is_over():
    # X shows down in hand A at table 1. Hand B at table 2 starts while A is
    # still running, so it must not know. Hand C, the next hand at table 1,
    # starts after A is over, so it should.
    a = showdown_hand("A", ["s1", "X", "y"], table="t1", seconds=0, shower="X", cards="AsAd")
    b = make_hand("B", ["s2", "X", "z"], ["p3 cc", "p1 f", "p2 cc", "d db 3c4d5h", "p2 cc", "p3 cc", "d db 8s", "p2 cc", "p3 cc", "d db Qd", "p2 cc", "p3 cc"], table="t2", seconds=20)
    c = make_hand("C", ["s1", "X", "y"], ["p3 cc", "p1 f", "p2 cc"], table="t1", seconds=60)
    dec, _ = table_from_hands([a, b, c])

    for uid in ("A", "B"):
        rows = rows_for(dec, uid, "X")
        assert len(rows) > 0
        assert (rows["h_sd_shown"] == 0).all()
        assert (rows["h_wtsd"] == 0).all()
        assert (rows["h_hands"] == 0).all()
    rows = rows_for(dec, "C", "X")
    assert (rows["h_sd_shown"] == 1).all()
    assert (rows["h_hands"] == 1).all()
    # aces checked down: strength is a pair
    assert (rows["h_sd_strength"] == 1).all()


def test_a_hand_never_sees_itself():
    hands = [showdown_hand(f"H{k}", ["s", "X", "y"], table="t", seconds=60 * k, shower="X", cards="KsKd") for k in range(5)]
    dec, _ = table_from_hands(hands)
    for k in range(5):
        rows = rows_for(dec, f"H{k}", "X")
        assert (rows["h_hands"] == k).all()
        assert (rows["h_sd_shown"] == k).all()


def test_same_second_hands_do_not_see_each_other():
    a = showdown_hand("A", ["s", "X", "y"], table="t1", seconds=0, shower="X", cards="QsQd")
    b = showdown_hand("B", ["s", "X", "y"], table="t2", seconds=0, shower="X", cards="JsJd")
    dec, _ = table_from_hands([a, b])
    assert (dec[dec["player"] == "X"]["h_hands"] == 0).all()


def test_end_bounds():
    starts = np.array([0, 30, 100, 5, 5000])
    tables = np.array([1, 1, 1, 2, 2])
    ends = end_bounds(starts, tables)
    assert list(ends) == [30, 100, 700, 605, 5600]


def random_hand(rng, uid, players, table, seconds):
    """A random but legal-looking 3-handed hand: limps, raises, folds, some showdowns."""
    actions = []
    pre = rng.choice([["p3 cc", "p1 cc", "p2 cc"], ["p3 cbr 6", "p1 f", "p2 cc"], ["p3 f", "p1 cc", "p2 cc"], ["p3 cbr 6", "p1 f", "p2 f"]])
    actions += pre
    if pre[-1].endswith("f") and pre[-2].endswith("f"):
        return make_hand(uid, players, actions, table=table, seconds=seconds)
    alive = [p for p in ("p1", "p2", "p3") if f"{p} f" not in pre]
    boards = ["2c7d9h", "Js", "Kd"]
    for card in boards:
        actions.append(f"d db {card}")
        if rng.random() < 0.3:
            actions.append(f"{alive[0]} cbr 4")
            actions.append(f"{alive[1]} f")
            return make_hand(uid, players, actions, table=table, seconds=seconds)
        actions.append(f"{alive[0]} cc")
        actions.append(f"{alive[1]} cc")
    actions.append(f"{alive[0]} sm AhAd")
    actions.append(f"{alive[1]} sm ????")
    return make_hand(uid, players, actions, table=table, seconds=seconds)


def random_session(seed, n_hands=120):
    rng = random.Random(seed)
    names = [f"P{i}" for i in range(6)]
    hands = []
    clock = {"t1": 0, "t2": 7, "t3": 13}
    for k in range(n_hands):
        table = rng.choice(list(clock))
        clock[table] += rng.randint(20, 90)
        players = rng.sample(names, 3)
        hands.append(random_hand(rng, f"R{k}", players, table, clock[table]))
    return hands


def feature_rows(dec):
    cols = [c for c in dec.columns if c not in ("hand_code", "player_code")]
    return dec[cols].sort_values(["uid", "decision_idx"]).reset_index(drop=True)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_features_do_not_change_when_future_hands_are_removed(seed):
    # Features for hands that started by time t must be identical whether or
    # not anything after t exists. Any difference means the future leaked in.
    hands = random_session(seed)
    full, _ = table_from_hands(hands)
    starts = sorted({h.start for h in hands})
    for cut in (starts[len(starts) // 4], starts[len(starts) // 2], starts[-10]):
        prefix = [h for h in hands if h.start <= cut]
        part, _ = table_from_hands(prefix)
        keep = set(part["uid"])
        a = feature_rows(full[full["uid"].isin(keep)])
        b = feature_rows(part)
        assert len(a) == len(b)
        assert a.equals(b)


def same_row(a, b):
    if a.keys() != b.keys():
        return False
    for key in a:
        x = a[key]
        y = b[key]
        both_nan = isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y)
        if x != y and not both_nan:
            return False
    return True


def test_truncating_a_hand_does_not_change_earlier_decisions():
    from pokermodel.walk import walk

    hand = random_session(4)[10]
    full, _ = walk(hand)
    for cut in range(len(hand.actions)):
        shorter = make_hand(hand.uid, hand.players, [a for a in hand.actions[3:cut] if a], table=hand.table)
        rows, _ = walk(shorter)
        for a, b in zip(rows, full):
            assert same_row(a, b)


def test_table_hands_counts_consecutive_hands_at_one_table():
    def quick(uid, table, seconds, players):
        return make_hand(uid, players, ["p3 f", "p1 f"], table=table, seconds=seconds)

    hands = [
        quick("a", "t1", 0, ["s", "X", "y"]),
        quick("b", "t1", 30, ["s", "X", "y"]),
        quick("c", "t2", 40, ["s", "X", "z"]),
        quick("d", "t1", 60, ["s", "X", "y"]),
        quick("e", "t1", 2000, ["s", "X", "y"]),
    ]
    dec, _ = table_from_hands(hands)
    # p2 is the big blind and wins without acting, so look at the button's folds
    seen = dict(zip(dec[dec["player"] == "y"]["uid"], dec[dec["player"] == "y"]["table_hands"]))
    assert seen == {"a": 0, "b": 1, "d": 2, "e": 0}
    assert dec[(dec["player"] == "z")]["table_hands"].tolist() == [0]


def test_hands_without_a_table_wait_the_full_cap():
    from pokermodel.handhq import table_name
    from pokermodel.history import MAX_HAND_SECONDS

    assert table_name("HandHQ", "IPN:1") != table_name("HandHQ", "IPN:2")
    assert table_name("abc", "PS:1") == "abc"
    # a multi-tabler at two unnamed tables: the first hand is still running
    # when the second one starts, so it must not be in history yet
    first = showdown_hand("a", ["s", "X", "y"], table_name("HandHQ", "a"), 0, "y", "AhAd")
    second = make_hand("b", ["q", "X", "y"], ["p3 f", "p1 f"], table=table_name("HandHQ", "b"), seconds=90)
    later = make_hand("c", ["q", "X", "y"], ["p3 f", "p1 f"], table=table_name("HandHQ", "c"), seconds=MAX_HAND_SECONDS + 5)
    dec, _ = table_from_hands([first, second, later])
    y = dec[dec["player"] == "y"].set_index("uid")
    assert y.loc["b", "h_hands"] == 0
    assert y.loc["c", "h_hands"] == 1
