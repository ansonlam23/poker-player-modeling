import itertools
import warnings

import pytest

from handmaker import make_hand
from pokermodel.hands import to_pokerkit
from pokermodel.walk import CALL, CHECK, FIELD, FOLD, LARGE, MEDIUM, SMALL, hand_category, walk


def three_handed():
    # p1 small blind, p2 big blind, p3 button
    return make_hand(
        "h1",
        ["sb", "bb", "btn"],
        ["p3 cbr 6", "p1 f", "p2 cc", "d db AhKd2c", "p2 cc", "p3 cbr 4", "p2 f"],
    )


def test_labels_and_amounts_three_handed():
    rows, _ = walk(three_handed())
    labels = [r["label"] for r in rows]
    # open to 6 over a 2 blind: (6 - 2) / (3 + 2) = 0.8 -> medium; flop bet 4 into 13 -> small
    assert labels == [MEDIUM, FOLD, CALL, CHECK, SMALL, FOLD]
    open_raise = rows[0]
    assert open_raise["player"] == "btn"
    assert open_raise["pot"] == pytest.approx(1.5)
    assert open_raise["to_call"] == pytest.approx(1.0)
    assert open_raise["pos_from_btn"] == 0
    assert open_raise["n_behind"] == 2
    bb_call = rows[2]
    assert bb_call["to_call"] == pytest.approx(2.0)
    assert bb_call["is_bb"] == 1
    flop_bet = rows[4]
    assert flop_bet["street"] == 1
    assert flop_bet["pot"] == pytest.approx(6.5)
    assert flop_bet["checks_street"] == 1
    assert flop_bet["is_pf_aggressor"] == 1
    assert flop_bet["in_position"] == 1
    assert flop_bet["board_high"] == 12


def test_summary_stats_three_handed():
    _, s = walk(three_handed())
    sb, bb, btn = 0, 1, 2
    assert s[btn, FIELD["vpip"]] == 1 and s[btn, FIELD["pfr"]] == 1
    assert s[btn, FIELD["steal_opp"]] == 1 and s[btn, FIELD["steal"]] == 1
    assert s[btn, FIELD["cbet_opp"]] == 1 and s[btn, FIELD["cbet"]] == 1
    assert s[bb, FIELD["vpip"]] == 1 and s[bb, FIELD["pfr"]] == 0
    assert s[bb, FIELD["three_bet_opp"]] == 1 and s[bb, FIELD["three_bet"]] == 0
    assert s[bb, FIELD["fold_to_cbet_opp"]] == 1 and s[bb, FIELD["fold_to_cbet"]] == 1
    assert s[sb, FIELD["vpip"]] == 0 and s[sb, FIELD["saw_flop"]] == 0
    assert s[bb, FIELD["saw_flop"]] == 1 and s[btn, FIELD["saw_flop"]] == 1
    assert s[bb, FIELD["wtsd"]] == 0
    assert s[btn, FIELD["pre_unopened__medium"]] == 1
    assert s[bb, FIELD["flop_facing__fold"]] == 1


def test_heads_up_positions_and_blinds():
    # heads-up: p1 is the big blind, p2 the button posting the small blind and acting first
    hand = make_hand("hu", ["bb", "btn"], ["p2 cc", "p1 cc", "d db 2c3d4h", "p1 cc", "p2 cbr 2", "p1 f"])
    rows, _ = walk(hand)
    first = rows[0]
    assert first["player"] == "btn"
    assert first["to_call"] == pytest.approx(0.5)
    assert first["is_sb"] == 1
    assert rows[1]["player"] == "bb" and rows[1]["label"] == CHECK
    assert rows[2]["player"] == "bb" and rows[2]["street"] == 1


def test_all_in_call_for_less():
    hand = make_hand(
        "allin",
        ["sb", "bb", "btn"],
        ["p3 cbr 50", "p1 f", "p2 cc"],
        stacks=[100.0, 20.0, 100.0],
    )
    rows, _ = walk(hand)
    call = rows[-1]
    assert call["label"] == CALL
    # only 18 more chips behind, so that's all the big blind can put in
    assert call["to_call"] == pytest.approx(9.0)


def test_shove_counts_as_large():
    hand = make_hand("shove", ["sb", "bb", "btn"], ["p3 cbr 100", "p1 f", "p2 f"])
    rows, _ = walk(hand)
    assert rows[0]["label"] == LARGE


def test_hand_categories():
    assert hand_category(["Ah", "Kh", "Qh", "Jh", "Th", "2c", "3d"]) == 8
    assert hand_category(["Ah", "2h", "3h", "4h", "5h", "Kc", "Kd"]) == 8
    assert hand_category(["9s", "9h", "9d", "9c", "2h", "3d", "4c"]) == 7
    assert hand_category(["9s", "9h", "9d", "2c", "2h", "3d", "3c"]) == 6
    assert hand_category(["As", "Ts", "7s", "4s", "2s", "Kd", "Kc"]) == 5
    assert hand_category(["As", "2d", "3c", "4h", "5s", "Kd", "Qc"]) == 4
    assert hand_category(["9s", "9h", "9d", "2c", "5h", "Jd", "Kc"]) == 3
    assert hand_category(["9s", "9h", "2d", "2c", "5h", "Jd", "Kc"]) == 2
    assert hand_category(["9s", "9h", "2d", "7c", "5h", "Jd", "Kc"]) == 1
    assert hand_category(["As", "9h", "2d", "7c", "5h", "Jd", "Kc"]) == 0


def pokerkit_view(hand):
    """(actor, pot, to_call, actor stack) before every player action, from PokerKit's replay."""
    out = []
    snap = None
    for state, action in to_pokerkit(hand).state_actions:
        if action is not None and not action.startswith("d "):
            parts = action.split()
            if parts[1] in ("f", "cc", "cbr"):
                i = int(parts[0][1:]) - 1
                out.append((i, snap[0], snap[1], snap[2][i]))
        to_call = 0.0
        if state.actor_index is not None and state.checking_or_calling_amount is not None:
            to_call = float(state.checking_or_calling_amount)
        pot = sum(float(p.amount) for p in state.pots) + sum(float(b) for b in state.bets)
        snap = (pot, to_call, [float(s) for s in state.stacks])
    return out


def walker_view(hand):
    rows, _ = walk(hand)
    bb = hand.big_blind
    return [(hand.players.index(r["player"]), r["pot"] * bb, r["to_call"] * bb, r["stack"] * bb) for r in rows]


def assert_same_view(hand):
    expected = pokerkit_view(hand)
    got = walker_view(hand)
    assert len(expected) == len(got)
    for a, b in zip(expected, got):
        assert a[0] == b[0]
        assert a[1:] == pytest.approx(b[1:])


def test_walker_matches_pokerkit_on_synthetic_hands():
    assert_same_view(three_handed())
    assert_same_view(make_hand("hu", ["bb", "btn"], ["p2 cc", "p1 cbr 6", "p2 cbr 18", "p1 cc", "d db 2c3d4h", "p1 cc", "p2 cbr 9", "p1 f"]))
    assert_same_view(make_hand("allin", ["sb", "bb", "btn"], ["p3 cbr 50", "p1 f", "p2 cc"], stacks=[100.0, 20.0, 100.0]))


@pytest.mark.slow
def test_walker_matches_pokerkit_on_real_hands():
    from pokermodel import download, handhq

    groups = download.downloaded_groups()
    if not groups:
        pytest.skip("no HandHQ data downloaded")
    checked = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, text in itertools.islice(download.iter_group_files(groups[0]), 3):
            for hand in handhq.hands_from_text(text, groups[0], name):
                try:
                    pokerkit_view(hand)
                except ValueError:
                    # PokerKit refuses a few all-in hands whose cards were shown before the runout
                    continue
                assert_same_view(hand)
                checked += 1
    assert checked > 1000
