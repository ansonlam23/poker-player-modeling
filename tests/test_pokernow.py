"""PokerNow log parsing, on small made-up logs (never real ones)."""

import csv
import json
from collections import Counter
from datetime import datetime, timedelta

from pokermodel import pokernow
from pokermodel.hands import to_pokerkit

ALICE = '"Alice @ a1b2c3d4"'
BOB = '"Bob @ b2c3d4e5"'
CAROL = '"Carol @ c3d4e5f6"'
DAVE = '"Dave @ d4e5f6a7"'

# four-handed, Carol downloaded the log, so her cards are the 'Your hand is' line
FULL_HAND = [
    f"-- starting hand #1 (id: hand0001)  No Limit Texas Hold'em (dealer: {DAVE}) --",
    f"Player stacks: #1 {ALICE} (1000) | #3 {BOB} (1000) | #4 {CAROL} (1000) | #7 {DAVE} (1000)",
    "Your hand is 10♠, J♥",
    f"{ALICE} posts a small blind of 10",
    f"{BOB} posts a big blind of 20",
    f"{CAROL} raises to 60",
    f"{DAVE} folds",
    f"{ALICE} calls 60",
    f"{BOB} folds",
    "Flop:  [2♣, 7♦, K♠]",
    f"{ALICE} checks",
    f"{CAROL} bets 80",
    f"{ALICE} calls 80",
    "Turn: 2♣, 7♦, K♠ [Q♥]",
    f"{ALICE} checks",
    f"{CAROL} checks",
    "River: 2♣, 7♦, K♠, Q♥ [3♦]",
    f"{ALICE} bets 200",
    f"{CAROL} calls 200",
    f"{ALICE} shows a K♦, 9♦.",
    f"{ALICE} collected 700 from pot with Pair, K's (combination: K♦, K♠, Q♥, 9♦, 7♦)",
    "-- ending hand #1 --",
    f"{DAVE} shows a 4♣.",
    f"The player {DAVE} quits the game with a stack of 1000.",
]

# Alice shoves over Bob's stack, Bob calls all in, and the extra goes back to Alice
ALL_IN_HAND = [
    f"-- starting hand #2 (id: hand0002)  No Limit Texas Hold'em (dealer: {ALICE}) --",
    f"Player stacks: #1 {ALICE} (1360) | #3 {BOB} (980) | #4 {CAROL} (660)",
    "Your hand is K♣, K♥",
    f"{BOB} posts a small blind of 10",
    f"{CAROL} posts a big blind of 20",
    f"{ALICE} raises to 1360 and go all in",
    f"{BOB} calls 980 and go all in",
    f"{CAROL} folds",
    f"Uncalled bet of 380 returned to {ALICE}",
    f"{BOB} shows a Q♠, Q♦.",
    f"{ALICE} shows a A♠, A♦.",
    "Flop:  [2♦, 5♣, 9♥]",
    "Turn: 2♦, 5♣, 9♥ [J♣]",
    "River: 2♦, 5♣, 9♥, J♣ [4♠]",
    f"{ALICE} collected 1980 from pot with Pair, A's (combination: A♠, A♦, J♣, 9♥, 5♣)",
    "-- ending hand #2 --",
]

HEADS_UP_HAND = [
    f"-- starting hand #3 (id: hand0003)  No Limit Texas Hold'em (dealer: {BOB}) --",
    f"Player stacks: #3 {BOB} (500) | #4 {CAROL} (700)",
    "Your hand is 8♠, 8♣",
    f"{BOB} posts a small blind of 10",
    f"{CAROL} posts a big blind of 20",
    f"{BOB} raises to 50",
    f"{CAROL} calls 50",
    "Flop:  [A♣, 7♠, 2♥]",
    f"{CAROL} checks",
    f"{BOB} bets 40",
    f"{CAROL} folds",
    f"Uncalled bet of 40 returned to {BOB}",
    f"{BOB} collected 100 from pot",
    "-- ending hand #3 --",
]

# the player who'd be small blind just left, so nobody posts one
DEAD_SMALL_BLIND_HAND = [
    f"-- starting hand #4 (id: hand0004)  No Limit Texas Hold'em (dealer: {ALICE}) --",
    f"Player stacks: #1 {ALICE} (1000) | #4 {CAROL} (1000) | #6 {DAVE} (1000)",
    "Dead Small Blind",
    f"{CAROL} posts a big blind of 20",
    f"{DAVE} calls 20",
    f"{ALICE} raises to 60",
    f"{CAROL} folds",
    f"{DAVE} calls 60",
    "Flop:  [3♣, 8♦, J♠]",
    f"{DAVE} checks",
    f"{ALICE} bets 100",
    f"{DAVE} folds",
    f"Uncalled bet of 100 returned to {ALICE}",
    f"{ALICE} collected 140 from pot",
    "-- ending hand #4 --",
]

# Carol "raises" when Bob is already all in; PokerKit only allows the call
OVER_RAISE_HAND = [
    f"-- starting hand #5 (id: hand0005)  No Limit Texas Hold'em (dealer: {ALICE}) --",
    f"Player stacks: #1 {ALICE} (1000) | #3 {BOB} (300) | #4 {CAROL} (1000)",
    f"{BOB} posts a small blind of 10",
    f"{CAROL} posts a big blind of 20",
    f"{ALICE} folds",
    f"{BOB} raises to 300 and go all in",
    f"{CAROL} raises to 1000 and go all in",
    f"Uncalled bet of 700 returned to {CAROL}",
    f"{BOB} shows a J♠, J♦.",
    f"{CAROL} shows a 5♣, 5♦.",
    "Flop:  [2♠, 3♥, 9♣]",
    "Turn: 2♠, 3♥, 9♣ [K♦]",
    "River: 2♠, 3♥, 9♣, K♦ [7♣]",
    f"{BOB} collected 600 from pot with Pair, J's (combination: J♠, J♦, K♦, 9♣, 7♣)",
    "-- ending hand #5 --",
]

# Bob calls all in for less than the big blind; PokerNow skips the big blind's
# option but PokerKit waits for Carol to check
SHORT_CALL_HAND = [
    f"-- starting hand #6 (id: hand0006)  No Limit Texas Hold'em (dealer: {ALICE}) --",
    f"Player stacks: #1 {ALICE} (1000) | #3 {BOB} (15) | #4 {CAROL} (1000)",
    f"{BOB} posts a small blind of 10",
    f"{CAROL} posts a big blind of 20",
    f"{ALICE} folds",
    f"{BOB} calls 15 and go all in",
    f"Uncalled bet of 5 returned to {CAROL}",
    f"{BOB} shows a 6♥, 6♦.",
    f"{CAROL} shows a K♣, 2♠.",
    "Flop:  [4♣, 8♥, 10♣]",
    "Turn: 4♣, 8♥, 10♣ [3♠]",
    "River: 4♣, 8♥, 10♣, 3♠ [A♥]",
    f"{BOB} collected 30 from pot with Pair, 6's (combination: 6♥, 6♦, A♥, 10♣, 8♥)",
    "-- ending hand #6 --",
]

STRADDLE_HAND = [
    f"-- starting hand #7 (id: hand0007)  No Limit Texas Hold'em (dealer: {DAVE}) --",
    f"Player stacks: #1 {ALICE} (1000) | #3 {BOB} (1000) | #4 {CAROL} (1000) | #7 {DAVE} (1000)",
    f"{ALICE} posts a small blind of 10",
    f"{BOB} posts a big blind of 20",
    f"{CAROL} posts a straddle of 40",
    f"{DAVE} calls 40",
    f"{ALICE} folds",
    f"{BOB} folds",
    f"{CAROL} checks",
    "Flop:  [Q♣, 6♦, 2♠]",
    f"{CAROL} checks",
    f"{DAVE} bets 80",
    f"{CAROL} folds",
    f"Uncalled bet of 80 returned to {DAVE}",
    f"{DAVE} collected 110 from pot",
    "-- ending hand #7 --",
]


def write_log(folder, game, entries, start=datetime(2026, 1, 2, 20, 0, 0)):
    """Save entries (oldest first) the way PokerNow exports them: newest first."""
    rows = []
    for k, entry in enumerate(entries):
        at = start + timedelta(seconds=k)
        rows.append({"entry": entry, "at": at.isoformat(timespec="milliseconds") + "Z", "order": 1_000_000 + k})
    rows.reverse()
    path = folder / f"poker_now_log_{game}.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["entry", "at", "order"])
        writer.writeheader()
        writer.writerows(rows)
    return path


def parse(tmp_path, entries, hero="Carol"):
    hands = pokernow.parse_log(write_log(tmp_path, "pglTESTgame1", entries), hero=hero)
    assert len(hands) == 1
    return hands[0]


def test_reads_a_newest_first_log_in_play_order(tmp_path):
    path = write_log(tmp_path, "pglTESTgame1", FULL_HAND + ALL_IN_HAND)
    with open(path, encoding="utf-8") as fh:
        assert "-- ending hand #2 --" in fh.readlines()[1]

    hands = pokernow.parse_log(path, hero="Carol")
    assert [hand.extra["number"] for hand in hands] == [1, 2]
    first = hands[0]
    assert first.uid == "pglTESTgame1:hand0001"
    assert first.source == "pokernow"
    assert first.group == first.table == "pglTESTgame1"
    assert first.start == datetime(2026, 1, 2, 20, 0, 0)
    assert first.actions[4] == "p3 cbr 60"


def test_seats_and_blinds(tmp_path):
    hand = parse(tmp_path, FULL_HAND)
    # the small blind sits after the dealer, so the dealer ends up last
    assert hand.players == ["Alice", "Bob", "Carol", "Dave"]
    assert hand.extra["ids"] == ["a1b2c3d4", "b2c3d4e5", "c3d4e5f6", "d4e5f6a7"]
    assert hand.extra["seats"] == [1, 3, 4, 7]
    assert hand.stacks == [1000, 1000, 1000, 1000]
    assert hand.blinds == [10, 20, 0, 0]
    assert hand.antes == [0, 0, 0, 0]
    assert hand.big_blind == hand.min_bet == 20
    assert hand.extra["dead_small_blind"] is False


def test_raise_call_fold_through_every_street(tmp_path):
    hand = parse(tmp_path, FULL_HAND)
    assert hand.actions[4:] == [
        "p3 cbr 60", "p4 f", "p1 cc", "p2 f",
        "d db 2c7dKs", "p1 cc", "p3 cbr 80", "p1 cc",
        "d db Qh", "p1 cc", "p3 cc",
        "d db 3d", "p1 cbr 200", "p3 cc",
        "p1 sm Kd9d", "p3 sm ????",
    ]
    assert hand.winnings == [700, 0, 0, 0]


def test_hero_hole_cards(tmp_path):
    hand = parse(tmp_path, FULL_HAND)
    assert hand.extra["hero"] == 2
    assert hand.actions[:4] == ["d dh p1 ????", "d dh p2 ????", "d dh p3 TsJh", "d dh p4 ????"]

    nobody = parse(tmp_path, FULL_HAND, hero=None)
    assert nobody.extra["hero"] is None
    assert nobody.actions[2] == "d dh p3 ????"


def test_showdown_shows_and_shows_after_the_hand(tmp_path):
    hand = parse(tmp_path, FULL_HAND)
    # Alice shows at showdown, Carol mucks, Dave flashes a card once it's over
    assert "p1 sm Kd9d" in hand.actions
    assert "p3 sm ????" in hand.actions
    assert hand.extra["shown"] == {0: "Kd9d", 3: "4c"}


def test_all_in_with_uncalled_bet_returned(tmp_path):
    hand = parse(tmp_path, ALL_IN_HAND)
    assert hand.players == ["Bob", "Carol", "Alice"]
    assert hand.actions[3:] == [
        "p3 cbr 1360", "p1 cc", "p2 f",
        "p1 sm QsQd", "p3 sm AsAd",
        "d db 2d5c9h", "d db Jc", "d db 4s",
    ]
    assert hand.winnings == [0, 0, 1980]
    exact, ending = pokernow.replay(hand)
    assert exact
    assert ending == [0, 640, 2360]


def test_raise_over_an_all_in_is_a_call(tmp_path):
    hand = parse(tmp_path, OVER_RAISE_HAND)
    assert hand.actions[3:6] == ["p3 f", "p1 cbr 300", "p2 cc"]
    exact, ending = pokernow.replay(hand)
    assert exact
    assert ending == [600, 700, 1000]


def test_big_blind_gets_the_check_pokerkit_waits_for(tmp_path):
    hand = parse(tmp_path, SHORT_CALL_HAND)
    assert hand.actions[3:8] == ["p3 f", "p1 cc", "p2 cc", "p1 sm 6h6d", "p2 sm Kc2s"]
    exact, ending = pokernow.replay(hand)
    assert exact
    assert ending == [30, 985, 1000]


def test_heads_up_seat_order(tmp_path):
    hand = parse(tmp_path, HEADS_UP_HAND)
    # heads-up the big blind comes first and the dealer, who posts the small blind, second
    assert hand.players == ["Carol", "Bob"]
    assert hand.blinds == [10, 20]
    assert hand.extra["hero"] == 0
    assert hand.actions == [
        "d dh p1 8s8c", "d dh p2 ????",
        "p2 cbr 50", "p1 cc",
        "d db Ac7s2h", "p1 cc", "p2 cbr 40", "p1 f",
    ]
    exact, ending = pokernow.replay(hand)
    assert exact
    assert ending == [650, 550]


def test_dead_small_blind(tmp_path):
    hand = parse(tmp_path, DEAD_SMALL_BLIND_HAND, hero=None)
    assert hand.players == ["Carol", "Dave", "Alice"]
    assert hand.blinds == [20, 0, 0]
    assert hand.extra["dead_small_blind"] is True
    exact, ending = pokernow.replay(hand)
    assert exact
    assert ending == [980, 940, 1080]


def test_straddle_goes_in_the_blinds(tmp_path):
    hand = parse(tmp_path, STRADDLE_HAND, hero=None)
    assert hand.blinds == [10, 20, 40, 0]
    assert hand.actions[4:] == ["p4 cc", "p1 f", "p2 f", "p3 cc", "d db Qc6d2s", "p3 cc", "p4 cbr 80", "p3 f"]
    exact, ending = pokernow.replay(hand)
    assert exact
    assert ending == [990, 980, 960, 1070]


def test_full_hand_replays_cleanly_in_pokerkit(tmp_path):
    hand = parse(tmp_path, FULL_HAND)
    states = list(to_pokerkit(hand).state_actions)
    applied = [action for state, action in states if action is not None]
    assert applied == hand.actions
    assert states[-1][0].status is False

    exact, ending = pokernow.replay(hand)
    assert exact
    assert ending == [1360, 980, 660, 1000]


def test_skips_hands_it_cannot_map_and_keeps_going(tmp_path):
    odd_line = list(HEADS_UP_HAND)
    odd_line[6] = f"{CAROL} does something new"
    broken_card = list(HEADS_UP_HAND)
    broken_card[2] = "Your hand is 8★, 8♣"
    unfinished = FULL_HAND[:9]
    path = write_log(tmp_path, "pglTESTgame1", odd_line + broken_card + ALL_IN_HAND + unfinished)

    skipped = Counter()
    hands = pokernow.parse_log(path, hero="Carol", skipped=skipped)
    assert [hand.extra["number"] for hand in hands] == [2]
    assert skipped == {"unrecognized line": 1, "error: KeyError": 1, "unfinished": 1}


def test_load_logs_uses_the_config_and_sorts_by_start(tmp_path):
    later = write_log(tmp_path, "pglTESTgame1", FULL_HAND, start=datetime(2026, 1, 3, 20, 0, 0))
    earlier = write_log(tmp_path, "pglTESTgame2", HEADS_UP_HAND, start=datetime(2026, 1, 2, 20, 0, 0))
    config = tmp_path / "players.json"
    config.write_text(json.dumps({"hero": "Carol", "aliases": {"Bob": "Robert"}}), encoding="utf-8")

    hands = pokernow.load_logs([later, earlier], config_path=config)
    assert [hand.group for hand in hands] == ["pglTESTgame2", "pglTESTgame1"]
    assert hands[0].players == ["Carol", "Robert"]
    assert hands[1].extra["hero"] == 2

    without_config = pokernow.load_logs([later], config_path=tmp_path / "missing.json")
    assert without_config[0].extra["hero"] is None


def test_check_prints_counts_and_no_names(tmp_path, capsys):
    write_log(tmp_path, "pglTESTgame1", FULL_HAND + ALL_IN_HAND)
    config = tmp_path / "players.json"
    config.write_text(json.dumps({"hero": "Carol", "aliases": {}}), encoding="utf-8")

    pokernow.main([
        "--check",
        "--logs", str(tmp_path / "poker_now_log_*.csv"),
        "--exports", str(tmp_path / "no_exports_*.json"),
        "--config", str(config),
    ])
    out = capsys.readouterr().out
    assert "hands parsed: 2" in out
    assert "without errors: 2/2" in out
    # Alice, Bob and Carol play both hands and their stacks carry over
    assert "starting stacks: 3/3" in out
    for secret in ("Alice", "Bob", "Carol", "Dave", "a1b2c3d4", "c3d4e5f6"):
        assert secret not in out
