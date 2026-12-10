from pokermodel.showdowns import hand_of, headsup_blocks, row_of, rows_from_text, shown_cards


def block(number, players, actions, stacks):
    quoted = ", ".join(f"'{p}'" for p in players)
    acts = ", ".join(f"'{a}'" for a in actions)
    n = len(players)
    zeros = ", ".join(["0"] * n)
    blinds = ", ".join(["0.25", "0.50"] + ["0"] * (n - 2))
    return f"""[{number}]
variant = 'NT'
ante_trimming_status = false
antes = [{zeros}]
blinds_or_straddles = [{blinds}]
min_bet = 0.50
starting_stacks = [{", ".join(str(s) for s in stacks)}]
actions = [{acts}]
venue = 'PokerStars'
time = 12:07:16
day = 20
month = 7
year = 2009
hand = {1000 + number}
seat_count = {n}
table = 'T1'
players = [{quoted}]
currency_symbol = '$'
time_zone_abbreviation = 'ET'
"""


HEADS_UP = [
    "d dh p1 ????", "d dh p2 ????", "p2 cbr 1.50", "p1 cc",
    "d db 9d3s5c", "p1 cc", "p2 cc", "d db 3h", "p1 cc", "p2 cc", "d db 7c", "p1 cc", "p2 cc",
    "p1 sm JdTc", "p2 sm ????",
]
THREE_WAY = ["d dh p1 ????", "d dh p2 ????", "d dh p3 ????", "p3 f", "p1 f"]


def phhs():
    return "\n".join(
        [
            block(1, ["a", "b", "c"], THREE_WAY, [50, 50, 50]),
            block(2, ["a", "b"], HEADS_UP, [58.55, 51.75]),
        ]
    )


def test_only_two_player_hands_are_kept():
    found = headsup_blocks(phhs())
    assert [i for i, _ in found] == [1]
    assert found[0][1].startswith("variant = 'NT'")


def test_shown_cards_skip_the_runout_mucks():
    actions = ["p1 cbr 100", "p2 cc", "p1 sm ????", "p2 sm ????", "d db Ad", "p1 sm ????", "p2 sm ????", "d db Qc", "p1 sm QhAh", "p2 sm ????"]
    assert shown_cards(actions, 2) == ["QhAh", None]
    assert shown_cards(["p2 f"], 2) == [None, None]


def test_rows_round_trip_to_hands():
    rows = rows_from_text(phhs(), "PS-2009-07-01_2009-07-23_50NLH_OBFU", "file")
    assert len(rows) == 1
    row = rows[0]
    assert row["uid"] == "PS:1002"
    assert row["seat_count"] == 2
    assert row["showdown"]
    assert (row["shown0"], row["shown1"]) == ("JdTc", None)
    hand = hand_of(row)
    assert hand.actions == HEADS_UP
    assert hand.stacks == [58.55, 51.75]
    assert row_of(hand, 2) == row
