import numpy as np
import pytest

from pokermodel.cards import card_from_str, card_to_str, equity, score7


def score(text):
    cards = [card_from_str(text[i : i + 2]) for i in range(0, len(text), 2)]
    return int(score7(np.array([cards]))[0])


def test_card_round_trip():
    for c in range(52):
        assert card_from_str(card_to_str(c)) == c


def test_category_order():
    ladder = [
        "AsKdQh9c7d3s2h",  # high card
        "AsAdQh9c7d3s2h",  # pair
        "AsAdQhQc7d3s2h",  # two pair
        "AsAdAhQc7d3s2h",  # trips
        "As2d3h4c5d9sKh",  # wheel straight
        "6s2d3h4c5d9sKh",  # six-high straight
        "AsTs7s4s2sKdQh",  # flush
        "AsAdAhQcQd3s2h",  # full house
        "AsAdAhAcQd3s2h",  # quads
        "As2s3s4s5s9dKh",  # steel wheel
        "AsKsQsJsTs9dKh",  # royal
    ]
    scores = [score(h) for h in ladder]
    assert scores == sorted(scores)
    assert len(set(scores)) == len(scores)


def test_kickers_and_ties():
    # quads with a pair on board: the kicker is the best other card, not the pair
    assert score("KsKdKhKc2d2sAh") > score("KsKdKhKcQdQsJh")
    # three pairs: best two plus the highest leftover card
    assert score("KsKdQhQc2d2sAh") > score("KsKdQhQc3d3sJh")
    # same best five cards tie
    assert score("AsKdQh9c7d3s2h") == score("AhKcQs9d7h3c2d")
    # two trips make a full house with the higher trips
    assert score("AsAdAhKcKdKh2h") > score("AsAdAhQcQdQh2h")


def test_matches_pokerkit_on_random_hands():
    from pokerkit import StandardHighHand

    rng = np.random.default_rng(7)
    for _ in range(300):
        cards = rng.choice(52, 14, replace=False)
        a = [card_to_str(c) for c in cards[:7]]
        b = [card_to_str(c) for c in cards[7:]]
        ours = np.sign(score("".join(a)) - score("".join(b)))
        ha = StandardHighHand.from_game("".join(a[:2]), "".join(a[2:]))
        hb = StandardHighHand.from_game("".join(b[:2]), "".join(b[2:]))
        theirs = (ha > hb) - (ha < hb)
        assert ours == theirs


def test_equity_sanity():
    rng = np.random.default_rng(0)
    aces = equity([card_from_str("As"), card_from_str("Ad")], [], rng, 2000)
    trash = equity([card_from_str("7c"), card_from_str("2d")], [], rng, 2000)
    assert aces == pytest.approx(0.85, abs=0.03)
    assert trash == pytest.approx(0.35, abs=0.04)
    nuts = equity([card_from_str("As"), card_from_str("Ks")], [card_from_str(c) for c in ("Qs", "Js", "Ts")], rng, 500)
    assert nuts == 1.0
