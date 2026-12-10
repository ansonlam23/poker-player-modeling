import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from pokermodel import equity, handfeatures
from pokermodel.blueprint import PAIRS
from pokermodel.cards import card_from_str, score7
from pokermodel.rangemodel import N_CLASSES, SITUATION, PlayerHand, RangeModel, em, label_class, logit_rows, pair_index, prior_mask
from pokermodel.rangereads import PlayerRead, matched, spread
from pokermodel.table import play_hand
from pokermodel.walk import CALL, FOLD


def cards(text):
    return [card_from_str(text[i : i + 2]) for i in range(0, len(text), 2)]


def index_of(text):
    return pair_index(cards(text))


def test_fast_scores_handle_five_and_six_cards():
    if equity.library() is None:
        pytest.skip("no C compiler")
    rng = np.random.default_rng(1)
    for width in (5, 6):
        rows = np.array([rng.permutation(52)[:width] for _ in range(5000)])
        assert (equity.scores(rows) == score7(rows)).all()


def test_pair_index_matches_the_blueprint_order():
    assert all(pair_index(list(pair)) == i for i, pair in enumerate(PAIRS))


def test_made_hand_rank_puts_the_nuts_on_top_and_dead_pairs_at_zero():
    board = cards("AhKhQh2c7d")
    f = handfeatures.features(board)
    assert f[index_of("JhTh"), 0] == f[:, 0].max()
    assert f[index_of("3s4d"), 0] < f[index_of("AsAd"), 0]
    assert f[index_of("Ah3s"), 0] == 0.0


def test_draws_only_count_when_the_hole_cards_help():
    f = handfeatures.features(cards("9h8h2c"))
    flush, open_ender, gutshot = 2, 3, 4
    assert f[index_of("KhQh"), flush] == 1
    assert f[index_of("KcQd"), flush] == 0
    assert f[index_of("7c6d"), open_ender] == 1
    assert f[index_of("JcTd"), open_ender] == 1
    assert f[index_of("6c5d"), gutshot] == 1
    assert f[index_of("AcAd"), open_ender] + f[index_of("AcAd"), gutshot] == 0


def test_folding_when_you_could_check_counts_as_a_check():
    assert label_class({"label": FOLD, "to_call": 0}) == 1
    assert label_class({"label": FOLD, "to_call": 100}) == 0
    assert label_class({"label": CALL, "to_call": 100}) == 1


def test_a_muck_at_showdown_leaves_only_hands_that_lose():
    board = cards("AhKd7c4s2h")
    winner = cards("AsKs")
    beat = int(score7(np.array([winner + board]))[0])
    ph = PlayerHand(
        contexts=np.zeros(1, dtype=np.int8),
        situations=np.zeros((1, len(SITUATION)), dtype=np.float32),
        labels=np.ones(1, dtype=np.int8),
        facing=np.zeros(1, dtype=bool),
        boards=[()],
        final=tuple(board),
        dead=tuple(board) + tuple(winner),
        shown=-1,
        beat=beat,
    )
    allowed = np.isfinite(prior_mask(ph))
    assert not allowed[index_of("7d7s")]
    assert allowed[index_of("QcJc")]
    rows = np.concatenate([PAIRS[allowed], np.tile(board, (allowed.sum(), 1))], axis=1)
    assert (score7(rows) < beat).all()


def test_two_class_fits_give_the_same_chances_as_sklearn():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 3))
    y = np.where(x[:, 0] > 0, 1, 3)
    est = LogisticRegression().fit(x, y)
    classes, coef, intercept = logit_rows(est)
    logits = x @ coef.T + intercept
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    assert list(classes) == [1, 3]
    assert np.allclose(p, est.predict_proba(x))


def synthetic_hands(n, rng, shown_share=0.3):
    """Players who bet (class 4) with the top third of hands and check the rest, cards mostly hidden."""
    out = []
    for _ in range(n):
        context = int(rng.integers(0, 8))
        street = context // 2
        deck = rng.permutation(52)
        size = [0, 3, 4, 5][street]
        board = tuple(int(c) for c in deck[2 : 2 + size])
        hole = int(pair_index([int(deck[0]), int(deck[1])]))
        strong = handfeatures.strength(board)[hole] > 0.67
        label = 1
        if strong:
            label = 4
        shown = -1
        if rng.random() < shown_share:
            shown = hole
        out.append(
            PlayerHand(
                contexts=np.array([context], dtype=np.int8),
                situations=rng.normal(size=(1, len(SITUATION))).astype(np.float32),
                labels=np.array([label], dtype=np.int8),
                facing=np.array([False]),
                boards=[board],
                final=board,
                dead=board,
                shown=shown,
                beat=-1,
            )
        )
    return out


def test_em_learns_that_strong_hands_bet_even_when_most_cards_are_hidden():
    rng = np.random.default_rng(3)
    model, history = em(synthetic_hands(1500, rng), iterations=2, log=lambda line: None)
    board = cards("Td7c3s")
    p = model.probs(2, np.zeros(len(SITUATION), dtype=np.float32), board, False)
    s = handfeatures.strength(board)
    live = handfeatures.live_pairs(board)
    assert p[live & (s > 0.8), 4].mean() > 0.7
    assert p[live & (s < 0.5), 4].mean() < 0.2
    assert history[-1] >= history[0] - 1e-3


def flat_model():
    """A RangeModel that checks or bets small with every hand, half and half."""
    k = len(SITUATION) + handfeatures.N_FEATURES * (1 + 5)
    fits = {c: (np.array([0, 1, 2]), np.zeros((3, k)), np.zeros(3)) for c in range(8)}
    return RangeModel(np.zeros(len(SITUATION)), np.ones(len(SITUATION)), fits)


def test_player_read_learns_a_player_who_bets_more_than_the_population():
    model = flat_model()
    read = PlayerRead()
    board = cards("Td7c3s")
    lp = model.log_probs(2, np.zeros(len(SITUATION), dtype=np.float32), board, False)
    uniform = handfeatures.live_pairs(board) / handfeatures.live_pairs(board).sum()
    for _ in range(60):
        read.add_hand([(2, 2, board, lp)], uniform)
    assert read.b[2, 2] > 0.5
    assert read.b[2, 1] < 0
    assert np.allclose(read.b[[0, 1, 3, 4, 5, 6, 7]], 0, atol=1e-6)


def test_spread_moves_a_missing_class_to_the_nearest_bet_and_keeps_totals():
    rng = np.random.default_rng(0)
    class_probs = rng.dirichlet(np.ones(N_CLASSES), size=len(PAIRS))
    blueprint = rng.dirichlet(np.ones(4), size=len(PAIRS))
    out = spread(class_probs, blueprint, np.array([0, 1, 4, 4]))
    assert np.allclose(out.sum(axis=1), 1)
    assert np.allclose(out[:, 0], class_probs[:, 0])
    assert np.allclose(out[:, 2:].sum(axis=1), class_probs[:, 2:].sum(axis=1))


def test_matched_hits_the_target_frequencies():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(N_CLASSES), size=len(PAIRS))
    w = rng.random(len(PAIRS))
    w /= w.sum()
    q = np.array([0.1, 0.5, 0.25, 0.0, 0.15])
    tilted = matched(np.where(q > 0, p, 0.0), w, q, 50)
    assert np.allclose(w @ tilted, q, atol=1e-3)


class Caller:
    def reset(self, rng):
        pass

    def act(self, spot):
        return "cc", 0


class Folder(Caller):
    def act(self, spot):
        return "f", 0


def test_hands_that_reach_showdown_record_both_holdings():
    deck = list(range(52))
    _, hand, deal = play_hand([Caller(), Caller()], ["a", "b"], deck)
    assert hand.extra["shown"] == {0: deal.holes[0], 1: deal.holes[1]}
    _, hand, _ = play_hand([Folder(), Folder()], ["a", "b"], deck)
    assert "shown" not in hand.extra


def fitted_range_model():
    from pokermodel import rangefit

    path = rangefit.model_path("a")
    if not path.exists():
        pytest.skip("no fitted range model")
    import joblib

    return joblib.load(path)["model"]


@pytest.mark.slow
def test_range_hero_within_support_only_moves_to_actions_the_blueprint_plays():
    from pokermodel.headsup import play_match
    from pokermodel.rangereads import RangeReadsBot
    from pokermodel.reads import TiltedBot, ones
    from test_headsup import solver_blueprint

    picked = []

    class Checked(RangeReadsBot):
        def choose(self, index, spot, gto):
            before = self.deviations
            k = super().choose(index, spot, gto)
            if self.deviations > before:
                picked.append(gto[k])
            return k

    model = fitted_range_model()
    bp = solver_blueprint()
    hero = Checked(bp, model, PlayerRead(), within_support=True)
    play_match(hero, TiltedBot(bp, ones()), 30, seed=2)
    assert picked
    assert min(picked) >= hero.support
    # hands where they never act (we fold first) teach nothing and are skipped
    assert 40 < hero.player_read.hands <= 60
