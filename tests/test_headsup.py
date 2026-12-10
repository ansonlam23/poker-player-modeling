import subprocess
from pathlib import Path

import numpy as np
import pytest

from pokermodel import equity
from pokermodel.blueprint import BET, CALL, FOLD, PAIRS, Blueprint, BoardIndex, Node, Strategy, all_buckets, canonical, hcp_index, parse_tree
from pokermodel.cards import card_from_str, score7
from pokermodel.headsup import cards_out_at_all_in, snap, to_table
from pokermodel.reads import FixedReads, OnlineReads, ReadsBot, TiltedBot, cartoon, ones, tilt
from pokermodel.walk import LARGE, MEDIUM, SMALL

SOLVER = Path("data/solver")
SOLVER_BIN = Path("third_party/slumbot2019/bin")

TINY_TREE = """\
"" (id 0 lbt 100 ns 3 st 0 p1c)
  "C" (id 0 lbt 100 ns 0 st 0)
  "F" (id 1 lbt 50 ns 0 st 0 p0c)
  "B" (id 1 lbt 300 ns 2 st 0 p0c)
    "BC" (id 2 lbt 300 ns 0 st 0)
    "BF" (id 3 lbt 100 ns 0 st 0 p1c)
"""


class FakeBuckets:
    counts = [2, 1, 1, 1]


def cards(text):
    return [card_from_str(text[i : i + 2]) for i in range(0, len(text), 2)]


def test_fast_scores_match_score7():
    if equity.library() is None:
        pytest.skip("no C compiler")
    rng = np.random.default_rng(0)
    rows = np.array([rng.permutation(52)[:7] for _ in range(20000)])
    assert (equity.scores(rows) == score7(rows)).all()


def test_versus_adds_up_to_one():
    rng = np.random.default_rng(1)
    a, b, board = cards("AsKs"), cards("QhQd"), cards("2s7h9s")
    assert equity.versus(a, b, board, rng) + equity.versus(b, a, board, rng) == pytest.approx(1.0)


def test_equity_against_every_hand_matches_one_on_one():
    rng = np.random.default_rng(2)
    hero, board = cards("AhTd"), cards("2c7d9hKs")
    eq = equity.equity_vs_all(hero, board, rng)
    for villain in (cards("KhQh"), cards("9c9d"), cards("3s4s")):
        hi, lo = max(villain), min(villain)
        index = hi * (hi - 1) // 2 + lo
        assert (PAIRS[index] == [hi, lo]).all()
        assert eq[index] == pytest.approx(equity.versus(hero, villain, board, rng))
    blocked = [k for k, (hi, lo) in enumerate(PAIRS) if hi in hero + board or lo in hero + board]
    assert (eq[blocked] == 0).all()


def test_tree_and_strategy(tmp_path):
    nodes = parse_tree(TINY_TREE)
    assert [n.terminal for n in nodes] == [False, True, True, False, True, True]
    assert nodes[0].kinds == [CALL, FOLD, BET]
    assert nodes[2].winner == 0 and nodes[5].winner == 1
    # root (player 1) has 2 buckets x 3 actions; node 3 (player 0) has 2 x 2
    np.array([3, 1, 0, 0, 0, 0], dtype="<i4").tofile(tmp_path / "sumprobs.x.0.0.0.7.p1.i")
    np.array([1, 1, 0, 4], dtype="<i4").tofile(tmp_path / "sumprobs.x.0.0.0.7.p0.i")
    strategy = Strategy(nodes, FakeBuckets(), tmp_path, 7)
    assert strategy.probs(0, 0) == pytest.approx([0.75, 0.25, 0.0])
    # a bucket training never reached checks or calls
    assert strategy.probs(0, 1) == pytest.approx([1.0, 0.0, 0.0])
    assert strategy.probs(3, 1) == pytest.approx([0.0, 1.0])
    assert strategy.child(0, BET, 280) == 3

    bp = Blueprint.__new__(Blueprint)
    bp.nodes = nodes
    bp.strategy = strategy
    assert bp.follow(["p2 cbr 300", "p1 f"]) == (5, 0)
    moves, index, _, _ = bp.walk(["p2 cbr 300", "p1 cc"])
    assert moves == [(0, 2, []), (3, 0, [])] and index == 4

    np.array([1, 2, 3], dtype="<i4").tofile(tmp_path / "sumprobs.x.0.0.0.7.p0.i")
    with pytest.raises(ValueError):
        Strategy(nodes, FakeBuckets(), tmp_path, 7)


def test_tree_moves_become_table_moves():
    nodes = parse_tree(TINY_TREE)
    assert to_table(nodes, 0, 2, 0) == ("cbr", 300)
    assert to_table(nodes, 3, 1, 0) == ("f", 0)


def test_snap_picks_the_nearest_size_in_class():
    nodes = [Node(street=1, player=0, nt=0, bet_to=100, kinds=[CALL, FOLD, BET, BET, BET], children=[1, 2, 3, 4, 5])]
    for bet_to in (100, 100, 200, 300, 10000):
        nodes.append(Node(street=1, player=1, nt=0, bet_to=bet_to))
    # raises to 200 and 300 are 0.5 and 1.0 of the pot after calling: medium and large
    assert snap(nodes, 0, "f") == 1
    assert snap(nodes, 0, "cc") == 0
    assert snap(nodes, 0, MEDIUM) == 2
    assert snap(nodes, 0, LARGE) == 3
    assert snap(nodes, 0, SMALL) == 2


def test_cards_out_at_all_in():
    class Hand:
        actions = ["p2 cbr 300", "p1 cc", "d db 2c7d9h", "p1 cbr 9700", "p2 cc", "d db Ks", "d db 3h"]

    assert cards_out_at_all_in(Hand()) == 3


def test_tilt_and_reads():
    probs = np.array([[0.2, 0.5, 0.3], [0.0, 0.0, 0.0]])
    classes = np.array([0, 1, 2])
    assert tilt(probs, classes, np.ones(5)) == pytest.approx(probs)
    doubled = tilt(probs, classes, np.array([2.0, 1, 1, 1, 1]))
    assert doubled[0] == pytest.approx([0.4 / 1.2, 0.5 / 1.2, 0.3 / 1.2])

    prior = ones() * 1.5
    gto = np.full((8, 5), 0.2)
    reads = OnlineReads(prior, gto)
    assert reads.weights() == pytest.approx(prior)
    # folding twice as often as the blueprint would, many times over
    for _ in range(2000):
        reads.learn(3, np.array([0, 1]), np.array([0.25, 0.75]), 0)
        reads.learn(3, np.array([0, 1]), np.array([0.25, 0.75]), 1)
    assert reads.weights()[3, 0] == pytest.approx(2.0, rel=0.02)
    assert reads.weights()[3, 1] == pytest.approx(2 / 3, rel=0.02)
    assert reads.weights()[2] == pytest.approx(prior[2])


def solver_blueprint():
    from pokermodel import exp3

    if not (SOLVER / "tree_sizes3.txt").exists() or not exp3.RUN_DIR.exists():
        pytest.skip("no trained blueprint")
    return exp3.load_blueprint()


@pytest.mark.slow
def test_canonical_index_matches_the_solver():
    if not (SOLVER_BIN / "check_index").exists():
        pytest.skip("solver not built")
    boards = BoardIndex(SOLVER)
    rng = np.random.default_rng(4)
    lines = []
    ours = []
    for k in range(400):
        deck = rng.permutation(52)
        street = k % 4
        hole, board = [int(c) for c in deck[:2]], [int(c) for c in deck[2 : 2 + [0, 3, 4, 5][street]]]
        lines.append(" ".join(str(c) for c in [street] + hole + board))
        canon_board, canon_hole = canonical(board, hole)
        ours.append((boards.lookup(canon_board, street), hcp_index(canon_board, canon_hole)))
    out = subprocess.run([str(SOLVER_BIN.resolve() / "check_index"), "hu100_params"], input="\n".join(lines) + "\n", capture_output=True, text=True, cwd=SOLVER, check=True)
    theirs = [tuple(int(v) for v in line.split()) for line in out.stdout.split("\n") if line.strip()]
    assert theirs == ours


@pytest.mark.slow
def test_all_buckets_match_single_lookups():
    bp = solver_blueprint()
    rng = np.random.default_rng(5)
    for size in (0, 3, 4, 5):
        board = [int(c) for c in rng.permutation(52)[:size]]
        every = all_buckets(bp.buckets, board)
        for k in rng.integers(0, len(PAIRS), 40):
            hole = [int(c) for c in PAIRS[k]]
            if set(hole) & set(board):
                assert every[k] == -1
            else:
                assert every[k] == bp.buckets.bucket(hole, board)


@pytest.mark.slow
def test_on_the_fly_river_buckets_match_the_file():
    if not (SOLVER_BIN / "check_river").exists():
        pytest.skip("solver not built")
    table = np.memmap(SOLVER / "buckets.hu100.13.4.3.uhs.3", dtype="<u2", mode="r")
    hands = np.random.default_rng(6).integers(0, len(table), 3000)
    out = subprocess.run([str(SOLVER_BIN.resolve() / "check_river"), "hu100_params", "k2000otf_params"], input="\n".join(map(str, hands)) + "\n", capture_output=True, text=True, cwd=SOLVER, check=True)
    assert (np.array(out.stdout.split(), dtype=int) == table[hands]).all()


@pytest.mark.slow
def test_tree_moves_are_legal_on_the_table():
    from pokermodel.table import play_hand

    bp = solver_blueprint()
    rng = np.random.default_rng(7)

    class Walker:
        def act(self, spot):
            index, start = bp.follow(spot.hand.actions)
            node = bp.nodes[index]
            assert node.player == spot.seat
            assert (FOLD in node.kinds) == spot.facing()
            assert (BET in node.kinds) == spot.can_raise
            verb, amount = to_table(bp.nodes, index, int(rng.integers(len(node.kinds))), start)
            if verb == "cbr":
                assert spot.min_raise_to <= amount <= spot.all_in_to
            return verb, amount

    for _ in range(500):
        _, hand, _ = play_hand([Walker(), Walker()], ["a", "b"], rng.permutation(52))
        assert bp.nodes[bp.follow(hand.actions)[0]].terminal


@pytest.mark.slow
def test_a_blueprint_read_never_leaves_the_blueprint():
    from pokermodel.headsup import play_match

    bp = solver_blueprint()
    hero = ReadsBot(bp, FixedReads(ones()))
    play_match(hero, TiltedBot(bp, ones()), 20, seed=1)
    assert hero.decisions > 0 and hero.deviations == 0


@pytest.mark.slow
def test_within_support_reads_only_move_to_actions_the_blueprint_plays():
    from pokermodel.headsup import play_match

    picked = []

    class Checked(ReadsBot):
        def choose(self, index, spot, gto):
            before = self.deviations
            k = super().choose(index, spot, gto)
            if self.deviations > before:
                picked.append(gto[k])
            return k

    bp = solver_blueprint()
    hero = Checked(bp, FixedReads(cartoon("maniac")), within_support=True)
    play_match(hero, TiltedBot(bp, cartoon("maniac")), 30, seed=2)
    assert picked
    assert min(picked) >= hero.support
