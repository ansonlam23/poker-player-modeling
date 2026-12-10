"""Read a strategy trained by the solver and look up what it does.

The solver (slumbot2019) writes three things we need:

  - the betting tree, which we read from `show_betting_tree`'s printout
  - a bucket for every hand on every street, indexed by canonical board and
    hole-card pair, so this module copies its canonical form exactly
  - sumprobs: for each decision node, bucket and action, how often the
    average strategy took that action

Cards use the same numbering as cards.py (rank * 4 + suit, suits "cdhs"),
which happens to be the solver's numbering too. Player 1 is the button and
acts first preflop; player 0 is the big blind and acts first after the flop.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from pokermodel.cards import card_from_str
from pokermodel.hands import parse_action

STREET_CARDS = [0, 3, 1, 1]
BOARD_SIZE = [0, 3, 4, 5]
HOLE_PAIRS = [1326, 1176, 1128, 1081]
LINE = re.compile(r'^( *)"([^"]*)" \(id (\d+) lbt (\d+) ns (\d+) st (\d)(?: p(\d)c)?\)')

CALL = "c"
FOLD = "f"
BET = "b"


def street_of(board):
    return BOARD_SIZE.index(len(board))


def suit_order(board, hole, street):
    """Raw suit -> canonical suit, ranking suits by their cards street by street (flop first)."""
    codes = []
    for suit in range(4):
        code = 0
        start = 0
        for st in range(1, street + 1):
            bits = 0
            for card in board[start : start + STREET_CARDS[st]]:
                if card % 4 == suit:
                    bits |= 1 << (card // 4)
            code |= bits << (16 * (street + 1 - st))
            start += STREET_CARDS[st]
        for card in hole:
            if card % 4 == suit:
                code |= 1 << (card // 4)
        codes.append(code)
    # ties keep the lower raw suit first, like the solver's strict ">" scan
    order = sorted(range(4), key=lambda s: -codes[s])
    mapping = [0] * 4
    for new, raw in enumerate(order):
        mapping[raw] = new
    return mapping


def canonical(board, hole):
    """(canonical board, canonical hole cards high first). Each street's cards are sorted high to low."""
    street = street_of(board)
    mapping = suit_order(board, hole, street)
    canon_board = []
    start = 0
    for st in range(1, street + 1):
        cards = [(c // 4) * 4 + mapping[c % 4] for c in board[start : start + STREET_CARDS[st]]]
        canon_board += sorted(cards, reverse=True)
        start += STREET_CARDS[st]
    canon_hole = sorted([(c // 4) * 4 + mapping[c % 4] for c in hole], reverse=True)
    return canon_board, canon_hole


def hcp_index(board, hole):
    """The solver's index of a (high, low) hole-card pair among pairs that miss the board."""
    hi, lo = hole
    below_hi = sum(1 for c in board if c < hi)
    below_lo = sum(1 for c in board if c < lo)
    hi_index = hi - below_hi
    lo_index = lo - below_lo
    return (hi_index - 1) * hi_index // 2 + lo_index


def board_code(cards):
    code = 0
    for i, card in enumerate(cards):
        code += int(card) * 52**i
    return code


class BoardIndex:
    """Canonical board -> the solver's board number, from `show_boards` dumps."""

    def __init__(self, folder):
        self.codes = [np.zeros(1, dtype=np.int64)]
        self.order = [np.zeros(1, dtype=np.int64)]
        for street in (1, 2, 3):
            codes = load_board_codes(Path(folder), street)
            order = np.argsort(codes)
            self.codes.append(codes[order])
            self.order.append(order)

    def lookup(self, canon_board, street):
        if street == 0:
            return 0
        code = board_code(canon_board)
        i = int(np.searchsorted(self.codes[street], code))
        if i >= len(self.codes[street]) or self.codes[street][i] != code:
            raise KeyError(f"board {canon_board} is not canonical")
        return int(self.order[street][i])


def load_board_codes(folder, street):
    cache = folder / f"board_codes_{street}.npy"
    if cache.exists():
        return np.load(cache)
        codes = []
    with open(folder / f"boards_{street}.txt") as fh:
        for line in fh:
            parts = line.split()
            codes.append(board_code([card_from_str(text) for text in parts[1:]]))
    codes = np.array(codes, dtype=np.int64)
    np.save(cache, codes)
    return codes


class Buckets:
    """Bucket of any hand on any street, read straight from the solver's files."""

    def __init__(self, folder, game, bucketings):
        folder = Path(folder)
        self.boards = BoardIndex(folder)
        self.tables = []
        self.counts = []
        for street, name in enumerate(bucketings):
            stem = f"{game}.13.4.3.{name}.{street}"
            count = int(np.fromfile(folder / f"num_buckets.{stem}", dtype="<i4")[0])
            path = folder / f"buckets.{stem}"
            dtype = "<u2"
            if path.stat().st_size == 4 * len(self.boards.codes[street]) * HOLE_PAIRS[street]:
                dtype = "<i4"
            self.tables.append(np.memmap(path, dtype=dtype, mode="r"))
            self.counts.append(count)

    def bucket(self, hole, board):
        street = street_of(board)
        canon_board, canon_hole = canonical(board, hole)
        bd = self.boards.lookup(canon_board, street)
        h = bd * HOLE_PAIRS[street] + hcp_index(canon_board, canon_hole)
        return int(self.tables[street][h])


@dataclass
class Node:
    street: int
    player: int
    nt: int
    bet_to: int
    kinds: list = field(default_factory=list)
    children: list = field(default_factory=list)
    terminal: bool = False
    winner: int = -1


def parse_tree(text):
    """Nodes in depth-first order from `show_betting_tree` output. Children are in the solver's succ order."""
    nodes = []
    stack = []
    for line in text.splitlines():
        m = LINE.match(line)
        if m is None:
            continue
        indent, name, nt, bet_to, num_succs, street, player = m.groups()
        depth = len(indent) // 2
        node = Node(street=int(street), player=-1, nt=int(nt), bet_to=int(bet_to))
        if int(num_succs) == 0:
            node.terminal = True
            # a fold leaf names the player left in the hand; a showdown leaf names nobody
            if player is not None:
                node.winner = int(player)
        else:
            node.player = int(player)
        index = len(nodes)
        nodes.append(node)
        del stack[depth:]
        if stack:
            parent = nodes[stack[-1]]
            parent.children.append(index)
            parent.kinds.append(name[-1].lower())
        stack.append(index)
    return nodes


class Strategy:
    """The average strategy: action probabilities per (node, bucket)."""

    def __init__(self, nodes, buckets, run_dir, batch):
        self.nodes = nodes
        self.buckets = buckets
        self.offsets = {}
        totals = {}
        for i, node in enumerate(nodes):
            # one-child nodes (both players all-in) store nothing
            if node.terminal or len(node.children) < 2:
                continue
            key = (node.player, node.street)
            self.offsets[i] = totals.get(key, 0)
            totals[key] = totals.get(key, 0) + buckets.counts[node.street] * len(node.children)
        self.sums = {}
        for (player, street), total in totals.items():
            path = Path(run_dir) / f"sumprobs.x.0.0.{street}.{batch}.p{player}.i"
            values = np.memmap(path, dtype="<i4", mode="r")
            if len(values) != total:
                raise ValueError(f"{path.name} has {len(values)} values, the tree needs {total}")
            self.sums[(player, street)] = values

    def probs(self, index, bucket):
        node = self.nodes[index]
        n = len(node.children)
        if n == 1:
            return np.ones(1)
        start = self.offsets[index] + bucket * n
        counts = np.asarray(self.sums[(node.player, node.street)][start : start + n], dtype=float)
        total = counts.sum()
        if total <= 0:
            # never sampled in training: check or call
            out = np.zeros(n)
            out[node.kinds.index(CALL)] = 1.0
            return out
        return counts / total

    def child(self, index, kind, bet_to=None):
        """The child reached by an action. Bets go to the child with the nearest bet-to."""
        node = self.nodes[index]
        if kind != BET:
            return node.children[node.kinds.index(kind)]
        best = None
        for k, c in zip(node.kinds, node.children):
            if k != BET:
                continue
            gap = abs(self.nodes[c].bet_to - bet_to)
            if best is None or gap < best[0]:
                best = (gap, c)
        if best is None:
            return node.children[node.kinds.index(CALL)]
        return best[1]


# all 1326 hole-card pairs as (high, low), in a fixed order shared by every range
PAIRS = np.array([(hi, lo) for hi in range(52) for lo in range(hi)], dtype=np.int64)


def all_buckets(buckets, board):
    """Bucket of every hole-card pair on this board, -1 where a card is on the board."""
    street = street_of(board)
    hi = PAIRS[:, 0]
    lo = PAIRS[:, 1]
    # board part of each suit's code, then each pair adds its own low bits
    codes = np.zeros((len(PAIRS), 4), dtype=np.int64)
    for suit in range(4):
        code = 0
        start = 0
        for st in range(1, street + 1):
            bits = 0
            for card in board[start : start + STREET_CARDS[st]]:
                if card % 4 == suit:
                    bits |= 1 << (card // 4)
            code |= bits << (16 * (street + 1 - st))
            start += STREET_CARDS[st]
        codes[:, suit] = code
        codes[:, suit] |= np.where(hi % 4 == suit, 1 << (hi // 4), 0)
        codes[:, suit] |= np.where(lo % 4 == suit, 1 << (lo // 4), 0)
    # rank suits by code, ties to the lower raw suit (a stable sort of -code)
    order = np.argsort(-codes, axis=1, kind="stable")
    mapping = np.empty_like(order)
    rows = np.arange(len(PAIRS))[:, None]
    mapping[rows, order] = np.arange(4)[None, :]
    canon_a = (hi // 4) * 4 + mapping[np.arange(len(PAIRS)), hi % 4]
    canon_b = (lo // 4) * 4 + mapping[np.arange(len(PAIRS)), lo % 4]
    canon_hi = np.maximum(canon_a, canon_b)
    canon_lo = np.minimum(canon_a, canon_b)

    # the canonical board is the same for every pair (tied suits look identical on it)
    canon_board, _ = canonical(board, [])
    bd = buckets.boards.lookup(canon_board, street)
    board_cards = np.array(canon_board, dtype=np.int64)
    below_hi = (board_cards[None, :] < canon_hi[:, None]).sum(axis=1)
    below_lo = (board_cards[None, :] < canon_lo[:, None]).sum(axis=1)
    hi_index = canon_hi - below_hi
    lo_index = canon_lo - below_lo
    hcp = (hi_index - 1) * hi_index // 2 + lo_index

    out = np.full(len(PAIRS), -1, dtype=np.int64)
    live = np.ones(len(PAIRS), dtype=bool)
    for card in board:
        live &= (hi != card) & (lo != card)
    table = buckets.tables[street]
    out[live] = table[bd * HOLE_PAIRS[street] + hcp[live]]
    return out


class Blueprint:
    """Tree, buckets and average strategy together, plus the moves between them and our table."""

    def __init__(self, folder, tree_file, run_dir, batch, game="hu100", bucketings=("null", "k2000", "k2000", "uhs")):
        self.nodes = parse_tree(Path(tree_file).read_text())
        self.buckets = Buckets(folder, game, list(bucketings))
        self.strategy = Strategy(self.nodes, self.buckets, run_dir, batch)
        self._board_cache = {}

    def probs(self, index, hole, board):
        return self.strategy.probs(index, self.buckets.bucket(hole, board))

    def all_probs(self, index, board):
        """(1326, children) action probabilities for every hole-card pair; rows of dead pairs are 0."""
        node = self.nodes[index]
        n = len(node.children)
        key = tuple(board)
        hands = self._board_cache.get(key)
        if hands is None:
            hands = all_buckets(self.buckets, list(board))
            if len(self._board_cache) > 64:
                self._board_cache.clear()
            self._board_cache[key] = hands
        out = np.zeros((len(PAIRS), n))
        if n == 1:
            out[hands >= 0] = 1.0
            return out
        start = self.strategy.offsets[index]
        count = self.buckets.counts[node.street]
        sums = np.asarray(self.strategy.sums[(node.player, node.street)][start : start + count * n], dtype=float).reshape(count, n)
        totals = sums.sum(axis=1, keepdims=True)
        table = np.zeros_like(sums)
        table[:, node.kinds.index(CALL)] = 1.0
        seen = totals[:, 0] > 0
        table[seen] = sums[seen] / totals[seen]
        live = hands >= 0
        out[live] = table[hands[live]]
        return out

    def walk(self, actions):
        """Follow a hand's actions down the tree.

        Returns (moves, node index, street start, board). moves has a
        (node index, child position, board) for every player action; street
        start is what each player had in when the current street began.
        """
        moves = []
        index = 0
        street_start = 0
        board = []
        for action in actions:
            verb, _, arg = parse_action(action)
            if verb == "db":
                street_start = self.nodes[index].bet_to
                board = board + [card_from_str(arg[i : i + 2]) for i in range(0, len(arg), 2)]
                # once someone is all-in the tree checks down; the table just deals
                while not self.nodes[index].terminal and len(self.nodes[index].children) == 1:
                    index = self.nodes[index].children[0]
                continue
            if verb == "f":
                child = self.strategy.child(index, FOLD)
            elif verb == "cc":
                child = self.strategy.child(index, CALL)
            elif verb == "cbr":
                child = self.strategy.child(index, BET, street_start + int(arg))
            else:
                continue
            moves.append((index, self.nodes[index].children.index(child), board))
            index = child
        return moves, index, street_start, board

    def follow(self, actions):
        """(node index, street start) after a hand's actions."""
        _, index, street_start, _ = self.walk(actions)
        return index, street_start
