"""Which hands people play which way, learned from heads-up hands and what they showed down.

For one decision (the table as walk.py records it) the model gives each of
the 1,326 hole-card pairs a chance of each action class: fold, check/call, or
a small, medium or large bet. It's one multinomial logistic regression per
situation (walk.CONTEXTS), on the situation, the hand (handfeatures.py) and
the hand crossed with what moves the thresholds: the price, stack depth, the
size of the last bet, position and the number of raises.

Cards are only seen at showdown, so a fit on shown hands alone would think
nobody folds and big bets are never bluffs. The fit is stochastic EM over
every hand instead: a player's unseen cards are hidden, and each round draws
them from what the current model says they could hold given everything they
did in the hand (and that they lost, if they mucked at showdown), then refits
on those draws plus the hands that were shown.
"""

import hashlib
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.linear_model import LogisticRegression

from pokermodel import handfeatures
from pokermodel.blueprint import PAIRS
from pokermodel.cards import card_from_str
from pokermodel.equity import scores
from pokermodel.showdowns import OUT as HANDS_DIR
from pokermodel.showdowns import hand_of, missing
from pokermodel.walk import CONTEXT_ACTIONS, CONTEXTS, context_action, walk

SITUATION = [
    "is_sb", "log_pot", "pot_odds", "log_to_call", "log_spr", "raises_street", "pre_raises", "last_aggr",
    "is_pf_aggressor", "is_prev_aggressor", "my_raises",
    "board_paired", "board_suit_max", "board_connected", "board_broadway", "board_high",
]
INTERACT = ["pot_odds", "log_spr", "last_aggr", "is_sb", "raises_street"]
INTERACT_AT = [SITUATION.index(name) for name in INTERACT]
N_CLASSES = len(CONTEXT_ACTIONS)
FOLD, PASSIVE = 0, 1
N_HAND = handfeatures.N_FEATURES
DRAWS = 2


def situation(row):
    """The decision's public state as a vector, in SITUATION order."""
    return np.array(
        [
            row["is_sb"],
            np.log1p(row["pot"]),
            row["pot_odds"],
            np.log1p(row["to_call"]),
            np.log(np.clip(row["spr"], 0.05, 200.0)),
            min(row["raises_street"], 4),
            min(row["pre_raises"], 4),
            np.clip(row["last_aggr_frac"], 0.0, 3.0),
            row["is_pf_aggressor"],
            row["is_prev_aggressor"],
            min(row["my_raises"], 4),
            row["board_paired"],
            row["board_suit_max"] / 5.0,
            row["board_connected"] / 5.0,
            row["board_broadway"] / 5.0,
            row["board_high"] / 12.0,
        ],
        dtype=np.float32,
    )


def label_class(row):
    """walk's label as an action class. Folding when you could check counts as checking."""
    c = context_action(row["label"])
    if c == FOLD and row["to_call"] <= 1e-9:
        return PASSIVE
    return c


def design(z, hands):
    """Model inputs for each row of `hands` at one (standardized) situation z."""
    n = len(hands)
    crossed = (hands[:, :, None] * z[INTERACT_AT][None, None, :]).reshape(n, -1)
    return np.concatenate([np.broadcast_to(z, (n, len(z))), hands, crossed], axis=1)


class RangeModel:
    def __init__(self, mean, std, fits):
        self.mean = mean
        self.std = std
        # context -> (classes, coef, intercept) from a LogisticRegression
        self.fits = fits

    def standardize(self, s):
        return (s - self.mean) / self.std

    def logits(self, context, z, hands):
        """(n, 5) logits for each row of `hands`; -inf for a class never seen in this situation."""
        classes, coef, intercept = self.fits[context]
        k = len(SITUATION)
        crossed = coef[:, k + N_HAND :].reshape(len(classes), N_HAND, len(INTERACT))
        per_hand = coef[:, k : k + N_HAND] + crossed @ z[INTERACT_AT]
        base = coef[:, :k] @ z + intercept
        out = np.full((len(hands), N_CLASSES), -np.inf)
        out[:, classes] = hands @ per_hand.T + base
        return out

    def log_probs(self, context, s, board, facing, extra=None):
        """(1326, 5) log chance of each class for every pair. `extra` adds to the logits (a player's read)."""
        logits = self.logits(context, self.standardize(s), handfeatures.features(board))
        if extra is not None:
            logits = logits + extra
        if not facing:
            logits[:, FOLD] = -np.inf
        return logits - logsumexp(logits, axis=1, keepdims=True)

    def probs(self, context, s, board, facing, extra=None):
        return np.exp(self.log_probs(context, s, board, facing, extra))


@dataclass
class PlayerHand:
    """One player's side of one hand, as EM needs it."""

    contexts: np.ndarray
    situations: np.ndarray
    labels: np.ndarray
    facing: np.ndarray
    boards: list
    final: tuple
    dead: tuple
    shown: int
    beat: int


def pair_index(cards):
    hi = max(cards)
    lo = min(cards)
    return hi * (hi - 1) // 2 + lo


def player_key(group, name):
    return f"{group.split('-')[0]}-{name}"


def side_of(key):
    """Half the players are "a" (the hero's model), half "b" (the clones' model)."""
    if int(hashlib.sha1(key.encode()).hexdigest(), 16) % 2 == 0:
        return "a"
    return "b"


def cards_of(text):
    return [card_from_str(text[i : i + 2]) for i in range(0, len(text), 2)]


def boards_by_street(actions):
    boards = [()]
    for action in actions:
        if action.startswith("d db "):
            boards.append(boards[-1] + tuple(cards_of(action[5:])))
    return boards


def player_hands(row, wanted):
    """PlayerHand for each seat of this hand whose player `wanted(key)` accepts."""
    hand = hand_of(row)
    keys = [player_key(row["group"], p) for p in hand.players]
    seats = [s for s in (0, 1) if wanted(keys[s])]
    if not seats:
        return []
    rows, _ = walk(hand)
    boards = boards_by_street(hand.actions)
    final = boards[-1]
    shown = [row["shown0"], row["shown1"]]
    for s in (0, 1):
        if missing(shown[s]):
            shown[s] = None
    reached = [f"p{s + 1} sm" in row["actions"] for s in (0, 1)]
    out = []
    for seat in seats:
        mine = [r for r in rows if r["player"] == hand.players[seat]]
        if not mine:
            continue
        other = shown[1 - seat]
        dead = tuple(final)
        beat = -1
        if other is not None:
            dead = dead + tuple(cards_of(other))
            # mucking at showdown after they showed means losing to them
            if reached[seat] and shown[seat] is None and len(final) == 5:
                beat = int(scores(np.array([cards_of(other) + list(final)]))[0])
        mine_shown = -1
        if shown[seat] is not None:
            mine_shown = pair_index(cards_of(shown[seat]))
        out.append(
            PlayerHand(
                contexts=np.array([r["context"] for r in mine], dtype=np.int8),
                situations=np.stack([situation(r) for r in mine]),
                labels=np.array([label_class(r) for r in mine], dtype=np.int8),
                facing=np.array([r["to_call"] > 1e-9 for r in mine]),
                boards=[boards[min(r["street"], len(boards) - 1)] for r in mine],
                final=tuple(final),
                dead=dead,
                shown=mine_shown,
                beat=beat,
            )
        )
    return out


def load_player_hands(wanted, n_hands, seed):
    """PlayerHands from a random sample of heads-up hands that have at least one wanted player."""
    df = pd.read_parquet(HANDS_DIR)
    keys0 = [player_key(g, p) for g, p in zip(df["group"], df["player0"])]
    keys1 = [player_key(g, p) for g, p in zip(df["group"], df["player1"])]
    either = np.array([wanted(a) or wanted(b) for a, b in zip(keys0, keys1)])
    df = df[either]
    if len(df) > n_hands:
        df = df.sample(n_hands, random_state=seed)
    out = []
    for row in df.to_dict("records"):
        try:
            out += player_hands(row, wanted)
        except (ValueError, IndexError, ZeroDivisionError):
            continue
    return out


def prior_mask(ph):
    """Log prior over pairs: uniform over pairs that fit the dead cards (and lose, after a muck)."""
    live = handfeatures.live_pairs(ph.dead)
    if ph.beat >= 0:
        rows = np.concatenate([PAIRS[live], np.tile(np.array(ph.final), (live.sum(), 1))], axis=1)
        lose = np.zeros(len(PAIRS), dtype=bool)
        lose[live] = scores(rows) < ph.beat
        if lose.any():
            live = lose
    out = np.full(len(PAIRS), -np.inf)
    out[live] = 0.0
    return out


def action_log_lik(model, ph):
    """(1326,) log chance of everything this player did in the hand, for each pair they might hold."""
    total = np.zeros(len(PAIRS))
    for t in range(len(ph.labels)):
        lp = model.log_probs(int(ph.contexts[t]), ph.situations[t], ph.boards[t], bool(ph.facing[t]))
        total += lp[:, ph.labels[t]]
    return total


def e_step(model, ph, rng, draws=DRAWS):
    """Pairs drawn for this player-hand, and the log likelihood of their actions."""
    prior = prior_mask(ph)
    n_live = np.isfinite(prior).sum()
    log_post = prior.copy()
    if model is not None:
        log_post = prior + action_log_lik(model, ph)
    marginal = logsumexp(log_post) - np.log(n_live)
    if ph.shown >= 0:
        return [ph.shown] * draws, marginal
    p = np.exp(log_post - logsumexp(log_post))
    return list(rng.choice(len(PAIRS), size=draws, p=p)), marginal


def training_rows(mean, std, ph, picks):
    """Design rows (one per decision per drawn pair) with their contexts and labels."""
    xs, contexts, labels = [], [], []
    for t in range(len(ph.labels)):
        z = (ph.situations[t] - mean) / std
        hands = handfeatures.features(ph.boards[t])[picks]
        xs.append(design(z, hands))
        contexts += [int(ph.contexts[t])] * len(picks)
        labels += [int(ph.labels[t])] * len(picks)
    return xs, contexts, labels


def fit_contexts(x, contexts, labels, previous=None):
    fits = {}
    estimators = {}
    for c in range(len(CONTEXTS)):
        take = contexts == c
        est = None
        if previous is not None:
            est = previous.get(c)
        if est is None:
            est = LogisticRegression(C=1.0, max_iter=300, warm_start=True)
        est.fit(x[take], labels[take])
        estimators[c] = est
        fits[c] = logit_rows(est)
    return fits, estimators


def logit_rows(est):
    """(classes, coef, intercept) with one logit row per class, even for a two-class fit."""
    coef = est.coef_.astype(np.float64)
    intercept = est.intercept_.astype(np.float64)
    if len(est.classes_) == 2:
        # sklearn keeps one row for two classes: the second class's logit against the first
        coef = np.vstack([np.zeros_like(coef), coef])
        intercept = np.concatenate([[0.0], intercept])
    return est.classes_.astype(int), coef, intercept


def standardization(records):
    s = np.concatenate([ph.situations for ph in records])
    std = s.std(axis=0)
    std[std < 1e-6] = 1.0
    return s.mean(axis=0), std


def em(records, iterations=4, seed=0, log=print):
    """Fit a RangeModel to PlayerHands. Returns the model and the per-round mean log likelihood per decision."""
    rng = np.random.default_rng(seed)
    mean, std = standardization(records)
    n_decisions = sum(len(ph.labels) for ph in records)
    model = None
    estimators = None
    history = []
    for round_ in range(iterations + 1):
        began = time.time()
        xs, contexts, labels = [], [], []
        total = 0.0
        for ph in records:
            picks, marginal = e_step(model, ph, rng)
            total += marginal
            x, c, y = training_rows(mean, std, ph, picks)
            xs += x
            contexts += c
            labels += y
        if model is not None:
            history.append(total / n_decisions)
        fits, estimators = fit_contexts(np.concatenate(xs), np.array(contexts), np.array(labels), estimators)
        model = RangeModel(mean, std, fits)
        detail = ""
        if history:
            detail = f", log likelihood per decision {history[-1]:.4f}"
        log(f"  EM round {round_}: {time.time() - began:.0f}s{detail}")
    return model, history


def fit_shown_only(records):
    """The naive model: fit only on hands whose cards were shown. For comparison."""
    mean, std = standardization(records)
    xs, contexts, labels = [], [], []
    for ph in records:
        if ph.shown < 0:
            continue
        x, c, y = training_rows(mean, std, ph, [ph.shown])
        xs += x
        contexts += c
        labels += y
    fits, _ = fit_contexts(np.concatenate(xs), np.array(contexts), np.array(labels))
    return RangeModel(mean, std, fits)
