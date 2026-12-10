"""Fit the range models and check them on players they never saw.

Players are split in half by a hash of their id. Half "a" trains the model
the hero reads opponents with; half "b" trains the one the new clones play
their cards with, so the hero never reads the exact model behind its
opponents. The 12 clone players always go to "b".

The check runs the "a" model over hands of "b" players:
  - each action given the earlier ones in the hand, with the player's cards
    unseen and their range tracked, against a model that ignores cards
  - at showdown, how much the model's range expected the hand that was
    shown, and where it fell in that range (calibration, on showdowns where
    both hands were shown, since a loser may muck)
"""

import json
import time
import warnings

import joblib
import numpy as np
from scipy.special import logsumexp
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from pokermodel import exp1, handfeatures, plots
from pokermodel.blueprint import PAIRS
from pokermodel.rangemodel import (
    CONTEXTS,
    N_CLASSES,
    em,
    fit_shown_only,
    load_player_hands,
    prior_mask,
    side_of,
    standardization,
)

CLONE_BUNDLE = exp1.MODELS / "exp3_headsup.joblib"
CHECK_SEED = 7


def model_path(side):
    return exp1.MODELS / f"range_{side}.joblib"


def clone_keys():
    return {p.name for p in joblib.load(CLONE_BUNDLE)["clones"].values()}


def wanted_for(side):
    clones = clone_keys()
    if side == "a":
        return lambda key: side_of(key) == "a" and key not in clones
    return lambda key: side_of(key) == "b" or key in clones


class SituationOnly:
    """Action chances from the situation alone, ignoring cards: the baseline for the check."""

    def __init__(self, records):
        self.mean, self.std = standardization(records)
        z = np.concatenate([(ph.situations - self.mean) / self.std for ph in records])
        contexts = np.concatenate([ph.contexts for ph in records])
        labels = np.concatenate([ph.labels for ph in records])
        self.fits = {}
        for c in range(len(CONTEXTS)):
            take = contexts == c
            self.fits[c] = LogisticRegression(max_iter=500).fit(z[take], labels[take])

    def probs(self, context, s, facing):
        est = self.fits[context]
        out = np.zeros(N_CLASSES)
        out[est.classes_] = est.predict_proba(((s - self.mean) / self.std)[None, :])[0]
        if not facing:
            out[0] = 0.0
        return out / out.sum()


def fit_side(side, n_hands=250_000, iterations=4, seed=0):
    began = time.time()
    records = load_player_hands(wanted_for(side), n_hands, seed)
    decisions = sum(len(ph.labels) for ph in records)
    shown = sum(ph.shown >= 0 for ph in records)
    print(f"[ranges {side}] {len(records)} player-hands, {decisions} decisions, {shown} shown, {time.time() - began:.0f}s", flush=True)
    with warnings.catch_warnings():
        # a few situations stop at the iteration cap; the next round starts from there
        warnings.simplefilter("ignore", ConvergenceWarning)
        model, history = em(records, iterations=iterations, seed=seed, log=lambda line: print(f"[ranges {side}]{line}", flush=True))
        out = {"model": model, "history": history, "player_hands": len(records), "decisions": decisions, "shown": shown}
        if side == "a":
            out["shown_only"] = fit_shown_only(records)
            out["situation_only"] = SituationOnly(records)
    joblib.dump(out, model_path(side))
    print(f"[ranges {side}] saved, {time.time() - began:.0f}s", flush=True)
    return out


def floor_log(p):
    return float(np.log(max(p, 1e-6)))


def sequential_log_loss(model, ph):
    """Per decision: -log chance of what they did, given their earlier actions in the hand (cards unknown)."""
    log_range = np.zeros(len(PAIRS))
    out = []
    for t in range(len(ph.labels)):
        live = handfeatures.live_pairs(ph.boards[t])
        current = np.where(live, log_range, -np.inf)
        w = np.exp(current - logsumexp(current))
        lp = model.log_probs(int(ph.contexts[t]), ph.situations[t], ph.boards[t], bool(ph.facing[t]))
        a = ph.labels[t]
        out.append(-floor_log(w @ np.exp(lp[:, a])))
        log_range = log_range + lp[:, a]
    return out


def card_blind_log_loss(base, ph):
    out = []
    for t in range(len(ph.labels)):
        p = base.probs(int(ph.contexts[t]), ph.situations[t], bool(ph.facing[t]))
        out.append(-floor_log(p[ph.labels[t]]))
    return out


def showdown_fit(model, ph):
    """(log chance the range gave the shown pair minus a uniform guess's, where it fell in the range)."""
    prior = prior_mask(ph)
    log_post = prior.copy()
    for t in range(len(ph.labels)):
        lp = model.log_probs(int(ph.contexts[t]), ph.situations[t], ph.boards[t], bool(ph.facing[t]))
        log_post += lp[:, ph.labels[t]]
    log_post -= logsumexp(log_post)
    n_live = np.isfinite(prior).sum()
    gain = float(log_post[ph.shown] + np.log(n_live))
    # a loser may muck, so shown hands lean strong; only hands where both showed are a fair calibration test
    both_shown = len(ph.dead) == len(ph.final) + 2
    if len(ph.final) < 5 or not both_shown:
        return gain, None
    strength = handfeatures.features(ph.final)[:, 0]
    post = np.exp(log_post)
    s = strength[ph.shown]
    where = float(post[strength < s].sum() + 0.5 * post[strength == s].sum())
    return gain, where


def shapes(model, records, contexts=(6, 7), limit=3000):
    """What the model says players do by hand strength (deciles), averaged over real spots, for a few situations."""
    out = {}
    for c in contexts:
        totals = np.zeros((10, N_CLASSES))
        counts = np.zeros(10)
        seen = 0
        for ph in records:
            for t in np.flatnonzero(ph.contexts == c):
                p = model.probs(c, ph.situations[t], ph.boards[t], bool(ph.facing[t]))
                live = handfeatures.live_pairs(ph.boards[t])
                bins = np.minimum((handfeatures.strength(ph.boards[t]) * 10).astype(int), 9)[live]
                np.add.at(totals, bins, p[live])
                counts += np.bincount(bins, minlength=10)
                seen += 1
            if seen >= limit:
                break
        out[CONTEXTS[c]] = (totals / np.maximum(counts, 1)[:, None]).tolist()
    return out


def check(n_hands=40_000):
    """Score the "a" model, the shown-only model and the card-blind baseline on "b" players' hands."""
    began = time.time()
    fitted = joblib.load(model_path("a"))
    others = load_player_hands(lambda key: side_of(key) == "b", n_hands, CHECK_SEED)
    base_losses = []
    for ph in others:
        base_losses += card_blind_log_loss(fitted["situation_only"], ph)
    base_loss = float(np.mean(base_losses))
    out = {"player_hands": len(others), "decisions": len(base_losses), "card_blind_log_loss": base_loss}
    calibration = {}
    for name in ("model", "shown_only"):
        model = fitted[name]
        losses, gains, wheres = [], [], []
        for ph in others:
            losses += sequential_log_loss(model, ph)
            if ph.shown >= 0:
                gain, where = showdown_fit(model, ph)
                gains.append(gain)
                if where is not None:
                    wheres.append(where)
        out[name] = {
            "log_loss": float(np.mean(losses)),
            "improvement": float(1 - np.mean(losses) / base_loss),
            "showdowns": len(gains),
            "shown_hand_gain_nats": float(np.mean(gains)),
            "calibration_deciles": np.histogram(wheres, bins=10, range=(0, 1))[0].tolist(),
        }
        calibration[name] = wheres
        print(f"[ranges check] {name}: {out[name]}", flush=True)
    out["by_strength"] = shapes(fitted["model"], others)
    out["seconds"] = round(time.time() - began)
    (exp1.RESULTS / "range_check.json").write_text(json.dumps(out, indent=1))
    plots.range_calibration(calibration, exp1.RESULTS / "figures" / "range_calibration.png")
    plots.range_shapes(out["by_strength"], exp1.RESULTS / "figures" / "range_by_strength.png")
    return out
