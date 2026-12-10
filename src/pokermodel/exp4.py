"""Experiment 4: heads-up, GTO against GTO plus a range read.

Experiment 3's reads only knew how often a player folds, calls or bets. These
heroes put the opponent on a range instead, with the range model fitted on
half the heads-up players in HandHQ (rangemodel.py, rangefit.py):

  gto                the same blueprint as Experiment 3
  range_population   reads every opponent as the average player
  range_player       the same, adjusted to this opponent as the match goes
                     on, from their actions and the hands they show down
  range_player_safe  range_player, but it only shifts between actions the
                     blueprint plays with its hand (Experiment 3's follow-up)

Opponents are Experiment 3's (the blueprint, four cartoons, twelve clones)
plus the same twelve players again as range clones: they act as often as the
player did, with hands chosen by a range model fitted on the other half of
the players, so the hero never reads its opponent with the model that drives
it. Scoring is Experiment 3's: duplicate deals, all-ins by equity, 95% CIs
over deals, and paired differences from the gto hero on the same deals.
"""

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import joblib
import numpy as np

from pokermodel import exp1, plots, rangefit
from pokermodel.bots import ActionModel, CloneBot
from pokermodel.exp3 import BUNDLE, Recorder, class_freq, curve, interval, latest_batch, load_blueprint, per_deal
from pokermodel.headsup import GtoBot, TreeClone, play_match
from pokermodel.rangereads import PlayerRead, RangeClone, RangeReadsBot
from pokermodel.ranges import Ranges
from pokermodel.reads import CARTOONS, TiltedBot, cartoon
from pokermodel.strength import load_or_build
from pokermodel.walk import CONTEXTS

HEROES = ["gto", "range_population", "range_player", "range_player_safe"]
RANGE_PREFIX = "range_"
COMPARISONS = [("range_player", "range_population"), ("range_player_safe", "range_player")]

_worker = {}


def start_worker(batch):
    bundle = joblib.load(BUNDLE)
    _worker["bp"] = load_blueprint(batch)
    _worker["bundle"] = bundle
    _worker["actions"] = ActionModel(bundle["model"], "gbm", True, bundle["priors"])
    strength, paths = load_or_build()
    _worker["strength"] = strength
    _worker["ranges"] = Ranges(paths)
    _worker["hero_model"] = joblib.load(rangefit.model_path("a"))["model"]
    _worker["clone_model"] = joblib.load(rangefit.model_path("b"))["model"]


def make_opponent(name):
    bp = _worker["bp"]
    if name in CARTOONS:
        return TiltedBot(bp, cartoon(name))
    bundle = _worker["bundle"]
    if name.startswith(RANGE_PREFIX):
        profile = bundle["clones"][name[len(RANGE_PREFIX) :]]
        return TreeClone(RangeClone(profile, _worker["actions"], _worker["clone_model"]), bp)
    clone = CloneBot(bundle["clones"][name], _worker["actions"], _worker["strength"], _worker["ranges"], bundle["priors"])
    return TreeClone(clone, bp)


def make_hero(name):
    bp = _worker["bp"]
    model = _worker["hero_model"]
    if name == "gto":
        return GtoBot(bp)
    if name == "range_population":
        return RangeReadsBot(bp, model)
    return RangeReadsBot(bp, model, PlayerRead(), within_support=name == "range_player_safe")


def run_match(task):
    opponent, hero_name, match, deals, seed = task
    began = time.time()
    hero = make_hero(hero_name)
    villain = Recorder(make_opponent(opponent), _worker["bp"])
    adjusted, dealt = play_match(hero, villain, deals, seed=seed * 1000 + match, villain_name=opponent)
    out = {
        "opponent": opponent,
        "hero": hero_name,
        "match": match,
        "adjusted": adjusted,
        "dealt": dealt,
        "deviations": getattr(hero, "deviations", 0),
        "decisions": getattr(hero, "decisions", 0),
        "seconds": time.time() - began,
    }
    if hero_name == "gto":
        out["villain_moves"] = villain.seen
    return out


def family_of(opponent):
    if opponent in CARTOONS:
        return "cartoons"
    if opponent.startswith(RANGE_PREFIX):
        return "range_clones"
    return "clones"


def summarize(done, opponents):
    by_key = {}
    for r in done:
        by_key.setdefault((r["opponent"], r["hero"]), []).append(r)

    def runs(opponent, hero):
        return [r["adjusted"] for r in sorted(by_key[(opponent, hero)], key=lambda r: r["match"])]

    def paired(opponent, hero, base):
        return [a - b for a, b in zip(runs(opponent, hero), runs(opponent, base))]

    out = {"opponents": {}, "pooled": {}, "curves": {}}
    for opponent in opponents:
        entry = {"winrates": {}, "versus_gto": {}, "deviation_rate": {}, "family": family_of(opponent)}
        for h in HEROES:
            entry["winrates"][h] = interval(per_deal(runs(opponent, h)), 50)
            mine = by_key[(opponent, h)]
            decisions = sum(r["decisions"] for r in mine)
            if decisions:
                entry["deviation_rate"][h] = sum(r["deviations"] for r in mine) / decisions
        for h in HEROES[1:]:
            entry["versus_gto"][h] = interval(per_deal(paired(opponent, h, "gto")), 50)
        for a, b in COMPARISONS:
            entry[f"{a}_minus_{b}"] = interval(per_deal(paired(opponent, a, b)), 50)
        entry["hands"] = int(sum(len(r) for r in runs(opponent, "gto")))
        out["opponents"][opponent] = entry

    families = {}
    for o in opponents:
        if o != "gto":
            families.setdefault(family_of(o), []).append(o)
    for family, names in families.items():
        out["pooled"][family] = {}
        out["curves"][family] = {}
        for h in HEROES[1:]:
            diffs = []
            for o in names:
                diffs += paired(o, h, "gto")
            out["pooled"][family][h] = interval(per_deal(diffs), 50)
            out["curves"][family][h] = curve(diffs)
        for a, b in COMPARISONS:
            diffs = []
            for o in names:
                diffs += paired(o, a, b)
            out["pooled"][family][f"{a}_minus_{b}"] = interval(per_deal(diffs), 50)
    return out


def fidelity(done, bundle):
    """How close each clone's action frequencies were to the real player's, for both kinds of clone."""
    out = {}
    for family in ("clones", "range_clones"):
        sims, reals = [], []
        for name, real in bundle["real_freq"].items():
            opponent = name
            if family == "range_clones":
                opponent = RANGE_PREFIX + name
            seen = []
            for r in done:
                if r["opponent"] == opponent and r["hero"] == "gto":
                    seen += r["villain_moves"]
            if not seen:
                continue
            sim, counts = class_freq(np.array([c for c, _ in seen]), np.array([a for _, a in seen]))
            for c in range(len(CONTEXTS)):
                if counts[c].sum() < 50:
                    continue
                sims += list(sim[c])
                reals += list(real[c])
        if sims:
            sims = np.array(sims)
            reals = np.array(reals)
            out[family] = {
                "cells": len(sims),
                "mean_abs_diff": float(np.abs(sims - reals).mean()),
                "correlation": float(np.corrcoef(sims, reals)[0, 1]),
            }
    return out


def run(name, matches=4, deals=2500, seed=0, workers=None, batch=None, opponents=None):
    began = time.time()
    if workers is None:
        workers = max(1, (os.cpu_count() or 2) - 1)
    if batch is None:
        batch = latest_batch()
    bundle = joblib.load(BUNDLE)
    clones = sorted(bundle["clones"])
    if opponents is None:
        opponents = list(CARTOONS) + clones + [RANGE_PREFIX + c for c in clones]
    # the range heroes are the slow ones, so they go first
    tasks = [(o, h, m, deals, seed) for h in reversed(HEROES) for o in opponents for m in range(matches)]
    done = []
    with ProcessPoolExecutor(workers, initializer=start_worker, initargs=(batch,)) as pool:
        futures = [pool.submit(run_match, t) for t in tasks]
        for future in as_completed(futures):
            done.append(future.result())
            if len(done) % 10 == 0 or len(done) == len(tasks):
                print(f"[exp4 {name}] {len(done)}/{len(tasks)} matches, {time.time() - began:.0f}s", flush=True)

    out = summarize(done, opponents)
    out.update(
        {
            "name": name,
            "batch": batch,
            "seed": seed,
            "matches": matches,
            "deals_per_match": deals,
            "hands_per_opponent_per_hero": matches * deals * 2,
            "clone_fidelity": fidelity(done, bundle),
            "seconds": round(time.time() - began),
        }
    )
    exp1.RESULTS.mkdir(exist_ok=True)
    (exp1.RESULTS / f"exp4_{name}.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(
        exp1.MODELS / f"exp4_{name}_hands.npz",
        **{f"{r['opponent']}__{r['hero']}__{r['match']}": r["adjusted"] for r in done},
    )
    plots.exp4_versus_gto(out, exp1.RESULTS / "figures" / f"exp4_{name}.png")
    plots.exp4_curve(out, exp1.RESULTS / "figures" / f"exp4_{name}_curve.png")
    return out

