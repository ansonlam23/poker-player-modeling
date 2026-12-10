"""Experiment 3: heads-up, GTO against GTO plus reads.

Three heroes play the same deals against the same opponents, one opponent at
a time (the heroes never play each other):

  gto               the blueprint we trained with slumbot2019 (100bb heads-up)
  reads_population  the blueprint plus one fixed read of how heads-up players
                    in HandHQ play on average
  reads_player      the same read to start with, then updated from this
                    opponent's own actions as the match goes on

Opponents:

  cartoons  the blueprint with one leak each (reads.CARTOONS). "gto" is the
            blueprint itself, the safety check: reads should cost nothing there
  clones    heads-up regulars who were strangers in Experiment 1, driven by a
            player-aware model trained on heads-up decisions only, with their
            bets moved to the nearest size in the tree

Each match plays every deal twice with the seats swapped. Results are bb/100
with all-in hands scored by equity, 95% CIs over deals, and each reads hero's
paired difference from the gto hero on the same deals.
"""

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from pokermodel import exp1, features, plots
from pokermodel.blueprint import Blueprint
from pokermodel.bots import ActionModel, CloneBot, profiles_from
from pokermodel.build import PROCESSED
from pokermodel.headsup import GtoBot, TreeClone, deal_rng, play_match
from pokermodel.ranges import Ranges
from pokermodel.reads import AGGRESSIVE, CARTOONS, FOLDS, PASSIVE, Classes, FixedReads, LocalBestResponse, OnlineReads, ReadsBot, TiltedBot, cartoon, context_of, ones
from pokermodel.strength import load_or_build
from pokermodel.table import play_hand
from pokermodel.walk import CONTEXT_ACTIONS, CONTEXTS

SOLVER = Path("data/solver")
TREE = SOLVER / "tree_sizes3.txt"
RUN_DIR = SOLVER / "hu100.2.k2000otf.13.4.3.sizes3.ecfr"
BUNDLE = exp1.MODELS / "exp3_headsup.joblib"
HEADS_UP = [("n_players", "==", 2)]
HEROES = ["gto", "reads_population", "reads_player"]
CLONES = 12
# sampled heads-up decisions a stranger needs before we clone them
CLONE_MIN_ROWS = 800
# fold, check, call, small, medium, large -> fold, passive, small, medium, large
CLASS_OF_LABEL = np.array([0, 1, 1, 2, 3, 4])
POPULATION_WEIGHTS = (0.1, 10.0)
CURVE_BIN = 500

_worker = {}


def latest_batch(run_dir=RUN_DIR):
    batches = [int(p.name.split(".")[5]) for p in Path(run_dir).glob("sumprobs.x.0.0.0.*.p0.i")]
    return max(batches)


def load_blueprint(batch=None):
    if batch is None:
        batch = latest_batch()
    return Blueprint(SOLVER, TREE, RUN_DIR, batch)


def headsup_groups():
    """Built folders that have any heads-up decisions."""
    groups = []
    for folder in sorted(PROCESSED.iterdir()):
        path = folder / "decisions.parquet"
        if not path.exists():
            continue
        n = pd.read_parquet(path, columns=["n_players"])["n_players"]
        if (n == 2).any():
            groups.append(folder.name)
    return groups


def class_freq(contexts, classes):
    """(contexts, classes) table of how often each class was taken, per context."""
    counts = np.zeros((len(CONTEXTS), len(CONTEXT_ACTIONS)))
    np.add.at(counts, (contexts, classes), 1)
    total = counts.sum(axis=1, keepdims=True)
    out = np.zeros_like(counts)
    seen = total[:, 0] > 0
    out[seen] = counts[seen] / total[seen]
    return out, counts


def rows_freq(rows):
    return class_freq(rows["context"].to_numpy(dtype=np.int64), CLASS_OF_LABEL[rows["label"].to_numpy()])


def build_bundle(groups, max_train=1_000_000, seed=0):
    """Fit the heads-up clone model, measure the population's frequencies and pick the clones."""
    began = time.time()
    df, _ = exp1.load(groups, HEADS_UP)
    train, tests = exp1.split(df, max_train, seed)
    print(f"[exp3] {len(df)} heads-up decisions, train {len(train)}", flush=True)
    priors = features.fit_priors(train)
    model = exp1.fit_gbm(features.design(train, priors, True), train["label"].to_numpy(), seed)
    strangers = tests["strangers"]
    p = exp1.predict(model, features.design(strangers, priors, True), features.legal_mask(strangers), "gbm")
    check = exp1.summarize(p, strangers["label"].to_numpy())
    population, _ = rows_freq(train)

    pool = df[df["stranger"]].copy()
    pool["player_id"] = pool["player_key"].astype(str)
    sizes = pool.groupby("player_id").size()
    regulars = sorted(sizes[sizes >= CLONE_MIN_ROWS].index)
    rng = np.random.default_rng(seed)
    chosen = sorted(rng.choice(regulars, min(CLONES, len(regulars)), replace=False))
    profiles = profiles_from(pool[pool["player_id"].isin(chosen)], 0)
    clones = {}
    real = {}
    for k, pid in enumerate(chosen):
        name = f"clone_{k + 1:02d}"
        clones[name] = profiles[pid]
        real[name] = rows_freq(pool[pool["player_id"] == pid])[0]
    bundle = {
        "model": model,
        "priors": priors,
        "population": population,
        "clones": clones,
        "real_freq": real,
        "stranger_check": check,
        "groups": groups,
        "train_rows": int(len(train)),
        "regulars": len(regulars),
    }
    joblib.dump(bundle, BUNDLE)
    print(f"[exp3] clone model fit, stranger log loss {check['log_loss']:.4f}, {len(regulars)} regulars, {time.time() - began:.0f}s", flush=True)
    return bundle


def moves_by_class(bp, classes, hand, seat):
    """(context, class) of every decision seat made in a hand."""
    out = []
    moves, _, _, _ = bp.walk(hand.actions)
    for index, k, _ in moves:
        node = bp.nodes[index]
        if node.player == seat and len(node.children) > 1:
            out.append((context_of(node), int(classes(index)[k])))
    return out


def gto_freq(bp, deals=20_000, seed=99):
    """The blueprint's class frequencies per context, from playing itself."""
    classes = Classes(bp)
    bots = [GtoBot(bp), GtoBot(bp)]
    seen = []
    for k in range(deals):
        for i, bot in enumerate(bots):
            bot.reset(deal_rng(seed, k, i))
        _, hand, _ = play_hand(bots, ["a", "b"], deal_rng(seed, k, 9).permutation(52))
        for seat in (0, 1):
            seen += moves_by_class(bp, classes, hand, seat)
    contexts = np.array([c for c, _ in seen])
    taken = np.array([a for _, a in seen])
    return class_freq(contexts, taken)[0]


def population_weights(population, gto):
    """How much more (or less) often the population folds, checks or calls, and bets than the blueprint does.

    Bet sizes are pooled: real players make sizes the tree doesn't have (min-raises
    above all), so per-size ratios would compare things that don't line up. Every
    bet size gets the overall aggression ratio.
    """
    coarse = []
    for freq in (population, gto):
        coarse.append(np.stack([freq[:, FOLDS], freq[:, PASSIVE], freq[:, AGGRESSIVE].sum(axis=1)], axis=1))
    ratio = np.ones_like(coarse[0])
    both = (coarse[0] > 0) & (coarse[1] > 0)
    ratio[both] = coarse[0][both] / coarse[1][both]
    ratio = np.clip(ratio, *POPULATION_WEIGHTS)
    out = np.ones_like(population)
    out[:, FOLDS] = ratio[:, 0]
    out[:, PASSIVE] = ratio[:, 1]
    out[:, AGGRESSIVE] = ratio[:, 2:3]
    return out


def start_worker(batch, gto, safe=False):
    bundle = joblib.load(BUNDLE)
    _worker["safe"] = safe
    _worker["bp"] = load_blueprint(batch)
    _worker["bundle"] = bundle
    _worker["model"] = ActionModel(bundle["model"], "gbm", True, bundle["priors"])
    strength, paths = load_or_build()
    _worker["strength"] = strength
    _worker["ranges"] = Ranges(paths)
    _worker["gto"] = gto
    _worker["population"] = population_weights(bundle["population"], gto)


def make_opponent(name):
    bp = _worker["bp"]
    if name in CARTOONS:
        return TiltedBot(bp, cartoon(name))
    bundle = _worker["bundle"]
    clone = CloneBot(bundle["clones"][name], _worker["model"], _worker["strength"], _worker["ranges"], bundle["priors"])
    return TreeClone(clone, bp)


def make_hero(name):
    bp = _worker["bp"]
    if name == "gto":
        return GtoBot(bp)
    safe = _worker["safe"]
    if name == "reads_population":
        return ReadsBot(bp, FixedReads(_worker["population"]), within_support=safe)
    return ReadsBot(bp, OnlineReads(_worker["population"], _worker["gto"]), within_support=safe)


class Recorder:
    """Wraps the opponent to count its actions per context, for the clone fidelity check."""

    def __init__(self, bot, bp):
        self.bot = bot
        self.bp = bp
        self.classes = Classes(bp)
        self.seen = []

    def reset(self, rng):
        self.bot.reset(rng)

    def act(self, spot):
        return self.bot.act(spot)

    def observe(self, hand, seat):
        self.bot.observe(hand, seat)
        self.seen += moves_by_class(self.bp, self.classes, hand, seat)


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


def interval(values, scale):
    values = np.asarray(values, dtype=float) * scale
    mean = float(values.mean())
    half = float(1.96 * values.std(ddof=1) / np.sqrt(len(values)))
    return {"bb_per_100": mean, "low": mean - half, "high": mean + half, "significant": bool(abs(mean) > half)}


def per_deal(results):
    """Concatenate matches in order and add up each deal's two hands."""
    return np.concatenate([r.reshape(-1, 2).sum(axis=1) for r in results])


def curve(diffs):
    """Mean paired difference (bb/100) by hand number within a match, in bins of CURVE_BIN hands."""
    stacked = np.stack(diffs)
    rows = []
    for start in range(0, stacked.shape[1], CURVE_BIN):
        part = stacked[:, start : start + CURVE_BIN]
        deal_sums = part.reshape(part.shape[0], -1, 2).sum(axis=2).reshape(-1)
        e = interval(deal_sums, 50)
        e["hands_from"] = start
        e["hands_to"] = start + part.shape[1]
        rows.append(e)
    return rows


def summarize(done, opponents):
    by_key = {}
    for r in done:
        by_key.setdefault((r["opponent"], r["hero"]), []).append(r)
    out = {"opponents": {}, "curves": {}}
    for opponent in opponents:
        entry = {"winrates": {}, "versus_gto": {}, "deviation_rate": {}}
        runs = {h: sorted(by_key[(opponent, h)], key=lambda r: r["match"]) for h in HEROES}
        for h in HEROES:
            entry["winrates"][h] = interval(per_deal([r["adjusted"] for r in runs[h]]), 50)
            entry["winrates"][h]["as_dealt"] = float(np.mean(np.concatenate([r["dealt"] for r in runs[h]])) * 100)
            decisions = sum(r["decisions"] for r in runs[h])
            if decisions:
                entry["deviation_rate"][h] = sum(r["deviations"] for r in runs[h]) / decisions
        base = [r["adjusted"] for r in runs["gto"]]
        for h in HEROES[1:]:
            diffs = [r["adjusted"] - b for r, b in zip(runs[h], base)]
            entry["versus_gto"][h] = interval(per_deal(diffs), 50)
        player = [r["adjusted"] for r in runs["reads_player"]]
        population = [r["adjusted"] for r in runs["reads_population"]]
        entry["player_minus_population"] = interval(per_deal([a - b for a, b in zip(player, population)]), 50)
        entry["hands"] = int(sum(len(r["adjusted"]) for r in runs["gto"]))
        out["opponents"][opponent] = entry

    for family, names in (("cartoons", [o for o in opponents if o in CARTOONS and o != "gto"]), ("clones", [o for o in opponents if o not in CARTOONS])):
        if not names:
            continue
        family_curves = {}
        for h in HEROES[1:]:
            diffs = []
            for o in names:
                runs = sorted(by_key[(o, h)], key=lambda r: r["match"])
                base = sorted(by_key[(o, "gto")], key=lambda r: r["match"])
                diffs += [r["adjusted"] - b["adjusted"] for r, b in zip(runs, base)]
            family_curves[h] = curve(diffs)
            pooled = np.concatenate([d.reshape(-1, 2).sum(axis=1) for d in diffs])
            out.setdefault("pooled", {}).setdefault(family, {})[h] = interval(pooled, 50)
        out["curves"][family] = family_curves
    return out


def fidelity(done, bundle):
    """Each clone's action frequencies in the matches next to the real player's, per context."""
    rows = []
    for name, real in bundle["real_freq"].items():
        seen = []
        for r in done:
            if r["opponent"] == name and r["hero"] == "gto":
                seen += r["villain_moves"]
        if not seen:
            continue
        sim, counts = class_freq(np.array([c for c, _ in seen]), np.array([a for _, a in seen]))
        for c, context in enumerate(CONTEXTS):
            if counts[c].sum() < 50:
                continue
            for a, action in enumerate(CONTEXT_ACTIONS):
                rows.append({"clone": name, "context": context, "action": action, "real": float(real[c, a]), "sim": float(sim[c, a])})
    table = pd.DataFrame(rows)
    if table.empty:
        return {}, table
    summary = {
        "cells": int(len(table)),
        "mean_abs_diff": float((table["sim"] - table["real"]).abs().mean()),
        "correlation": float(np.corrcoef(table["sim"], table["real"])[0, 1]),
    }
    return summary, table


def run(name, matches=4, deals=2500, seed=0, workers=None, batch=None, opponents=None, lbr_matches=8, lbr_deals=1000, safe=False):
    began = time.time()
    if workers is None:
        workers = max(1, (os.cpu_count() or 2) - 1)
    if batch is None:
        batch = latest_batch()
    bundle = joblib.load(BUNDLE)
    bp = load_blueprint(batch)
    gto = gto_freq(bp)
    print(f"[exp3 {name}] blueprint batch {batch}, gto frequencies done in {time.time() - began:.0f}s", flush=True)
    if opponents is None:
        opponents = list(CARTOONS) + sorted(bundle["clones"])
    # the reads heroes are the slow ones, so they go first
    tasks = [(o, h, m, deals, seed) for h in reversed(HEROES) for o in opponents for m in range(matches)]
    done = []
    with ProcessPoolExecutor(workers, initializer=start_worker, initargs=(batch, gto, safe)) as pool:
        futures = [pool.submit(run_match, t) for t in tasks]
        for future in as_completed(futures):
            done.append(future.result())
            if len(done) % 10 == 0 or len(done) == len(tasks):
                print(f"[exp3 {name}] {len(done)}/{len(tasks)} matches, {time.time() - began:.0f}s", flush=True)

    out = summarize(done, opponents)
    out["within_support"] = safe
    if lbr_matches:
        lbr = exploitability(matches=lbr_matches, deals=lbr_deals, workers=workers)
        out["exploitability"] = {str(b): e for b, e in lbr.items()}
        print(f"[exp3 {name}] local best response done, {time.time() - began:.0f}s", flush=True)
    fit, table = fidelity(done, bundle)
    out.update(
        {
            "name": name,
            "batch": batch,
            "matches": matches,
            "deals_per_match": deals,
            "hands_per_opponent_per_hero": matches * deals * 2,
            "gto_freq": gto.tolist(),
            "population_weights": population_weights(bundle["population"], gto).tolist(),
            "clone_model_stranger_log_loss": bundle["stranger_check"]["log_loss"],
            "clone_fidelity": fit,
            "seconds": round(time.time() - began),
        }
    )
    exp1.RESULTS.mkdir(exist_ok=True)
    (exp1.RESULTS / f"exp3_{name}.json").write_text(json.dumps(out, indent=1))
    table.to_json(exp1.MODELS / f"exp3_{name}_fidelity.json", orient="records")
    np.savez_compressed(
        exp1.MODELS / f"exp3_{name}_hands.npz",
        **{f"{r['opponent']}__{r['hero']}__{r['match']}": r["adjusted"] for r in done},
    )
    plots.exp3_versus_gto(out, exp1.RESULTS / "figures" / f"exp3_{name}.png")
    plots.exp3_curve(out, exp1.RESULTS / "figures" / f"exp3_{name}_curve.png")
    if lbr_matches:
        plots.exp3_exploitability(out, exp1.RESULTS / "figures" / f"exp3_{name}_lbr.png")
    return out


_blueprints = {}


def lbr_match(task):
    batch, match, deals, seed = task
    bp = _blueprints.get(batch)
    if bp is None:
        bp = load_blueprint(batch)
        _blueprints[batch] = bp
    adjusted, _ = play_match(LocalBestResponse(bp), TiltedBot(bp, ones()), deals, seed=seed * 1000 + match)
    return batch, adjusted


def exploitability(batches=None, matches=8, deals=1000, seed=5, workers=None):
    """What local best response wins against each saved blueprint checkpoint (bb/100, 95% CI)."""
    if batches is None:
        batches = sorted(int(p.name.split(".")[5]) for p in RUN_DIR.glob("sumprobs.x.0.0.0.*.p0.i"))
    if workers is None:
        workers = max(1, (os.cpu_count() or 2) - 1)
    tasks = [(b, m, deals, seed) for b in batches for m in range(matches)]
    found = {b: [] for b in batches}
    with ProcessPoolExecutor(workers) as pool:
        for batch, adjusted in pool.map(lbr_match, tasks):
            found[batch].append(adjusted)
    return {b: interval(per_deal(runs), 50) for b, runs in found.items()}
