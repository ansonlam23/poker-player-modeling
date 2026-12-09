"""Experiment 2: does exploiting the predictions win more than a fixed strategy?

Three versions of the hero play the same deals against the same lineups of
five clones:

  baseline            fixed equity-based strategy, no opponent model
  exploit_population  baseline + exploit layer using the population model
  exploit_player      baseline + exploit layer using the player-aware model,
                      which knows each clone's history

Clones are built from real PS 25NL regulars who were strangers in Experiment
1, driven by the player-aware gradient boosting model. The hero's models are
the logistic regressions, so the hero isn't reading the exact model that
generates the opponents. Results are bb/100 with 95% CIs from session-level
variation, and paired differences on identical cards.
"""

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from pokermodel import exp1, plots
from pokermodel.bots import ActionModel, BaselineBot, CloneBot, ExploitBot, profiles_from
from pokermodel.ranges import Ranges
from pokermodel.build import OVERALL_FIELDS, PROCESSED
from pokermodel.strength import load_or_build
from pokermodel.table import BB, play_hand
from pokermodel.walk import CONTEXT_ACTIONS, FIELD, walk

RESULTS = Path("results")
VARIANTS = ["baseline", "exploit_population", "exploit_player"]
SESSION_HANDS = 100
OPPONENTS = 5
POOL_MIN_HANDS = 1000
# a random sample of them, small enough that each clone plays enough simulated hands to check its stats
POOL_SIZE = 120

_worker = {}


def pool_path(name):
    return exp1.MODELS / f"sim_pool_{name}.joblib"


def build_pool(name, groups):
    """Clone profiles: regulars who were strangers in Experiment 1."""
    columns = ["player_code", "start_s", "context", "group"] + [f"h_{f}" for f in OVERALL_FIELDS] + [f"hc_{a}" for a in CONTEXT_ACTIONS]
    frames = []
    for group in groups:
        folder = PROCESSED / group
        dec = pd.read_parquet(folder / "decisions.parquet", columns=columns)
        players = pd.read_parquet(folder / "players.parquet")
        names = players.set_index("player_code")["player"]
        totals = players.set_index("player_code")["hands"]
        dec["player_id"] = names.reindex(dec["player_code"].to_numpy()).to_numpy()
        dec["player_total_hands"] = totals.reindex(dec["player_code"].to_numpy()).to_numpy()
        frames.append(dec)
    dec = pd.concat(frames, ignore_index=True)
    dec = dec[dec["player_id"].map(exp1.is_stranger)]
    profiles = profiles_from(dec, POOL_MIN_HANDS)
    rng = np.random.default_rng(0)
    chosen = rng.choice(sorted(profiles), min(POOL_SIZE, len(profiles)), replace=False)
    profiles = {pid: profiles[pid] for pid in sorted(chosen)}
    joblib.dump(profiles, pool_path(name))
    return profiles


def start_worker(model_name, pool_name):
    bundle = joblib.load(exp1.MODELS / f"exp1_{model_name}.joblib")
    models = bundle["models"]
    priors = bundle["priors"]
    _worker["priors"] = priors
    _worker["clone_model"] = ActionModel(models["gbm_player"], "gbm", True, priors)
    _worker["hero_population"] = ActionModel(models["logreg_population"], "logreg", False, priors)
    _worker["hero_player"] = ActionModel(models["logreg_player"], "logreg", True, priors)
    strength, paths = load_or_build()
    _worker["strength"] = strength
    _worker["ranges"] = Ranges(paths)
    _worker["pool"] = joblib.load(pool_path(pool_name))


def make_hero(variant, lineup):
    strength = _worker["strength"]
    priors = _worker["priors"]
    baseline = BaselineBot(strength)
    if variant == "baseline":
        return baseline
    profiles = {p.name: p for p in lineup}
    ranges = _worker["ranges"]
    if variant == "exploit_population":
        return ExploitBot(baseline, _worker["hero_population"], profiles, priors, ranges)
    return ExploitBot(baseline, _worker["hero_player"], profiles, priors, ranges, population=_worker["hero_population"])


def run_session(task):
    seed, session, hands, variants = task
    pool = _worker["pool"]
    names = sorted(pool)
    rng = np.random.default_rng([seed, session])
    lineup = [pool[names[i]] for i in rng.choice(len(names), OPPONENTS, replace=False)]
    clones = [CloneBot(p, _worker["clone_model"], _worker["strength"], _worker["ranges"], _worker["priors"]) for p in lineup]
    heroes = {v: make_hero(v, lineup) for v in variants}
    results = {v: [] for v in variants}
    clone_stats = {}
    for k in range(hands):
        deck = np.random.default_rng([seed, session, k, 1]).permutation(52)
        shift = k % (OPPONENTS + 1)
        for variant in variants:
            hero = heroes[variant]
            hero.reset(np.random.default_rng([seed, session, k, 2]))
            for i, clone in enumerate(clones):
                clone.reset(np.random.default_rng([seed, session, k, 3 + i]))
            bots = [hero] + clones
            labels = ["hero"] + [p.name for p in lineup]
            bots = bots[shift:] + bots[:shift]
            labels = labels[shift:] + labels[:shift]
            net, hand, _ = play_hand(bots, labels, deck, uid=f"{session}-{k}")
            results[variant].append(net[labels.index("hero")] / BB)
            if variant == variants[0]:
                _, summary = walk(hand)
                for seat, label in enumerate(labels):
                    if label != "hero":
                        clone_stats[label] = clone_stats.get(label, 0) + summary[seat].astype(np.int64)
    deviations = {}
    for v, hero in heroes.items():
        if isinstance(hero, ExploitBot):
            deviations[v] = [hero.deviations, hero.decisions]
    return {"session": session, "results": results, "clone_stats": clone_stats, "deviations": deviations}


def interval(per_session):
    """bb/100 and a 95% CI from per-session means (sessions are equal length)."""
    values = np.asarray(per_session) * 100
    mean = float(values.mean())
    half = float(1.96 * values.std(ddof=1) / np.sqrt(len(values)))
    return {"bb_per_100": mean, "low": mean - half, "high": mean + half, "significant": bool(abs(mean) > half)}


def summarize(sessions, variants):
    per_session = {v: [np.mean(s["results"][v]) for s in sessions] for v in variants}
    out = {"winrates": {v: interval(per_session[v]) for v in variants}, "differences": {}}
    pairs = [("exploit_population", "baseline"), ("exploit_player", "baseline"), ("exploit_player", "exploit_population")]
    for a, b in pairs:
        if a in variants and b in variants:
            diffs = [np.mean(np.array(s["results"][a]) - np.array(s["results"][b])) for s in sessions]
            out["differences"][f"{a} - {b}"] = interval(diffs)
    dev = {}
    for s in sessions:
        for v, (d, n) in s["deviations"].items():
            total = dev.setdefault(v, [0, 0])
            total[0] += d
            total[1] += n
    out["deviation_rate"] = {v: d / max(n, 1) for v, (d, n) in dev.items()}
    return out


def clone_fidelity(sessions, pool):
    """Compare each clone's simulated VPIP / PFR / 3-bet / c-bet with the real player's."""
    totals = {}
    for s in sessions:
        for name, vec in s["clone_stats"].items():
            totals[name] = totals.get(name, 0) + vec
    stats = [("vpip", "vpip", "hands"), ("pfr", "pfr", "hands"), ("three_bet", "three_bet", "three_bet_opp"), ("cbet", "cbet", "cbet_opp"), ("fold_to_cbet", "fold_to_cbet", "fold_to_cbet_opp")]
    rows = []
    for name, vec in totals.items():
        real = pool[name].overall
        row = {"player": name, "sim_hands": int(vec[FIELD["hands"]])}
        for label, num, den in stats:
            row[f"{label}_sim"] = float(vec[FIELD[num]] / max(vec[FIELD[den]], 1))
            row[f"{label}_real"] = float(real[f"h_{num}"] / max(real[f"h_{den}"], 1))
        rows.append(row)
    table = pd.DataFrame(rows)
    summary = {}
    for label, _, _ in stats:
        sim = table[f"{label}_sim"]
        real = table[f"{label}_real"]
        summary[label] = {
            "mean_real": float(real.mean()),
            "mean_sim": float(sim.mean()),
            "mean_abs_diff": float((sim - real).abs().mean()),
            "correlation": float(np.corrcoef(sim, real)[0, 1]),
        }
    return summary, table


def run(name, model_name, pool_name, sessions=120, hands=SESSION_HANDS, seed=0, workers=None, variants=VARIANTS):
    began = time.time()
    if workers is None:
        workers = max(1, (os.cpu_count() or 2) - 1)
    tasks = [(seed, s, hands, list(variants)) for s in range(sessions)]
    done = []
    with ProcessPoolExecutor(workers, initializer=start_worker, initargs=(model_name, pool_name)) as pool:
        for result in pool.map(run_session, tasks):
            done.append(result)
            if len(done) % 10 == 0:
                print(f"[sim {name}] {len(done)}/{sessions} sessions, {time.time() - began:.0f}s", flush=True)
    profiles = joblib.load(pool_path(pool_name))
    out = summarize(done, variants)
    fidelity, table = clone_fidelity(done, profiles)
    out.update(
        {
            "name": name,
            "model": model_name,
            "sessions": sessions,
            "hands_per_session": hands,
            "hands": sessions * hands,
            "pool_size": len(profiles),
            "clone_fidelity": fidelity,
            "seconds": round(time.time() - began),
        }
    )
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"sim_{name}.json").write_text(json.dumps(out, indent=1))
    table.to_json(exp1.MODELS / f"sim_{name}_clones.json", orient="records")
    plots.winrates(out, RESULTS / "figures" / f"sim_{name}.png")
    return out
