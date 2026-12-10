"""Experiment 1: does knowing a player's history help predict their next action?

Players are hashed into "known" (80%) and "strangers" (20%). Models train on
known players' decisions before a cutoff time (the 70th percentile of the
folder's decision times, since folders cover different date ranges) and are
tested two ways:

  - known players, later hands (train on their earlier hands, test on later)
  - strangers, all their hands: the model never trained on a single one of
    their decisions, it only sees their running history as it builds up

Both models see the same game-state features. The player-aware one also gets
the actor's history (history.py makes sure that's only hands already over).
The learning curve groups test decisions by how many of that player's hands
had been seen at the time, which is the "how fast can you learn someone" plot.
"""

import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from pokermodel import features
from pokermodel.build import PROCESSED
from pokermodel.walk import ACTIONS

RESULTS = Path("results")
MODELS = RESULTS / "models"
# the last 30% of each folder's decisions (by time) are the "later" test period
LATER_SHARE = 0.3
STRANGER_SHARE = 0.2
MAX_TEST_ROWS = 1_500_000
BUCKETS = [
    (0, 1, "0"),
    (1, 25, "1-24"),
    (25, 50, "25-49"),
    (50, 100, "50-99"),
    (100, 250, "100-249"),
    (250, 500, "250-499"),
    (500, 1000, "500-999"),
    (1000, 10**9, "1000+"),
]
BOOTSTRAPS = 300


def is_stranger(player_id):
    digest = hashlib.sha1(player_id.encode()).digest()
    return digest[0] / 256 < STRANGER_SHARE


def load_group(group, filters=None):
    folder = PROCESSED / group
    dec = pd.read_parquet(folder / "decisions.parquet", filters=filters)
    players = pd.read_parquet(folder / "players.parquet").set_index("player_code")
    codes = dec["player_code"].to_numpy()
    # categoricals keep millions of repeated 22-character ids cheap
    dec["player_id"] = pd.Categorical.from_codes(players.index.get_indexer(codes), players["player"].astype(str))
    dec["player_total_hands"] = players["hands"].reindex(codes).to_numpy()
    dec["player_key"] = pd.Categorical.from_codes(dec["player_id"].cat.codes, dec["group"].iloc[0] + "/" + players["player"].astype(str))
    stranger = np.array([is_stranger(p) for p in players["player"].astype(str)])
    dec["stranger"] = stranger[dec["player_id"].cat.codes.to_numpy()]
    cutoff_s = int(np.quantile(dec["start_s"].to_numpy(), 1 - LATER_SHARE))
    dec["after_cutoff"] = dec["start_s"] >= cutoff_s
    dec.attrs["cutoff"] = str(np.datetime64(cutoff_s, "s"))
    return dec


def load(groups, filters=None):
    frames = [load_group(g, filters) for g in groups]
    cutoffs = {f["group"].iloc[0]: f.attrs["cutoff"] for f in frames}
    if len(frames) == 1:
        return frames[0], cutoffs
    return pd.concat(frames, ignore_index=True), cutoffs


def split(df, max_train, seed):
    train = df[~df["stranger"] & ~df["after_cutoff"]]
    if len(train) > max_train:
        train = train.sample(max_train, random_state=seed)
    tests = {
        "known_later": df[~df["stranger"] & df["after_cutoff"]],
        "strangers": df[df["stranger"]],
    }
    for name, test in tests.items():
        if len(test) > MAX_TEST_ROWS:
            tests[name] = test.sample(MAX_TEST_ROWS, random_state=seed)
    return train, tests


def fit_gbm(x, y, seed):
    categorical = [x.columns.get_loc(c) for c in features.CATEGORICAL]
    model = HistGradientBoostingClassifier(
        learning_rate=0.1,
        max_iter=400,
        max_leaf_nodes=63,
        min_samples_leaf=200,
        l2_regularization=1.0,
        categorical_features=categorical,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        random_state=seed,
    )
    return model.fit(x.to_numpy(), y)


def fit_logreg(x, y):
    numeric = [c for c in x.columns if c not in features.CATEGORICAL]
    prep = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), features.CATEGORICAL),
            ("num", StandardScaler(), numeric),
        ]
    )
    model = make_pipeline(prep, LogisticRegression(max_iter=300, C=1.0))
    return model.fit(x, y)


def predict(model, x, mask, kind):
    if kind == "gbm":
        proba = model.predict_proba(x.to_numpy())
    else:
        proba = model.predict_proba(x)
    return features.apply_mask(proba, mask)


def row_losses(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0))


def calibration(p, y, bins=15):
    """Top-label reliability: (confidence, accuracy, count) per bin, plus ECE."""
    conf = p.max(axis=1)
    hit = (p.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
    table = []
    ece = 0.0
    for b in range(bins):
        m = which == b
        if m.sum() == 0:
            continue
        table.append([float(conf[m].mean()), float(hit[m].mean()), int(m.sum())])
        ece += m.mean() * abs(conf[m].mean() - hit[m].mean())
    return {"ece": float(ece), "bins": table}


def summarize(p, y):
    return {
        "log_loss": float(row_losses(p, y).mean()),
        "accuracy": float((p.argmax(axis=1) == y).mean()),
        "calibration": calibration(p, y),
    }


def cluster_bootstrap(diff, players, rng):
    """Mean of diff with a 95% CI that resamples whole players, not rows."""
    codes, inverse = np.unique(players, return_inverse=True)
    sums = np.bincount(inverse, weights=diff)
    counts = np.bincount(inverse).astype(float)
    estimate = sums.sum() / counts.sum()
    draws = rng.integers(0, len(codes), size=(BOOTSTRAPS, len(codes)))
    boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return float(estimate), float(low), float(high)


def learning_curve(test, loss_pop, loss_aware, seed):
    rng = np.random.default_rng(seed)
    seen = test["h_hands"].to_numpy()
    players = test["player_key"].to_numpy()
    rows = []
    for lo, hi, name in BUCKETS:
        m = (seen >= lo) & (seen < hi)
        if m.sum() < 200:
            continue
        diff = loss_pop[m] - loss_aware[m]
        est, low, high = cluster_bootstrap(diff, players[m], rng)
        base = float(loss_pop[m].mean())
        rows.append(
            {
                "bucket": name,
                "rows": int(m.sum()),
                "players": int(len(np.unique(players[m]))),
                "log_loss_population": base,
                "log_loss_player": float(loss_aware[m].mean()),
                "gain_nats": est,
                "gain_low": low,
                "gain_high": high,
                "gain_pct": 100 * est / base,
                "gain_pct_low": 100 * low / base,
                "gain_pct_high": 100 * high / base,
            }
        )
    return rows


def by_street(test, loss_pop, loss_aware):
    out = []
    for street, name in enumerate(["preflop", "flop", "turn", "river"]):
        m = test["street"].to_numpy() == street
        base = float(loss_pop[m].mean())
        out.append({"street": name, "rows": int(m.sum()), "log_loss_population": base, "log_loss_player": float(loss_aware[m].mean()), "gain_pct": 100 * (base - float(loss_aware[m].mean())) / base})
    return out


def run(groups, name, max_train=1_500_000, seed=0, with_logreg=True):
    began = time.time()
    df, cutoffs = load(groups)
    total_rows = len(df)
    train, tests = split(df, max_train, seed)
    del df
    priors = features.fit_priors(train)
    y_train = train["label"].to_numpy()
    print(f"[{name}] {total_rows} decisions, train {len(train)}, " + ", ".join(f"{k} {len(v)}" for k, v in tests.items()), flush=True)

    kinds = ["gbm"]
    if with_logreg:
        kinds.append("logreg")
    models = {}
    for kind in kinds:
        for with_player in (False, True):
            x = features.design(train, priors, with_player)
            t = time.time()
            if kind == "gbm":
                model = fit_gbm(x, y_train, seed)
            else:
                model = fit_logreg(x, y_train)
            label = f"{kind}_population"
            if with_player:
                label = f"{kind}_player"
            models[label] = model
            print(f"[{name}] fit {label} in {time.time() - t:.0f}s", flush=True)

    results = {
        "name": name,
        "groups": groups,
        "cutoffs": cutoffs,
        "decisions": int(total_rows),
        "stranger_share": STRANGER_SHARE,
        "max_train": max_train,
        "train_rows": int(len(train)),
        "train_players": int(train["player_key"].nunique()),
        "label_share": {ACTIONS[i]: float(v) for i, v in enumerate(np.bincount(y_train, minlength=len(ACTIONS)) / len(y_train))},
        "tests": {},
    }
    for test_name, test in tests.items():
        y = test["label"].to_numpy()
        mask = features.legal_mask(test)
        entry = {"rows": int(len(test)), "players": int(test["player_key"].nunique()), "models": {}, "curves": {}}
        losses = {}
        for label, model in models.items():
            kind = label.split("_")[0]
            x = features.design(test, priors, label.endswith("player"))
            p = predict(model, x, mask, kind)
            entry["models"][label] = summarize(p, y)
            losses[label] = row_losses(p, y)
        for kind in kinds:
            pop = losses[f"{kind}_population"]
            aware = losses[f"{kind}_player"]
            entry["curves"][kind] = learning_curve(test, pop, aware, seed)
            entry["curves"][f"{kind}_by_street"] = by_street(test, pop, aware)
            regulars = test["player_total_hands"].to_numpy() >= 1000
            if regulars.sum() > 1000:
                entry["curves"][f"{kind}_regulars"] = learning_curve(test[regulars], pop[regulars], aware[regulars], seed)
        results["tests"][test_name] = entry
        print(f"[{name}] {test_name}: " + ", ".join(f"{k} {v['log_loss']:.4f}" for k, v in entry["models"].items()), flush=True)

    results["seconds"] = round(time.time() - began)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"exp1_{name}.json").write_text(json.dumps(results, indent=1))
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": models, "priors": priors, "groups": groups}, MODELS / f"exp1_{name}.joblib")
    print(f"[{name}] done in {results['seconds']}s", flush=True)
    return results
