"""Figures and markdown tables from the saved Experiment 1 results.

The notebook and the README both call these, so the numbers in the write-up
always come from results/exp1_<name>.json.
"""

import json
from pathlib import Path

from pokermodel import plots

RESULTS = Path("results")
FIGURES = RESULTS / "figures"
MODEL_NAMES = {
    "gbm_population": "GBM, population",
    "gbm_player": "GBM, player-aware",
    "logreg_population": "logistic, population",
    "logreg_player": "logistic, player-aware",
}
TEST_NAMES = {"strangers": "strangers (never trained on)", "known_later": "known players, later hands"}


def load(name):
    return json.loads((RESULTS / f"exp1_{name}.json").read_text())


def figures(name, title_suffix=""):
    r = load(name)
    FIGURES.mkdir(parents=True, exist_ok=True)
    strangers = r["tests"]["strangers"]["curves"]
    known = r["tests"]["known_later"]["curves"]
    series = [
        ("strangers", strangers["gbm"]),
        ("known players, later hands", known["gbm"]),
    ]
    if "gbm_regulars" in strangers:
        series.append(("strangers with 1,000+ hands", strangers["gbm_regulars"]))
    plots.learning_curve(
        series,
        FIGURES / f"exp1_{name}_learning_curve.png",
        f"How much player history helps, by hands already seen{title_suffix}",
        note="Gradient boosting. Bands are 95% CIs from resampling players. Log loss on the next action (6 classes).",
    )
    plots.learning_curve(
        [("logistic regression", r["tests"]["strangers"]["curves"]["logreg"]), ("gradient boosting", strangers["gbm"])],
        FIGURES / f"exp1_{name}_models.png",
        f"Same curve for both model types, on strangers{title_suffix}",
        legend="center right",
    )
    plots.reliability(
        [(MODEL_NAMES[m], r["tests"]["strangers"]["models"][m]["calibration"]["bins"]) for m in ("gbm_population", "gbm_player")],
        FIGURES / f"exp1_{name}_calibration.png",
        f"Calibration on strangers{title_suffix}",
    )
    return r


def models_table(r):
    lines = [
        "| test set | model | log loss | accuracy | ECE |",
        "|---|---|---|---|---|",
    ]
    for test, label in TEST_NAMES.items():
        entry = r["tests"][test]
        for model, mlabel in MODEL_NAMES.items():
            if model not in entry["models"]:
                continue
            m = entry["models"][model]
            lines.append(f"| {label} | {mlabel} | {m['log_loss']:.4f} | {m['accuracy']:.3f} | {m['calibration']['ece']:.4f} |")
    return "\n".join(lines)


def curve_table(r, kind="gbm"):
    lines = [
        "| hands already seen | strangers: decisions | strangers: players | strangers: gain | known, later: gain |",
        "|---|---|---|---|---|",
    ]
    known = {b["bucket"]: b for b in r["tests"]["known_later"]["curves"][kind]}
    for b in r["tests"]["strangers"]["curves"][kind]:
        k = known.get(b["bucket"])
        known_text = "n/a"
        if k is not None:
            known_text = f"{k['gain_pct']:.1f}% [{k['gain_pct_low']:.1f}, {k['gain_pct_high']:.1f}]"
        lines.append(
            f"| {b['bucket']} | {b['rows']:,} | {b['players']:,} | "
            f"{b['gain_pct']:.1f}% [{b['gain_pct_low']:.1f}, {b['gain_pct_high']:.1f}] | {known_text} |"
        )
    return "\n".join(lines)


def street_table(r, kind="gbm"):
    lines = ["| street | strangers: gain | known, later: gain |", "|---|---|---|"]
    known = {s["street"]: s for s in r["tests"]["known_later"]["curves"][f"{kind}_by_street"]}
    for s in r["tests"]["strangers"]["curves"][f"{kind}_by_street"]:
        lines.append(f"| {s['street']} | {s['gain_pct']:.1f}% | {known[s['street']]['gain_pct']:.1f}% |")
    return "\n".join(lines)
