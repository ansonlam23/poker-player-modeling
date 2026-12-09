"""README figures.

Static PNGs, so lines are labeled directly at their ends and the README keeps
the numbers in tables as well. Colors are the first slots of a validated
categorical palette (checked for color-blind separation); text stays in
neutral inks.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def new_axes(width=8.0, height=4.6):
    fig, ax = plt.subplots(figsize=(width, height), dpi=150)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    return fig, ax


def finish(fig, ax, title, xlabel, ylabel, path, note=None):
    ax.set_title(title, loc="left", color=TEXT, fontsize=12, pad=12)
    ax.set_xlabel(xlabel, color=TEXT, fontsize=10)
    ax.set_ylabel(ylabel, color=TEXT, fontsize=10)
    if note:
        fig.text(0.01, 0.01, note, color=MUTED, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def learning_curve(series, path, title, note=None, legend="lower right"):
    """series: list of (label, buckets) where buckets are exp1 curve rows."""
    fig, ax = new_axes()
    names = [b["bucket"] for b in series[0][1]]
    for k, (label, buckets) in enumerate(series):
        color = SERIES[k]
        xs = [names.index(b["bucket"]) for b in buckets]
        ys = [b["gain_pct"] for b in buckets]
        lows = [b["gain_pct_low"] for b in buckets]
        highs = [b["gain_pct_high"] for b in buckets]
        ax.fill_between(xs, lows, highs, color=color, alpha=0.12, linewidth=0)
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=5, markeredgecolor="white", markeredgewidth=1, label=label)
    # lines often end on the same point, so a legend reads better than end labels
    ax.legend(loc=legend, frameon=False, fontsize=9, labelcolor=TEXT)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_xlim(-0.3, len(names) - 0.7)
    finish(
        fig,
        ax,
        title,
        "hands of this player already seen (history available at decision time)",
        "log loss reduction vs population model (%)",
        path,
        note,
    )


def reliability(series, path, title):
    """series: list of (label, calibration bins [confidence, accuracy, count])."""
    fig, ax = new_axes(5.6, 5.0)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--")
    for k, (label, bins) in enumerate(series):
        xs = [b[0] for b in bins if b[2] >= 100]
        ys = [b[1] for b in bins if b[2] >= 100]
        ax.plot(xs, ys, color=SERIES[k], linewidth=2, marker="o", markersize=5, label=label)
    ax.set_xlim(0.2, 1.0)
    ax.set_ylim(0.2, 1.0)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    finish(fig, ax, title, "predicted probability of the top action", "how often the top action happened", path)


def survival(series, path, title):
    """series: list of (label, sorted hands-per-player array). Log-log 'players with >= N hands'."""
    fig, ax = new_axes()
    for k, (label, hands) in enumerate(series):
        xs = sorted(set(int(v) for v in hands))
        n = len(hands)
        counts = []
        idx = 0
        sorted_hands = sorted(hands)
        for x in xs:
            while idx < n and sorted_hands[idx] < x:
                idx += 1
            counts.append(n - idx)
        ax.plot(xs, counts, color=SERIES[k % len(SERIES)], linewidth=2, label=label)
    ax.axvline(1000, color=MUTED, linewidth=1, linestyle="--")
    ax.annotate("1,000 hands", (1000, 1.5), xytext=(4, 0), textcoords="offset points", fontsize=8, color=MUTED)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    finish(fig, ax, title, "hands played under one anonymized ID (N)", "IDs with at least N hands", path)


LABELS = {
    "baseline": "baseline (no model)",
    "exploit_population": "exploit, population model",
    "exploit_player": "exploit, player model",
    "exploit_population - baseline": "population exploit vs baseline",
    "exploit_player - baseline": "player exploit vs baseline",
    "exploit_player - exploit_population": "player vs population exploit",
}


def winrates(result, path):
    """Hero bb/100 per variant, and paired differences, each with a 95% CI."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8), dpi=150)
    panels = [
        (axes[0], result["winrates"], "Hero win rate vs clone tables"),
        (axes[1], result["differences"], "Paired differences (same cards)"),
    ]
    for ax, entries, title in panels:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=9)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        names = list(entries)
        for k, name in enumerate(names):
            e = entries[name]
            ax.plot([e["low"], e["high"]], [k, k], color=SERIES[0], linewidth=2)
            ax.plot([e["bb_per_100"]], [k], marker="o", markersize=7, color=SERIES[0], markeredgecolor="white", markeredgewidth=1.5)
            note = "not significant"
            if e["significant"]:
                note = "95% CI excludes 0"
            ax.annotate(f"{e['bb_per_100']:+.1f}  ({note})", (e["high"], k), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=TEXT)
        ax.axvline(0, color=MUTED, linewidth=1)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels([LABELS.get(n, n) for n in names])
        ax.set_ylim(-0.6, len(names) - 0.4)
        ax.invert_yaxis()
        ax.set_xlabel("bb/100 (95% CI)", color=TEXT, fontsize=9)
        ax.set_title(title, loc="left", color=TEXT, fontsize=11)
        low = min(e["low"] for e in entries.values())
        high = max(e["high"] for e in entries.values())
        span = max(high - low, 1.0)
        ax.set_xlim(min(low, 0) - 0.1 * span, max(high, 0) + 0.9 * span)
    fig.tight_layout(w_pad=3)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
