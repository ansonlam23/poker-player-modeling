"""README figures.

Static PNGs, so lines are labeled directly at their ends and the README keeps
the numbers in tables as well. Colors are the first slots of a validated
categorical palette (checked for color-blind separation); text stays in
neutral inks.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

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


HERO_LABELS = {
    "gto": "GTO (blueprint)",
    "reads_population": "GTO + population read",
    "reads_player": "GTO + read of this player",
    "range_population": "GTO + population range read",
    "range_player": "GTO + range read of this player",
    "range_player_safe": "same, within the blueprint's support",
}
RANGE_HEROES = ["range_population", "range_player", "range_player_safe"]


def interval_rows(ax, rows, color, offset, label):
    """One dot with a 95% CI line per row; rows are (y, entry)."""
    for k, (y, e) in enumerate(rows):
        ax.plot([e["low"], e["high"]], [y + offset, y + offset], color=color, linewidth=2)
        point_label = None
        if k == 0:
            point_label = label
        ax.plot([e["bb_per_100"]], [y + offset], marker="o", markersize=6, color=color, markeredgecolor="white", markeredgewidth=1.2, label=point_label)


def exp3_versus_gto(result, path):
    """Left: the blueprint's own win rate per opponent. Right: each reads hero minus the blueprint, same deals."""
    names = list(result["opponents"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.42 * len(names) + 1.8), dpi=150, sharey=True)
    panels = [
        (axes[0], [("gto", "winrates")], "GTO win rate (bb/100)"),
        (axes[1], [("reads_population", "versus_gto"), ("reads_player", "versus_gto")], "Reads minus GTO, same deals (bb/100)"),
    ]
    for ax, series, title in panels:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=9)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        offsets = [0.0]
        if len(series) == 2:
            offsets = [-0.16, 0.16]
        for k, (hero, key) in enumerate(series):
            rows = [(i, result["opponents"][n][key][hero]) for i, n in enumerate(names)]
            interval_rows(ax, rows, SERIES[k + len(series) - 1], offsets[k], HERO_LABELS[hero])
        ax.axvline(0, color=MUTED, linewidth=1)
        ax.set_title(title, loc="left", color=TEXT, fontsize=11)
        if len(series) == 2:
            ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=2)
    axes[0].set_yticks(range(len(names)))
    axes[0].set_yticklabels(names)
    axes[0].set_ylim(-0.6, len(names) - 0.4)
    axes[0].invert_yaxis()
    fig.tight_layout(w_pad=2)
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def exp3_curve(result, path):
    """Reads minus GTO by how far into the match we are, cartoons and clones side by side."""
    families = [f for f in ("cartoons", "clones") if f in result["curves"]]
    fig, axes = plt.subplots(1, len(families), figsize=(6 * len(families), 4.2), dpi=150, squeeze=False)
    for ax, family in zip(axes[0], families):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=9)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for k, hero in enumerate(("reads_population", "reads_player")):
            rows = result["curves"][family][hero]
            xs = [(r["hands_from"] + r["hands_to"]) / 2 for r in rows]
            ax.fill_between(xs, [r["low"] for r in rows], [r["high"] for r in rows], color=SERIES[k + 1], alpha=0.12, linewidth=0)
            ax.plot(xs, [r["bb_per_100"] for r in rows], color=SERIES[k + 1], linewidth=2, marker="o", markersize=5, markeredgecolor="white", markeredgewidth=1, label=HERO_LABELS[hero])
        ax.axhline(0, color=MUTED, linewidth=1)
        ax.set_title(f"vs {family}", loc="left", color=TEXT, fontsize=11)
        ax.set_xlabel("hands into the match", color=TEXT, fontsize=10)
        ax.set_ylabel("reads minus GTO (bb/100)", color=TEXT, fontsize=10)
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    fig.tight_layout(w_pad=3)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def exp3_exploitability(result, path):
    """What local best response wins against each saved blueprint checkpoint."""
    entries = result["exploitability"]
    batches = sorted(entries, key=int)
    fig, ax = new_axes(6.4, 3.8)
    xs = [int(b) for b in batches]
    ax.fill_between(xs, [entries[b]["low"] for b in batches], [entries[b]["high"] for b in batches], color=SERIES[0], alpha=0.12, linewidth=0)
    ax.plot(xs, [entries[b]["bb_per_100"] for b in batches], color=SERIES[0], linewidth=2, marker="o", markersize=5, markeredgecolor="white", markeredgewidth=1)
    for b in batches:
        ax.annotate(f"{entries[b]['bb_per_100']:+.0f}", (int(b), entries[b]["bb_per_100"]), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8, color=TEXT)
    ax.axhline(0, color=MUTED, linewidth=1)
    finish(fig, ax, "Local best response vs the blueprint", "training batches (49M iterations each)", "LBR win rate (bb/100, 95% CI)", path)


def range_calibration(wheres, path):
    """Where each shown hand fell in the range the model gave that player: flat means calibrated."""
    labels = {"model": "range model (EM)", "shown_only": "fit on shown hands only"}
    fig, ax = new_axes(6.4, 3.8)
    edges = np.linspace(0, 1, 11)
    centers = (edges[:-1] + edges[1:]) / 2
    width = 0.04
    for k, (name, values) in enumerate(wheres.items()):
        counts, _ = np.histogram(values, bins=edges)
        share = counts / max(counts.sum(), 1)
        ax.bar(centers + (k - 0.5) * width, share, width=width, color=SERIES[k + 1], label=labels.get(name, name))
    ax.axhline(0.1, color=MUTED, linewidth=1, linestyle="--")
    ax.set_xlabel("where the shown hand fell in the predicted range (0 = weakest)", color=TEXT, fontsize=10)
    ax.set_ylabel("share of showdowns", color=TEXT, fontsize=10)
    ax.set_title("Range calibration on players the model never saw", loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def exp4_versus_gto(result, path):
    """Each range hero minus the blueprint on the same deals, one row per opponent."""
    names = list(result["opponents"])
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(names) + 1.8), dpi=150)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for k, hero in enumerate(RANGE_HEROES):
        rows = [(i, result["opponents"][n]["versus_gto"][hero]) for i, n in enumerate(names)]
        interval_rows(ax, rows, SERIES[k + 1], (k - 1) * 0.22, HERO_LABELS[hero])
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.invert_yaxis()
    ax.set_title("Range read minus GTO, same deals (bb/100, 95% CI)", loc="left", color=TEXT, fontsize=11)
    ax.legend(frameon=False, fontsize=8, labelcolor=TEXT, loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=3)
    fig.tight_layout()
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def exp4_curve(result, path):
    """Range heroes minus GTO by how far into the match we are, one panel per opponent family."""
    families = [f for f in ("cartoons", "clones", "range_clones") if f in result["curves"]]
    fig, axes = plt.subplots(1, len(families), figsize=(5 * len(families), 4.0), dpi=150, squeeze=False, sharey=True)
    for ax, family in zip(axes[0], families):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=9)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for k, hero in enumerate(RANGE_HEROES):
            rows = result["curves"][family][hero]
            xs = [(r["hands_from"] + r["hands_to"]) / 2 for r in rows]
            ax.fill_between(xs, [r["low"] for r in rows], [r["high"] for r in rows], color=SERIES[k + 1], alpha=0.10, linewidth=0)
            ax.plot(xs, [r["bb_per_100"] for r in rows], color=SERIES[k + 1], linewidth=2, marker="o", markersize=4, markeredgecolor="white", markeredgewidth=1, label=HERO_LABELS[hero])
        ax.axhline(0, color=MUTED, linewidth=1)
        ax.set_title(f"vs {family.replace('_', ' ')}", loc="left", color=TEXT, fontsize=11)
        ax.set_xlabel("hands into the match", color=TEXT, fontsize=10)
    axes[0][0].set_ylabel("range read minus GTO (bb/100)", color=TEXT, fontsize=10)
    axes[0][0].legend(frameon=False, fontsize=8, labelcolor=TEXT)
    fig.tight_layout(w_pad=2)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def range_shapes(by_strength, path):
    """The range model's action chances by hand strength on the river, checked to and facing a bet."""
    titles = {"river_free": "River, checked to", "river_facing": "River, facing a bet"}
    actions = ["fold", "check / call", "small bet or raise", "medium bet or raise", "large bet or raise"]
    fig, axes = plt.subplots(1, len(by_strength), figsize=(5.2 * len(by_strength), 3.8), dpi=150, squeeze=False, sharey=True)
    for ax, (context, rows) in zip(axes[0], by_strength.items()):
        rows = np.array(rows)
        xs = (np.arange(10) + 0.5) / 10
        bottom = np.zeros(10)
        for a in range(rows.shape[1]):
            if rows[:, a].max() < 0.005:
                continue
            ax.bar(xs, rows[:, a], width=0.098, bottom=bottom, color=SERIES[a], label=actions[a], edgecolor="white", linewidth=1)
            bottom += rows[:, a]
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=MUTED, labelcolor=TEXT, labelsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(titles.get(context, context), loc="left", color=TEXT, fontsize=11)
        ax.set_xlabel("made-hand rank on the river (0 = weakest)", color=TEXT, fontsize=10)
    axes[0][0].set_ylabel("share of hands", color=TEXT, fontsize=10)
    found = {}
    for ax in axes[0]:
        for handle, label in zip(*ax.get_legend_handles_labels()):
            found[label] = handle
    labels = [a for a in actions if a in found]
    fig.legend([found[a] for a in labels], labels, frameon=False, fontsize=8, labelcolor=TEXT, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)

