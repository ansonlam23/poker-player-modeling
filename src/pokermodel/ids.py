"""Are HandHQ's anonymized player IDs stable enough to model individuals?

If IDs were re-randomized per table or per session, nobody would show up at
dozens of tables over many days and hands per ID would stay small. This
counts hands, tables and days per ID for every built group, checks whether
IDs repeat across stakes on the same site, and plots how many IDs have at
least N hands.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from pokermodel import plots
from pokermodel.build import PROCESSED

RESULTS = Path("results")
THRESHOLDS = [25, 100, 250, 500, 1000, 2500, 5000]
# IPN records no table names, so every hand is its own "table" there
NO_TABLE_NAMES = {"IPN"}


def load_players():
    frames = [pd.read_parquet(p) for p in sorted(PROCESSED.glob("*/players.parquet"))]
    players = pd.concat(frames, ignore_index=True)
    players["site"] = players["group"].str.split("-").str[0]
    players["span_days"] = (players["last_s"] - players["first_s"]) / 86400
    return players


def describe(hands_per_id, frame):
    h = hands_per_id
    regulars = frame[frame["hands"] >= 1000]
    row = {
        "ids": int(len(h)),
        "player_hands": int(h.sum()),
        "median_hands": float(np.median(h)),
        "p90_hands": float(np.percentile(h, 90)),
        "max_hands": int(h.max()),
        "share_of_hands_from_1000plus": float(h[h >= 1000].sum() / h.sum()),
    }
    for t in THRESHOLDS:
        row[f"ids_with_{t}plus"] = int((h >= t).sum())
    if len(regulars):
        if not set(frame["site"]) & NO_TABLE_NAMES:
            row["regulars_median_tables"] = float(regulars["tables"].median())
        row["regulars_median_days"] = float(regulars["days"].median())
        row["regulars_median_span_days"] = float(regulars["span_days"].median())
    return row


def analyze():
    players = load_players()
    by_group = {}
    for group, g in players.groupby("group"):
        by_group[group] = describe(g["hands"].to_numpy(), g)

    by_site = {}
    site_hands = {}
    for site, g in players.groupby("site"):
        per_id = g.groupby("player")["hands"].sum()
        stakes = g.groupby("player")["group"].nunique()
        row = describe(per_id.to_numpy(), g)
        row["stakes"] = int(g["group"].nunique())
        row["ids_at_2plus_stakes"] = int((stakes > 1).sum())
        row["share_ids_at_2plus_stakes"] = float((stakes > 1).mean())
        by_site[site] = row
        site_hands[site] = per_id.to_numpy()

    site_counts = players.groupby("player")["site"].nunique()
    result = {
        "groups": by_group,
        "sites": by_site,
        "ids_on_2plus_sites": int((site_counts > 1).sum()),
        "total_ids": int(len(site_counts)),
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "figures").mkdir(exist_ok=True)
    (RESULTS / "ids_summary.json").write_text(json.dumps(result, indent=1))
    order = sorted(site_hands, key=lambda s: -len(site_hands[s]))
    plots.survival(
        [(s, site_hands[s]) for s in order],
        RESULTS / "figures" / "hands_per_player.png",
        "HandHQ: how many anonymized IDs have at least N hands (per site, all stakes)",
    )
    return result


def markdown_table(result):
    lines = [
        "| site | stakes | IDs | player-hands | median hands/ID | IDs with 100+ | IDs with 1,000+ | share of hands from 1,000+ IDs | IDs seen at 2+ stakes |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for site, r in sorted(result["sites"].items(), key=lambda kv: -kv[1]["player_hands"]):
        lines.append(
            f"| {site} | {r['stakes']} | {r['ids']:,} | {r['player_hands']:,} | {r['median_hands']:.0f} | "
            f"{r['ids_with_100plus']:,} | {r['ids_with_1000plus']:,} | {100 * r['share_of_hands_from_1000plus']:.0f}% | "
            f"{r['ids_at_2plus_stakes']:,} ({100 * r['share_ids_at_2plus_stakes']:.0f}%) |"
        )
    return "\n".join(lines)
