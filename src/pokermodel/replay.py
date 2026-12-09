"""Replay PokerNow games: what the models predicted vs what each player did.

Every decision in the logs gets the population model's prediction and the
player-aware model's prediction (using that player's history from earlier
hands in the logs, built the same leak-free way as for HandHQ). The output
is a per-player scoreboard and a hand-by-hand replay.

Everything is written under data/pokernow/replay/, which is gitignored: the
logs hold friends' names and play, so none of this leaves the machine.
"""

import glob
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from pokermodel import exp1, features, pokernow
from pokermodel.build import table_from_hands
from pokermodel.walk import ACTIONS

OUT = Path("data/pokernow/replay")
STREETS = ["preflop", "flop", "turn", "river"]
MODELS = {"population": "gbm_population", "player": "gbm_player"}


def predict_all(hands, bundle):
    """One row per decision with both models' probabilities and log losses."""
    dec, _ = table_from_hands(hands)
    mask = features.legal_mask(dec)
    y = dec["label"].to_numpy()
    out = dec[["uid", "player", "decision_idx", "street", "label", "pot", "to_call", "h_hands"]].copy()
    out["start"] = pd.to_datetime(dec["start_s"], unit="s")
    for short, name in MODELS.items():
        x = features.design(dec, bundle["priors"], short == "player")
        p = exp1.predict(bundle["models"][name], x, mask, "gbm")
        for j, action in enumerate(ACTIONS):
            out[f"{short}_{action}"] = p[:, j]
        out[f"{short}_loss"] = exp1.row_losses(p, y)
        out[f"{short}_top"] = p.argmax(axis=1)
    return out


def scoreboard(pred):
    rows = []
    for player, d in pred.groupby("player"):
        mix = np.bincount(d["label"], minlength=len(ACTIONS)) / len(d)
        rows.append(
            {
                "player": player,
                "decisions": len(d),
                "hands_seen_at_end": int(d["h_hands"].max()),
                "log_loss_population": d["population_loss"].mean(),
                "log_loss_player": d["player_loss"].mean(),
                "accuracy_population": (d["population_top"] == d["label"]).mean(),
                "accuracy_player": (d["player_top"] == d["label"]).mean(),
                "fold": mix[0],
                "check": mix[1],
                "call": mix[2],
                "bet_raise": mix[3:].sum(),
            }
        )
    board = pd.DataFrame(rows).sort_values("decisions", ascending=False)
    base = board["log_loss_population"]
    board["gain_pct"] = 100 * (base - board["log_loss_player"]) / base
    return board


def markdown_table(df):
    def cell(value):
        if isinstance(value, float):
            return f"{value:.3f}"
        return str(value)

    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(cell(v) for v in row) + " |")
    return "\n".join(lines)


def top_three(row, short):
    probs = [(row[f"{short}_{a}"], a) for a in ACTIONS]
    probs.sort(reverse=True)
    return ", ".join(f"{a} {p:.0%}" for p, a in probs[:3])


def hand_text(pred, uid):
    d = pred[pred["uid"] == uid].sort_values("decision_idx")
    lines = [f"### {uid} ({d['start'].iloc[0]:%Y-%m-%d %H:%M})", ""]
    lines.append("| street | player | pot (bb) | to call | player model says | actual | |")
    lines.append("|---|---|---|---|---|---|---|")
    for _, r in d.iterrows():
        actual = ACTIONS[int(r["label"])]
        mark = ""
        if int(r["player_top"]) == int(r["label"]):
            mark = "hit"
        lines.append(
            f"| {STREETS[int(r['street'])]} | {r['player']} | {r['pot']:.1f} | {r['to_call']:.1f} | "
            f"{top_three(r, 'player')} | {actual} | {mark} |"
        )
    return "\n".join(lines)


def write_report(pred, board, recent):
    OUT.mkdir(parents=True, exist_ok=True)
    pred.to_csv(OUT / "predictions.csv", index=False)
    board.to_csv(OUT / "scoreboard.csv", index=False)
    lines = ["# PokerNow replay", ""]
    lines.append(f"{pred['uid'].nunique()} hands, {len(pred)} decisions. Player-aware vs population model, both trained on PokerStars 25NL.")
    lines.append("")
    lines.append(markdown_table(board))
    lines.append("")
    lines.append(f"## Last {recent} hands")
    lines.append("")
    order = pred.sort_values("start")["uid"].drop_duplicates().tolist()
    for uid in order[-recent:]:
        lines.append(hand_text(pred, uid))
        lines.append("")
    (OUT / "report.md").write_text("\n".join(lines))


def run(model_name="ps25", recent=30, logs=pokernow.LOGS):
    hands = pokernow.load_logs(sorted(glob.glob(logs)))
    bundle = joblib.load(exp1.MODELS / f"exp1_{model_name}.joblib")
    pred = predict_all(hands, bundle)
    board = scoreboard(pred)
    write_report(pred, board, recent)
    return pred, board
