"""Model inputs.

State features describe the spot (what anyone at the table could see).
Player features turn a player's history counts (from history.py, so only
hands that were already over) into rates, shrunk toward the population rate
so that 3 hands of history don't look like a wild maniac.
"""

import numpy as np
import pandas as pd

from pokermodel.walk import ACTIONS, CALL, CHECK, CONTEXT_ACTIONS, CONTEXTS, context_action

STATE_FEATURES = [
    "street", "context", "n_players", "n_active", "n_behind", "pos_from_btn",
    "is_sb", "is_bb", "in_position", "pot", "to_call", "stack", "eff_stack",
    "spr", "pot_odds", "raises_street", "pre_raises", "limpers", "callers_street",
    "checks_street", "last_aggr_frac", "is_pf_aggressor", "is_prev_aggressor",
    "my_calls", "my_raises", "board_high", "board_paired", "board_suit_max",
    "board_connected", "board_broadway", "table_hands",
]
CATEGORICAL = ["street", "context"]

# (feature, numerator, denominator); the denominator can be a sum of columns
RATES = [
    ("vpip", "h_vpip", ["h_hands"]),
    ("pfr", "h_pfr", ["h_hands"]),
    ("open", "h_open", ["h_open_opp"]),
    ("limp", "h_limp", ["h_open_opp"]),
    ("three_bet", "h_three_bet", ["h_three_bet_opp"]),
    ("fold_to_three_bet", "h_fold_to_three_bet", ["h_fold_to_three_bet_opp"]),
    ("steal", "h_steal", ["h_steal_opp"]),
    ("saw_flop", "h_saw_flop", ["h_hands"]),
    ("cbet", "h_cbet", ["h_cbet_opp"]),
    ("fold_to_cbet", "h_fold_to_cbet", ["h_fold_to_cbet_opp"]),
    ("wtsd", "h_wtsd", ["h_saw_flop"]),
    ("wsd", "h_wsd", ["h_wtsd"]),
    ("post_aggr", "h_post_aggr", ["h_post_aggr", "h_post_call", "h_post_check", "h_post_fold"]),
    ("post_call", "h_post_call", ["h_post_aggr", "h_post_call", "h_post_check", "h_post_fold"]),
    ("post_fold", "h_post_fold", ["h_post_aggr", "h_post_call", "h_post_check", "h_post_fold"]),
    ("river_bluff", "h_river_bluff_sd", ["h_river_aggr_sd"]),
    ("sd_strength", "h_sd_strength", ["h_sd_shown"]),
]
CONTEXT_COLUMNS = [f"hc_{a}" for a in CONTEXT_ACTIONS]
PRIOR_WEIGHT = 10.0

PLAYER_FEATURES = (
    ["log_hands", "log_context_n"]
    + [f"r_{name}" for name, _, _ in RATES]
    + [f"ctx_{a}" for a in CONTEXT_ACTIONS]
    + [f"ctx_dev_{a}" for a in CONTEXT_ACTIONS]
)


def denominator(df, columns):
    total = np.zeros(len(df), dtype=np.float64)
    for col in columns:
        total += df[col].to_numpy(dtype=np.float64)
    return total


def fit_priors(train):
    """Population numbers the player features shrink toward, from training rows only."""
    rates = {}
    for name, num, den in RATES:
        d = denominator(train, den)
        n = train[num].to_numpy(dtype=np.float64)
        rates[name] = float(n.sum() / max(d.sum(), 1.0))
    # how the population acts in each context, using the 5 history buckets
    buckets = np.array([context_action(label) for label in range(len(ACTIONS))])
    context_rates = np.zeros((len(CONTEXTS), len(CONTEXT_ACTIONS)))
    labels = buckets[train["label"].to_numpy()]
    contexts = train["context"].to_numpy()
    for c in range(len(CONTEXTS)):
        counts = np.bincount(labels[contexts == c], minlength=len(CONTEXT_ACTIONS)).astype(float)
        context_rates[c] = (counts + 1.0) / (counts.sum() + len(CONTEXT_ACTIONS))
    return {"rates": rates, "context_rates": context_rates.tolist()}


def player_features(df, priors):
    out = {"log_hands": np.log1p(df["h_hands"].to_numpy(dtype=np.float64))}
    for name, num, den in RATES:
        d = denominator(df, den)
        n = df[num].to_numpy(dtype=np.float64)
        out[f"r_{name}"] = (n + PRIOR_WEIGHT * priors["rates"][name]) / (d + PRIOR_WEIGHT)
    counts = df[CONTEXT_COLUMNS].to_numpy(dtype=np.float64)
    total = counts.sum(axis=1)
    prior = np.asarray(priors["context_rates"])[df["context"].to_numpy()]
    freq = (counts + PRIOR_WEIGHT * prior) / (total[:, None] + PRIOR_WEIGHT)
    out["log_context_n"] = np.log1p(total)
    for j, a in enumerate(CONTEXT_ACTIONS):
        out[f"ctx_{a}"] = freq[:, j]
        out[f"ctx_dev_{a}"] = freq[:, j] - prior[:, j]
    return pd.DataFrame(out, index=df.index)[PLAYER_FEATURES]


# chip amounts are heavy tailed; logs help the linear model and don't matter to trees
LOG_FEATURES = ["pot", "to_call", "stack", "eff_stack", "spr", "last_aggr_frac", "table_hands"]


def design(df, priors, with_player):
    """Feature matrix (float32) for the population or the player-aware model."""
    values = df[STATE_FEATURES].to_numpy(dtype=np.float32)
    for col in LOG_FEATURES:
        j = STATE_FEATURES.index(col)
        values[:, j] = np.log1p(np.clip(values[:, j], 0, None))
    columns = list(STATE_FEATURES)
    if with_player:
        extra = player_features(df, priors).to_numpy(dtype=np.float32)
        values = np.concatenate([values, extra], axis=1)
        columns += PLAYER_FEATURES
    return pd.DataFrame(values, columns=columns, index=df.index)


def legal_mask(df):
    """Which of the 6 actions are possible: no checking into a bet, no calling nothing."""
    facing = df["to_call"].to_numpy() > 1e-9
    mask = np.ones((len(df), len(ACTIONS)), dtype=bool)
    mask[facing, CHECK] = False
    mask[~facing, CALL] = False
    return mask


def apply_mask(proba, mask):
    p = np.where(mask, proba, 0.0)
    total = p.sum(axis=1, keepdims=True)
    # if a model put everything on illegal actions, fall back to uniform over legal ones
    empty = total[:, 0] <= 0
    p[empty] = mask[empty]
    total[empty] = mask[empty].sum(axis=1, keepdims=True)
    return p / total
