"""Turn a downloaded HandHQ group into a decision table with history features.

parse_group: parse and walk every file in parallel. Each file's output is
cached under data/processed/<group>/parts/ so an interrupted run resumes.

assemble: drop duplicate hands, run the history pass in start-time order,
and write data/processed/<group>/decisions.parquet and players.parquet.
"""

import json
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from pokermodel import download, handhq
from pokermodel.history import HistoryBook, end_bounds
from pokermodel.walk import CONTEXT_ACTIONS, CONTEXTS, FIELD, SUMMARY_FIELDS, walk

PROCESSED = Path("data/processed")

# decision rows are kept for this share of hands (history still uses every hand)
DECISION_SAMPLE_PCT = 20

# history features: every overall stat, plus the counts for the decision's own context
OVERALL_FIELDS = [f for f in SUMMARY_FIELDS if "__" not in f]
HISTORY_COLUMNS = [f"h_{f}" for f in OVERALL_FIELDS] + [f"hc_{a}" for a in CONTEXT_ACTIONS]


def keep_decisions(uid, pct):
    return zlib.crc32(uid.encode()) % 100 < pct


def parts_dir(group):
    return PROCESSED / group / "parts"


def part_path(group, k, kind):
    return parts_dir(group) / f"{k:05d}-{kind}.parquet"


def shrink_dtypes(df):
    for col in df.columns:
        if df[col].dtype == np.float64:
            df[col] = df[col].astype(np.float32)
        elif df[col].dtype == np.int64:
            df[col] = pd.to_numeric(df[col], downcast="integer")
    return df


def process_member(job):
    """Parse and walk one .phhs file; writes its three parts. Returns (k, hands, failures)."""
    group, k, member, pct = job
    if part_path(group, k, "dec").exists():
        return k, None, None
    blob, _ = download.blob_paths(group)
    with open(blob, "rb") as fh:
        text = download.read_member(fh, member)
    hands = handhq.hands_from_text(text, group, member["name"])

    hand_rows = []
    summ_uids = []
    summ_players = []
    blocks = []
    decisions = []
    failures = 0
    for hand in hands:
        try:
            rows, summary = walk(hand, record=keep_decisions(hand.uid, pct))
        except (ValueError, IndexError, ZeroDivisionError):
            failures += 1
            continue
        hand_rows.append({"uid": hand.uid, "table": hand.table, "start": hand.start, "n": hand.n})
        summ_uids.extend([hand.uid] * hand.n)
        summ_players.extend(hand.players)
        blocks.append(summary)
        for row in rows:
            row["uid"] = hand.uid
        decisions.extend(rows)

    out = parts_dir(group)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(hand_rows).to_parquet(part_path(group, k, "hands"), index=False)
    if blocks:
        matrix = np.clip(np.vstack(blocks), 0, 255).astype(np.uint8)
    else:
        matrix = np.zeros((0, len(SUMMARY_FIELDS)), dtype=np.uint8)
    summ = pd.DataFrame(matrix, columns=SUMMARY_FIELDS)
    summ.insert(0, "player", summ_players)
    summ.insert(0, "uid", summ_uids)
    summ.to_parquet(part_path(group, k, "summ"), index=False)
    # the decision part goes last: its existence marks the file as done
    shrink_dtypes(pd.DataFrame(decisions)).to_parquet(part_path(group, k, "dec"), index=False)
    return k, len(hands), failures


def parse_group(group, workers=6, pct=DECISION_SAMPLE_PCT):
    members = download.group_members(group)
    jobs = [(group, k, m, pct) for k, m in enumerate(members)]
    began = time.time()
    hands = 0
    failures = 0
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for k, n_hands, n_failed in pool.map(process_member, jobs, chunksize=4):
            done += 1
            if n_hands is not None:
                hands += n_hands
                failures += n_failed
            if done % 200 == 0 or done == len(jobs):
                print(f"  {group}: {done}/{len(jobs)} files, {hands} new hands, {failures} failed, {time.time() - began:.0f}s", flush=True)
    stats_path = PROCESSED / group / "parse_stats.json"
    old = {"hands": 0, "failures": 0}
    if stats_path.exists():
        old = json.loads(stats_path.read_text())
    stats_path.write_text(json.dumps({"hands": old["hands"] + hands, "failures": old["failures"] + failures}))


def load_parts(group, kind, k_values):
    frames = []
    for k in k_values:
        df = pd.read_parquet(part_path(group, k, kind))
        df["part"] = np.int32(k)
        frames.append(df)
    return frames


def drop_parts(group):
    for path in parts_dir(group).glob("*.parquet"):
        path.unlink()
    parts_dir(group).rmdir()


def assemble(group):
    """Dedupe, attach leak-free history to every kept decision, write the tables."""
    began = time.time()
    k_values = sorted(int(p.name.split("-")[0]) for p in parts_dir(group).glob("*-dec.parquet"))

    hands = pd.concat(load_parts(group, "hands", k_values), ignore_index=True)
    total_rows = len(hands)
    hands = hands.drop_duplicates("uid", keep="first")
    hands["start_s"] = hands["start"].astype("datetime64[s]").astype(np.int64)
    hands = hands.sort_values(["start_s", "uid"], kind="stable").reset_index(drop=True)
    hand_code = {(u, p): i for i, (u, p) in enumerate(zip(hands["uid"], hands["part"]))}
    table_codes, _ = pd.factorize(hands["table"])
    ends = end_bounds(hands["start_s"].to_numpy(), table_codes)
    starts = hands["start_s"].to_numpy()
    print(f"{group}: {len(hands)} hands ({total_rows - len(hands)} duplicates dropped)", flush=True)

    player_code = {}
    summ_hand = []
    summ_player = []
    summ_blocks = []
    dec_frames = []
    for k in k_values:
        summ = pd.read_parquet(part_path(group, k, "summ"))
        codes = np.array([hand_code.get((u, k), -1) for u in summ["uid"]], dtype=np.int64)
        keep = codes >= 0
        players = summ["player"].to_numpy()[keep]
        summ_hand.append(codes[keep])
        summ_player.append(np.array([player_code.setdefault(p, len(player_code)) for p in players], dtype=np.int32))
        summ_blocks.append(summ[SUMMARY_FIELDS].to_numpy()[keep])

        dec = pd.read_parquet(part_path(group, k, "dec"))
        if len(dec):
            dcodes = np.array([hand_code.get((u, k), -1) for u in dec["uid"]], dtype=np.int64)
            dec = dec[dcodes >= 0].copy()
            dec["hand_code"] = dcodes[dcodes >= 0]
            dec["player_code"] = np.array([player_code.setdefault(p, len(player_code)) for p in dec["player"]], dtype=np.int32)
            dec_frames.append(dec.drop(columns=["uid", "player"]))

    summ_hand = np.concatenate(summ_hand)
    summ_player = np.concatenate(summ_player)
    summ_matrix = np.concatenate(summ_blocks)
    order = np.argsort(summ_hand, kind="stable")
    summ_hand = summ_hand[order]
    summ_player = summ_player[order]
    summ_matrix = summ_matrix[order]

    dec = pd.concat(dec_frames, ignore_index=True)
    dec = dec.sort_values(["hand_code", "decision_idx"], kind="stable").reset_index(drop=True)
    print(f"{group}: {len(summ_hand)} player-hands, {len(dec)} decisions, {len(player_code)} players; history pass...", flush=True)

    history = history_pass(starts, ends, summ_hand, summ_player, summ_matrix, dec)
    for j, col in enumerate(HISTORY_COLUMNS):
        dec[col] = history[:, j]
    counts = sitting_counts(summ_hand, summ_player, table_codes, starts)
    attach_table_hands(dec, summ_hand, summ_player, counts)
    dec["start_s"] = starts[dec["hand_code"].to_numpy()]
    dec["group"] = handhq.short_group(group)

    out = PROCESSED / group
    dec.to_parquet(out / "decisions.parquet", index=False)
    player_table(group, hands, summ_hand, summ_player, player_code).to_parquet(out / "players.parquet", index=False)
    stats = {
        "group": handhq.short_group(group),
        "hands": int(len(hands)),
        "duplicates_dropped": int(total_rows - len(hands)),
        "player_hands": int(len(summ_hand)),
        "players": int(len(player_code)),
        "decisions_kept": int(len(dec)),
        "first_hand": str(hands["start"].min()),
        "last_hand": str(hands["start"].max()),
    }
    (out / "assemble_stats.json").write_text(json.dumps(stats, indent=1))
    print(f"{group}: assembled in {time.time() - began:.0f}s", flush=True)


def start_seconds(when):
    return int(np.datetime64(when, "s").astype(np.int64))


def table_from_hands(hands, pct=100):
    """Same as parse_group + assemble, but for a list of Hand objects in memory.

    Used for PokerNow logs and in the tests. Returns (decisions, players) where
    players maps player name -> player_code.
    """
    hands = sorted(hands, key=lambda h: (start_seconds(h.start), h.uid))
    starts = np.array([start_seconds(h.start) for h in hands], dtype=np.int64)
    table_codes, _ = pd.factorize(pd.Series([h.table for h in hands], dtype=object))
    ends = end_bounds(starts, table_codes)

    player_code = {}
    summ_hand = []
    summ_player = []
    blocks = []
    decisions = []
    for code, hand in enumerate(hands):
        rows, summary = walk(hand, record=keep_decisions(hand.uid, pct))
        for j, name in enumerate(hand.players):
            summ_hand.append(code)
            summ_player.append(player_code.setdefault(name, len(player_code)))
            blocks.append(summary[j])
        for row in rows:
            row["hand_code"] = code
            row["uid"] = hand.uid
            row["player_code"] = player_code.setdefault(row["player"], len(player_code))
            decisions.append(row)

    dec = pd.DataFrame(decisions)
    if dec.empty:
        return dec, player_code
    summ_matrix = np.array(blocks, dtype=np.int64)
    summ_hand = np.array(summ_hand, dtype=np.int64)
    summ_player = np.array(summ_player, dtype=np.int64)
    history = history_pass(starts, ends, summ_hand, summ_player, summ_matrix, dec)
    for j, col in enumerate(HISTORY_COLUMNS):
        dec[col] = history[:, j]
    counts = sitting_counts(summ_hand, summ_player, table_codes, starts)
    attach_table_hands(dec, summ_hand, summ_player, counts)
    dec["start_s"] = starts[dec["hand_code"].to_numpy()]
    return dec, player_code


SITTING_GAP_SECONDS = 600


def sitting_counts(summ_hand, summ_player, hand_tables, starts):
    """How many hands in a row each player had already been dealt at this table.

    Everyone at the table can see who just sat down, so this is public
    information and the population model gets it too. Rows must be grouped by
    hand, with hands in start order.
    """
    counts = np.zeros(len(summ_hand), dtype=np.int32)
    previous = {}
    i = 0
    n = len(summ_hand)
    while i < n:
        h = summ_hand[i]
        j = i
        while j < n and summ_hand[j] == h:
            j += 1
        last = previous.get(hand_tables[h])
        current = {}
        for k in range(i, j):
            count = 0
            if last is not None and starts[h] - last[0] <= SITTING_GAP_SECONDS:
                before = last[1].get(summ_player[k])
                if before is not None:
                    count = before + 1
            counts[k] = count
            current[summ_player[k]] = count
        previous[hand_tables[h]] = (starts[h], current)
        i = j
    return counts


def attach_table_hands(dec, summ_hand, summ_player, counts):
    width = int(summ_player.max()) + 1
    keys = summ_hand.astype(np.int64) * width + summ_player
    order = np.argsort(keys, kind="stable")
    want = dec["hand_code"].to_numpy().astype(np.int64) * width + dec["player_code"].to_numpy()
    pos = np.searchsorted(keys[order], want)
    dec["table_hands"] = counts[order][pos]


def history_pass(starts, ends, summ_hand, summ_player, summ_matrix, dec):
    """For each decision, the actor's totals from hands that ended before this hand started."""
    width = len(SUMMARY_FIELDS)
    overall = [FIELD[f] for f in OVERALL_FIELDS]
    context_slices = []
    for c in CONTEXTS:
        context_slices.append([FIELD[f"{c}__{a}"] for a in CONTEXT_ACTIONS])
    dec_hand = dec["hand_code"].to_numpy()
    dec_player = dec["player_code"].to_numpy()
    dec_context = dec["context"].to_numpy()
    out = np.zeros((len(dec), len(HISTORY_COLUMNS)), dtype=np.int32)

    book = HistoryBook(width)
    s = 0
    d = 0
    n_summ = len(summ_hand)
    n_dec = len(dec)
    for h in range(len(starts)):
        book.release_until(starts[h])
        while d < n_dec and dec_hand[d] == h:
            totals = book.get(dec_player[d])
            out[d, : len(overall)] = totals[overall]
            out[d, len(overall) :] = totals[context_slices[dec_context[d]]]
            d += 1
        while s < n_summ and summ_hand[s] == h:
            book.hold(ends[h], summ_player[s], summ_matrix[s])
            s += 1
    return out


def player_table(group, hands, summ_hand, summ_player, player_code):
    """Hands, tables and days per player id: the input for the ID consistency check."""
    names = np.empty(len(player_code), dtype=object)
    for name, code in player_code.items():
        names[code] = name
    table_codes, _ = pd.factorize(hands["table"])
    days = hands["start"].dt.normalize().to_numpy()
    df = pd.DataFrame(
        {
            "player_code": summ_player,
            "table": table_codes[summ_hand],
            "day": days[summ_hand],
            "start_s": hands["start_s"].to_numpy()[summ_hand],
        }
    )
    per = df.groupby("player_code").agg(
        hands=("table", "size"),
        tables=("table", "nunique"),
        days=("day", "nunique"),
        first_s=("start_s", "min"),
        last_s=("start_s", "max"),
    )
    per = per.reset_index()
    per["player"] = names[per["player_code"].to_numpy()]
    per["group"] = handhq.short_group(group)
    return per
