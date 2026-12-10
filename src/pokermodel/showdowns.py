"""Heads-up hands with the cards players showed, for learning what hands people play.

A player's cards are only known when they show at showdown, and iPoker never
records shown cards at all, so its folders are skipped. Every other heads-up
hand is kept, shown or not: the ones that end before showdown are what a fit
needs to correct for only ever seeing showdowns.

Writes data/processed/headsup/<group>.parquet, one row per hand.
"""

import re
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq
from pokerkit import HandHistory

from pokermodel import download, handhq
from pokermodel.build import PROCESSED
from pokermodel.hands import Hand

OUT = PROCESSED / "headsup"
NO_SHOWN_CARDS = {"IPN"}
HAND_START = re.compile(r"\n(?=\[\d+\]\n)")

SCHEMA = pa.schema(
    [
        ("uid", pa.string()),
        ("group", pa.string()),
        ("table", pa.string()),
        ("seat_count", pa.int8()),
        ("start", pa.timestamp("s")),
        ("player0", pa.string()),
        ("player1", pa.string()),
        ("stack0", pa.float64()),
        ("stack1", pa.float64()),
        ("blind0", pa.float64()),
        ("blind1", pa.float64()),
        ("ante0", pa.float64()),
        ("ante1", pa.float64()),
        ("min_bet", pa.float64()),
        ("winnings0", pa.float64()),
        ("winnings1", pa.float64()),
        ("actions", pa.string()),
        ("showdown", pa.bool_()),
        ("shown0", pa.string()),
        ("shown1", pa.string()),
    ]
)


def player_count(block):
    start = block.find("\nplayers = [")
    if start < 0:
        return 0
    names = block[start + 12 :].split("]\n", 1)[0]
    return names.count("', '") + 1


def headsup_blocks(text):
    """(index in file, hand text without its [k] header) for each two-player hand."""
    out = []
    for i, block in enumerate(HAND_START.split(text)):
        if player_count(block) == 2:
            out.append((i, block.split("\n", 1)[1]))
    return out


def shown_cards(actions, n):
    """Each seat's shown cards, or None. All-in runouts repeat 'sm ????' every street, so the real show wins."""
    shown = [None] * n
    for action in actions:
        parts = action.split()
        if len(parts) == 3 and parts[1] == "sm" and parts[2] != "????":
            shown[int(parts[0][1:]) - 1] = parts[2]
    return shown


def row_of(hand, seat_count):
    shown = shown_cards(hand.actions, 2)
    winnings = hand.winnings
    if winnings is None:
        winnings = [None, None]
    return {
        "uid": hand.uid,
        "group": hand.group,
        "table": hand.table,
        "seat_count": seat_count,
        "start": hand.start,
        "player0": hand.players[0],
        "player1": hand.players[1],
        "stack0": hand.stacks[0],
        "stack1": hand.stacks[1],
        "blind0": hand.blinds[0],
        "blind1": hand.blinds[1],
        "ante0": hand.antes[0],
        "ante1": hand.antes[1],
        "min_bet": hand.min_bet,
        "winnings0": winnings[0],
        "winnings1": winnings[1],
        "actions": ";".join(hand.actions),
        "showdown": any(" sm " in a for a in hand.actions),
        "shown0": shown[0],
        "shown1": shown[1],
    }


def missing(value):
    # pandas reads a null float back as NaN, the one value not equal to itself
    return value is None or value != value


def hand_of(row):
    """A row back into a Hand."""
    blinds = [row["blind0"], row["blind1"]]
    winnings = None
    if not missing(row["winnings0"]):
        winnings = [row["winnings0"], row["winnings1"]]
    return Hand(
        uid=row["uid"],
        source="handhq",
        group=row["group"],
        table=row["table"],
        start=row["start"],
        players=[row["player0"], row["player1"]],
        stacks=[row["stack0"], row["stack1"]],
        blinds=blinds,
        antes=[row["ante0"], row["ante1"]],
        big_blind=max(blinds),
        actions=row["actions"].split(";"),
        min_bet=row["min_bet"],
        winnings=winnings,
    )


def rows_from_text(text, group, file_name):
    rows = []
    with warnings.catch_warnings():
        # HandHQ files carry a 'time_zone_abbreviation' field PokerKit warns about
        warnings.simplefilter("ignore")
        for index, body in headsup_blocks(text):
            hh = HandHistory.loads(body)
            hand = handhq.hand_from_history(hh, group, file_name, index)
            if hand is not None:
                rows.append(row_of(hand, hh.seat_count))
    return rows


def rows_from_member(job):
    group, member = job
    blob, _ = download.blob_paths(group)
    with open(blob, "rb") as fh:
        text = download.read_member(fh, member)
    return rows_from_text(text, group, member["name"])


def extract_group(group, workers=2):
    path = OUT / f"{group}.parquet"
    if path.exists():
        return
    OUT.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    jobs = [(group, m) for m in download.group_members(group)]
    hands = 0
    shown = 0
    with pq.ParquetWriter(partial, SCHEMA) as writer, ProcessPoolExecutor(workers) as pool:
        for rows in pool.map(rows_from_member, jobs, chunksize=8):
            if not rows:
                continue
            writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
            hands += len(rows)
            shown += sum((r["shown0"] is not None) + (r["shown1"] is not None) for r in rows)
    partial.rename(path)
    print(f"  {group}: {hands} heads-up hands, {shown} shown hands", flush=True)


def extract(groups=None, workers=2):
    if groups is None:
        groups = download.downloaded_groups()
    began = time.time()
    for group in groups:
        if handhq.site_of(group) in NO_SHOWN_CARDS:
            continue
        extract_group(group, workers)
    print(f"[showdowns] done in {time.time() - began:.0f}s", flush=True)
