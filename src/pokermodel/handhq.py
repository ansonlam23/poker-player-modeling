"""HandHQ PHH files -> Hand objects, parsed with PokerKit."""

import warnings
from datetime import datetime

from pokerkit import HandHistory

from pokermodel.hands import Hand


def site_of(group):
    return group.split("-")[0]


def short_group(group):
    """'PS-2009-07-01_2009-07-23_25NLH_OBFU' -> 'PS-25NLH'."""
    parts = group.split("_")
    return f"{site_of(group)}-{parts[-2]}"


def to_float_list(values):
    return [float(v) for v in values]


# IPN hands all carry this instead of a real table name
PLACEHOLDER_TABLES = {"", "None", "HandHQ"}


def table_name(raw, uid):
    """The table, or the hand's own id when the site didn't record one.

    history.py ends a hand when the next hand starts at the same table, capped
    at 10 minutes. With no table name every hand gets its own "table", so it
    simply waits the full 10 minutes before entering anyone's history.
    """
    name = str(raw)
    if name in PLACEHOLDER_TABLES:
        return f"solo:{uid}"
    return name


def hand_from_history(hh, group, file_name, index):
    if hh.time is None or hh.year is None:
        return None
    t = hh.time
    start = datetime(hh.year, hh.month, hh.day, t.hour, t.minute, t.second)
    blinds = to_float_list(hh.blinds_or_straddles)
    # site hand numbers are unique per site; fall back to the file position
    if hh.hand is not None:
        uid = f"{site_of(group)}:{hh.hand}"
    else:
        uid = f"{group}:{file_name}:{index}"
    winnings = None
    if hh.winnings is not None:
        winnings = to_float_list(hh.winnings)
    return Hand(
        uid=uid,
        source="handhq",
        group=group,
        table=table_name(hh.table, uid),
        start=start,
        players=list(hh.players),
        stacks=to_float_list(hh.starting_stacks),
        blinds=blinds,
        antes=to_float_list(hh.antes),
        big_blind=max(blinds),
        actions=list(hh.actions),
        min_bet=float(hh.min_bet),
        winnings=winnings,
    )


def hands_from_text(text, group, file_name):
    """All hands in one .phhs file, skipping any without a timestamp."""
    with warnings.catch_warnings():
        # HandHQ files carry a 'time_zone_abbreviation' field PokerKit warns about
        warnings.simplefilter("ignore")
        histories = list(HandHistory.loads_all(text))
    hands = []
    for i, hh in enumerate(histories):
        hand = hand_from_history(hh, group, file_name, i)
        if hand is not None:
            hands.append(hand)
    return hands
