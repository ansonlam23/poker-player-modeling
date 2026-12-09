"""Replay a hand and record what each player faced and what they did.

`walk(hand)` steps through the PHH actions with a small float-based betting
tracker (tests check it against PokerKit's own replay) and returns:

  - one row per decision with the public state at that moment, i.e. only what
    anyone at the table could see, plus the action that was taken
  - one summary vector per player for their running history (VPIP, PFR,
    c-bets, showdowns, action counts by situation, ...)

The summaries can include showdown cards. That's fine because history.py only
lets a hand into anyone's history after the hand is over.
"""

from collections import Counter

import numpy as np

from pokermodel.hands import big_blind_index, parse_action, posted_blind, small_blind_index, split_cards

ACTIONS = ["fold", "check", "call", "bet_small", "bet_medium", "bet_large"]
FOLD, CHECK, CALL, SMALL, MEDIUM, LARGE = range(6)

# a bet or raise is sized by its increment over the current bet, as a
# fraction of the pot after calling: 0.4 is small, 0.75 medium, pot or more large
SMALL_UPTO = 0.5
MEDIUM_UPTO = 1.0

# history keeps action counts per situation: street x facing a bet or not
# (preflop "facing" means someone already raised; blinds don't count)
CONTEXTS = [
    "pre_unopened", "pre_raised",
    "flop_free", "flop_facing",
    "turn_free", "turn_facing",
    "river_free", "river_facing",
]
CONTEXT_ACTIONS = ["fold", "passive", "small", "medium", "large"]

SUMMARY_FIELDS = [
    "hands", "vpip", "pfr", "open_opp", "open", "limp",
    "three_bet_opp", "three_bet", "fold_to_three_bet_opp", "fold_to_three_bet",
    "steal_opp", "steal", "saw_flop",
    "cbet_opp", "cbet", "fold_to_cbet_opp", "fold_to_cbet",
    "wtsd", "wsd", "post_aggr", "post_call", "post_check", "post_fold",
    "sd_shown", "sd_strength", "river_aggr_sd", "river_bluff_sd",
] + [f"{c}__{a}" for c in CONTEXTS for a in CONTEXT_ACTIONS]
FIELD = {name: i for i, name in enumerate(SUMMARY_FIELDS)}

RANKS = "23456789TJQKA"
HAND_CATEGORIES = [
    "high card", "pair", "two pair", "trips", "straight",
    "flush", "full house", "quads", "straight flush",
]


def size_bucket(frac):
    if frac < SMALL_UPTO:
        return SMALL
    if frac < MEDIUM_UPTO:
        return MEDIUM
    return LARGE


def context_of(street, raises_this_street, to_call):
    facing = to_call > 1e-9
    if street == 0:
        facing = raises_this_street > 0
    return street * 2 + int(facing)


def context_action(label):
    """6-way action label -> the 5 history buckets (check and call merge)."""
    if label == FOLD:
        return 0
    if label in (CHECK, CALL):
        return 1
    return label - 1


def ctx_field(context, label):
    return FIELD[f"{CONTEXTS[context]}__{CONTEXT_ACTIONS[context_action(label)]}"]


def straight_high(rank_set):
    """Highest straight top card among ranks (0..12), or -1. Ace plays low too."""
    ranks = set(rank_set)
    if 12 in ranks:
        ranks.add(-1)
    for top in range(12, 2, -1):
        if all(r in ranks for r in range(top - 4, top + 1)):
            return top
    return -1


def hand_category(cards):
    """Category index (0 high card .. 8 straight flush) of the best 5 of 5-7 cards."""
    ranks = [RANKS.index(c[0]) for c in cards]
    suits = [c[1] for c in cards]
    suit_counts = Counter(suits)
    flush_suit = None
    for suit, count in suit_counts.items():
        if count >= 5:
            flush_suit = suit
    if flush_suit is not None:
        suited = [RANKS.index(c[0]) for c in cards if c[1] == flush_suit]
        if straight_high(suited) >= 0:
            return 8
    counts = sorted(Counter(ranks).values(), reverse=True)
    if counts[0] == 4:
        return 7
    if counts[0] == 3 and len(counts) > 1 and counts[1] >= 2:
        return 6
    if flush_suit is not None:
        return 5
    if straight_high(ranks) >= 0:
        return 4
    if counts[0] == 3:
        return 3
    if counts[0] == 2 and len(counts) > 1 and counts[1] == 2:
        return 2
    if counts[0] == 2:
        return 1
    return 0


def board_features(board):
    if not board:
        return 0, 0, 0, 0, 0
    ranks = [RANKS.index(c[0]) for c in board]
    paired = int(len(set(ranks)) < len(ranks))
    suit_max = max(Counter(c[1] for c in board).values())
    # most distinct board ranks inside any 5-rank window: 3+ means straights are around
    distinct = set(ranks)
    if 12 in distinct:
        distinct.add(-1)
    connected = max(sum(1 for r in distinct if lo <= r <= lo + 4) for lo in range(-1, 9))
    broadway = sum(1 for r in ranks if r >= 8)
    return max(ranks), paired, suit_max, connected, broadway


def preflop_first_actor(hand):
    if hand.n == 2:
        return 1
    last_blind = 0
    for i, b in enumerate(hand.blinds):
        if b > 0:
            last_blind = i
    return (last_blind + 1) % hand.n


def walk(hand, record=True):
    """Replay `hand`. Returns (decision rows, per-player summary array)."""
    n = hand.n
    bb = hand.big_blind
    stacks = [float(s) for s in hand.stacks]
    bets = [0.0] * n
    pot = 0.0
    folded = [False] * n
    shown = [None] * n
    summary = np.zeros((n, len(SUMMARY_FIELDS)), dtype=np.int16)
    summary[:, FIELD["hands"]] = 1

    for i in range(n):
        ante = min(hand.antes[i], stacks[i])
        stacks[i] -= ante
        pot += ante
    for i in range(n):
        blind = min(posted_blind(hand, i), stacks[i])
        stacks[i] -= blind
        bets[i] = blind
    max_bet = max(bets)

    sb_seat = small_blind_index(n)
    bb_seat = big_blind_index(n)
    first_pre = preflop_first_actor(hand)

    street = 0
    board = []
    raises_street = 0
    pre_raises = 0
    pf_aggressor = None
    opener = None
    street_aggressor = None
    prev_aggressor = None
    last_aggr_frac = 0.0
    callers_street = 0
    checks_street = 0
    limpers = 0
    my_calls = [0] * n
    my_raises = [0] * n
    river_aggr = [False] * n
    seen_unopened = [False] * n
    seen_three_bet_spot = [False] * n
    seen_fold_to_three_bet_spot = [False] * n
    acted_on_flop = [False] * n
    seen_cbet_facing = [False] * n
    rows = []
    decision_idx = 0

    for action in hand.actions:
        verb, i, arg = parse_action(action)
        if verb == "dh":
            continue
        if verb == "db":
            pot += sum(bets)
            bets = [0.0] * n
            max_bet = 0.0
            street += 1
            board += split_cards(arg)
            prev_aggressor = street_aggressor
            street_aggressor = None
            raises_street = 0
            callers_street = 0
            checks_street = 0
            last_aggr_frac = 0.0
            if street == 1:
                for j in range(n):
                    if not folded[j]:
                        summary[j, FIELD["saw_flop"]] = 1
            continue
        if verb == "sm":
            if arg and "?" not in arg:
                shown[i] = split_cards(arg)
            continue

        to_call = max(0.0, max_bet - bets[i])
        to_call_paid = min(to_call, stacks[i])
        pot_now = pot + sum(bets)

        if verb == "f":
            label = FOLD
        elif verb == "cc":
            if to_call > 1e-9:
                label = CALL
            else:
                label = CHECK
        elif verb == "cbr":
            target = float(arg)
            frac = (target - max_bet) / max(pot_now + to_call, 1e-9)
            label = size_bucket(frac)
        else:
            raise ValueError(f"unknown action {action!r} in {hand.uid}")

        context = context_of(street, raises_street, to_call)

        if record:
            active = [j for j in range(n) if not folded[j]]
            if street == 0:
                order = (i - first_pre) % n
                behind = sum(1 for j in active if (j - first_pre) % n > order and stacks[j] > 0)
            else:
                behind = sum(1 for j in active if j > i and stacks[j] > 0)
            others = [stacks[j] + bets[j] for j in active if j != i]
            eff = stacks[i] + bets[i]
            if others:
                eff = min(eff, max(others))
            high, paired, suit_max, connected, broadway = board_features(board)
            bet_frac = float("nan")
            if verb == "cbr":
                bet_frac = frac
            rows.append(
                {
                    "player": hand.players[i],
                    "decision_idx": decision_idx,
                    "street": street,
                    "label": label,
                    "context": context,
                    "n_players": n,
                    "n_active": len(active),
                    "n_behind": behind,
                    "pos_from_btn": n - 1 - i,
                    "is_sb": int(i == sb_seat),
                    "is_bb": int(i == bb_seat),
                    "in_position": int(street > 0 and i == max(active)),
                    "pot": pot_now / bb,
                    "to_call": to_call_paid / bb,
                    "stack": stacks[i] / bb,
                    "eff_stack": eff / bb,
                    "spr": eff / max(pot_now, 1e-9),
                    "pot_odds": to_call_paid / max(pot_now + to_call_paid, 1e-9),
                    "raises_street": raises_street,
                    "pre_raises": pre_raises,
                    "limpers": limpers,
                    "callers_street": callers_street,
                    "checks_street": checks_street,
                    "last_aggr_frac": last_aggr_frac,
                    "is_pf_aggressor": int(pf_aggressor == i),
                    "is_prev_aggressor": int(prev_aggressor == i),
                    "my_calls": my_calls[i],
                    "my_raises": my_raises[i],
                    "board_high": high,
                    "board_paired": paired,
                    "board_suit_max": suit_max,
                    "board_connected": connected,
                    "board_broadway": broadway,
                    "bet_frac": bet_frac,
                }
            )
        decision_idx += 1

        summary[i, ctx_field(context, label)] += 1
        aggressive = label >= SMALL
        if street == 0:
            if pre_raises == 0 and not seen_unopened[i]:
                seen_unopened[i] = True
                summary[i, FIELD["open_opp"]] = 1
                if aggressive:
                    summary[i, FIELD["open"]] = 1
                if label == CALL:
                    summary[i, FIELD["limp"]] = 1
                if limpers == 0 and (n - 1 - i <= 1 or i == sb_seat):
                    summary[i, FIELD["steal_opp"]] = 1
                    if aggressive:
                        summary[i, FIELD["steal"]] = 1
            if pre_raises == 1 and opener != i and not seen_three_bet_spot[i]:
                seen_three_bet_spot[i] = True
                summary[i, FIELD["three_bet_opp"]] = 1
                if aggressive:
                    summary[i, FIELD["three_bet"]] = 1
            if pre_raises == 2 and opener == i and not seen_fold_to_three_bet_spot[i]:
                seen_fold_to_three_bet_spot[i] = True
                summary[i, FIELD["fold_to_three_bet_opp"]] = 1
                if label == FOLD:
                    summary[i, FIELD["fold_to_three_bet"]] = 1
            if label == CALL or aggressive:
                summary[i, FIELD["vpip"]] = 1
            if aggressive:
                summary[i, FIELD["pfr"]] = 1
        else:
            if street == 1:
                if i == pf_aggressor and raises_street == 0 and not acted_on_flop[i]:
                    summary[i, FIELD["cbet_opp"]] = 1
                    if aggressive:
                        summary[i, FIELD["cbet"]] = 1
                facing_cbet = (
                    raises_street == 1 and street_aggressor == pf_aggressor and pf_aggressor is not None
                )
                if facing_cbet and i != pf_aggressor and not seen_cbet_facing[i]:
                    seen_cbet_facing[i] = True
                    summary[i, FIELD["fold_to_cbet_opp"]] = 1
                    if label == FOLD:
                        summary[i, FIELD["fold_to_cbet"]] = 1
                acted_on_flop[i] = True
            if aggressive:
                summary[i, FIELD["post_aggr"]] += 1
            elif label == CALL:
                summary[i, FIELD["post_call"]] += 1
            elif label == CHECK:
                summary[i, FIELD["post_check"]] += 1
            else:
                summary[i, FIELD["post_fold"]] += 1
            if street == 3 and aggressive:
                river_aggr[i] = True

        if label == FOLD:
            folded[i] = True
        elif label in (CHECK, CALL):
            stacks[i] -= to_call_paid
            bets[i] += to_call_paid
            if label == CALL:
                callers_street += 1
                my_calls[i] += 1
                if street == 0 and pre_raises == 0:
                    limpers += 1
            else:
                checks_street += 1
        else:
            paid = min(target - bets[i], stacks[i])
            stacks[i] -= paid
            bets[i] += paid
            max_bet = max(max_bet, bets[i])
            last_aggr_frac = frac
            raises_street += 1
            street_aggressor = i
            my_raises[i] += 1
            if street == 0:
                pre_raises += 1
                pf_aggressor = i
                if opener is None:
                    opener = i

    remaining = [j for j in range(n) if not folded[j]]
    showdown = len(remaining) >= 2
    for j in remaining:
        if not showdown:
            break
        if summary[j, FIELD["saw_flop"]]:
            summary[j, FIELD["wtsd"]] = 1
            if hand.winnings is not None and hand.winnings[j] > 0:
                summary[j, FIELD["wsd"]] = 1
        category = None
        if shown[j] is not None and len(board) == 5:
            category = hand_category(shown[j] + board)
            summary[j, FIELD["sd_shown"]] = 1
            summary[j, FIELD["sd_strength"]] = category
        if river_aggr[j]:
            summary[j, FIELD["river_aggr_sd"]] = 1
            if category == 0:
                summary[j, FIELD["river_bluff_sd"]] = 1
    return rows, summary
