"""Bots for the simulations.

CloneBot plays like one real player. The player-aware model gives the chance
of each action from that player's history, and the bot picks in strength
order within its current range (see ranges.py), so over many hands its
action frequencies match the model's predictions.

BaselineBot is a fixed equity-based player that ignores who it's facing.

ExploitBot plays the baseline, reads each opponent's range from their
actions with an opponent model, and scores a few alternatives to the
baseline action (fold instead of call, bet instead of check, another size).
It switches only when the model says the alternative is clearly better. Two
caps keep it from wandering far from the baseline, in the spirit of DBBR
(Ganzfried & Sandholm 2011): it can only move one step from the baseline
action, and the player model's probabilities are clipped to within 0.2 of
the population model's.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pokermodel import features
from pokermodel.build import OVERALL_FIELDS
from pokermodel.fastgbm import FastTrees
from pokermodel.ranges import action_regions, choice_of_label, region_of
from pokermodel.walk import CONTEXT_ACTIONS, FOLD, LARGE, MEDIUM, SMALL, walk

# raise increment as a share of the pot after calling, per size bucket
SIZE_FRACTIONS = {SMALL: 0.33, MEDIUM: 0.75, LARGE: 1.25}
# everyone in a simulation has been at the table a while
TABLE_HANDS = 30
STRENGTH_NOISE = 0.05
# share of its equity a hand actually collects before the river (position, later bets)
REALIZE = 0.85


@dataclass
class Profile:
    """A real player's history counts, as the models see them."""

    name: str
    overall: dict
    by_context: np.ndarray

    def columns(self, context):
        out = dict(self.overall)
        for j, a in enumerate(CONTEXT_ACTIONS):
            out[f"hc_{a}"] = float(self.by_context[context, j])
        return out

    def rate(self, numerator, denominator, prior):
        n = self.overall[numerator]
        d = self.overall[denominator]
        return (n + features.PRIOR_WEIGHT * prior) / (d + features.PRIOR_WEIGHT)


class ActionModel:
    """A fitted Experiment 1 model that takes walker rows and returns legal action probabilities."""

    def __init__(self, model, kind, with_player, priors):
        self.model = model
        self.with_player = with_player
        self.priors = priors
        self.trees = None
        if kind == "gbm":
            self.trees = FastTrees(model)

    def predict(self, rows, profiles):
        df = pd.DataFrame(rows)
        df["table_hands"] = TABLE_HANDS
        if self.with_player:
            history = pd.DataFrame([p.columns(r["context"]) for r, p in zip(rows, profiles)])
            df = pd.concat([df, history], axis=1)
        x = features.design(df, self.priors, self.with_player)
        if self.trees is not None:
            proba = self.trees.predict_proba(x.to_numpy())
        else:
            proba = self.model.predict_proba(x)
        return features.apply_mask(proba, features.legal_mask(df))


def raise_target(spot, size):
    target = spot.max_bet + SIZE_FRACTIONS[size] * (spot.pot + spot.to_call)
    target = int(round(target / 10.0) * 10)
    return min(max(target, spot.min_raise_to), spot.all_in_to)


def bluff_share(profile, priors):
    rate = profile.rate("h_river_bluff_sd", "h_river_aggr_sd", priors["rates"]["river_bluff"])
    return float(np.clip(rate, 0.05, 0.5))


def action_for(spot, choice):
    if choice == "f":
        return "f", 0
    if choice == "cc":
        return "cc", 0
    return "cbr", raise_target(spot, choice)


class CloneBot:
    def __init__(self, profile, model, strength, ranges, priors):
        self.profile = profile
        self.model = model
        self.strength = strength
        self.ranges = ranges
        self.bluff = bluff_share(profile, priors)
        self.reset(np.random.default_rng(0))

    def reset(self, rng):
        self.rng = rng
        self.mask = self.ranges.everything()

    def act(self, spot):
        return action_for(spot, self.choose(spot))

    def choose(self, spot):
        """"f", "cc" or a bet size class."""
        p = self.model.predict([spot.features()], [self.profile])[0]
        u = self.strength.percentile(spot.hole, spot.board, self.rng)
        v = self.ranges.position(spot.street, u, self.mask)
        v = float(np.clip(v + self.rng.normal(0.0, STRENGTH_NOISE), 0.0, 0.9999))
        regions = action_regions(p, spot.facing(), spot.can_raise, self.bluff)
        choice = region_of(regions, v)
        self.mask = self.ranges.narrow(spot.street, self.mask, regions[choice])
        return choice


# percentile a hand needs to open-raise, by seat at a 6-max table (0 is the small blind)
OPEN_FROM = {0: 0.60, 1: 0.80, 2: 0.83, 3: 0.79, 4: 0.72, 5: 0.55}
VALUE_FROM = {1: 0.75, 2: 0.85}
DEFAULT_BET_RANGE = 0.35
DEFAULT_RAISE_RANGE = 0.15
VALUE_RAISE_FROM = 0.8


class BaselineBot:
    """Fixed equity-based play: position-based preflop ranges, value bets and pot-odds calls after."""

    def __init__(self, strength):
        self.strength = strength
        self.reset(np.random.default_rng(0))

    def reset(self, rng):
        self.rng = rng

    def act(self, spot):
        verb, amount, _ = self.decide(spot)
        return verb, amount

    def decide(self, spot):
        row = spot.features()
        u = self.strength.percentile(spot.hole, spot.board, self.rng)
        if spot.street == 0:
            verb, amount = self.preflop(spot, u, row)
        else:
            verb, amount = self.postflop(spot, u, row)
        return verb, amount, {"u": u, "row": row}

    def raise_to(self, spot, target):
        if not spot.can_raise:
            return "cc", 0
        return "cbr", int(min(max(target, spot.min_raise_to), spot.all_in_to))

    def check_or_fold(self, spot):
        if spot.facing():
            return "f", 0
        return "cc", 0

    def preflop(self, spot, u, row):
        raises = row["pre_raises"]
        if raises == 0:
            if u >= OPEN_FROM.get(spot.seat, 0.8):
                return self.raise_to(spot, 250 + 100 * row["limpers"])
            return self.check_or_fold(spot)
        if raises == 1:
            if u >= 0.955:
                return self.raise_to(spot, int(3.2 * spot.max_bet))
            call_from = 0.86
            if spot.seat == 1:
                call_from = 0.70
            if u >= call_from:
                return "cc", 0
            return "f", 0
        if raises == 2:
            if u >= 0.985:
                return self.raise_to(spot, int(2.3 * spot.max_bet))
            if u >= 0.95:
                return "cc", 0
            return "f", 0
        if u >= 0.99:
            return self.raise_to(spot, spot.all_in_to)
        return "f", 0

    def postflop(self, spot, u, row):
        opponents = len(spot.live) - 1
        bet_size = spot.max_bet + int(0.66 * (spot.pot + spot.to_call))
        if not spot.facing():
            if u >= VALUE_FROM.get(opponents, 0.9):
                return self.raise_to(spot, bet_size)
            if opponents == 1 and u < 0.15 and self.rng.random() < 0.33:
                return self.raise_to(spot, bet_size)
            return "cc", 0
        q = DEFAULT_BET_RANGE
        if row["raises_street"] >= 2:
            q = DEFAULT_RAISE_RANGE
        win = self.strength.vs_top(spot.street, u, q)
        odds = spot.to_call / (spot.pot + spot.to_call)
        if win >= 0.7 and spot.can_raise:
            return self.raise_to(spot, spot.max_bet + spot.pot + spot.to_call)
        if win >= odds:
            return "cc", 0
        return "f", 0


class ExploitBot:
    """The baseline plus a capped, model-based deviation at each decision."""

    def __init__(self, baseline, model, profiles, priors, ranges, population=None, cap=0.2, margin=0.1):
        self.baseline = baseline
        self.model = model
        self.population = population
        self.profiles = profiles
        self.priors = priors
        self.ranges = ranges
        self.cap = cap
        self.margin = margin
        self.deviations = 0
        self.decisions = 0
        self.reset(np.random.default_rng(0))

    def reset(self, rng):
        self.baseline.reset(rng)
        self.reads = {}
        self.seen = 0

    @property
    def strength(self):
        return self.baseline.strength

    def act(self, spot):
        verb, amount, info = self.baseline.decide(spot)
        self.decisions += 1
        options = self.neighbors(spot, verb, amount, info["u"])
        if len(options) == 1:
            return verb, amount
        self.update_reads(spot)
        u = info["u"]
        responses = self.responses(spot, options)
        evs = []
        for option_verb, option_amount in options:
            if option_verb == "f":
                evs.append(0.0)
            elif option_verb == "cc":
                evs.append(self.passive_ev(spot, u))
            else:
                evs.append(self.raise_ev(spot, u, option_amount, responses[option_amount]))
        best = int(np.argmax(evs))
        if best != 0 and evs[best] - evs[0] > self.margin * spot.pot + 30:
            self.deviations += 1
            return options[best]
        return verb, amount

    def neighbors(self, spot, verb, amount, u):
        """The baseline action first, then the few alternatives the layer may switch to."""
        options = [(verb, amount)]
        if verb == "f":
            options.append(("cc", 0))
        elif verb == "cc" and spot.facing():
            options.append(("f", 0))
            if spot.can_raise and u >= VALUE_RAISE_FROM:
                options.append(("cbr", raise_target(spot, MEDIUM)))
        elif verb == "cc":
            if spot.can_raise:
                options.append(("cbr", raise_target(spot, SMALL)))
                options.append(("cbr", raise_target(spot, MEDIUM)))
        else:
            options.append(("cc", 0))
            for size in (SMALL, MEDIUM, LARGE):
                target = raise_target(spot, size)
                if target != amount:
                    options.append(("cbr", target))
        unique = []
        for option in options:
            if option not in unique:
                unique.append(option)
        return unique

    def profile_at(self, spot, seat):
        return self.profiles.get(spot.hand.players[seat])

    def bluff_of(self, spot, seat):
        profile = self.profile_at(spot, seat)
        if profile is None or self.population is None:
            return float(np.clip(self.priors["rates"]["river_bluff"], 0.05, 0.5))
        return bluff_share(profile, self.priors)

    def predict(self, rows, profiles):
        p = self.model.predict(rows, profiles)
        if self.population is None:
            return p
        base = self.population.predict(rows, profiles)
        p = np.clip(p, np.clip(base - self.cap, 0.0, None), base + self.cap)
        return p / p.sum(axis=1, keepdims=True)

    def update_reads(self, spot):
        """Narrow each opponent's range with every action they've taken since the last look."""
        rows, _ = walk(spot.hand)
        me = spot.hand.players[spot.seat]
        pending = [r for r in rows[self.seen :] if r["player"] != me]
        self.seen = len(rows)
        if not pending:
            return
        seats = [spot.hand.players.index(r["player"]) for r in pending]
        probs = self.predict(pending, [self.profile_at(spot, s) for s in seats])
        for row, seat, p in zip(pending, seats, probs):
            regions = action_regions(p, row["to_call"] > 0, True, self.bluff_of(spot, seat))
            choice = choice_of_label(row["label"])
            self.reads[seat] = self.ranges.narrow(row["street"], self.read(seat), regions[choice])

    def read(self, seat):
        if seat not in self.reads:
            self.reads[seat] = self.ranges.everything()
        return self.reads[seat]

    def win_vs(self, street, u, mask):
        return self.strength.win_against(street, u, self.ranges.paths[mask, street])

    def responders(self, spot):
        n = len(spot.hand.players)
        order = [(spot.seat + k) % n for k in range(1, n)]
        return [j for j in order if j in spot.live and spot.stacks[j] > 0]

    def responses(self, spot, options):
        """Each opponent's predicted reply to each raise (earlier repliers assumed to fold)."""
        rows = []
        owners = []
        for verb, amount in options:
            if verb != "cbr":
                continue
            before = [f"p{spot.seat + 1} cbr {amount}"]
            for seat in self.responders(spot):
                rows.append(spot.probe(before, seat))
                owners.append((amount, seat))
                before = before + [f"p{seat + 1} f"]
        out = {amount: [] for verb, amount in options if verb == "cbr"}
        if rows:
            probs = self.predict(rows, [self.profile_at(spot, seat) for _, seat in owners])
            for (amount, seat), p in zip(owners, probs):
                out[amount].append((seat, p))
        return out

    def realize(self, street):
        if street == 3:
            return 1.0
        return REALIZE

    def passive_ev(self, spot, u):
        share = 1.0
        for seat in spot.live:
            if seat != spot.seat:
                share *= self.win_vs(spot.street, u, self.read(seat))
        return self.realize(spot.street) * share * (spot.pot + spot.to_call) - spot.to_call

    def raise_ev(self, spot, u, amount, replies):
        cost = amount - spot.bet
        if not replies:
            return self.passive_ev(spot, u)
        street = spot.street
        everyone_folds = 1.0
        nobody_raises = 1.0
        caller = None
        raiser = None
        for seat, p in replies:
            fold = float(p[FOLD])
            raise_share = float(p[SMALL:].sum())
            call = max(0.0, 1.0 - fold - raise_share)
            everyone_folds *= fold
            nobody_raises *= 1.0 - raise_share
            if caller is None or call > caller[2]:
                caller = (seat, p, call)
            if raiser is None or raise_share > raiser[2]:
                raiser = (seat, p, raise_share)
        someone_raises = 1.0 - nobody_raises
        calls = max(0.0, 1.0 - everyone_folds - someone_raises)
        realize = self.realize(street)
        win_call = self.win_vs(street, u, self.continuing(spot, caller, ["cc"]))
        win_raise = self.win_vs(street, u, self.continuing(spot, raiser, [SMALL, MEDIUM, LARGE]))
        called = realize * win_call * (spot.pot + 2 * cost) - cost
        reraised = max(-cost, realize * win_raise * (spot.pot + 6 * cost) - 3 * cost)
        return everyone_folds * spot.pot + calls * called + someone_raises * reraised

    def continuing(self, spot, reply, choices):
        seat, p, _ = reply
        regions = action_regions(p, True, True, self.bluff_of(spot, seat))
        intervals = []
        for choice in choices:
            intervals += regions[choice]
        return self.ranges.select(spot.street, self.read(seat), intervals)


def profiles_from(dec, min_hands):
    """Each player's latest history counts (overall and per situation) from a decisions table."""
    keep = dec[dec["player_total_hands"] >= min_hands]
    keep = keep.sort_values("start_s", kind="stable")
    last = keep.groupby("player_id").tail(1).set_index("player_id")
    by_context = keep.groupby(["player_id", "context"]).tail(1)
    overall_columns = [f"h_{f}" for f in OVERALL_FIELDS]
    context_columns = [f"hc_{a}" for a in CONTEXT_ACTIONS]
    profiles = {}
    for pid, row in last.iterrows():
        table = np.zeros((8, len(CONTEXT_ACTIONS)))
        mine = by_context[by_context["player_id"] == pid]
        for context, counts in zip(mine["context"], mine[context_columns].to_numpy()):
            table[int(context)] = counts
        overall = {c: float(row[c]) for c in overall_columns}
        profiles[pid] = Profile(pid, overall, table)
    return profiles
