"""Read PokerNow CSV logs into `Hand`s.

A PokerNow log is a CSV of (entry, at, order) rows, newest first. Each hand
runs from '-- starting hand #N (id: ...)' to '-- ending hand #N --' and
becomes the same PHH-style `Hand` the HandHQ hands use (see hands.py), so
replay, features and models don't care which site a hand came from.

What the logs say, checked against stacks and PokerNow's own JSON export:
- 'calls X', 'bets X' and 'raises to X' all give the player's total for the
  street, which is what PHH's 'cbr X' means too.
- 'Player stacks' lists exactly the players dealt in. Anyone sitting out or
  waiting isn't on it, and everyone on it acts in every finished hand.
- 'Your hand is ...' is the downloader's hole cards. Everyone else's are known
  only if they show, at showdown or after the hand (extra["shown"]).
- 'Dead Small Blind' means nobody posts a small blind that hand, with no dead
  money. The big blind then goes first in the seat order with blinds
  [bb, 0, ...], the one layout where PokerKit acts in PokerNow's order (big
  blind last preflop, first after the flop). Index 1 isn't the big blind in
  those hands, so they carry extra["dead_small_blind"] = True.

Where PokerNow and PokerKit disagree, the hand follows PokerKit so it replays:
- A raise when everyone else is already all in becomes a call ('cc'), the
  only move PokerKit allows there. PokerNow hands the extra back anyway.
- When everyone else is all in for no more than the big blind, PokerNow skips
  the big blind's option but PokerKit waits for it, so we add their check.
- Players at a showdown who don't show get 'sm ????', as in the HandHQ hands.

Hands that can't be mapped cleanly (unfinished, a big blind all in for less
than the blind, run it twice, bomb pots, any line we don't recognize) are
skipped and counted. Check the local logs with
`uv run python -m pokermodel.pokernow --check`.
"""

import argparse
import csv
import glob
import json
import re
import warnings
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

from pokerkit import CheckingOrCalling, CompletionBettingOrRaisingTo, Folding

from pokermodel.hands import Hand, number_text, parse_action, posted_blind, to_pokerkit

LOGS = "data/pokernow/poker_now_log_*.csv"
EXPORTS = "data/pokernow/poker-now-hands-game-*.json"
CONFIG = "data/pokernow/players.json"
HOLDEM = "No Limit Texas Hold'em"

PLAYER = r'"(?P<name>.+?) @ (?P<id>[^"]+)"'
AMOUNT = r"(?P<amount>\d+(?:\.\d+)?)"
ALL_IN = r"(?P<all_in> and go all in)?"

START = re.compile(
    r"-- starting hand #(?P<number>\d+) \(id: (?P<hand_id>[^)]+)\)\s+(?P<variant>.+?) "
    r"\((?:dealer: " + PLAYER + r"|dead button)\) --"
)
END = re.compile(r"-- ending hand #\d+ --")
SEAT = re.compile(r"#(?P<seat>\d+) " + PLAYER + r" \(" + AMOUNT + r"\)")
BOARD = re.compile(r"(?:Flop|Turn|River): .*\[(?P<cards>[^\]]+)\]")
UNCALLED = re.compile(r"Uncalled bet of " + AMOUNT + r" returned to " + PLAYER)
BLIND_CHANGE = re.compile(r"The game's (?P<blind>small|big) blind was changed from \S+ to " + AMOUNT + r"\.")
TAGGED = re.compile(PLAYER)
MOVE = re.compile(PLAYER + r" (?P<move>.+)")

MOVES = {
    "small blind": re.compile(r"posts a small blind of " + AMOUNT + ALL_IN),
    "big blind": re.compile(r"posts a big blind of " + AMOUNT + ALL_IN),
    "straddle": re.compile(r"posts a straddle of " + AMOUNT + ALL_IN),
    "fold": re.compile(r"folds"),
    "check": re.compile(r"checks"),
    "call": re.compile(r"calls " + AMOUNT + ALL_IN),
    "bet": re.compile(r"bets " + AMOUNT + ALL_IN),
    "raise": re.compile(r"raises to " + AMOUNT + ALL_IN),
    "show": re.compile(r"shows a (?P<cards>.+)\."),
    "collect": re.compile(r"collected " + AMOUNT + r" from pot(?: with .*)?"),
}
POSTS = ("small blind", "big blind", "straddle")
SUITS = {"♠": "s", "♥": "h", "♦": "d", "♣": "c"}
DECISIONS = {Folding: "f", CheckingOrCalling: "cc", CompletionBettingOrRaisingTo: "cbr"}


class Skip(Exception):
    """A hand we can't map cleanly. The message is the reason and never holds a name."""


class Seat(NamedTuple):
    number: int
    name: str
    player_id: str
    stack: float


def load_logs(paths, config_path=CONFIG, skipped=None):
    """Hands from every log, sorted by start time.

    The optional config is {"hero": name, "aliases": {"other name": "canonical name"}}.
    Pass a Counter as `skipped` to see why hands were left out.
    """
    hero, aliases = read_config(config_path)
    hands = []
    for path in paths:
        hands.extend(parse_log(path, hero, aliases, skipped))
    hands.sort(key=lambda hand: hand.start)
    return hands


def parse_log(path, hero=None, aliases=None, skipped=None):
    """One Hand per played hand in a PokerNow log, in the order they were played."""
    hands = []
    for rows, hand, reason in read_log(path, hero, aliases):
        if hand is not None:
            hands.append(hand)
        elif skipped is not None:
            skipped[reason] += 1
    return hands


def read_config(path):
    """(hero, aliases) from the optional players.json, or (None, {}) without one."""
    path = Path(path)
    if not path.exists():
        return None, {}
    config = json.loads(path.read_text(encoding="utf-8"))
    return config.get("hero"), config.get("aliases", {})


def read_log(path, hero=None, aliases=None):
    """Yield (rows, hand, skip reason) for each hand in a log. hand is None when skipped."""
    game = Path(path).stem.removeprefix("poker_now_log_")
    table_blinds = {}
    for rows in split_hands(read_rows(path)):
        try:
            yield rows, parse_hand(game, rows, hero, aliases, table_blinds), None
        except Skip as skip:
            yield rows, None, str(skip)
        except Exception as error:
            # one misread hand shouldn't take the rest of the log down with it
            yield rows, None, f"error: {type(error).__name__}"
        track_blinds(rows, table_blinds)


def read_rows(path):
    """The log's (entry, at) pairs, oldest first."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    rows.sort(key=lambda row: int(row["order"]))
    return [(row["entry"].strip(), row["at"]) for row in rows]


def split_hands(rows):
    """Group rows by hand, each group running from its starting line up to the next hand's."""
    hands = []
    for entry, at in rows:
        if entry.startswith("-- starting hand"):
            hands.append([])
        if hands:
            hands[-1].append((entry, at))
    return hands


def split_at_end(rows):
    """(rows before the ending line, rows after it). The first is None if the hand never ended."""
    for i, (entry, at) in enumerate(rows):
        if END.fullmatch(entry):
            return rows[:i], rows[i + 1 :]
    return None, []


def track_blinds(rows, table_blinds):
    """Remember the table's blinds, for the odd blind posted all in for less."""
    for entry, at in rows:
        change = BLIND_CHANGE.fullmatch(entry)
        if change:
            table_blinds[change["blind"] + " blind"] = float(change["amount"])
        line = MOVE.fullmatch(entry)
        if line is None:
            continue
        for kind in ("small blind", "big blind"):
            post = MOVES[kind].fullmatch(line["move"])
            if post and not post["all_in"]:
                table_blinds[kind] = float(post["amount"])


def parse_hand(game, rows, hero=None, aliases=None, table_blinds=None):
    """One hand's log rows -> Hand. Raises Skip for hands we can't map cleanly."""
    aliases = aliases or {}
    table_blinds = table_blinds or {}
    header, started = rows[0]
    heading = START.fullmatch(header)
    if heading is None:
        raise Skip(unknown_line(header))
    if heading["variant"] != HOLDEM:
        raise Skip("not no-limit hold'em")
    body, tail = split_at_end(rows[1:])
    if body is None:
        raise Skip("unfinished")

    posts = find_posts(body)
    if "big blind" not in posts:
        raise Skip("no big blind")
    big_id, big_posted, _ = posts["big blind"]
    small_id = None
    if "small blind" in posts:
        small_id = posts["small blind"][0]
    order = seat_order(read_seats(body), heading["id"], small_id, big_id)
    ids = [seat.player_id for seat in order]
    n = len(order)

    posted = [0.0] * n
    for kind, (player_id, amount, all_in) in posts.items():
        posted[ids.index(player_id)] = nominal_blind(kind, amount, all_in, table_blinds)
    big_blind = posted[ids.index(big_id)]
    if big_posted < big_blind:
        # PokerNow still makes everyone call the full blind, but PokerKit's bet
        # to match is the most anyone actually put in, so the calls can't line up
        raise Skip("big blind all in for less than the blind")
    blinds = list(posted)
    if n == 2:
        # heads-up PHH still lists [sb, bb] and PokerKit posts them reversed
        blinds.reverse()

    reader = HandReader(ids, [seat.stack for seat in order])
    for entry, _ in body:
        reader.read(entry)
    reader.finish()
    for entry, _ in tail:
        reader.read_after(entry)
    if sum(reader.put_in) != sum(reader.winnings):
        raise Skip("pot doesn't add up")

    names = [aliases.get(seat.name, seat.name) for seat in order]
    hero_index = None
    if hero in names:
        hero_index = names.index(hero)
    deals = []
    for i in range(n):
        hole = "????"
        if i == hero_index and reader.hole_cards:
            hole = reader.hole_cards
        deals.append(f"d dh p{i + 1} {hole}")

    return Hand(
        uid=f"{game}:{heading['hand_id']}",
        source="pokernow",
        group=game,
        table=game,
        start=datetime.fromisoformat(started).replace(tzinfo=None),
        players=names,
        stacks=[seat.stack for seat in order],
        blinds=blinds,
        antes=[0.0] * n,
        big_blind=big_blind,
        actions=deals + reader.actions,
        min_bet=big_blind,
        winnings=reader.winnings,
        extra={
            "ids": ids,
            "hero": hero_index,
            "seats": [seat.number for seat in order],
            "number": int(heading["number"]),
            "dead_small_blind": small_id is None,
            "shown": reader.shown,
        },
    )


def find_posts(body):
    """{kind: (player id, amount, all in)} for the blinds and straddle posted."""
    posts = {}
    for entry, at in body:
        line = MOVE.fullmatch(entry)
        if line is None:
            continue
        for kind in POSTS:
            post = MOVES[kind].fullmatch(line["move"])
            if post:
                if kind in posts:
                    raise Skip(f"two {kind}s")
                posts[kind] = (line["id"], float(post["amount"]), bool(post["all_in"]))
    return posts


def nominal_blind(kind, amount, all_in, table_blinds):
    """The blind as the game sets it. A short stack can post less, and PokerKit caps that itself."""
    if all_in and kind in table_blinds:
        return max(amount, table_blinds[kind])
    return amount


def read_seats(body):
    for entry, at in body:
        if entry.startswith("Player stacks:"):
            seats = []
            for seat in SEAT.finditer(entry):
                seats.append(Seat(int(seat["seat"]), seat["name"], seat["id"], float(seat["amount"])))
            seats.sort()
            return seats
    raise Skip("no stacks line")


def seat_order(seats, dealer, small_blind, big_blind):
    """The seats rotated into PHH order: small blind first, button last.

    The big blind goes first instead when nobody posts a small blind, and
    heads-up, where PHH puts the big blind first and the button second.
    """
    ids = [seat.player_id for seat in seats]
    first = small_blind
    if first is None or len(seats) == 2:
        first = big_blind
    if first not in ids or big_blind not in ids:
        raise Skip("blind from a player not dealt in")
    k = ids.index(first)
    order = seats[k:] + seats[:k]
    if dealer is not None and order[-1].player_id != dealer:
        raise Skip("blinds don't follow the button")
    if len(order) > 2 and small_blind is not None and order[1].player_id != big_blind:
        raise Skip("blinds don't follow the button")
    return order


def unknown_line(entry):
    """Name a line we can't map without repeating it, since lines hold player names."""
    text = entry.lower()
    if "run it twice" in text or "second run" in text:
        return "run it twice"
    if "bomb pot" in text:
        return "bomb pot"
    return "unrecognized line"


def cards(text):
    """'10♠, J♥' -> 'TsJh'."""
    out = []
    for card in text.split(","):
        card = card.strip()
        out.append(card[:-1].replace("10", "T") + SUITS[card[-1]])
    return "".join(out)


class HandReader:
    """Walks one hand's lines, writing PHH actions and keeping the chips straight.

    Every amount is checked against the stacks as it goes (an all-in has to
    empty the stack, a call has to match the bet), so a hand that comes out
    of here adds up.
    """

    def __init__(self, ids, stacks):
        n = len(ids)
        self.index = {player_id: i for i, player_id in enumerate(ids)}
        self.stacks = list(stacks)
        self.behind = list(stacks)
        self.blinds = [0.0] * n
        self.put_in = [0.0] * n
        self.winnings = [0.0] * n
        self.folded = set()
        self.face_up = set()
        self.shown = {}
        self.hole_cards = None
        self.actions = []
        self.preflop = True
        self.new_street()

    def new_street(self):
        self.street = [0.0] * len(self.stacks)
        self.acted = set()
        self.raised = False

    def read(self, entry):
        if entry.startswith(("Player stacks:", "The player ", "The game's ")):
            return
        if entry == "Dead Small Blind":
            return
        if entry.startswith("Your hand is "):
            self.hole_cards = cards(entry.removeprefix("Your hand is "))
            return
        board = BOARD.fullmatch(entry)
        if board:
            self.big_blind_option()
            # once nobody can bet any more, PokerKit holds a showdown before
            # each card that's still to come
            if len(self.live()) > 1 and len(self.with_chips()) < 2:
                self.show_unknown()
            self.actions.append(f"d db {cards(board['cards'])}")
            self.preflop = False
            self.new_street()
            return
        uncalled = UNCALLED.fullmatch(entry)
        if uncalled:
            self.give_back(self.player(uncalled["id"]), float(uncalled["amount"]))
            return
        line = MOVE.fullmatch(entry)
        if line is None:
            raise Skip(unknown_line(entry))
        i = self.player(line["id"])
        for kind, pattern in MOVES.items():
            move = pattern.fullmatch(line["move"])
            if move:
                self.play(kind, i, move)
                return
        raise Skip(unknown_line(entry))

    def read_after(self, entry):
        """After the hand ends anyone can still show, folded or not."""
        line = MOVE.fullmatch(entry)
        if line is None or line["id"] not in self.index:
            return
        move = MOVES["show"].fullmatch(line["move"])
        if move:
            self.add_shown(self.index[line["id"]], cards(move["cards"]))

    def player(self, player_id):
        if player_id not in self.index:
            raise Skip("line from a player not dealt in")
        return self.index[player_id]

    def play(self, kind, i, move):
        if kind in POSTS:
            self.blinds[i] = float(move["amount"])
            self.put(i, float(move["amount"]), move["all_in"])
        elif kind == "fold":
            self.folded.add(i)
            self.act(i, "f")
        elif kind == "check":
            if self.street[i] != max(self.street):
                raise Skip("check facing a bet")
            self.act(i, "cc")
        elif kind == "call":
            self.call(i, float(move["amount"]), move["all_in"])
        elif kind in ("bet", "raise"):
            self.raise_to(i, float(move["amount"]), move["all_in"])
        elif kind == "show":
            self.show(i, cards(move["cards"]))
        elif kind == "collect":
            self.winnings[i] += float(move["amount"])

    def act(self, i, action):
        self.actions.append(f"p{i + 1} {action}")
        self.acted.add(i)

    def call(self, i, total, all_in):
        # a call matches the bet, or is everything the caller has left
        if total != min(max(self.street), self.street[i] + self.behind[i]):
            raise Skip("call doesn't match the bet")
        self.put(i, total, all_in)
        self.act(i, "cc")

    def raise_to(self, i, total, all_in):
        if total <= max(self.street):
            raise Skip("raise doesn't raise")
        bet_to_match = max(self.street)
        self.put(i, total, all_in)
        if self.can_call_more(i, bet_to_match):
            self.act(i, f"cbr {number_text(total)}")
            self.raised = True
        else:
            # PokerNow lets you raise when everyone else is already all in and
            # hands the extra back; PokerKit only allows the call it amounts to
            self.act(i, "cc")

    def can_call_more(self, i, bet_to_match):
        """Whether anyone besides i could put in more than the current bet."""
        for j in self.live():
            if j != i and self.street[j] + self.behind[j] > bet_to_match:
                return True
        return False

    def put(self, i, total, all_in):
        """Player i brings their chips for this street up to `total`."""
        more = total - self.street[i]
        if more <= 0 or more > self.behind[i]:
            raise Skip("amounts don't add up")
        self.behind[i] -= more
        self.put_in[i] += more
        self.street[i] = total
        if bool(all_in) != (self.behind[i] == 0):
            raise Skip("all-in doesn't match the stack")

    def give_back(self, i, amount):
        self.behind[i] += amount
        self.put_in[i] -= amount
        self.street[i] -= amount

    def live(self):
        return [i for i in self.index.values() if i not in self.folded]

    def with_chips(self):
        return [i for i in self.live() if self.behind[i]]

    def big_blind_option(self):
        """Add the big blind's check PokerKit waits for and PokerNow skips.

        Called once the preflop betting is over. When nobody raised and
        everyone else is all in for no more than the big blind, PokerNow moves
        straight on, but PokerKit still gives the big blind (or straddler)
        the option and waits for them to check.
        """
        option = max(self.index.values(), key=lambda j: (self.blinds[j], j))
        if not self.preflop or self.raised or option in self.acted or option in self.folded:
            return
        if len(self.live()) < 2 or not self.behind[option] or self.street[option] < max(self.street):
            return
        # PokerKit leaves them out from the start when nobody else could bet past the blind
        if max(self.stacks[j] for j in self.index.values() if j != option) <= self.blinds[option]:
            return
        self.act(option, "cc")

    def show(self, i, shown):
        self.add_shown(i, shown)
        # only a showdown is a PHH show; PokerKit has no show once everyone else folded
        if i not in self.folded and len(self.live()) > 1:
            self.big_blind_option()
            self.actions.append(f"p{i + 1} sm {shown}")
            self.face_up.add(i)

    def show_unknown(self):
        """Everyone at a showdown has to show or muck in PHH; cards nobody showed are '????'."""
        for i in self.live():
            if i not in self.face_up:
                self.actions.append(f"p{i + 1} sm ????")

    def finish(self):
        if len(self.live()) > 1:
            self.show_unknown()

    def add_shown(self, i, shown):
        # people can show one card, then the other
        known = self.shown.get(i, "")
        for k in range(0, len(shown), 2):
            if shown[k : k + 2] not in known:
                known += shown[k : k + 2]
        self.shown[i] = known


def replay(hand):
    """Replay a hand through PokerKit and return (exact, ending stacks).

    When an action doesn't fit, PokerKit's `state_actions` quietly checks,
    calls or folds for whoever is due and tries again, so getting through
    without an error isn't enough. `exact` means every decision PokerKit made
    is the one in hand.actions, with the same amounts.
    """
    state = None
    lowest = list(hand.stacks)
    with warnings.catch_warnings():
        # PokerKit warns about folds that could have checked; people do that
        warnings.simplefilter("ignore")
        for state, action in to_pokerkit(hand).state_actions:
            lowest = [min(low, float(stack)) for low, stack in zip(lowest, state.stacks)]

    expected = []
    for action in hand.actions:
        verb, actor, arg = parse_action(action)
        if verb == "cbr":
            expected.append((verb, actor, float(arg)))
        elif verb in ("f", "cc"):
            expected.append((verb, actor, None))
    done = []
    for operation in state.operations:
        verb = DECISIONS.get(type(operation))
        if verb == "cbr":
            done.append((verb, operation.player_index, float(operation.amount)))
        elif verb is not None:
            done.append((verb, operation.player_index, None))

    # chips only leave a stack during the betting and come back when the pot
    # is paid, so each stack's low point says what that player put in
    put_in = [start - low for start, low in zip(hand.stacks, lowest)]
    back = uncalled(put_in)
    ending = []
    for i, start in enumerate(hand.stacks):
        ending.append(start - put_in[i] + back[i] + hand.winnings[i])
    return done == expected, ending


def uncalled(put_in):
    """What goes back to the biggest bettor when nobody matched all of it."""
    back = [0.0] * len(put_in)
    ranked = sorted(put_in)
    back[put_in.index(ranked[-1])] = ranked[-1] - ranked[-2]
    return back


def joined_or_left(earlier, later):
    """Ids that joined or quit between two hands, whose stacks can change outside any hand."""
    _, between = split_at_end(earlier[1:])
    for row in later:
        if row[0].startswith("Player stacks:"):
            break
        between.append(row)
    ids = set()
    for entry, _ in between:
        if entry.startswith("The player "):
            ids.add(TAGGED.search(entry)["id"])
    return ids


def reconcile(parsed, ending):
    """Compare ending stacks with the next hand's starting stacks, for one log.

    `parsed` is [(rows, hand)] in log order and `ending` maps uid -> stacks.
    """
    counts = Counter()
    for (rows, hand), (next_rows, next_hand) in zip(parsed, parsed[1:]):
        if next_hand.extra["number"] != hand.extra["number"] + 1 or hand.uid not in ending:
            continue
        starting = dict(zip(next_hand.extra["ids"], next_hand.stacks))
        moved = joined_or_left(rows, next_rows)
        for player_id, stack in zip(hand.extra["ids"], ending[hand.uid]):
            if player_id not in starting:
                continue
            if player_id in moved:
                counts["joined or left"] += 1
            elif stack == starting[player_id]:
                counts["match"] += 1
            else:
                counts["differ"] += 1
    return counts


def compare_with_export(hands, path):
    """Count hands that agree with PokerNow's own JSON export of the same game."""
    with open(path, encoding="utf-8") as fh:
        export = json.load(fh)
    ours = {hand.uid: hand for hand in hands}
    counts = Counter()
    for record in export["hands"]:
        hand = ours.get(f"{export['gameId']}:{record['id']}")
        if hand is None:
            counts["not parsed"] += 1
            continue
        counts["compared"] += 1
        differences = export_differences(hand, record)
        if not differences:
            counts["agree"] += 1
        for field in differences:
            counts[f"{field} differ"] += 1
    return counts


def export_differences(hand, record):
    """Which parts of a hand disagree with PokerNow's JSON record of it. Seats stand in for names."""
    seats = hand.extra["seats"]
    differences = []

    stacks = {player["seat"]: player["stack"] for player in record["players"]}
    if stacks != dict(zip(seats, hand.stacks)):
        differences.append("stacks")
    if not button_matches(record["dealerSeat"], seats):
        differences.append("button")

    known = {player["seat"]: "".join(player["hand"]) for player in record["players"] if player.get("hand")}
    ours = {seats[i]: shown for i, shown in hand.extra["shown"].items()}
    hero = hand.extra["hero"]
    if hero is not None:
        ours[seats[hero]] = parse_action(hand.actions[hero])[2]
    if known != ours:
        differences.append("shown cards")

    blinds = {}
    decisions = []
    board = []
    won = Counter()
    bet_to_match = 0
    for event in record["events"]:
        payload = event["payload"]
        kind = payload["type"]
        if kind in (2, 3):
            blinds[payload["seat"]] = payload["value"]
            bet_to_match = max(bet_to_match, payload["value"])
        elif kind in (7, 8) and payload["value"] > bet_to_match:
            # the export files a bet of exactly the big blind as a call (7)
            decisions.append((payload["seat"], "cbr", payload["value"]))
            bet_to_match = payload["value"]
        elif kind in (0, 7):
            decisions.append((payload["seat"], "cc", None))
        elif kind == 11:
            decisions.append((payload["seat"], "f", None))
        elif kind == 9:
            board.append("".join(payload["cards"]))
            bet_to_match = 0
        elif kind == 10:
            won[payload["seat"]] += payload["value"]

    our_blinds = {}
    for i, seat in enumerate(seats):
        if posted_blind(hand, i):
            our_blinds[seat] = min(posted_blind(hand, i), hand.stacks[i])
    if blinds != our_blinds:
        differences.append("blinds")

    our_decisions = []
    our_board = []
    for action in hand.actions:
        verb, actor, arg = parse_action(action)
        if verb == "cbr":
            our_decisions.append((seats[actor], verb, float(arg)))
        elif verb in ("f", "cc"):
            our_decisions.append((seats[actor], verb, None))
        elif verb == "db":
            our_board.append(arg)
    if decisions != our_decisions:
        differences.append("actions")
    if board != our_board:
        differences.append("board")

    our_won = {seats[i]: amount for i, amount in enumerate(hand.winnings) if amount}
    if {seat: amount for seat, amount in won.items() if amount} != our_won:
        differences.append("winnings")
    return differences


def button_matches(dealer_seat, seats):
    """The export's dealer is our last player, or with a dead button an empty seat just before the first."""
    if dealer_seat in seats:
        return dealer_seat == seats[-1]
    last, first = seats[-1], seats[0]
    if last < first:
        return last < dealer_seat < first
    return dealer_seat > last or dealer_seat < first


def check(paths, config_path=CONFIG, exports=()):
    """Parse every log, replay each hand and cross-check what we can. Returns counts only."""
    hero, aliases = read_config(config_path)
    report = Counter()
    stacks = Counter()
    agreement = Counter()
    hands = []
    for path in paths:
        parsed = []
        ending = {}
        for rows, hand, reason in read_log(path, hero, aliases):
            if hand is None:
                report[f"skipped: {reason}"] += 1
                continue
            report["parsed"] += 1
            parsed.append((rows, hand))
            hands.append(hand)
            try:
                exact, ending[hand.uid] = replay(hand)
            except Exception:
                continue
            report["replayed"] += 1
            if exact:
                report["replayed exactly"] += 1
        stacks.update(reconcile(parsed, ending))
    for path in exports:
        agreement.update(compare_with_export(hands, path))
    return report, stacks, agreement


def share(part, whole):
    if not whole:
        return f"{part}/{whole}"
    return f"{part}/{whole} ({100 * part / whole:.1f}%)"


def print_report(report, stacks, agreement, log_count, export_count):
    parsed = report["parsed"]
    skipped = {key.removeprefix("skipped: "): count for key, count in report.items() if key.startswith("skipped: ")}
    print(f"logs: {log_count}")
    print(f"hands parsed: {parsed}")
    print(f"hands skipped: {sum(skipped.values())}")
    for reason, count in sorted(skipped.items(), key=lambda item: -item[1]):
        print(f"  {reason}: {count}")
    print(f"PokerKit replay without errors: {share(report['replayed'], parsed)}")
    print(f"PokerKit replay with no decision filled in or changed: {share(report['replayed exactly'], parsed)}")
    compared = stacks["match"] + stacks["differ"]
    print(f"ending stacks matching the next hand's starting stacks: {share(stacks['match'], compared)} player-hands")
    print(f"  not compared, joined or left in between: {stacks['joined or left']}")
    if not export_count:
        print("JSON exports: none found")
        return
    print(f"hands agreeing with PokerNow's JSON export ({export_count} game): {share(agreement['agree'], agreement['compared'])}")
    print(f"  export hands we didn't parse: {agreement['not parsed']}")
    for key, count in sorted(agreement.items()):
        if key.endswith(" differ"):
            print(f"  {key}: {count}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m pokermodel.pokernow", description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="parse every log, replay it in PokerKit, print counts")
    parser.add_argument("--logs", default=LOGS, help="glob of PokerNow CSV logs")
    parser.add_argument("--exports", default=EXPORTS, help="glob of PokerNow JSON hand exports to compare with")
    parser.add_argument("--config", default=CONFIG, help="players.json with the hero and name aliases")
    args = parser.parse_args(argv)
    if not args.check:
        parser.print_help()
        return
    paths = sorted(glob.glob(args.logs))
    exports = sorted(glob.glob(args.exports))
    report, stacks, agreement = check(paths, args.config, exports)
    print_report(report, stacks, agreement, len(paths), len(exports))


if __name__ == "__main__":
    main()
