"""Refuse to commit or push anything that would publish real hands.

Real hand data (HandHQ downloads, PokerNow logs, anything parsed from them)
lives under data/ and stays on this machine. This blocks those paths and file
types, and also any text that mentions a player name or PokerNow id found in
the local logs under data/pokernow/. The names are read at run time, so this
file itself never contains any.

    python3 scripts/check_private.py --staged    # pre-commit
    python3 scripts/check_private.py --tracked   # pre-push
"""

import csv
import glob
import re
import subprocess
import sys

BLOCKED_PATH = re.compile(r"(^|/)data/|\.(csv|phh|phhs|parquet|7z|zip)$", re.IGNORECASE)
PLAYER_TAG = re.compile(r'"(.+?) @ ([^"]+)"')


def git_lines(args):
    out = subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout
    return [line for line in out.splitlines() if line]


def private_strings():
    found = set()
    for path in glob.glob("data/pokernow/**/*.csv", recursive=True):
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.reader(fh):
                if not row:
                    continue
                for name, player_id in PLAYER_TAG.findall(row[0]):
                    # very short names ("MBZ") would match ordinary text
                    if len(name) >= 5:
                        found.add(name)
                    if len(player_id) >= 6:
                        found.add(player_id)
    return found


def file_text(path, staged):
    if staged:
        result = subprocess.run(["git", "show", f":{path}"], capture_output=True)
        data = result.stdout
    else:
        with open(path, "rb") as fh:
            data = fh.read()
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def main():
    staged = "--staged" in sys.argv
    if staged:
        paths = git_lines(["diff", "--cached", "--name-only", "--diff-filter=ACMR"])
    else:
        paths = git_lines(["ls-files"])

    problems = []
    for path in paths:
        if BLOCKED_PATH.search(path):
            problems.append(f"{path}: data file type or data/ path")

    secrets = private_strings()
    if secrets:
        for path in paths:
            text = file_text(path, staged)
            if text is None:
                continue
            hits = [s for s in secrets if s in text]
            if hits:
                problems.append(f"{path}: mentions {len(hits)} name(s)/id(s) from the local PokerNow logs")

    if problems:
        print("check_private: refusing, this would publish private hand data:")
        for p in problems:
            print("  " + p)
        sys.exit(1)


if __name__ == "__main__":
    main()
