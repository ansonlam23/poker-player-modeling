"""Command line entry point: `pokermodel <command>`."""

import argparse

from pokermodel import download


def cmd_download(args):
    files = download.load_index(refresh=args.refresh_index)
    groups = download.list_groups(files)
    if args.list:
        for name, (count, packed, unpacked) in sorted(groups.items()):
            print(f"{name:45s} {count:6d} files {packed / 1e9:6.2f} GB zipped {unpacked / 1e9:6.2f} GB raw")
        return
    wanted = sorted(groups)
    if args.only:
        wanted = [g for g in wanted if any(part in g for part in args.only)]
    for group in wanted:
        download.download_group(files, group, workers=args.workers)


def matching_groups(only):
    groups = download.downloaded_groups()
    if only:
        groups = [g for g in groups if any(part in g for part in only)]
    return groups


def cmd_build(args):
    from pokermodel import build

    for group in matching_groups(args.only):
        if (build.PROCESSED / group / "decisions.parquet").exists() and not args.rebuild:
            print(f"{group}: already built")
            continue
        if not args.assemble_only:
            build.parse_group(group, workers=args.workers, pct=args.sample_pct)
        build.assemble(group)
        if not args.keep_parts:
            build.drop_parts(group)


def cmd_exp1(args):
    from pokermodel import exp1

    groups = matching_groups(args.only)
    exp1.run(groups, args.name, max_train=args.max_train, with_logreg=not args.skip_logreg)


def cmd_showdowns(args):
    from pokermodel import showdowns

    showdowns.extract(workers=args.workers)


def cmd_exp4(args):
    from pokermodel import exp4

    opponents = None
    if args.opponents:
        opponents = args.opponents.split(",")
    exp4.run(args.name, matches=args.matches, deals=args.deals, seed=args.seed, workers=args.workers, opponents=opponents)


def cmd_ranges(args):
    from pokermodel import rangefit

    if args.check:
        rangefit.check(n_hands=args.hands)
        return
    rangefit.fit_side(args.side, n_hands=args.hands, iterations=args.iterations)


def cmd_ids(args):
    from pokermodel import ids

    result = ids.analyze()
    print(ids.markdown_table(result))
    print(f"IDs on 2+ sites: {result['ids_on_2plus_sites']} of {result['total_ids']}")


def cmd_replay(args):
    from pokermodel import replay

    pred, board = replay.run(args.model, args.recent)
    # names stay in the local report; the terminal only gets totals
    total = len(pred)
    pop = pred["population_loss"].mean()
    aware = pred["player_loss"].mean()
    print(f"{pred['uid'].nunique()} hands, {total} decisions, {len(board)} players")
    print(f"log loss: population {pop:.3f}, player-aware {aware:.3f} ({100 * (pop - aware) / pop:+.1f}%)")
    print(f"wrote {replay.OUT}/report.md, scoreboard.csv, predictions.csv")


def cmd_sim(args):
    from pokermodel import sim

    if args.build_pool or not sim.pool_path(args.pool).exists():
        groups = matching_groups(args.only)
        profiles = sim.build_pool(args.pool, groups)
        print(f"clone pool: {len(profiles)} players")
    out = sim.run(args.name, args.model, args.pool, sessions=args.sessions, hands=args.hands, seed=args.seed, workers=args.workers)
    for variant, e in out["winrates"].items():
        print(f"{variant:20s} {e['bb_per_100']:+7.2f} bb/100  [{e['low']:+.2f}, {e['high']:+.2f}]")
    for pair, e in out["differences"].items():
        verdict = "not significant"
        if e["significant"]:
            verdict = "significant"
        print(f"{pair:42s} {e['bb_per_100']:+7.2f} bb/100  [{e['low']:+.2f}, {e['high']:+.2f}]  {verdict}")


def cmd_exp3(args):
    from pokermodel import exp3

    if args.fit or not exp3.BUNDLE.exists():
        exp3.build_bundle(exp3.headsup_groups(), max_train=args.max_train)
    if args.fit_only:
        return
    out = exp3.run(
        args.name,
        matches=args.matches,
        deals=args.deals,
        seed=args.seed,
        workers=args.workers,
        batch=args.batch,
        opponents=args.opponents,
        lbr_matches=args.lbr_matches,
        safe=args.safe,
    )
    for opponent, e in out["opponents"].items():
        line = f"{opponent:10s} gto {e['winrates']['gto']['bb_per_100']:+7.1f}"
        for hero, d in e["versus_gto"].items():
            line += f" | {hero} {d['bb_per_100']:+6.1f} [{d['low']:+.1f}, {d['high']:+.1f}]"
        print(line)


def build_parser():
    parser = argparse.ArgumentParser(prog="pokermodel")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("replay", help="PokerNow logs: predicted vs actual actions per player (writes under data/)")
    p.add_argument("--model", default="ps25", help="which Experiment 1 run's models to use")
    p.add_argument("--recent", type=int, default=30, help="how many of the latest hands to write out in full")
    p.set_defaults(func=cmd_replay)

    p = sub.add_parser("sim", help="Experiment 2: baseline vs exploit bots against clones")
    p.add_argument("--name", default="ps25")
    p.add_argument("--model", default="ps25", help="Experiment 1 run whose models drive clones and hero")
    p.add_argument("--pool", default="ps25", help="name of the clone pool")
    p.add_argument("--only", nargs="*", default=["PS-2009-07-01_2009-07-23_25NLH"], help="folders the clone pool comes from")
    p.add_argument("--build-pool", action="store_true")
    p.add_argument("--sessions", type=int, default=300)
    p.add_argument("--hands", type=int, default=100, help="hands per session")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=None)
    p.set_defaults(func=cmd_sim)

    p = sub.add_parser("exp3", help="Experiment 3: heads-up GTO vs GTO plus reads")
    p.add_argument("--name", default="hu100")
    p.add_argument("--fit", action="store_true", help="refit the heads-up clone model and pick clones")
    p.add_argument("--fit-only", action="store_true")
    p.add_argument("--max-train", type=int, default=1_000_000)
    p.add_argument("--matches", type=int, default=4, help="matches per opponent and hero")
    p.add_argument("--deals", type=int, default=2500, help="deals per match (each is played twice)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--batch", type=int, default=None, help="blueprint checkpoint (default: the latest)")
    p.add_argument("--opponents", nargs="*", default=None)
    p.add_argument("--safe", action="store_true", help="reads heroes only shift between actions the blueprint plays")
    p.add_argument("--lbr-matches", type=int, default=8, help="local best response matches per checkpoint (0 skips it)")
    p.set_defaults(func=cmd_exp3)

    p = sub.add_parser("showdowns", help="heads-up hands with the cards players showed (writes under data/)")
    p.add_argument("--workers", type=int, default=2)
    p.set_defaults(func=cmd_showdowns)

    p = sub.add_parser("exp4", help="heads-up: GTO vs GTO plus a range read")
    p.add_argument("--name", default="hu100")
    p.add_argument("--matches", type=int, default=4)
    p.add_argument("--deals", type=int, default=2500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--opponents", default=None, help="comma-separated, default all")
    p.set_defaults(func=cmd_exp4)

    p = sub.add_parser("ranges", help="fit a range model on half the heads-up players (or --check it)")
    p.add_argument("--side", choices=["a", "b"], default="a", help="a: the hero's model, b: the clones'")
    p.add_argument("--hands", type=int, default=250_000)
    p.add_argument("--iterations", type=int, default=4)
    p.add_argument("--check", action="store_true", help="score the a model on b players' hands")
    p.set_defaults(func=cmd_ranges)

    p = sub.add_parser("ids", help="are the anonymized player IDs consistent?")
    p.set_defaults(func=cmd_ids)

    p = sub.add_parser("exp1", help="population vs player-aware action prediction")
    p.add_argument("--only", nargs="*", default=["PS-2009-07-01_2009-07-23_25NLH"], help="built folders whose name contains any of these")
    p.add_argument("--name", default="ps25")
    p.add_argument("--max-train", type=int, default=1_500_000)
    p.add_argument("--skip-logreg", action="store_true")
    p.set_defaults(func=cmd_exp1)

    p = sub.add_parser("build", help="parse downloaded groups into decision tables")
    p.add_argument("--only", nargs="*", help="keep folders whose name contains any of these, e.g. PS-2009-07-01_2009-07-23_25NLH")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--sample-pct", type=int, default=20, help="share of hands whose decisions are kept")
    p.add_argument("--keep-parts", action="store_true", help="keep the per-file cache after assembling")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--assemble-only", action="store_true")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("download", help="fetch HandHQ files from the Zenodo zip")
    p.add_argument("--list", action="store_true", help="show the site/stake folders and sizes")
    p.add_argument("--only", nargs="*", help="fetch folders whose name contains any of these, e.g. PS-2009-07-01_2009-07-23_25NLH")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--refresh-index", action="store_true")
    p.set_defaults(func=cmd_download)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
