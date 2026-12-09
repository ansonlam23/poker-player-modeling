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


def cmd_ids(args):
    from pokermodel import ids

    result = ids.analyze()
    print(ids.markdown_table(result))
    print(f"IDs on 2+ sites: {result['ids_on_2plus_sites']} of {result['total_ids']}")


def build_parser():
    parser = argparse.ArgumentParser(prog="pokermodel")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ids", help="are the anonymized player IDs consistent?")
    p.set_defaults(func=cmd_ids)

    p = sub.add_parser("exp1", help="population vs player-aware action prediction")
    p.add_argument("--only", nargs="*", default=["PS-2009-07-01_2009-07-23_25NLH"], help="substrings of built folder names")
    p.add_argument("--name", default="ps25")
    p.add_argument("--max-train", type=int, default=1_500_000)
    p.add_argument("--skip-logreg", action="store_true")
    p.set_defaults(func=cmd_exp1)

    p = sub.add_parser("build", help="parse downloaded groups into decision tables")
    p.add_argument("--only", nargs="*", help="substrings of folder names, e.g. PS- 25NLH")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--sample-pct", type=int, default=20, help="share of hands whose decisions are kept")
    p.add_argument("--keep-parts", action="store_true", help="keep the per-file cache after assembling")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--assemble-only", action="store_true")
    p.set_defaults(func=cmd_build)

    p = sub.add_parser("download", help="fetch HandHQ files from the Zenodo zip")
    p.add_argument("--list", action="store_true", help="show the site/stake folders and sizes")
    p.add_argument("--only", nargs="*", help="substrings of folder names to fetch, e.g. PS- 25NLH")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--refresh-index", action="store_true")
    p.set_defaults(func=cmd_download)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
