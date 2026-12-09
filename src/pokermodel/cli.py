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
        if not args.assemble_only:
            build.parse_group(group, workers=args.workers, pct=args.sample_pct)
        build.assemble(group)


def build_parser():
    parser = argparse.ArgumentParser(prog="pokermodel")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build", help="parse downloaded groups into decision tables")
    p.add_argument("--only", nargs="*", help="substrings of folder names, e.g. PS- 25NLH")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--sample-pct", type=int, default=25, help="share of hands whose decisions are kept")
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
