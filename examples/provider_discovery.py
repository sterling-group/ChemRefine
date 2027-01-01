"""List saved compute profiles. Only --live permits named worker probes."""

from __future__ import annotations

import argparse

import chemrefine as cr
from chemrefine.errors import ConfigError


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--live", nargs="+", metavar="PROFILE", help="inspect only these saved names or here"
    )
    parser.add_argument(
        "--run",
        nargs=2,
        action="append",
        default=[],
        metavar=("PROFILE", "RUN_ID"),
        help="check a collected water result for a named live profile (once per profile)",
    )
    parser.add_argument("--json", action="store_true", help="print the full registry as JSON")
    args = parser.parse_args(argv)
    runs = dict(args.run)
    if len(runs) != len(args.run):
        parser.error("supply only one --run per profile")
    if runs.keys() - set(args.live or ()):
        parser.error("each --run profile must be named in --live")

    try:
        if args.live:
            registry = cr.resources.discover(on=args.live, live=True, runs=runs)
        else:
            registry = cr.resources.discover()
    except ConfigError as exc:
        parser.error(str(exc))
    if args.json:
        print(registry.model_dump_json(indent=2))
    else:
        registry.show()


if __name__ == "__main__":
    main()
