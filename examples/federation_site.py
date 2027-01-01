"""Serve one lab reference under a site-controlled SSH forced command.

The SSH administrator fixes every argument, including the authenticated
principal. Never expand SSH_ORIGINAL_COMMAND into arguments or a shell.
Grant administration stays in a separate, operator-only Python session.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from chemrefine import federation
from chemrefine.errors import ChemRefineError


def main(argv: list[str] | None = None) -> int:
    """Serve an authenticated binary channel. Keep stdout reserved for the protocol."""
    if os.environ.get("SSH_ORIGINAL_COMMAND") != "chemrefine-federation-v1":
        print("Expected the fixed ChemRefine federation command.", file=sys.stderr)
        return 2
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--institution", required=True)
    parser.add_argument("--principal", required=True)
    parser.add_argument("--service", required=True)
    parser.add_argument("--reference-run", required=True)
    parser.add_argument(
        "--allow-submit",
        action="store_true",
        help="Operator opt-in. Both service and member grants must also allow submission.",
    )
    args = parser.parse_args(argv)
    if not args.ledger.is_absolute():
        parser.error("The ledger path must be absolute.")
    try:
        publication = federation.Publication.water(args.service, args.reference_run)
        site = federation.Institution(
            args.institution,
            federation.Ledger(args.ledger),
            (publication,),
            allow_submit=args.allow_submit,
        )
        site.serve(args.principal)
    except (ChemRefineError, OSError, ValueError):
        print("The federation service could not open this session.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
