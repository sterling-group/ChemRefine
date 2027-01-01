"""Preview a bundled water request, submit it once with --run or reopen it using --id."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import chemrefine as cr


def main() -> None:
    """Keep review and recovery usable without creating another calculation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "operation",
        nargs="?",
        default="energy",
        choices=("energy", "gradient", "optimize", "frequencies"),
    )
    parser.add_argument("--xyz", type=Path, help="An isolated XYZ molecule, in angstrom")
    parser.add_argument("--charge", type=int, default=0)
    parser.add_argument("--multiplicity", type=int, default=1)
    parser.add_argument("--provider", default="here", help="Saved target or pool")
    parser.add_argument("--cpus", type=int, default=4)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--run", action="store_true", help="Submit one new job instead of previewing"
    )
    action.add_argument("--id", help="Retrieve an existing calculation by its original ID")
    args = parser.parse_args()
    if args.id:
        job = cr.job(args.id)
        if job.calculation is None:
            parser.error("Choose a molecular calculation ID.")
    else:
        xyz = args.xyz or cr.water_reference().with_name("step1.xyz")
        request = cr.calculation(
            args.operation,
            xyz,
            engine="pyscf",
            method="PBE",
            basis="def2-SVP",
            charge=args.charge,
            multiplicity=args.multiplicity,
        )
        plan = request.plan(provider=args.provider, cpus=args.cpus)
        plan.show()
        if not args.run:
            return
        print("Save this ID for recovery", plan.id, flush=True)
        job = plan.submit()
    result = job.result()
    if isinstance(result, cr.CalculationResult):
        print(json.dumps(result.to_dict(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
