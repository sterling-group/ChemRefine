"""Compare a trusted provider registry export offline. No probes or submissions."""

from __future__ import annotations

import argparse
from pathlib import Path

from chemrefine.broker import ResourceBroker, ResourceRequirements
from chemrefine.providers import ProviderRegistry


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registry", type=Path, help="JSON export from provider discovery")
    parser.add_argument("--engine", default="pyscf")
    parser.add_argument("--cpus", type=int, default=4)
    parser.add_argument("--memory-gb", type=int, default=8)
    parser.add_argument("--qualified", action="store_true", help="require CPU water evidence")
    args = parser.parse_args(argv)

    try:
        registry = ProviderRegistry.model_validate_json(args.registry.read_bytes())
    except (OSError, ValueError):
        parser.error("expected a readable ChemRefine provider registry JSON file")
    try:
        request = ResourceRequirements(
            engine=args.engine, cpus=args.cpus, memory_gb=args.memory_gb, qualified=args.qualified
        )
    except ValueError:
        parser.error("check the engine, CPU count, memory and qualification scope")
    ResourceBroker(registry).find(request).show()


if __name__ == "__main__":
    main()
