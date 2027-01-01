"""Portable scientific inputs. A request contains values, never paths or execution settings."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self

from pydantic import ConfigDict, Field, model_validator

from chemrefine import io
from chemrefine import remote_wire as wire
from chemrefine.errors import ConfigError

if TYPE_CHECKING:
    from chemrefine import cluster, portable
    from chemrefine.broker import Offer, Offers
    from chemrefine.calculation_result import CalculationResult

Operation = Literal["energy", "gradient", "optimize", "frequencies"]
Vector = tuple[float, float, float]


class Molecule(wire.Record):
    """One isolated geometry in angstrom with a fixed atom order and electronic state."""

    model_config = ConfigDict(revalidate_instances="always")

    symbols: tuple[str, ...]
    positions_angstrom: tuple[Vector, ...]
    charge: int
    multiplicity: int = Field(ge=1)
    source_sha256: wire.Digest | None = None

    @model_validator(mode="after")
    def validate_geometry(self) -> Self:
        """Use the same finite-coordinate, element and spin checks for files and arrays."""
        from chemrefine.scientific.inputs import Frame

        frame = Frame(
            structure_id="0",
            source="molecule.xyz",
            source_index=0,
            source_digest=self.source_sha256 or "0" * 64,
            atom_ids=tuple(map(str, range(len(self.symbols)))),
            symbols=self.symbols,
            positions_angstrom=self.positions_angstrom,
        )
        frame.require_isolated(charge=self.charge, multiplicity=self.multiplicity)
        return self

    @classmethod
    def from_xyz(cls, text: str | bytes, *, charge: int, multiplicity: int) -> Self:
        """Parse one XYZ frame from text or bytes, preserving its original digest."""
        from chemrefine.scientific.inputs import iter_frames

        frames = iter_frames("molecule.xyz", text.encode() if isinstance(text, str) else text)
        frame = next(frames)
        if next(frames, None) is not None:
            raise ValueError("expected exactly one geometry")
        frame.require_isolated(charge=charge, multiplicity=multiplicity)
        return cls(
            symbols=frame.symbols,
            positions_angstrom=frame.positions_angstrom,
            charge=charge,
            multiplicity=multiplicity,
            source_sha256=frame.source_digest,
        )

    @classmethod
    def from_file(cls, path: str | Path, *, charge: int, multiplicity: int) -> Self:
        """Snapshot a single XYZ file. Later edits cannot redirect a reviewed request."""
        source = Path(path).expanduser()
        if source.suffix.lower() not in (".xyz", ".extxyz") or not io.file_there(source):
            raise ValueError("expected one XYZ file")
        return cls.from_xyz(source.read_bytes(), charge=charge, multiplicity=multiplicity)

    def to_xyz(self) -> str:
        """Export coordinates with round-trip precision and explicit charge and spin."""
        rows = [
            str(len(self.symbols)),
            f"charge={self.charge} multiplicity={self.multiplicity} units=angstrom",
        ]
        for symbol, position in zip(self.symbols, self.positions_angstrom, strict=True):
            rows.append(" ".join((symbol, *map(repr, position))))
        return "\n".join(rows) + "\n"


class Calculation(wire.Record):
    """An immutable, serializable scientific request reusable on multiple providers."""

    model_config = ConfigDict(revalidate_instances="always")

    version: Literal[1] = 1
    operation: Operation
    molecule: Molecule
    engine: str = Field(min_length=1, pattern=r"\S")
    method: str = Field(min_length=1, pattern=r"\S")
    basis: str = Field(min_length=1, pattern=r"\S")
    max_steps: int | None = Field(default=None, ge=1, le=10000)
    gradient_tolerance: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def check_settings(self) -> Self:
        """Prevent scientific settings silently carrying over to an unrelated operation."""
        if self.operation != "optimize" and (
            self.max_steps is not None or self.gradient_tolerance is not None
        ):
            raise ValueError("Only optimization accepts max_steps and gradient_tolerance.")
        return self

    @property
    def fingerprint(self) -> str:
        """Hash scientific settings independent of provider, source comments and path."""
        import json

        spec = self.model_dump(mode="json", exclude={"molecule": {"source_sha256"}})
        # A signed zero has no geometric meaning. Leave the original request and
        # its exact input bytes intact, including full precision for nonzero values.
        spec["molecule"]["positions_angstrom"] = [
            [0.0 if v == 0 else v for v in row] for row in self.molecule.positions_angstrom
        ]
        for field in ("engine", "method", "basis"):
            spec[field] = spec[field].lower()
        if self.operation == "optimize":
            spec.update(
                max_steps=self.max_steps or 100,
                gradient_tolerance=self.gradient_tolerance or 0.0003,
            )
        return hashlib.sha256(
            json.dumps(spec, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()

    def find(
        self,
        *,
        on: str | None = None,
        pool: str | None = None,
        provider: str | None = None,
        cpus: int = 4,
    ) -> Offers:
        """Find offers for this operation without transferring the geometry or executing."""
        from chemrefine import resources
        from chemrefine.calculation_sdk import recipe

        recipe(self)
        return resources.find(
            engine=self.engine.lower(),
            operation=self.operation,
            cpus=cpus,
            on=on,
            pool=pool,
            provider=provider,
        )

    def study(self, *, cpus: int = 4) -> Path:
        """Materialize a private workflow without selecting or contacting a provider."""
        from chemrefine.calculation_sdk import study

        return study(self, cpus=cpus)

    def plan(
        self,
        *,
        provider: str | Offer = "here",
        cpus: int = 4,
        partition: str | None = None,
        allocation: cluster.Allocation | None = None,
        worker_sha256: str | None = None,
    ) -> portable.Plan:
        """Resolve a destination and bind the original scientific request to the plan."""
        from chemrefine.calculation_sdk import plan_calculation

        return plan_calculation(
            self,
            provider=provider,
            cpus=cpus,
            partition=partition,
            allocation=allocation,
            worker_sha256=worker_sha256,
        )

    def submit(self, *, provider: str | Offer = "here", cpus: int = 4) -> portable.Job:
        """Submit once. Review an explicit plan first when consent or allocation is needed."""
        return self.plan(provider=provider, cpus=cpus).submit()

    def run(
        self, *, provider: str | Offer = "here", cpus: int = 4, timeout: float | None = None
    ) -> CalculationResult:
        """Run synchronously. A timeout leaves the same job available for recovery."""
        from chemrefine.calculations import calculate

        return calculate(self, provider=provider, cpus=cpus, timeout=timeout)


def calculation(
    operation: Operation,
    molecule: str | Path | Molecule,
    *,
    engine: str,
    method: str,
    basis: str,
    charge: int | None = None,
    multiplicity: int | None = None,
    max_steps: int | None = None,
    gradient_tolerance: float | None = None,
) -> Calculation:
    """Create an engine-checked request from one file or an existing molecule."""
    from chemrefine.calculation_sdk import recipe

    try:
        if isinstance(molecule, Molecule):
            if (charge is not None and (type(charge) is not int or charge != molecule.charge)) or (
                multiplicity is not None
                and (type(multiplicity) is not int or multiplicity != molecule.multiplicity)
            ):
                raise ValueError("Explicit state conflicts with the molecule.")
            geometry = molecule
        elif isinstance(molecule, (str, Path)) and charge is not None and multiplicity is not None:
            geometry = Molecule.from_file(molecule, charge=charge, multiplicity=multiplicity)
        else:
            raise ValueError("Provide an XYZ file with charge and multiplicity or a Molecule.")
        request = Calculation(
            operation=operation,
            molecule=geometry,
            engine=engine,
            method=method,
            basis=basis,
            max_steps=max_steps,
            gradient_tolerance=gradient_tolerance,
        )
    except (ValueError, OSError, RuntimeError) as exc:
        raise ConfigError(f"Invalid calculation request. {exc}") from exc
    recipe(request)
    return request
