"""Plan an explicit same-structure dependency, then bind the verified local product."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from chemrefine.config import Config, StepConfig
from chemrefine.engines.api import InputLink
from chemrefine.engines.qiskit.artifacts.bundles import (
    DEFAULT_MAX_BYTES,
    bundle_dependencies,
    read_bundle,
)
from chemrefine.engines.qiskit.artifacts.circuit_io import (
    CircuitDescription,
    validate_circuit_bundle,
)
from chemrefine.engines.qiskit.artifacts.state_io import artifact_references
from chemrefine.engines.qiskit.experiment import (
    EXPERIMENTS,
    REPORT_OPERATIONS,
    SOURCE_FIELDS,
    ReportOptions,
    validate_experiment,
)
from chemrefine.engines.qiskit.options import QiskitOptions
from chemrefine.engines.qiskit.registry import ALGORITHMS, validate_component_graph
from chemrefine.errors import ConfigError, OutputParseError
from chemrefine.ids import structure_artifact_path
from chemrefine.state import RowInput


@dataclass(frozen=True)
class _Product:
    """Explicit source contract. A root is an energy-ordered index, never a filename."""

    step: int
    kind: str
    root: int | None
    limit: int

    def bind(self, step: StepConfig, sid: str, output: Path, row_key: str) -> RowInput:
        """Supply one strict worker input and the exact files used for this survivor."""
        report = ReportOptions.from_raw(step.engine_options())
        method = report.algorithm.name
        field = SOURCE_FIELDS[method]
        settings = dict(report.algorithm.options)
        identity: dict[str, Any] = {
            "step": self.step,
            "structure_id": sid,
            "kind": self.kind,
            "root": self.root,
            "row_key": row_key,
        }
        if self.kind == "fermionic_shadows":
            bundle = read_bundle(output, max_bytes=self.limit)
            origin = bundle.metadata.get("source")
            if (
                bundle.description.kind != self.kind
                or not {"one_body", "two_body"} <= bundle.arrays.keys()
                or not isinstance(origin, dict)
                or origin.get("structure_id") != sid
            ):
                raise OutputParseError("expected linked shadows with one- and two-body tensors")
            if bundle.metadata.get("num_particles") not in (
                None,
                settings["reconstruction"]["num_particles"],
            ):
                raise OutputParseError(
                    "reconstruction particle count disagrees with the shadow data"
                )
            path = output
            settings[field] = str(path)
        else:
            metadata, paths = artifact_references(output)
            matches: list[tuple[Path, CircuitDescription | None]] = []
            for path in paths:
                bundle = read_bundle(path, max_bytes=max(DEFAULT_MAX_BYTES, self.limit))
                if bundle.description.kind != self.kind:
                    continue
                if self.kind == "electronic_structure":
                    matches.append((path, None))
                else:
                    circuit = validate_circuit_bundle(
                        bundle, parameterized=self.kind == "parameterized_circuit"
                    )
                    if circuit.root == self.root:
                        matches.append((path, circuit))
            if len(matches) != 1:
                raise OutputParseError(
                    f"expected one {self.kind} for root {self.root}, found {len(matches)}"
                )
            path, matched = matches[0]
            settings[field] = str(path)
            if matched is not None:
                result = metadata.get("result")
                if not isinstance(result, dict) or (
                    result.get("num_qubits") not in (None, matched.num_qubits)
                    or result.get("num_particles") not in (None, list(matched.num_particles))
                    or result.get("mapping") not in (None, matched.mapping.get("name"))
                ):
                    raise OutputParseError(
                        "circuit register, mapping or particles disagree with source"
                    )
                if method == "pauli_resources":
                    settings[field] = matched.active_hamiltonian
                elif method == "variational_dynamics":
                    settings.update(
                        initial_parameters=matched.parameter_values,
                        observable=matched.active_hamiltonian,
                    )
                elif report.measures_hamiltonian:
                    if "nuclear_repulsion_energy" not in matched.energy_offsets:
                        raise OutputParseError(
                            "total molecular energy requires the nuclear_repulsion_energy offset"
                        )
                    settings["observable"] = matched.active_hamiltonian
                    identity["energy_offsets"] = matched.energy_offsets
                elif method in {"pauli_measurement", "pauli_estimation", "circuit_cutting"}:
                    if any(len(label) != matched.num_qubits for label in settings["observable"]):
                        raise OutputParseError(
                            f"observable must match the {matched.num_qubits}-qubit source"
                        )
                elif method == "fermionic_shadows":
                    if (
                        matched.mapping.get("name") != "jordan_wigner"
                        or matched.num_qubits != matched.num_spin_orbitals
                    ):
                        raise OutputParseError("shadows require an unreduced Jordan-Wigner source")
                    count = settings["shadows"].get("num_particles")
                    if count is not None and count != sum(matched.num_particles):
                        raise OutputParseError("shadow particle count disagrees with source")
        resolved = report.model_dump(mode="json", exclude={"source"})
        resolved["algorithm"]["options"] = settings
        validate_experiment(ReportOptions.from_raw(resolved).worker_options())
        return RowInput(
            options=resolved,
            files={"descriptor": path, **bundle_dependencies(path)},
            identity=identity,
        )


def _molecular_product(
    producer: StepConfig, method: str, root: int | None
) -> tuple[StepConfig, _Product]:
    """Accumulate requested exports on a copy without touching a user's size limits."""
    if producer.operation not in (None, "sp"):
        raise ConfigError(f"{method} requires a molecular single-point source")
    options = QiskitOptions.from_raw(producer.engine_options())
    raw = dict(producer.options)
    exports = set(options.checkpoint_export)
    limit = DEFAULT_MAX_BYTES
    if SOURCE_FIELDS[method] == "integral_bundle_path":
        if root is not None:
            raise ConfigError("molecular integrals do not select an electronic root")
        kind = "electronic_structure"
        exports.add("integrals")
    else:
        name = options.algorithm.name
        if "bound_circuit" not in ALGORITHMS.spec(name).capabilities:
            raise ConfigError(f"{name} cannot export a circuit for {method}")
        if method == "fermionic_shadows" and options.mapper.name != "jordan_wigner":
            raise ConfigError("fermionic shadows require an unreduced Jordan-Wigner source")
        solver = ALGORITHMS.options_for(options.algorithm).model_dump()
        root = solver.get("target_root", 0) if root is None else root
        if root >= solver.get("k", 1):
            raise ConfigError(f"root {root} is unavailable from {name}")
        kind = "bound_circuit"
        if method == "variational_dynamics":
            kind = "parameterized_circuit"
            exports.add("parameterized_circuit")
        raw.setdefault("circuit_export", {})
        if raw["circuit_export"] is None:
            raise ConfigError(
                f"{method} requires circuit_export, explicitly disabled on the source"
            )
        limit = options.circuit_export.max_bytes if options.circuit_export else 33554432
    if exports:
        raw["checkpoint_export"] = sorted(exports)
    effective = producer.model_copy(update={"options": raw})
    validate_component_graph(QiskitOptions.from_raw(effective.engine_options()))
    return effective, _Product(producer.step, kind, root, limit)


def plan_link(config: Config, step: StepConfig) -> InputLink:
    """Resolve a report's requested source using configuration facts only."""
    if step.operation not in REPORT_OPERATIONS:
        raise ConfigError(f"step {step.step}: source is only available on Qiskit reports")
    report = ReportOptions.from_raw(step.engine_options())
    source = report.source
    if source is None:
        raise ConfigError("a linked report requires options.source")
    selector = step.step - 1 if source == "previous" else source.step
    root = None if source == "previous" else source.root
    producer = config.find_step(selector)
    if producer is None or producer.step >= step.step or producer.engine != step.engine:
        raise ConfigError(f"step {step.step}: source {selector!r} must name an earlier Qiskit step")
    for middle in config.steps[producer.step : step.step - 1]:
        if middle.engine != step.engine or middle.operation not in REPORT_OPERATIONS:
            raise ConfigError(
                f"step {step.step}: source cannot cross a structure-changing step {middle.step}"
            )
    if producer.effective_charge(config.charge) != step.effective_charge(
        config.charge
    ) or producer.effective_multiplicity(config.multiplicity) != step.effective_multiplicity(
        config.multiplicity
    ):
        raise ConfigError(
            f"step {step.step}: charge and multiplicity must match source step {producer.step}"
        )
    method = report.algorithm.name
    if method == "rdm_reconstruction":
        upstream = ReportOptions.from_raw(producer.engine_options())
        if (
            upstream.algorithm.name != "fermionic_shadows"
            or upstream.source is None
            or producer.operation != "properties"
            or root is not None
        ):
            raise ConfigError(
                "RDM reconstruction requires linked fermionic_shadows without a root override"
            )
        shadows = EXPERIMENTS.options_for(
            upstream.worker_options(preflight=True).experiment
        ).model_dump()["shadows"]
        if shadows["max_order"] != 2:
            raise ConfigError("RDM reconstruction requires shadows with max_order: 2")
        product = _Product(producer.step, "fermionic_shadows", None, upstream.max_output_bytes)
    else:
        producer, product = _molecular_product(producer, method, root)
    info = f"{product.kind} from step {producer.step} per surviving structure"
    if product.root is not None:
        info += f" (root {product.root})"
    directory = config.step_dir(producer).resolve()

    def bind(consumer: StepConfig, sid: str, output: Path, row_key: str) -> RowInput:
        """Only the canonical producer job can supply an input, never an archived attempt."""
        expected = (
            directory / sid / "experiment" / "artifact.json"
            if product.kind == "fermionic_shadows"
            else structure_artifact_path(directory, producer.step, sid, "json")
        )
        if output.resolve() != expected:
            raise OutputParseError("source manifest does not identify the canonical output")
        return product.bind(consumer, sid, output, row_key)

    return InputLink(producer, info, bind)
