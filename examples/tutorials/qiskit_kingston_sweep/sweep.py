"""Prepare or inspect matched H2 shot budgets on disk. There is no submission path."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import yaml

from chemrefine.config import load_config
from chemrefine.engines.qiskit.benchmark import benchmark_report
from chemrefine.engines.qiskit.estimates import estimate_work
from chemrefine.errors import ChemRefineError

HERE = Path(__file__).resolve().parent
BENCHMARK = HERE.parent / "qiskit_hardware"
BUDGETS = (8064, 16128, 32256, 64512)
METHODS = ("z_only", "z_trex_zne")
TWIRLS = 32


def settings(budget: int, method: str) -> dict[str, Any]:
    """Reuse the cached H2 prefix, varying only the named fifth step."""
    if method not in METHODS or budget < 1:
        raise ValueError("Choose a known method and a positive shot budget")
    source: dict[str, Any] = yaml.safe_load((BENCHMARK / "mitigated_hardware.yaml").read_text())
    source["output_dir"] = "../qiskit_hardware/outputs_mitigated"
    step = source["steps"][-1]
    step["name"] = f"kingston_sweep_{method}_{budget}"
    options = step["options"]["algorithm"]["options"]
    options["z_verification"] = {"pauli": "ZZ", "sector": -1}
    full = method == "z_trex_zne"
    # Two bases, at either one or three scales, plus one shared TREX calibration.
    shots, remainder = divmod(budget, 7 if full else 2)
    if remainder or (full and shots % TWIRLS):
        raise ValueError("Shot budget must support complete measurement and twirling batches")
    runtime = options["estimator"]["options"]
    runtime.update(
        backend_name="ibm_kingston",
        account_name="chemrefine",
        initial_layout=[68, 67],
        seed_transpiler=7,
        default_shots=shots,
        max_nominal_shots=4 * shots,
        resilience_level=0,
        trex=full,
        twirling={"enable_gates": False, "enable_measure": full},
        zne={"enable": full},
    )
    if full:
        runtime["twirling"].update(
            num_randomizations=TWIRLS, shots_per_randomization=shots // TWIRLS
        )
        runtime["zne"].update(
            amplifier="gate_folding", noise_factors=[1, 3, 5], extrapolator=["linear"]
        )
    return source


def prepare(path: Path, config: dict[str, Any], budget: int) -> None:
    """Write a missing configuration once without overwriting a user's settings."""
    if path.exists():
        if yaml.safe_load(path.read_text()) != config:
            raise ValueError(f"Preserving modified file {path.name}. Review before regenerating.")
        return
    with path.open("x", encoding="utf-8") as stream:
        stream.write(
            f"# H2 on IBM Kingston. Step 5 is one hardware job with {budget:,} expanded shots.\n"
            "# Steps 1-4 share the local mitigated.yaml checkpoints. Step 4 is a simulator.\n"
            "# Inspect with chemrefine qiskit estimate. Real submissions need separate approval.\n"
        )
        yaml.safe_dump(config, stream, sort_keys=False, default_flow_style=None, width=100)


def timing(budget: int, method: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize reported RUs and estimate circuit duration independently from timing data."""
    # The earlier unmitigated jobs also supplied the Z-only postprocessing.
    full = method == "z_trex_zne"
    prior = [
        job
        for job in records
        if job["device"] == "ibm_kingston"
        and job["initial_layout"] == [68, 67]
        and job["usage_status"] == "complete"
        and job["shots"] == 8064
        and job["trex"] == job["zne"] == full
    ]
    if not prior:
        raise ValueError(f"No matching Kingston timing records for {method}")
    for job in prior:
        for field in ("usage_ru", "circuits_execution_time_ns"):
            value = job.get(field)
            if (
                type(value) is not int and type(value) is not float
            ) or not 0 <= value <= sys.float_info.max:
                raise ValueError(f"Invalid Kingston timing field {field}")
    elapsed = statistics.mean(job["circuits_execution_time_ns"] / 1e9 for job in prior)
    return {
        "prior_jobs": len(prior),
        "prior_shots_per_job": 8064,
        "prior_mean_usage_ru": statistics.mean(job["usage_ru"] for job in prior),
        "estimated_circuit_seconds": round(elapsed * budget / 8064, 6),
    }


def inspect(path: Path, budget: int, method: str) -> dict[str, Any]:
    """Read local estimates and journal-validated results, never simulator energies."""
    if yaml.safe_load(path.read_text()) != settings(budget, method):
        raise ValueError(f"{path.name} differs from the matched sweep settings")
    config = load_config(path)
    work = estimate_work(config)
    hardware = work["hardware"]
    if hardware["runtime_jobs"] != 1 or hardware["expanded_shots"] != budget:
        raise ValueError(f"Check the shared local VQE checkpoint and shot count for {path.name}")
    report = benchmark_report(config)
    row = report["rows"][-1]
    if row["status"] == "complete" and row["shots"] != budget:
        raise ValueError(f"Unexpected hardware shot count for {path.name}")
    error = row["error_hartree"]
    return {
        "shots": budget,
        "method": method,
        "file": path.name,
        "nominal_shots": hardware["nominal_shots"],
        "status": row["status"],
        "exact_Ha": report["reference_energy_hartree"],
        "energy_Ha": row["total_energy_hartree"],
        "signed_error_mHa": None if error is None else 1000 * error,
        "absolute_error_mHa": None if error is None else 1000 * abs(error),
        "within_1_6_mHa": None if error is None else 1000 * abs(error) <= 1.6,
        "job_id": next(iter(row["job_ids"]), None),
    }


def main() -> None:
    """Generate independent YAML files or compare the saved results across budgets."""
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--prepare", action="store_true", help="Create missing YAMLs and stop")
    action.add_argument(
        "--estimate",
        action="store_true",
        help="Show historical RU usage and estimate circuit duration from local timings",
    )
    args = parser.parse_args()
    if args.estimate:
        study = BENCHMARK / "outputs_mitigated/kingston-repeat-study/results.json"
        records = json.loads(study.read_text())["hardware_jobs"]
    rows = []
    for budget in BUDGETS:
        for method in METHODS:
            path = HERE / f"{method}_{budget}.yaml"
            if args.prepare:
                prepare(path, settings(budget, method), budget)
                print(path.name)
            else:
                row = inspect(path, budget, method)
                if args.estimate:
                    row.update(timing(budget, method, records))
                rows.append(row)
    if rows:
        ids = [row["job_id"] for row in rows if row["job_id"]]
        if len(set(ids)) != len(ids) or len({row["exact_Ha"] for row in rows}) != 1:
            raise ValueError("Expected independent jobs and a shared exact energy")
        writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    try:
        main()
    except (ChemRefineError, OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
