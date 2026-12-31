"""Compare TREX, gate-folding ZNE and optional ZZ verification on the saved H2 preparation.

Run input.yaml first, then run this script in the qiskit-runtime environment.
The target is fixed to the packaged FakeManilaV2 snapshot. There is no live mode.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing
import tempfile
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

from chemrefine.config import load_config
from chemrefine.engines.qiskit.artifacts.circuit_io import load_circuit
from chemrefine.engines.qiskit.artifacts.state_io import artifact_references
from chemrefine.engines.qiskit.benchmark import benchmark_report
from chemrefine.engines.qiskit.components.runtime import build_runtime_resource
from chemrefine.engines.qiskit.components.runtime_options import RuntimeEstimatorOptions
from chemrefine.hardware_access import allow_hardware

HERE = Path(__file__).resolve().parent
# Name, measurement twirling, readout calibration, zero-noise extrapolation.
METHODS = (
    ("Unmitigated", False, False, False),
    ("Twirling only", True, False, False),
    ("TREX", True, True, False),
    ("ZNE", False, False, True),
    ("TREX + ZNE", True, True, True),
)
FACTORS = (1, 3, 5)
RANDOMIZATIONS = 32
# Two measurement bases, optional calibration, and either one or three scales.
# 8064 is a multiple of 32 times each of 2, 3, 6, and 7.
BUDGETS = ("8064 total", "4096 per basis per scale")


# The two estimators in each pair share samples. The Bell circuit adds one CX.
STANDARD = "Standard"
Z_ONLY = "Z only"
BELL_CONTROL = "Bell control"
BOTH = "Z + Bell"


def detection_pubs(physical: Any, bell: bool) -> list[tuple[Any, list[Any]]]:
    """Measure the H2 ZZ symmetry in the Z group and optionally alongside XX."""
    from qiskit.quantum_info import SparsePauliOp, Statevector

    z_ops = [SparsePauliOp(p).apply_layout(physical.layout) for p in ("IZ", "ZI", "ZZ")]
    xx = SparsePauliOp("XX").apply_layout(physical.layout)
    ideal = Statevector.from_instruction(physical)
    if abs(ideal.expectation_value(z_ops[2]) + 1) > 1e-8:
        raise ValueError("The saved state is outside the odd ZZ sector")
    if not bell:
        return [(physical, [*z_ops, xx])]

    # Bell readout maps XX to Z on the control and ZZ to Z on the target.
    # Append the native decomposition of H so the preparation is unchanged.
    control, target = physical.layout.final_index_layout()
    rotated = physical.copy()
    rotated.cx(control, target)
    rotated.rz(math.pi / 2, control)
    rotated.sx(control)
    rotated.rz(math.pi / 2, control)
    check = Statevector.from_instruction(rotated)
    if (
        abs(check.expectation_value(z_ops[1]) + 1) > 1e-8
        or abs(check.expectation_value(z_ops[0]) - ideal.expectation_value(xx)) > 1e-8
    ):
        raise ValueError("Bell readout does not preserve the expected XX and ZZ")
    return [(physical, z_ops), (rotated, z_ops)]


def sector_estimates(terms: dict[str, float], scalar: float, z: Any, x: Any) -> dict[str, float]:
    """Condition on odd ZZ using joint moments, after any termwise mitigation.

    z contains IZ, ZI, ZZ. x contains either XX alone or the joint Bell
    measurements XX, ZZ, XX*ZZ. A raw conditional mean exactly reproduces
    bitstring filtering. Mitigated weights need not be physical probabilities.
    """
    if len(x) not in (1, 3):
        raise ValueError("Expected XX alone or the three joint Bell moments")
    iz, zi, zz = map(float, z)
    xx = float(x[0])
    z_weight = (1 - zz) / 2
    x_weight = (1 - float(x[1])) / 2 if len(x) == 3 else 1.0
    if not (z_weight > 1e-8 and x_weight > 1e-8):
        raise ValueError("Vanishing odd-sector weight")
    verified_iz = (iz - zi) / (2 * z_weight)
    verified_xx = (xx - float(x[2])) / (2 * x_weight) if len(x) == 3 else xx
    direct = scalar + terms["IZ"] * iz + terms["ZI"] * zi + terms["ZZ"] * zz + terms["XX"] * xx
    verified = (
        scalar + (terms["IZ"] - terms["ZI"]) * verified_iz - terms["ZZ"] + terms["XX"] * verified_xx
    )
    values = {
        "energy_Ha": direct,
        "verified_Ha": verified,
        "z_weight": z_weight,
        "iz": iz,
        "zi": zi,
        "zz": zz,
        "xx": xx,
    }
    if len(x) == 3:
        values.update(bell_weight=x_weight, bell_zz=float(x[1]), bell_xx_zz=float(x[2]))
    if not all(math.isfinite(v) for v in values.values()):
        raise ValueError("Nonfinite sector estimate")
    return values


def trial(task: tuple[Path, Path, int, float, bool]) -> list[dict[str, Any]]:
    """Pair all methods within one seed and reuse the same transpiled circuit."""
    from qiskit.quantum_info import SparsePauliOp, Statevector

    checkpoint, directory, seed, reference, detect = task
    prepared = load_circuit(checkpoint)
    terms = prepared.description.active_hamiltonian.copy()
    # Identity is exact and has zero variance. Never send it to the ZNE fitter.
    scalar = terms.pop("II") + math.fsum(prepared.description.energy_offsets.values())
    if detect and set(terms) != {"IZ", "ZI", "ZZ", "XX"}:
        raise ValueError("Expected the H2 Hamiltonian commuting with ZZ")
    observable = SparsePauliOp.from_list(list(terms.items()))
    rows = []
    physical = None
    pubs_by_readout = {}
    for budget in BUDGETS:
        for (method, twirl, trex, zne), bell in product(
            METHODS, (False, True) if detect else (False,)
        ):
            scales = len(FACTORS) if zne else 1
            multiplier = 2 * scales + int(trex)
            shots = 8064 // multiplier if budget == BUDGETS[0] else 4096
            twirling: dict[str, Any] = {"enable_gates": False, "enable_measure": twirl}
            if twirl:
                twirling.update(
                    num_randomizations=RANDOMIZATIONS,
                    shots_per_randomization=shots // RANDOMIZATIONS,
                )
            options = RuntimeEstimatorOptions(
                fake_backend="FakeManilaV2",
                implementation="executor",
                mode="job",
                journal_dir=str(directory / str(seed)),
                initial_layout=(3, 4),
                optimization_level=1,
                seed_transpiler=7,
                seed_simulator=seed,
                resilience_level=0,
                trex=trex,
                twirling=twirling,
                default_shots=shots,
                zne={
                    "enable": zne,
                    "amplifier": "gate_folding",
                    "noise_factors": FACTORS,
                    "extrapolator": ["linear"],
                },
                max_jobs=1,
                max_pubs_per_job=2 if bell else 1,
                max_nominal_shots=shots * (6 if bell else 4 if detect else 1),
            )
            with allow_hardware(None):
                resource = build_runtime_resource(options, kind="estimator", device="cpu")
                with resource as estimator:
                    if physical is None:
                        physical = resource.transpiler.run(prepared.circuit)
                        mapped = observable.apply_layout(physical.layout)
                        ideal = Statevector.from_instruction(physical).expectation_value(mapped)
                        if abs(ideal + scalar - reference) > 1e-7:
                            raise ValueError(
                                "Compiled preparation does not reproduce the H2 reference"
                            )
                        if detect:
                            pubs_by_readout[False] = detection_pubs(physical, False)
                            pubs_by_readout[True] = detection_pubs(physical, True)
                        else:
                            pubs_by_readout[False] = [(physical, mapped)]
                    pubs = pubs_by_readout[bell]
                    batch = estimator.run(pubs)
                    result = batch.result()
                    program = batch.jobs[0].inputs
                    sizes = [item.size() * program.shots for item in program.items]
                    flags = result.metadata["jobs"][0]["options"]["resilience"]
                    if flags["measure_mitigation"] != trex or flags["zne_mitigation"] != zne:
                        raise ValueError("Runtime did not apply the requested mitigation")
                    expected = [shots, shots] if bell else [2 * shots]
                    if sizes != expected * scales + ([shots] if trex else []):
                        raise ValueError(f"Unexpected physical shot allocation: {sizes}")
                    data = result[0].data
                    extra = {}
                    if detect:
                        x = result[1].data.evs if bell else data.evs[3:]
                        extra = sector_estimates(terms, scalar, data.evs[:3], x)
                        energy = extra["energy_Ha"]
                        extra["verified_error_mHa"] = 1000 * (extra["verified_Ha"] - reference)
                    else:
                        energy = float(data.evs) + scalar
                    if not math.isfinite(energy):
                        raise ValueError("Nonfinite estimator result")
                    row = {
                        "budget": budget,
                        "seed": seed,
                        "method": method,
                        "shots_per_basis": shots,
                        "expanded_shots": sum(sizes),
                        "calibration_shots": shots if trex else 0,
                        "energy_Ha": energy,
                        "error_mHa": 1000 * (energy - reference),
                        "cx_gates": int(physical.count_ops().get("cx", 0)),
                        "simulator_job_id": batch.job_ids[0],
                    }
                    if detect:
                        row.update(
                            extra,
                            readout="Bell" if bell else STANDARD,
                            xx_cx_gates=int(pubs[-1][0].count_ops().get("cx", 0)),
                        )
                    elif zne:
                        for factor, value in zip(FACTORS, data.evs_noise_factors, strict=True):
                            row[f"factor_{factor}_Ha"] = float(value) + scalar
                    rows.append(row)
    return rows


def gain_interval(delta: np.ndarray, samples: np.ndarray) -> list[float]:
    """Bootstrap complete seed pairs, preserving within-run correlations."""
    return np.quantile(delta[samples].mean(axis=1), [0.025, 0.975]).tolist()


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compare each estimate to raw energy and its mitigation-matched control."""
    summaries = []
    for budget in BUDGETS:
        selected = [r for r in rows if r["budget"] == budget]
        standard = [r for r in selected if r.get("readout", STANDARD) == STANDARD]
        baseline = [r for r in standard if r["method"] == METHODS[0][0]]
        raw = np.abs([r["error_mHa"] for r in baseline])
        samples = np.random.default_rng(623).integers(0, len(raw), (10000, len(raw)))

        modes = (STANDARD, Z_ONLY, BELL_CONTROL, BOTH) if "readout" in rows[0] else (STANDARD,)
        for (method, *_), mode in product(METHODS, modes):
            control = np.abs([r["error_mHa"] for r in standard if r["method"] == method])
            readout = "Bell" if mode in (BELL_CONTROL, BOTH) else STANDARD
            group = [
                r
                for r in selected
                if r["method"] == method and r.get("readout", STANDARD) == readout
            ]
            if [r["seed"] for r in group] != [r["seed"] for r in baseline]:
                raise ValueError("Seeds do not match the unmitigated baseline")
            verify = mode in (Z_ONLY, BOTH)
            errors = np.array([r["verified_error_mHa" if verify else "error_mHa"] for r in group])
            absolute = np.abs(errors)
            summary = {
                "budget": budget,
                "method": method,
                "trials": len(group),
                "expanded_shots": group[0]["expanded_shots"],
                "mean_Ha": float(
                    np.mean([r["verified_Ha" if verify else "energy_Ha"] for r in group])
                ),
                "bias_mHa": float(errors.mean()),
                "sd_mHa": float(errors.std(ddof=1)),
                "mae_mHa": float(absolute.mean()),
                "rmse_mHa": float(np.sqrt(np.mean(errors**2))),
                "reduction_pct": float(100 * (1 - absolute.mean() / raw.mean())),
                "paired_mae_gain_ci95_mHa": gain_interval(raw - absolute, samples),
                "wins": int((absolute < raw).sum()),
                "below_exact": int((errors < 0).sum()),
            }
            if "readout" in rows[0]:
                delta = control - absolute
                summary.update(
                    detection=mode,
                    gain_vs_standard_mHa=float(delta.mean()),
                    gain_vs_standard_ci95_mHa=gain_interval(delta, samples),
                    wins_vs_standard=int((delta > 0).sum()),
                )
                if verify:
                    for key in ("z_weight", "bell_weight") if mode == BOTH else ("z_weight",):
                        weights = np.array([r[key] for r in group])
                        summary[f"mean_{key}"] = float(weights.mean())
                        summary[f"{key}_above_one"] = int((weights > 1).sum())
            summaries.append(summary)
    return summaries


def main() -> None:
    """Check the benchmark, run only local fake primitives, and retain the seed-level data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=64)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--detect", action="store_true", help="Also test H2 ZZ verification with Z and Bell readout"
    )
    args = parser.parse_args()
    if args.trials < 2 or args.workers < 1:
        parser.error("Use at least two trials and one worker")
    cfg = load_config(HERE / "input.yaml")
    benchmark = benchmark_report(cfg)
    reference = benchmark["reference_energy_hartree"]
    if benchmark["num_qubits"] != 2 or benchmark["mapping"] != "parity":
        raise ValueError("Expected the two-qubit parity benchmark")
    sidecar = cfg.step_dir(cfg.steps[1]) / "0/step2_0.json"
    _, exports = artifact_references(sidecar)
    (checkpoint,) = [p for p in exports if p.name.endswith(".root0.circuit.json")]
    directory = Path(
        tempfile.mkdtemp(dir=cfg.output_dir, prefix="detection-" if args.detect else "mitigation-")
    )
    print(directory, flush=True)
    seeds = list(range(1001, 1001 + args.trials))
    tasks = [(checkpoint, directory / "journals", seed, reference, args.detect) for seed in seeds]
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        rows = [row for group in pool.map(trial, tasks) for row in group]
    with (directory / "trials.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "backend": "FakeManilaV2",
        "layout": [3, 4],
        "seed_transpiler": 7,
        "gate_twirling": False,
        "zne_factors": FACTORS,
        "extrapolator": "linear",
        "measurement_randomizations": RANDOMIZATIONS,
        "exact_Ha": reference,
        "original_sampler_Ha": benchmark["rows"][3]["total_energy_hartree"],
        "versions": {
            k: version(k)
            for k in (
                "chemrefine",
                "qiskit",
                "qiskit-ibm-runtime",
                "qiskit-aer",
                "qiskit-mitigation",
                "samplomatic",
                "numpy",
            )
        },
        "results": summarize(rows),
    }
    if args.detect:
        report["symmetry"] = {
            "observable": "ZZ",
            "sector": -1,
            "order": "Estimate each joint moment with the requested mitigation, then condition",
            "extra_cx_per_bell_readout_before_folding": 1,
            "weights": "Acceptance fractions only before mitigation. No clipping applied.",
        }
    text = json.dumps(report, indent=2, allow_nan=False)
    (directory / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
