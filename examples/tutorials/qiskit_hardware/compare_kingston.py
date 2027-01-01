"""Compare cached H2 energies with the exact reference without opening an IBM session."""

from pathlib import Path

from chemrefine.config import load_config
from chemrefine.engines.qiskit.benchmark import benchmark_report
from chemrefine.errors import ChemRefineError

HERE = Path(__file__).resolve().parent


def compare() -> None:
    """Read only the accepted exact and hardware rows, leaving unrun results pending."""
    control = load_config(HERE / "unmitigated_hardware.yaml")
    treated = load_config(HERE / "mitigated_hardware.yaml")
    if control.output_dir != treated.output_dir or control.steps[:4] != treated.steps[:4]:
        raise ValueError("Kingston runs must share the exact and VQE checkpoints")

    baseline = benchmark_report(control)
    reference = baseline["reference_energy_hartree"]
    raw = baseline["rows"][-1]
    corrected = benchmark_report(treated)["rows"][-1]
    for config, row, enabled in ((control, raw, False), (treated, corrected, True)):
        settings = config.steps[4].options["algorithm"]["options"]
        runtime = settings["estimator"]["options"]
        if row["backend"] != "ibm_kingston" or runtime["initial_layout"] != [68, 67]:
            raise ValueError("Expected ibm_kingston with initial_layout [68, 67]")
        if row["status"] == "complete" and (
            row["shots"] != 8064
            or row["trex"] != enabled
            or row["zne"] != enabled
            or row["z_verification"] != ({"pauli": "ZZ", "sector": -1} if enabled else None)
        ):
            raise ValueError("Unexpected shot count or mitigation settings")
    if set(raw["job_ids"]) & set(corrected["job_ids"]):
        raise ValueError("Expected distinct hardware jobs for the two estimates")

    print("H2 on ibm_kingston · qubits [68, 67] · 8,064 shots per job")
    print(f"{'Calculation':<25} {'Energy (Ha)':>15} {'Δ (mHa)':>12} {'|Δ| (mHa)':>12}")
    for name, energy in (
        ("Exact", reference),
        ("Unmitigated", raw["total_energy_hartree"]),
        ("TREX + ZNE", corrected.get("unverified_total_energy_hartree")),
        ("TREX + ZNE + Z check", corrected["total_energy_hartree"]),
    ):
        if energy is None:
            print(f"{name:<25} {'pending':>15}")
        else:
            error = 1000 * (energy - reference)
            print(f"{name:<25} {energy:15.10f} {error:+12.4f} {abs(error):12.4f}")


if __name__ == "__main__":
    try:
        compare()
    except (ChemRefineError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
