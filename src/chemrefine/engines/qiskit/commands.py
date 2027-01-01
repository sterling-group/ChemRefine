"""Qiskit planning, offline verification and explicit IBM account management."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Any, Never

import typer

from chemrefine.config import load_config
from chemrefine.errors import ChemRefineError, ConfigError, refusal_text

app = typer.Typer(no_args_is_help=True)
ConfigFile = Annotated[Path, typer.Argument(exists=True, dir_okay=False, readable=True)]
Json = Annotated[bool, typer.Option("--json", help="Print machine-readable JSON.")]


def _fail(error: ChemRefineError) -> Never:
    """Use the same typed exit codes as the main CLI."""
    typer.echo(refusal_text(error), err=True)
    raise typer.Exit(code=error.exit_code)


def _format(value: Any, precision: int = 8) -> str:
    """Use an explicit missing marker even for numeric comparisons with zero."""
    return "—" if value is None else f"{value:.{precision}f}"


@app.command()
def devices(
    account_name: Annotated[
        str | None, typer.Option(help="Saved account for a read-only IBM query.")
    ] = None,
    instance: Annotated[str | None, typer.Option(help="IBM instance name or CRN.")] = None,
    fake_backend: Annotated[
        str | None, typer.Option(help="Inspect a packaged simulator offline.")
    ] = None,
    as_json: Json = False,
) -> None:
    """List accessible devices and active instance usage. Never submit a job."""
    from chemrefine.engines.qiskit.hardware import list_devices

    try:
        data = list_devices(account_name=account_name, instance=instance, fake_backend=fake_backend)
    except ChemRefineError as exc:
        _fail(exc)
    if as_json:
        typer.echo(json.dumps(data, indent=2, allow_nan=False))
        return
    typer.echo(
        "Offline simulator"
        if data["mode"] == "fake"
        else "IBM Quantum hardware · SDK-reported queue depths"
    )
    for item in data["backends"]:
        queue = item["pending_jobs"] if item["pending_jobs"] is not None else "unknown"
        typer.echo(f"{item['name']}  {item['num_qubits']} qubits  {item['status']}  queue={queue}")
    if not data["backends"]:
        typer.echo("No operational devices found.")
    if data["unavailable_status_count"]:
        typer.echo(f"Unavailable status for {data['unavailable_status_count']} device(s).")
    usage = data["usage"]
    if usage["scope"] == "active_instance":
        from chemrefine.engines.qiskit.estimates import format_usage

        typer.echo(format_usage(usage))


@app.command()
def estimate(
    config: ConfigFile,
    as_json: Json = False,
    account_name: Annotated[
        str | None, typer.Option(help="Also query this saved IBM account for usage.")
    ] = None,
    instance: Annotated[
        str | None, typer.Option(help="Restrict the usage lookup to this instance.")
    ] = None,
) -> None:
    """Estimate circuits, Runtime submissions and shots. Offline unless an account is specified."""
    from chemrefine.engines.qiskit.estimates import estimate_usage, estimate_work, format_estimate

    try:
        workflow = load_config(config)
        data = estimate_work(workflow)
        if account_name is not None or instance is not None:
            data["usage"] = estimate_usage(workflow, account_name, instance)
    except ChemRefineError as exc:
        _fail(exc)
    typer.echo(json.dumps(data, indent=2, allow_nan=False) if as_json else format_estimate(data))


@app.command()
def report(config: ConfigFile, as_json: Json = False) -> None:
    """Compare validated H2 energies and available standard errors from disk."""
    from chemrefine.engines.qiskit.benchmark import benchmark_report

    try:
        data = benchmark_report(load_config(config))
    except ChemRefineError as exc:
        _fail(exc)
    if as_json:
        typer.echo(json.dumps(data, indent=2, allow_nan=False))
        return
    typer.echo("H2 benchmark · total energies in hartree · signed differences from exact")
    typer.echo(
        f"{'Stage':<14} {'Backend':<20} {'Energy (Ha)':>14} "
        f"{'Δ (mHa)':>12} {'SE (mHa)':>11} {'Shots':>9} {'Jobs':>6}"
    )
    for row in data["rows"]:
        prefix = f"{row['name']:<14} {row['backend'] or '—':<20}"
        if row["status"] != "complete":
            typer.echo(f"{prefix}  {row['status']}")
            continue
        se = row["standard_error"]
        typer.echo(
            f"{prefix} {_format(row['total_energy_hartree']):>14} "
            f"{_format(1000 * row['error_hartree'], 4):>12} "
            f"{_format(1000 * se if se is not None else None, 4):>11} "
            f"{_format(row['shots'], 0):>9} {_format(row['jobs'], 0):>6}"
        )
        if row.get("algorithm") == "pauli_estimation":
            details = [
                "Estimator",
                f"TREX={'on' if row['trex'] else 'off'}",
                f"ZNE={'on' if row['zne'] else 'off'}",
                f"{row['nominal_shots']} nominal shots",
                f"{row['shots']} expanded",
                f"{_format(row['calibration_shots'], 0)} calibration",
            ]
            if check := row["z_verification"]:
                details.extend(
                    [
                        f"{check['pauli']} sector {check['sector']:+d}",
                        f"weight={_format(row['sector_weight'], 6)}",
                        f"before verification {_format(row['unverified_total_energy_hartree'])} Ha",
                    ]
                )
            typer.echo("  " + " · ".join(details))
    typer.echo("SE is the standard error when available (— otherwise). Fake jobs run locally.")


@app.command()
def journal(
    directory: Annotated[Path, typer.Argument(exists=True, file_okay=False, readable=True)],
    as_json: Json = False,
) -> None:
    """Inspect a local provider_jobs directory without querying IBM or retrying work."""
    from chemrefine.engines.qiskit.engine import QiskitEngine

    try:
        records = QiskitEngine.provider_journal(directory)
    except ChemRefineError as exc:
        _fail(exc)
    except OSError:
        _fail(ConfigError("Cannot read the selected provider journal."))
    if as_json:
        typer.echo(json.dumps([row.model_dump(mode="json") for row in records], indent=2))
        return
    if not records:
        typer.echo("No provider jobs recorded.")
    for row in records:
        typer.echo(
            f"{row.created_at}  {row.summary.backend}  {row.summary.kind}  "
            f"{row.state}  job={row.job_id or 'unknown'}  request={row.request_id}"
        )


@app.command()
def qualify(as_json: Json = False) -> None:
    """Check three exact H₂ mappings against the archived FCI energy on a local CPU."""
    from chemrefine.engines.qiskit.qualification import REFERENCE, check_worker

    try:
        values = check_worker()
    except ChemRefineError as exc:
        _fail(exc)
    passed = {name: abs(values[name] - ref) <= tol for name, (_, _, ref, tol) in REFERENCE.items()}
    if as_json:
        typer.echo(json.dumps({"energies_hartree": values, "passed": passed}, indent=2))
    else:
        for name, ok in passed.items():
            typer.echo(f"{name}  {values[name]:.12f} Eh  {'PASS' if ok else 'FAIL'}")
    if not all(passed.values()):
        raise typer.Exit(code=1)


def _key() -> str:
    """Read an IBM Cloud API key without an argument, shell history or echo fallback."""
    import getpass
    import warnings

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            return getpass.getpass("IBM Cloud API key (hidden): ")
    except (OSError, EOFError, getpass.GetPassWarning, KeyboardInterrupt):
        raise ConfigError("Use a private interactive terminal for hidden API key entry.") from None


@app.command()
def instances(as_json: Json = False) -> None:
    """List IBM Quantum instances for a prompted key without saving it."""
    from chemrefine.engines.qiskit.ibm import discover

    try:
        rows = discover(_key())
    except ChemRefineError as exc:
        _fail(exc)
    if as_json:
        typer.echo(json.dumps(rows, indent=2))
    elif not rows:
        typer.echo("No supported IBM Quantum instances found.")
    else:
        for row in rows:
            typer.echo(f"{row['name']}  {row['region']}  {row['crn']}")


@app.command()
def connect(
    name: str,
    instance: Annotated[
        str | None, typer.Option(help="Exact IBM instance CRN. Omit to select interactively.")
    ] = None,
) -> None:
    """Verify access, then save a new named IBM Quantum account in the OS keyring."""
    from chemrefine.engines.qiskit.ibm import connect as link_account
    from chemrefine.engines.qiskit.ibm import discover

    try:
        key = _key()
        if instance is None:
            rows = discover(key)
            if not rows:
                raise ConfigError(
                    "No supported IBM Quantum instances found. Check the API key and account."
                )
            if len(rows) == 1:
                row = rows[0]
                typer.echo(f"Using {row['name']} ({row['region']}).")
            else:
                for index, choice in enumerate(rows, 1):
                    typer.echo(
                        f"{index}. {choice['name']} ({choice['region']}) …{choice['crn'][-10:]}"
                    )
                number = typer.prompt("Instance number", type=int)
                if not 1 <= number <= len(rows):
                    raise ConfigError("Select a listed instance number.")
                row = rows[number - 1]
            instance = row["crn"]
        backends = link_account(name, key, instance)
    except ChemRefineError as exc:
        _fail(exc)
    typer.echo(f"Connected chemrefine:{name} ({len(backends)} devices).")
    typer.echo(
        f"Check plan and usage with chemrefine qiskit devices --account-name chemrefine:{name}"
    )


@app.command()
def disconnect(name: str) -> None:
    """Remove a local IBM keyring entry. The IBM account and SDK settings are unchanged."""
    from chemrefine.engines.qiskit.ibm import disconnect as unlink_account

    try:
        unlink_account(name)
    except ChemRefineError as exc:
        _fail(exc)
    typer.echo(f"Disconnected chemrefine:{name}.")
