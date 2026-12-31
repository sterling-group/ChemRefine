"""Run ChemRefine's combined local coverage check with a separate Qiskit resource worker."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESOURCE_TESTS = (
    "tests/test_engines_qiskit_resource_estimates.py",
    "tests/test_engines_qiskit_resource_experiment.py",
    "tests/test_engines_qiskit_resource_providers.py",
)


def main() -> None:
    """Collect in two environments and require the full combined line and branch coverage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resource-python",
        type=Path,
        default=os.environ.get("RESOURCE_PY", sys.executable),
        help="Python 3.12 with qiskit-resources (defaults to RESOURCE_PY or this interpreter)",
    )
    resource = str(parser.parse_args().resource_python.absolute())
    env = {**os.environ, "CHEMREFINE_REQUIRE_NODE": "1"}
    env.pop("PYTHONPATH", None)

    def run(python: str, *args: str, data: Path | None = None) -> None:
        """Propagate failures and keep coverage data out of the checkout."""
        process_env = env if data is None else {**env, "COVERAGE_FILE": str(data)}
        subprocess.run([python, *args], check=True, cwd=ROOT, env=process_env)  # noqa: S603

    primary = sys.executable
    check = (
        "from pathlib import Path; import chemrefine; "
        "assert Path(chemrefine.__file__).resolve().parent.parent == Path.cwd() / 'src', "
        "'install this checkout in editable mode'; "
    )
    run(
        primary,
        "-c",
        check + "import qiskit_ibm_runtime, qiskit_addon_cutting, qiskit_mitigation, "
        "samplomatic, cvxpy, scs",
    )
    run(
        resource,
        "-c",
        check + "import sys, openfermion, qualtran, pytest_cov, coverage; "
        "assert sys.version_info[:2] == (3, 12)",
    )
    with tempfile.TemporaryDirectory(prefix="chemrefine-quantum-") as tmp:
        work = Path(tmp)
        report = str(work / "resources.xml")
        flags = ("--cov", "--cov-report=", "--cov-fail-under=0", "-q")
        run(primary, "-m", "pytest", *flags, data=work / ".coverage.main")
        run(
            resource,
            "-m",
            "pytest",
            *RESOURCE_TESTS,
            *flags,
            f"--junitxml={report}",
            data=work / ".coverage.resources",
        )
        run(primary, "tests/provider_reports.py", report, *RESOURCE_TESTS)
        run(primary, "-m", "coverage", "combine", tmp, data=work / ".coverage")
        run(primary, "-m", "coverage", "report", "--fail-under=100", data=work / ".coverage")


if __name__ == "__main__":
    main()
