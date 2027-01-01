"""Build one portable worker for all desktop platforms, pinning controller-only updates."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["version"]


def release(edition: str) -> dict[str, str]:
    """Get a previously validated worker only for an explicitly listed desktop revision."""
    entry = json.loads((HERE / "worker-releases.json").read_bytes()).get(VERSION)
    if entry is None:
        return {"build": VERSION}
    pin = entry[edition]
    if not (
        re.fullmatch("[a-f0-9]{40}", pin["revision"])
        and re.fullmatch("[a-f0-9]{64}", pin["sha256"])
        and re.fullmatch(r"r[0-9]+", entry["build"])
    ):
        raise ValueError("Invalid worker release metadata")
    label = entry["build"]
    if os.environ.get("QUAC_STERLING_SOURCE") == "1":
        run = os.environ.get("QUAC_DESKTOP_BUILD_NUMBER", "")
        if edition != "main" or not re.fullmatch(r"[1-9][0-9]{0,11}", run):
            raise ValueError("Expected a numbered QUAC desktop build of the main edition.")
        label = f"r{1000 + int(run)}"
    return {
        "build": VERSION + "-" + label,
        "revision": pin["revision"],
        "sha256": pin["sha256"],
    }


def build(edition: str, output: Path) -> None:
    """Build from the signed-off Git tree and verify the result against the released bytes."""
    pin = release(edition)
    revision = pin.get("revision", "HEAD")
    output = output.resolve()
    git = shutil.which("git")
    if not git or not Path(git).is_absolute():
        raise RuntimeError("Git is required to reproduce the worker snapshot.")
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        source = folder / "source"
        archive = folder / "source.tar"
        subprocess.run(  # noqa: S603 - fixed Git command, no user paths in the revision
            [git, "archive", "--format=tar", "--output", str(archive), revision],
            cwd=ROOT,
            check=True,
        )
        with tarfile.open(archive) as tar:
            tar.extractall(source, filter="data")
        subprocess.run(  # noqa: S603 - package build with the current builder
            [
                sys.executable,
                "-I",
                "-m",
                "build",
                "--no-isolation",
                "--wheel",
                "--outdir",
                str(output),
            ],
            cwd=source,
            check=True,
        )
    worker = output / f"chemrefine-{VERSION}-py3-none-any.whl"
    if "sha256" in pin and hashlib.sha256(worker.read_bytes()).hexdigest() != pin["sha256"]:
        raise ValueError("Rebuilt worker differs from the published desktop. Stop packaging.")
    print(pin["build"], worker.name)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--edition", choices=["main", "python"], required=True)
    args.add_argument("--output", type=Path, required=True)
    options = args.parse_args()
    build(options.edition, options.output)
