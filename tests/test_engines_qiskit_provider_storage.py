"""Provider request records survive worker failure outside transient scratch storage."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from chemrefine import attempts
from chemrefine.config import StepConfig
from chemrefine.engines.api import get_step_engine
from chemrefine.engines.qiskit.components.journal import (
    RequestSummary,
    read_journal,
    request_digest,
)
from chemrefine.engines.qiskit.components.runtime import _runtime_journal
from chemrefine.engines.qiskit.components.runtime_options import RuntimeSamplerOptions
from chemrefine.errors import ConfigError
from chemrefine.slurm.script import (
    build_array_script,
    build_script,
    read_header,
    write_array_manifests,
)
from chemrefine.state import PipelineState, StepContext


@pytest.mark.parametrize(
    ("archive_id", "job_dir"),
    [("2", "2"), ("experiment", "experiment"), ("2", "2/experiment")],
)
def test_retry_refuses_prior_unresolved_request(tmp_path, monkeypatch, archive_id, job_dir):
    """Archive the same directories as the pipeline, then retry without touching a provider."""
    step = tmp_path / "step2"
    directory = step / job_dir / "provider_jobs"
    monkeypatch.setenv("CHEMREFINE_PROVIDER_JOURNAL_DIR", str(directory))
    options = RuntimeSamplerOptions(backend_name="ibm_test")
    digest = request_digest(b"unresolved request")
    summary = RequestSummary(kind="sampler", implementation="executor", backend="ibm_test")
    _runtime_journal(options).begin(digest, summary)
    attempts.archive_previous(step, [archive_id])

    retry = _runtime_journal(options)
    with pytest.raises(ConfigError, match="matching provider request remains intent"):
        retry.begin(digest, summary)
    assert read_journal(directory) == ()


def test_linked_journal_history_stays_with_its_structure(tmp_path, monkeypatch):
    """A different survivor or an explicit external journal has an independent history."""
    step = tmp_path / "step2"
    for sid in ("2", "3"):
        (step / sid / "experiment/provider_jobs").mkdir(parents=True)
    old, _ = attempts.archive_previous(step, ["2", "3"])
    directory = step / "2/experiment/provider_jobs"
    monkeypatch.setenv("CHEMREFINE_PROVIDER_JOURNAL_DIR", str(directory))
    options = RuntimeSamplerOptions(backend_name="ibm_test")
    assert _runtime_journal(options).history_directories == (old / "experiment/provider_jobs",)
    explicit = RuntimeSamplerOptions(backend_name="ibm_test", journal_dir=str(directory))
    assert _runtime_journal(explicit).history_directories == ()


@pytest.mark.parametrize(
    ("operation", "algorithm"), [("sp", "exact"), ("dynamics", "lattice_dynamics")]
)
@pytest.mark.parametrize("array", [False, True])
def test_provider_records_are_durable_before_failed_worker_copyback(
    tmp_path, operation, algorithm, array
):
    """Execute both real shell paths without submitting to SLURM or any quantum provider."""
    step = StepConfig(
        step=1,
        engine="qiskit",
        operation=operation,
        options={"algorithm": algorithm, "backend_python": sys.executable, "cores": 8},
    )
    engine = get_step_engine(step)
    output = tmp_path / "durable job"
    output.mkdir()
    source = output / "worker.py"
    source.write_text(
        "import json, os\nfrom pathlib import Path\n"
        "directory = Path(os.environ['CHEMREFINE_PROVIDER_JOURNAL_DIR'])\n"
        "directory.mkdir(parents=True)\n"
        "record = {'cwd': str(Path.cwd()), 'threads': os.environ['OMP_NUM_THREADS']}\n"
        "(directory / 'request.json').write_text(json.dumps(record))\n"
        "Path('result.json').write_text('{}')\nraise SystemExit(7)\n"
    )
    header = tmp_path / "header"
    header.write_text("#!/bin/bash\n")
    ctx = StepContext(
        step_cfg=step,
        step_dir=tmp_path,
        template_dir=tmp_path,
        template=None,
        operation=operation,
        scratch_dir=tmp_path / "scratch",
        prev_state=PipelineState(),
        charge=0,
        multiplicity=1,
        max_cores=2,
        slurm_template="header",
    )
    script = tmp_path / "job.sh"
    args = {
        "step_label": "quantum",
        "ntasks": 1,
        "cpus_per_task": 2,
        "slurm_header": read_header(header),
        "script_path": script,
        "output_dir": output,
        "scratch_dir": ctx.scratch_dir,
        "engine": engine.name,
        "operation": operation,
        "step": 1,
        "output_globs": engine.output_globs,
        "output_dirs": engine.output_dirs(ctx),
    }
    target = output / "result.json"
    command = ["bash", str(script)]
    if array:
        build_array_script(
            **args, run_block=engine.run_block(ctx, Path("$INP_NAME"), Path("$OUT_NAME"))
        )
        manifest = write_array_manifests([(source, target, "0")], tmp_path, step_label="quantum")
        command.append(str(manifest[0][0]))
    else:
        build_script(
            **args,
            job_name="quantum",
            input_path=source,
            structure_id="0",
            run_block=engine.run_block(ctx, source, target),
        )
    result = subprocess.run(
        command, env={**os.environ, "SLURM_ARRAY_TASK_ID": "0"}, capture_output=True, check=False
    )
    assert result.returncode == 7, result.stderr.decode()
    journal = output / "provider_jobs" / "request.json"
    record = json.loads(journal.read_text())
    assert Path(record["cwd"]).parent == ctx.scratch_dir
    assert record["threads"] == "2"
    assert journal.is_file() and target.is_file()
