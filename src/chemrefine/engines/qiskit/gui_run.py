"""Review and execute one saved local workflow with an exact, invocation-only IBM grant."""

from __future__ import annotations

import hashlib
import logging
import re
import sys
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from chemrefine import io, recovery, slurm
from chemrefine.config import Config
from chemrefine.engines.api import plan_inputs
from chemrefine.engines.qiskit.estimates import estimate_usage, estimate_work, runtime_controls
from chemrefine.errors import ChemRefineError, ConfigError
from chemrefine.hardware_access import allow_hardware
from chemrefine.recovery import Action
from chemrefine.validate import validate_config_text


class Workflow(BaseModel):
    """Non-secret, immutable launch arguments. No provider credentials or approval token."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: Path
    digest: str
    action: Action
    target: str | int | None
    instance_fingerprint: str | None = None
    trust_digest: str | None = None

    def launch_options(self) -> dict[str, Any]:
        """Bind the native desktop review to the same local run as the provider ticket."""
        return {
            "config_path": str(self.path),
            "action": self.action.value,
            "target": self.target,
            "compute_profile": None,
            "max_cores": None,
            "max_gpus": None,
        }

    def read(self) -> Config:
        """Check and parse the same text, including in the detached driver."""
        text = io.read_utf8(self.path, what="config")
        if hashlib.sha256(text.encode()).hexdigest() != self.digest:
            raise ConfigError("The file changed. Reopen the saved workflow and review it again.")
        report = validate_config_text(text, base_dir=self.path.parent)
        if not report.ok or report.config is None:
            raise ConfigError("Validate and correct the saved workflow before reviewing it.")
        return report.config

    def placement(self, config: Config) -> tuple[str, str, str | None, int] | None:
        """Consider every possible submission even when a cache makes estimates incomplete."""
        if self.target is not None and not self.action.takes_target:
            raise ConfigError("Choose all steps for Run or Resume.")
        selected = (
            recovery.resolve_target(config, self.target)
            if self.target is not None
            else config.steps[-1]
        )
        if self.action in (Action.REBUILD_CACHE, Action.REBUILD_NMS):
            return None
        first_step = selected.step if self.action == Action.RERUN_ERRORS else 1
        targets = [
            control
            for step in plan_inputs(config).steps
            if step.engine == "qiskit" and step.step >= first_step
            for control in runtime_controls(step).values()
            if control.backend_name and not control.retrieve_job_ids
        ]
        if not targets:
            return None
        if not slurm.dispatch_locally(config.dispatch):
            raise ConfigError("GUI hardware runs require local dispatch.")
        if any(not value.free_only or value.mode == "session" for value in targets):
            raise ConfigError(
                "GUI hardware runs require free_only on IBM Open Plan in job or batch mode."
            )
        if any(value.resubmission_policy != "refuse_unresolved" for value in targets):
            raise ConfigError("Resolve outstanding jobs first and use refuse_unresolved.")
        placements = {(t.backend_name, t.account_name, t.instance) for t in targets}
        if len(placements) != 1:
            raise ConfigError("Use one IBM backend, saved account and instance per hardware run.")
        backend, account, instance = placements.pop()
        if (
            not backend
            or backend.startswith("REPLACE_")
            or not account
            or account.startswith("REPLACE_")
        ):
            raise ConfigError("Select an IBM device and a named saved account.")
        return backend, account, instance, first_step

    def review(self, *, online: bool) -> tuple[dict[str, Any], Workflow | None]:
        """Keep workload inspection offline until the user explicitly requests a live check."""
        config = self.read()
        placement = self.placement(config)
        work = estimate_work(config)
        data: dict[str, Any] = {
            "work": work,
            "backend": None,
            "account_name": None,
            "instance": None,
            "usage": None,
            "ticket": None,
        }
        if placement:
            backend, account, instance, _ = placement
            # Cached zero survivors can truncate a fresh-pass estimate. A rerun may
            # change that outcome. Never invite approval with missing hardware rows.
            if len(work["rows"]) != sum(s.engine == "qiskit" for s in config.steps):
                raise ConfigError("Incomplete workload estimate. Resolve earlier steps first.")
            data.update(backend=backend, account_name=account, instance=instance)
            if online:
                usage, fingerprint = _live_usage(config, placement)
                data.update(usage=usage, instance_ref=fingerprint[:12])
                return data, self.model_copy(update={"instance_fingerprint": fingerprint})
        return data, None


def _live_usage(
    config: Config, placement: tuple[str, str, str | None, int]
) -> tuple[dict[str, Any], str]:
    """Bind the balance to its exact instance, even with an implicit SDK selector."""
    _, account, instance, first_step = placement
    usage = estimate_usage(
        config, account, instance, first_step=first_step, include_binding=True
    ).copy()
    fingerprint = usage.pop("instance_fingerprint", None)
    if not isinstance(fingerprint, str) or not re.fullmatch("[0-9a-f]{64}", fingerprint):
        raise ConfigError("Cannot verify the IBM instance. Check the Runtime worker version.")
    return usage, fingerprint


def drive(arguments: str, backend: str) -> int:
    """Recheck the saved file, target and live balance before permitting even cache mutation."""
    logging.basicConfig(level=logging.INFO)
    try:
        workflow = Workflow.model_validate_json(arguments)
        config = workflow.read()
        placement = workflow.placement(config)
        if placement is None or placement[0] != backend:
            raise ConfigError("Hardware target changed. Review the workflow again.")
        _, fingerprint = _live_usage(config, placement)
        if workflow.instance_fingerprint != fingerprint:
            raise ConfigError("The IBM instance changed. Review the account and balance again.")
        if workflow.trust_digest is not None:
            from chemrefine.gui.trust import summary

            if summary(workflow.launch_options())["digest"] != workflow.trust_digest:
                raise ConfigError("Workflow inputs changed during verification. Review again.")
        with allow_hardware(backend, binding=fingerprint):
            return recovery.execute(config, workflow.action, target=workflow.target)
    except ChemRefineError as exc:
        logging.getLogger("chemrefine").error("%s", exc)
        return exc.exit_code


if __name__ == "__main__":
    sys.exit(drive(*sys.argv[1:]))
