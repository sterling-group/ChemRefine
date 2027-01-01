"""Open and close the installed Linux desktop in a disposable display and home."""

from __future__ import annotations

import os
import sys
import tempfile
import time
from typing import Any
from unittest.mock import patch


def main() -> None:
    """Exercise private-mode WebKit with the real launcher, listener and installed assets."""
    with tempfile.TemporaryDirectory() as temp:
        for name in ("HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME"):
            os.environ[name] = temp
        # Mesa may otherwise create new shader cache files during WebKit shutdown.
        os.environ.update(
            PYWEBVIEW_GUI="gtk",
            LIBGL_ALWAYS_SOFTWARE="1",
            MESA_SHADER_CACHE_DISABLE="true",
            CHEMREFINE_NO_UPDATE_CHECK="1",
        )
        # Ubuntu 24.04's system GTK bindings match the Python 3.12 desktop job.
        if "--bundled" not in sys.argv:
            sys.path.append("/usr/lib/python3/dist-packages")
        import webview

        if "--bundled" in sys.argv:
            from importlib import import_module
            from pathlib import Path

            gi = import_module("gi")
            for module in (gi, webview):
                if not Path(module.__file__).is_relative_to(sys.prefix):
                    raise RuntimeError("Renderer was imported from outside the package.")

        from chemrefine import compute, desktop

        # Populate the disposable home only. Never connect or submit a job in this smoke test.
        compute.add({"kind": "cluster", "name": "Demo", "host": "sample.invalid", "max_cores": 4})

        if "--bundled" in sys.argv:
            from chemrefine import team_client, team_records, workflows

            local = team_client.connect()
            local.call("create", project="sample")
            record = team_records.bundled_workflow(workflows.slurm_reference()["id"])
            local.call("put", project="sample", document=record.model_dump(mode="json"))

        create = webview.create_window
        ready: list[bool] = []
        stage = ["Workflow library"]

        def watch(*args: Any, **kwargs: Any) -> Any:
            """Wait for authenticated application state before dismissing the window."""
            window = create(*args, **kwargs)

            def loaded() -> None:
                """Check the real bundled controls without any remote connection."""

                def select(label: str) -> None:
                    """Activate only visible, named controls in the isolated test window."""
                    stage[0] = label
                    # A tab can change before Alpine has made its controls visible.
                    # Poll for readiness and click at most once in the same UI task.
                    for _ in range(150):
                        if window.evaluate_js(
                            "(()=>{const item=Array.from(document.querySelectorAll('button'))"
                            ".find(b=>b.offsetWidth && !b.disabled && "
                            f"b.innerText.trim()==='{label}');"
                            "if(!item)return false;item.click();return true;})()"
                        ):
                            return
                        time.sleep(0.1)
                    raise RuntimeError(f"Missing enabled control {label}.")

                def wait_for(label: str) -> None:
                    """Allow the desktop's authenticated API to respond."""
                    stage[0] = label
                    for _ in range(150):
                        if window.evaluate_js(
                            f"document.body.innerText.toLowerCase().includes('{label.lower()}')"
                        ):
                            return
                        time.sleep(0.1)
                    raise RuntimeError(f"Missing desktop view {label}.")

                try:
                    for _ in range(100):
                        if window.evaluate_js(
                            "document.body.innerText.includes('Workflow library') && "
                            "document.body.innerText.includes('Projects') && "
                            "location.search === '' && location.hash === ''"
                        ):
                            wait_for("Start a study")
                            select("Prepare molecule")
                            select("Load water")
                            wait_for("parity consistent")
                            select("Builder")
                            select("Workflow map")
                            wait_for("Choose a role")
                            select("Done")
                            window.evaluate_js(
                                """Array.from(document.querySelectorAll('.workspace-nav button'))
                                .find(b=>b.textContent.trim()==='Compute').click();true"""
                            )
                            for _ in range(100):
                                if window.evaluate_js(
                                    """document.body.innerText.includes('Water reference') &&
                                    document.body.innerText.includes('Jobs & results') &&
                                    !!document.querySelector('.sd-build').textContent"""
                                ):
                                    if "--bundled" in sys.argv:
                                        select("Jobs")
                                        wait_for("Refresh jobs")
                                        select("Tools")
                                        wait_for("Engine packages")
                                        select("Validation")
                                        wait_for("Scientific contracts")
                                        select("Run checks")
                                        wait_for("8 of 8 checks passed")
                                        select("Updates")
                                        wait_for("Check for updates")
                                        select("Diagnostics")
                                        select("Preview report")
                                        wait_for("chemrefine.support/1")
                                        select("Cloud")
                                        select("Review limits")
                                        wait_for("Open estimates")
                                        select("Projects")
                                        wait_for("Restore a snapshot")
                                        wait_for("Pin for comparison")
                                        select("Refresh")
                                        wait_for("Pin for comparison")
                                        stage[0] = "project list after refresh"
                                        if not window.evaluate_js(
                                            """(() => {
                                                const list = document.querySelector(
                                                  '.team-page .result-list');
                                                return list.querySelectorAll('.result-item')
                                                  .length===1 && !list.querySelector('.empty-note');
                                            })()"""
                                        ):
                                            raise RuntimeError("Conflicting project list states.")
                                        # Native autofill can set a search value before an input
                                        # event reaches Alpine. Submit the visible controls.
                                        window.evaluate_js(
                                            """(() => {
                                               const form = document.querySelector(
                                                 '.team-page form.result-filters');
                                               form.elements.namedItem('query').value='missing-qa';
                                               form.requestSubmit();
                                            })();true"""
                                        )
                                        wait_for("No matching versions")
                                        select("Clear filters")
                                        wait_for("Pin for comparison")
                                    ready.append(True)
                                    break
                                time.sleep(0.1)
                            break
                        time.sleep(0.1)
                finally:
                    window.destroy()

            window.events.loaded += loaded
            return window

        with (
            patch.object(webview, "create_window", watch),
            patch.object(desktop, "_browser", side_effect=RuntimeError("Native launch failed")),
        ):
            if desktop.main() or not ready:
                raise RuntimeError(f"The installed WebKit window stopped at {stage[0]}.")


if __name__ == "__main__":
    main()
