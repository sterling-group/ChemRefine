"""Open and close the installed Linux desktop in a disposable display and home."""

from __future__ import annotations

import os
import sys
import tempfile
import time
from typing import Any
from unittest.mock import patch


def _check_home_preview(window: Any) -> None:
    """Exercise the real Home canvas and footer in both palettes, without saving preferences."""
    # The pinned click-reaction example has 31 atoms and 32 display sticks.
    # Count the finished gradient strokes, excluding their solid outlines.
    for _ in range(150):
        if window.evaluate_js(
            """(() => {
                const ui = window.Alpine?.$data(document.body);
                const button = Array.from(document.querySelectorAll('.cr-objective'))
                  .find(b => b.querySelector('b')?.textContent === 'Reaction paths');
                if (!button || !ui?.chemistry?.elements?.C ||
                    !ui.library.rows.some(r => r.id === 'transition-state' && r.xyz)) return false;
                button.click();
                return true;
            })()"""
        ):
            break
        time.sleep(0.1)
    else:
        raise RuntimeError("Missing reaction example on Home.")
    for _ in range(150):
        result = window.evaluate_js(
            r"""(() => {
                const ui = Alpine.$data(document.body);
                const card = document.querySelector('.cr-demo');
                const canvas = card.querySelector('canvas');
                const caption = card.querySelector('.cr-caption');
                const hint = card.querySelector('.cr-gesture');
                if (!canvas.offsetHeight || !caption.textContent.includes('Click reaction'))
                    return null;
                const ctx = canvas.getContext('2d'), initial = ui.theme;
                const stroke = ctx.stroke;
                let sticks = 0;
                ctx.stroke = function(...args) {
                    if (this.strokeStyle instanceof CanvasGradient) sticks++;
                    return stroke.apply(this, args);
                };
                const lum = color => {
                    const rgb = color.match(/[\d.]+/g).map(Number);
                    if (rgb.length !== 3) return NaN;
                    const [r,g,b] = rgb.map(x => x / 255).map(x =>
                        x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4);
                    return 0.2126*r + 0.7152*g + 0.0722*b;
                };
                try {
                    for (const mode of ['light','dark']) {
                        ui.setTheme(mode);
                        sticks = 0;
                        ui.redrawScenes();
                        if (sticks !== 32) return mode + ' reaction bonds: ' + sticks;
                        const bottom = canvas.getBoundingClientRect().bottom;
                        for (const el of [caption, hint]) {
                            if (!el.offsetWidth || el.getBoundingClientRect().top < bottom)
                                return mode + ' hidden or overlapping ' + el.className;
                            const css = getComputedStyle(el);
                            const a = lum(css.color), b = lum(css.backgroundColor);
                            const ratio = (Math.max(a,b) + .05) / (Math.min(a,b) + .05);
                            if (!(ratio >= 4.5)) return mode + ' contrast: ' + el.className;
                        }
                    }
                    return 'ok';
                } finally {
                    ctx.stroke = stroke;
                    ui.setTheme(initial);
                    ui.chooseObjective('energy');
                }
            })()"""
        )
        if result is not None:
            if result != "ok":
                raise RuntimeError(f"Invalid Home preview: {result}")
            return
        time.sleep(0.1)
    raise RuntimeError("Reaction preview did not render.")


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
                            stage[0] = "Home reaction preview"
                            _check_home_preview(window)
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
