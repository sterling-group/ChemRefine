"""Offline visual and recovery checks. See docs/running/desktop-sessions.md for usage."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def compare(output: Path, baseline: Path) -> None:
    """Compare corresponding screenshots on the same OS, fonts and browser version."""
    from PIL import Image, ImageChops

    def shots(root: Path) -> set[str]:
        return {p.name for p in root.glob("*.png")}

    if shots(output) != shots(baseline):
        raise SystemExit("The set of captured workspaces changed.")
    changed = []
    for name in sorted(shots(output)):
        with Image.open(output / name) as image, Image.open(baseline / name) as prior:
            if prior.size != image.size:
                changed.append((name, "size"))
                continue
            diff = ImageChops.difference(image.convert("RGB"), prior.convert("RGB"))
            mask = diff.convert("L").point(lambda v: 255 if v > 24 else 0)
            fraction = mask.histogram()[255] / (diff.width * diff.height)
            if fraction > 0.01:
                changed.append((name, f"{fraction:.1%}"))
    if changed:
        raise SystemExit(f"Inspect changes in {changed}")


def main() -> None:
    """Use a temporary data directory and send single-use URLs only through stdin."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    target = args.output.resolve()
    node = shutil.which("node")
    if not node:
        raise SystemExit("Install Node and Playwright first.")
    target.mkdir(mode=0o700, parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as temp:
        env = {
            k: str(Path(temp) / k)
            for k in (
                "CHEMREFINE_HOME",
                "XDG_CONFIG_HOME",
                "XDG_STATE_HOME",
                "XDG_DATA_HOME",
                "XDG_CACHE_HOME",
                "MPLCONFIGDIR",
                "LOCALAPPDATA",
            )
        }
        os.environ.update(env, HOME=temp, USERPROFILE=temp, CHEMREFINE_NO_UPDATE_CHECK="1")
        from chemrefine.gui import serve

        for phase in ("capture", "recover"):
            with serve.desktop_session(browser=True) as (url, _):
                subprocess.run(  # noqa: S603 - fixed local browser smoke harness
                    [node, str(Path(__file__).with_suffix(".cjs")), str(target), phase],
                    input=url,
                    text=True,
                    check=True,
                    timeout=300,
                )
    if args.baseline:
        compare(target, args.baseline)


if __name__ == "__main__":
    main()
