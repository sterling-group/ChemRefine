"""Exercise the file handoff on two copies of a freshly built Mac preview."""

from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path


def main() -> None:
    """Use only the throwaway copy installed by build.sh, never a system installation."""
    from chemrefine import desktop_macos, desktop_updates

    installed, image = (Path(value).resolve(strict=True) for value in sys.argv[1:])
    root = Path.home().resolve().parent
    if (
        not root.name.startswith("chemrefine.")
        or installed != root / "Applications Études" / "ChemRefine.app"
        or installed != Path(sys.prefix).resolve().parents[2]
        or image.parent != root
        or image.suffix != ".dmg"
    ):
        raise RuntimeError("Refuse to test outside a disposable Mac build.")
    app = desktop_updates.identity()
    if not app.public_key or not app.check_daily:
        raise RuntimeError("Expected a QUAC verification key and daily release checks.")
    with image.open("rb") as stream:
        artifact = desktop_updates.Artifact(
            size=image.stat().st_size,
            sha256=hashlib.file_digest(stream, "sha256").hexdigest(),
        )
    # Release signing happens later. This test covers the local macOS handoff
    # using the identical build; signature and version checks have separate tests.
    offer = desktop_updates.Offer(
        build=app.build, revision=app.revision, channel=app.channel, artifact=artifact
    )
    previous = installed.stat().st_ino
    staged = desktop_macos.prepare(app, offer, image)
    incoming = staged.incoming.stat().st_ino
    mark = subprocess.run(  # noqa: S603 - read-only check of this disposable update
        ["/usr/bin/xattr", "-p", "com.apple.quarantine", str(staged.incoming)],
        capture_output=True,
        check=True,
        timeout=15,
    )
    if previous == incoming or not mark.stdout.strip():
        raise RuntimeError("Expected a separate copy marked as a web download.")
    staged.exchange(app, offer)
    if installed.stat().st_ino != incoming or staged.incoming.stat().st_ino != previous:
        raise RuntimeError("Could not preserve both copies across the app swap.")
    print("Mac application staging, code seal, quarantine and atomic exchange verified.")


if __name__ == "__main__":
    main()
