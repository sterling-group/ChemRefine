"""Private desktop bootstrap, run by the OS launchers with -I -B -X utf8."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import subprocess
import sys
import tempfile
from importlib import import_module
from pathlib import Path
from urllib.parse import urlsplit

HOME = Path(__file__).resolve().parent


def check(ok: object, reason: str) -> None:
    if not ok:
        raise RuntimeError(reason)


def prepare() -> Path:
    """Never select a system interpreter or an environment inherited from a shell."""
    private = HOME / "python"
    exe = private / ("python.exe" if os.name == "nt" else "bin/python3")
    check(sys.flags.isolated and Path(sys.prefix).samefile(private), "Wrong Python runtime")
    for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONSTARTUP"):
        os.environ.pop(name, None)
    os.environ.update(
        CHEMREFINE_PYTHON=str(exe),
        PYTHONNOUSERSITE="1",
        PYTHONSAFEPATH="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
    )
    return exe


def self_test(exe: Path, workspace: Path) -> None:
    """Exercise the installed program with only disposable data, offline."""
    os.environ["CHEMREFINE_NO_UPDATE_CHECK"] = "1"
    for area in ("CONFIG", "DATA", "STATE"):
        os.environ[f"XDG_{area}_HOME"] = str(workspace / area)
    os.environ.update(
        HOME=str(workspace),
        USERPROFILE=str(workspace),
        CHEMREFINE_HOME=str(workspace / "engines"),
        MPLCONFIGDIR=str(workspace / "plots"),
    )
    from rdkit import Chem

    import chemrefine
    from chemrefine import catalog, compute, runtime, team_client, team_records, workflows
    from chemrefine.config import load_config
    from chemrefine.engines import _provision
    from chemrefine.gui import serve

    info = json.loads((HOME / "manifest.json").read_text("utf-8"))
    check(chemrefine.__version__ == info["version"], "Application version mismatch")
    check(Path(chemrefine.__file__).is_relative_to(Path(sys.prefix)), "Wrong package")
    for name in (
        "webview",
        "nacl.signing",
        "scipy.linalg",
        "pandas",
        "numpy",
        "ase.io",
        "matplotlib",
        "keyring",
        "certifi",
    ):
        module = import_module(name)
        check(Path(module.__file__).is_relative_to(Path(sys.prefix)), f"External package {name}")
    # Check the platform-specific vault extension and verified HTTPS roots without
    # opening a keychain, contacting providers or reading the build account.
    vault_module, vault_class, _ = import_module("chemrefine.credential_store")._BACKENDS[
        sys.platform
    ]
    check(
        hasattr(import_module("keyring.backends." + vault_module), vault_class),
        "Missing OS credential manager",
    )
    check(Path(import_module("certifi").where()).is_file(), "Missing TLS roots")
    if sys.platform == "darwin":
        import_module("WebKit")
        from chemrefine import environments, portable_files

        trial = workspace / "Local engine test"
        portable_files.mkdir_private(trial)
        environments.prepare_macos(trial, print)
        check(runtime.env_python(trial).samefile(exe), "Engine runtime changed")
        check((trial / "bin" / "pip").is_file(), "Missing local package installer")
    elif sys.platform == "win32":
        import_module("win32security")
        import_module("clr")
    check(Chem.MolFromSmiles("O").GetNumAtoms() == 1, "RDKit failed to load")
    if info["native_planner"]:
        check(import_module("chemrefine._native").load() is not None, "Missing native planner")
    else:
        check(
            not list(Path(chemrefine.__file__).parent.glob("_chemrefine_planner_test*")),
            "Unexpected planner library",
        )
    wheel = Path(sys.prefix) / "chemrefine-wheel" / info["application"]["wheel"]
    with wheel.open("rb") as file:
        check(
            hashlib.file_digest(file, "sha256").hexdigest() == info["application"]["sha256"],
            "Missing or changed application wheel",
        )
    portable = Path(sys.prefix) / "worker-wheel" / f"chemrefine-{info['version']}-py3-none-any.whl"
    check(
        hashlib.sha256(portable.read_bytes()).hexdigest() == info["worker_sha256"],
        "Missing portable worker",
    )
    check(
        _provision._install_target("pyscf") == [f"chemrefine[pyscf] @ {wheel.resolve().as_uri()}"],
        "Engine source is not relocatable",
    )
    check(Path(runtime.python()).samefile(exe), "Wrong worker")
    from chemrefine import desktop_updates, qualification

    identity = desktop_updates.identity()
    check(identity.build == info["desktop_build"], "Wrong updater identity")
    studies = [row for row in workflows.search() if row.get("paper")]
    check(len(studies) == 150, "Missing Sterling study records")
    for row in studies:
        inputs = workflows.files(row["id"], version=row["version"])
        check(set(inputs) == set(row["files"]), "Missing Sterling study inputs")
    panel = Path(chemrefine.__file__).parent / "engines/qiskit/panel"
    for name in (
        "gui.js",
        "gui.css",
        "workflow.html",
        "step.html",
        "results.html",
        "nav.html",
        "tab.html",
    ):
        check((panel / name).is_file(), f"Missing quantum panel asset {name}")
    check(qualification.run("core", lambda _: None)["passed"], "Scientific contract check failed")
    child = subprocess.run(  # noqa: S603 - bundled executable, fixed offline probe
        [exe, "-I", "-B", "-X", "utf8", "-m", "chemrefine", "engines", "--json"],
        check=True,
        capture_output=True,
        timeout=60,
    )
    check("pyscf" in child.stdout.decode("utf-8"), "Engine metadata missing")
    # Every installer contains its own role, record and review tables.
    from chemrefine import role_actions, roles

    directory = roles.catalog()
    check(
        len(directory["roles"]) == 61 and len(directory["records"]) == 40,
        "Missing scientific interfaces",
    )
    examples = role_actions.examples()
    check(len(examples) == 26, "Missing local evidence actions")
    for code, example in examples.items():
        proof = role_actions.evaluate(code, example["inputs"], example["settings"])
        role_actions.validate_evidence(code, json.loads(json.dumps(proof)))
    check(
        (Path(chemrefine.__file__).parent / "data/install_worker.py.txt").is_file(),
        "Missing worker setup program",
    )
    from chemrefine import slurm_review, worker_setup, worker_wheels

    check(
        (Path(chemrefine.__file__).parent / "data/slurm_desk.py.txt").is_file(),
        "Missing Slurm workspace support",
    )
    check(
        workflows.slurm_reference()["extra"] in worker_wheels.EXTRAS,
        "Missing reference worker catalog",
    )
    reference = slurm_review.reference_study()
    check(load_config(reference / "input.yaml").role_plan is not None, "Missing water study roles")

    check(worker_setup._wheel()[1] == info["worker_sha256"], "Worker wheel mismatch")
    for abi in worker_wheels.SUPPORTED:
        for extra in worker_wheels.EXTRAS:
            catalog_files = worker_wheels.catalog(abi, extra)
            check(
                any(f.filename.startswith("pyscf-") for f in catalog_files) == (extra == "pyscf"),
                "Invalid offline dependency catalog",
            )
    sample = workflows.copy_workflow("pyscf-water", workspace / "Water study")
    check(load_config(sample).scratch_dir is None, "Desktop water example needs system scratch")
    compute.add({"name": "desk", "kind": "local", "max_cores": 2})
    check(compute.get_target("desk").max_cores == 2, "Profile round trip failed")
    compute.remove("desk")
    db = catalog.Catalog(catalog.default_root())
    db.initialize()
    db.verify()
    project = team_client.connect()
    project.call("create", project="lab")
    workflow = team_records.bundled_workflow("pyscf-water")
    project.call("put", project="lab", document=workflow.model_dump(mode="json"))
    check(
        project.call("get", project="lab", revision=workflow.revision)["document"]
        == workflow.model_dump(mode="json"),
        "Project data changed",
    )
    # The native installer must exercise the desktop-only controls in an empty home.
    from chemrefine import cloud_controls, project_backup
    from chemrefine.gui import diagnostics, molecules, trust

    parsed = molecules.handle(
        {"action": "read", "format": "xyz", "text": workflows.water_inputs()["step1.xyz"]}
    )["frames"][0]
    study = molecules.handle(
        {
            "action": "study",
            "goal": "energy",
            "folder": str(workspace / "New molecule"),
            "frames": [{"symbols": parsed["symbols"], "positions": parsed["positions"]}],
            "charge": 0,
            "multiplicity": 1,
            "confirm": True,
        }
    )
    decision = trust.Reviews()
    request = {"config_path": study["path"], "compute_profile": None, "action": "run"}
    review = decision.preview(request)
    check(review["steps"] == 1 and review["dispatch"] == "local", "Invalid guided study")
    decision.consume(request, review["ticket"])
    check(not cloud_controls.assess()["active"], "Unexpected cloud activity")
    snapshot = project_backup.backup(
        project_backup.operator(False), "lab", "local", workspace / "snapshot"
    )
    restored = project_backup.restore(
        project_backup.operator(False),
        workspace / "snapshot",
        "restored",
        "local",
        snapshot["digest"],
    )
    check(
        restored["records"] == 1
        and project.call("get", project="restored", revision=workflow.revision)["document"]
        == workflow.model_dump(mode="json"),
        "Restored workflow did not match",
    )
    report = diagnostics.Session().handle({"action": "preview"})["preview"]
    check(
        json.loads(report)["desktop"]["revision"] == info["revision"]
        and str(workspace) not in report,
        "Unexpected diagnostic fields",
    )
    with serve.desktop_session(browser=False) as (address, _):
        link = urlsplit(address)
        connection = http.client.HTTPConnection("127.0.0.1", link.port, timeout=10)
        try:
            for path in ("/", "/static/app.js", "/api/bootstrap"):
                connection.request(
                    "GET",
                    path,
                    headers={"X-ChemRefine-Launch": link.fragment.removeprefix("launch=")}
                    if path.startswith("/api/")
                    else {},
                )
                response = connection.getresponse()
                check(response.status == 200 and response.read(), "Desktop server startup failed")
        finally:
            connection.close()
    print(f"ChemRefine {info['version']} {info['edition']} on {info['target']} passed.")


def main() -> int:
    exe = prepare()
    if sys.argv[1:] == ["--self-test"]:
        with tempfile.TemporaryDirectory() as folder:
            self_test(exe, Path(folder).resolve())
        return 0
    if sys.argv[1:2] == ["--cli"]:
        from chemrefine import cli

        sys.argv = ["chemrefine", *sys.argv[2:]]
        cli.main()
        return 0
    from chemrefine import desktop
    from chemrefine.gui import serve

    if sys.platform == "win32":
        # pywebview otherwise falls back to legacy MSHTML, which cannot run the UI.
        try:
            renderer = import_module("webview.platforms.winforms").renderer
        except (Exception, SystemExit):
            renderer = None
        if renderer != "edgechromium":
            return desktop._browser(serve)
    return desktop.main()


if __name__ == "__main__":
    raise SystemExit(main())
