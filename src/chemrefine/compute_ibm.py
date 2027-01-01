"""Explicit IBM connection checks and interactive account setup for the CLI.

The Runtime SDK owns the account format. Its account selectors are local to this
machine. Neither operation constructs a primitive, session, batch or job.
"""

from __future__ import annotations

import getpass
import json
import logging
import re
import subprocess
import sys
import tempfile
import warnings
from collections.abc import Iterator
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from typing import Any

from chemrefine import compute, credential_store, io, portable_files
from chemrefine import runtime as host_runtime
from chemrefine.compute import validate_ibm_selectors
from chemrefine.errors import ConfigError


@contextmanager
def _quiet_sdk(message: str) -> Iterator[None]:
    """Keep SDK diagnostics, including account details, out of this CLI process's output."""
    level = logging.root.manager.disable
    try:
        logging.disable(logging.CRITICAL)
        with redirect_stdout(None), redirect_stderr(None):
            yield
        return
    except (Exception, KeyboardInterrupt):
        # Drop the original exception before surfacing our own diagnostic.
        error = ConfigError(message)
    finally:
        logging.disable(level)
    raise error


_INSTALL = (
    "IBM connection commands require qiskit-ibm-runtime 0.50.x. "
    "Install it in this environment with python -m pip install 'qiskit-ibm-runtime~=0.50.0'."
)


def _runtime() -> Any:
    """Import the optional SDK only in the CLI setup process or an isolated check worker."""
    with _quiet_sdk(_INSTALL):
        if not version("qiskit-ibm-runtime").startswith("0.50."):
            raise ValueError
        return import_module("qiskit_ibm_runtime").QiskitRuntimeService


def _account_path() -> Path:
    """Locate the Runtime 0.50 account file without creating one on a connection check."""
    return Path.home() / ".qiskit" / "qiskit-ibm.json"


def check_ibm(account: str, instance: str) -> dict[str, Any]:
    """List accessible device names in a time-limited process isolated from the GUI."""
    validate_ibm_selectors(account, instance)
    if compute.managed_account(account):
        from chemrefine import ibm_connect

        return {"backends": ibm_connect.verify(desktop_key(account), instance)}
    # Never import the SDK or alter logging or standard streams in a GUI thread.
    # Only selectors cross stdin. The child looks up its own saved credentials.
    program = (
        "import json, sys\n"
        "from chemrefine.compute_ibm import _probe_ibm\n"
        "print(json.dumps(_probe_ibm(**json.load(sys.stdin))))"
    )
    try:
        result = subprocess.run(  # noqa: S603 - fixed program, no shell or user-supplied argv
            [host_runtime.python(), "-P", "-c", program],
            input=json.dumps({"account": account, "instance": instance}).encode(),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=60,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise ConfigError("IBM connection check timed out after 60 seconds.") from None
    except OSError:
        raise ConfigError("Could not start the IBM connection check.") from None
    if result.returncode:
        raise ConfigError(
            "IBM connection check failed. Verify the saved account and exact instance on "
            "this host, credentials and network access. " + _INSTALL
        )
    try:
        names = json.loads(result.stdout)
    except ValueError:
        names = None
    if not isinstance(names, list) or not all(
        isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", name) for name in names
    ):
        raise ConfigError("Invalid IBM connection check response.")
    return {"backends": sorted(set(names))}


def _probe_ibm(account: str, instance: str) -> list[str]:
    """Read device names for one saved account, in a dedicated child process only."""
    runtime = _runtime()
    with _quiet_sdk(
        "IBM account unavailable. Check the saved name and matching instance on this machine."
    ):
        path = _account_path()
        # SDK reads can create a missing account file. A check must leave it absent.
        if not io.file_there(path):
            raise ValueError
        saved_instance = runtime.saved_accounts(filename=str(path), name=account)[account].get(
            "instance"
        )
        # Passing an instance to the SDK overrides the file's value. Verify it first.
        if saved_instance != instance:
            raise ValueError

    with _quiet_sdk(
        "IBM connection check failed. Check credentials, network and instance access. "
        "Use a unique instance name or its CRN."
    ):
        service = runtime(filename=str(path), name=account, instance=instance)
        # A service name can match several instances. The SDK will aggregate their devices.
        field = "crn" if instance.startswith("crn:") else "name"
        (crn,) = [item["crn"] for item in service.instances() if item[field] == instance]
        if not crn.startswith("crn:") or service.active_instance() != crn:
            raise ValueError
        names = [device.name for device in service.backends(instance=crn, simulator=False)]
        if service.active_instance() != crn:
            raise ValueError
        return names


def _prompt() -> str:
    """Require affirmative consent and stop before getpass could fall back to echo."""
    print(
        "The IBM SDK stores your API key in plain text in ~/.qiskit/qiskit-ibm.json. "
        "Only continue on a trusted personal machine with a private home directory.\n"
        "Type yes to save a new named account: ",
        end="",
        file=sys.stderr,
        flush=True,
    )
    if sys.stdin.readline().strip().casefold() != "yes":
        raise ConfigError("IBM account setup cancelled.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            key = getpass.getpass("IBM Cloud API key (hidden): ")
    except (OSError, EOFError, getpass.GetPassWarning, KeyboardInterrupt):
        raise ConfigError(
            "Cannot read a hidden API key. Use a private interactive terminal."
        ) from None
    if not key.isprintable() or not key.strip() or key.strip() != key:
        raise ConfigError("A nonempty IBM Cloud API key without surrounding spaces is required.")
    return key


def _save(runtime: Any, account: str, instance: str, key: str) -> None:
    """Stage the SDK write privately so a failure cannot truncate an existing account file."""
    path = _account_path()
    with io.user_write(path):
        if io.absent(path.parent):
            portable_files.mkdir_private(path.parent, exist_ok=True)
        if not portable_files.is_private(path.parent, directory=True, relaxed=True):
            raise ValueError
        with tempfile.TemporaryDirectory(dir=path.parent) as private:
            staged = Path(private) / path.name
            try:
                info = path.lstat()
            except FileNotFoundError:
                info = None
            if info and not portable_files.is_private(path, relaxed=True):
                raise ValueError
            contents = path.read_bytes() if info else b"{}"
            if account in json.loads(contents):
                raise ValueError
            io.atomic_write(staged, contents, mode=0o600)
            runtime.save_account(
                filename=str(staged),
                name=account,
                instance=instance,
                token=key,
                channel="ibm_quantum_platform",
                overwrite=False,
                set_as_default=False,
            )
            if info is None:
                # Fail if another writer created the file while the SDK was saving.
                path.hardlink_to(staged)
            elif path.lstat().st_ctime_ns == info.st_ctime_ns and path.read_bytes() == contents:
                staged.replace(path)
            else:
                raise ValueError


def setup_ibm(account: str, instance: str) -> None:
    """Save a new non-default account locally after interactive consent, without connecting."""
    if not sys.stdin.isatty() or not sys.stderr.isatty():
        raise ConfigError("IBM setup needs an interactive terminal. Do not pipe an API key.")
    if account in {"default", "default-ibm-cloud", "default-ibm-quantum-platform"}:
        raise ConfigError("Choose a non-default name for the new IBM account.")
    validate_ibm_selectors(account, instance)
    runtime = _runtime()
    key = _prompt()
    try:
        with _quiet_sdk(
            "Could not save the IBM account. Choose an unused account name and check "
            "permissions on your private SDK account file."
        ):
            _save(runtime, account, instance, key)
    finally:
        del key


def desktop_key(account: str) -> str:
    """Retrieve an IBM key locally without persisting a second copy."""
    value = credential_store.get("ibm", account)
    if not value:
        raise ConfigError("Missing saved key. Unlink this profile and reconnect IBM Quantum.")
    return value


def runtime_service(factory: Any, **options: Any) -> Any:
    """Resolve a local profile, keeping the provider pinned to the linked instance."""
    import os
    from contextlib import suppress

    from chemrefine import ibm_connect

    selector = options.get("name")
    if not isinstance(selector, str) or not selector.startswith("chemrefine:"):
        return factory(**options)
    profile = compute.get_service(selector.removeprefix("chemrefine:"))
    if options.get("instance") not in (None, profile.instance):
        raise ConfigError("Select the exact instance linked to this IBM profile.")
    if not compute.managed_account(profile.account):
        # The SDK aggregates all matches when given a non-unique instance name.
        with suppress(Exception):
            service = factory(name=profile.account, instance=profile.instance)
            field = "crn" if profile.instance.startswith("crn:") else "name"
            (crn,) = [row["crn"] for row in service.instances() if row[field] == profile.instance]
            if crn.startswith("crn:") and service.active_instance() == crn:
                return service
        raise ConfigError("Check the saved IBM account and select one unique instance or CRN.")
    if options.get("channel") not in (None, "ibm_quantum_platform"):
        raise ConfigError("Use the IBM Quantum Platform channel with this profile.")
    if not ibm_connect.instance_region(profile.instance):
        raise ConfigError("Relink the IBM Quantum profile to a supported instance CRN.")

    # Runtime 0.50 reads IAM_URL directly. Its Cloud SDK clients can also
    # override endpoints via environment, ibm-credentials.env or VCAP.
    # Check effective settings before retrieving the key, without modifying
    # the caller's or any other thread's process environment.
    checked = False
    with suppress(Exception):
        if (
            options.keys() - {"name", "channel", "instance"}
            or os.environ.get("SSLKEYLOGFILE")
            or os.environ.get("IAM_URL")
            not in (None, "", "https://iam.cloud.ibm.com", "https://iam.cloud.ibm.com/")
            or os.environ.get("QISKIT_FUNCTIONS_EXPERIMENTAL")
        ):
            raise ValueError
        read = import_module("ibm_cloud_sdk_core.utils").read_external_sources
        for service_name, endpoint in (
            ("global_search", "https://api.global-search-tagging.cloud.ibm.com"),
            ("global_catalog", "https://globalcatalog.cloud.ibm.com/api/v1"),
        ):
            config = read(service_name)
            if config.get("URL") not in (None, "", endpoint, endpoint + "/") or (
                config.get("DISABLE_SSL", "").lower() == "true"
            ):
                raise ValueError
        checked = True
    if not checked:
        raise ConfigError("Use the standard verified IBM endpoints with a desktop profile.")
    key = desktop_key(profile.account)
    with suppress(Exception):
        service = factory(channel="ibm_quantum_platform", token=key, instance=profile.instance)
        if service.active_instance() == profile.instance:
            return service
    raise ConfigError("Could not verify the linked IBM Quantum instance.")
