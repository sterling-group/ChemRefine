"""Read-only IBM Quantum discovery and local, instance-bound account storage.

Discovery exchanges an API key at IBM Cloud IAM and reads IBM Global Search.
Connection verification and subsequent managed use share an instance-pinned
Runtime SDK client. Credentials never become command-line or workflow options.
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import re
import ssl
import sys
import time
import warnings
from collections.abc import Iterator
from contextlib import ExitStack, closing, contextmanager, suppress
from importlib import import_module
from threading import Lock
from typing import Any, Literal
from urllib.parse import urlencode

from chemrefine.errors import ConfigError

_IAM = "iam.cloud.ibm.com"
_SEARCH = "api.global-search-tagging.cloud.ibm.com"
_REGIONS = frozenset({"us-east", "eu-de"})
_INSTANCE = re.compile(
    r"crn:v1:bluemix:public:quantum-computing:([a-z0-9-]+):a/[A-Za-z0-9_.-]+:[A-Za-z0-9_.-]+::"
)
_MAX_BYTES = 2 * 1024**2
_MAX_PAGES = 20
_INVALID = "IBM returned an unexpected response. Retry or check IBM Quantum service status."


_PREFIX = "chemrefine:"
_BACKENDS = {
    "win32": ("Windows", "WinVaultKeyring"),
    "darwin": ("macOS", "Keyring"),
    "linux": ("SecretService", "Keyring"),
}


def _object(data: str) -> dict[str, Any]:
    """Reject ambiguous responses and saved credentials, including duplicate JSON keys."""

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError
        return result

    result = json.loads(data, object_pairs_hook=unique)
    if not isinstance(result, dict):
        raise ValueError
    return result


def _tls() -> ssl.SSLContext:
    """Use the bundled trust roots or the system trust store in an unpackaged install."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    try:
        certifi = import_module("certifi")
    except ImportError:
        context.load_default_certs()
    else:
        context.load_verify_locations(cafile=certifi.where())
    return context


def _request(
    host: str,
    path: str,
    deadline: float,
    *,
    headers: dict[str, str],
    body: bytes,
) -> dict[str, Any]:
    """Refuse redirects, oversized responses and HTTP diagnostics containing credentials."""
    try:
        timeout = min(15.0, deadline - time.monotonic())
        if timeout <= 0:
            raise TimeoutError
        with closing(http.client.HTTPSConnection(host, timeout=timeout, context=_tls())) as client:
            client.set_debuglevel(0)
            client.request(
                "POST",
                path,
                body=body,
                headers={"Accept": "application/json", **headers},
            )
            with closing(client.getresponse()) as response:
                status = response.status
                if status == 200:
                    data = response.read(_MAX_BYTES + 1)
                    if len(data) <= _MAX_BYTES:
                        return _object(data.decode("utf-8"))
                    raise ValueError
    except TimeoutError:
        error = "IBM connection timed out. Check your network and try again."
    except (OSError, http.client.HTTPException):
        error = "Could not establish a verified HTTPS connection to IBM. Check your network."
    except (ValueError, RecursionError):
        error = _INVALID
    else:
        if status == 429:
            error = "IBM rate limit reached. Wait a moment and retry."
        elif host == _IAM and status in {400, 401, 403}:
            error = "IBM rejected this key. Check your IBM Cloud API key and try again."
        elif status in {401, 403}:
            error = (
                "IBM denied access. Check the API key's permissions for this account or instance."
            )
        else:
            error = "IBM could not complete the request. Check IBM service status and retry."
    # Keep exceptions carrying the raw HTTP response out of the error chain.
    raise ConfigError(error)


def _valid_key(key: object) -> bool:
    """Use the same bounded format on initial entry and credential retrieval."""
    return isinstance(key, str) and re.fullmatch(r"[!-~]{1,4096}", key) is not None


def _authorize(key: str, deadline: float) -> str:
    """Exchange a single IBM Cloud API key for a short-lived IAM access token."""
    if not _valid_key(key):
        raise ConfigError("Enter an IBM Cloud API key without spaces.")
    response = _request(
        _IAM,
        "/identity/token",
        deadline,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        body=urlencode(
            {"grant_type": "urn:ibm:params:oauth:grant-type:apikey", "apikey": key}
        ).encode("ascii"),
    )
    token = response.get("access_token")
    if (
        not isinstance(token, str)
        or token == key
        or not re.fullmatch(r"[A-Za-z0-9.~+/_=-]{1,65536}", token)
    ):
        raise ConfigError(_INVALID)
    return token


def _text(value: object, key: str, token: str) -> str:
    """Only explicitly selected fields may leave the connector. Refuse reflected secrets."""
    if (
        not isinstance(value, str)
        or not value.strip()
        or not value.isprintable()
        or len(value) > 512
        or key in value
        or token in value
    ):
        raise ConfigError(_INVALID)
    return value


def instance_region(instance: object) -> str | None:
    """Return a supported region only for a complete public service-instance CRN."""
    if not isinstance(instance, str) or len(instance) > 512:
        return None
    match = _INSTANCE.fullmatch(instance)
    return match[1] if match and match[1] in _REGIONS else None


def _instances(key: str, token: str, deadline: float) -> dict[str, dict[str, str]]:
    """Search IBM Cloud by service, retaining distinct CRNs even if names collide."""
    query: dict[str, Any] = {
        "query": "service_name:quantum-computing",
        "fields": ["crn", "name", "doc"],
    }
    by_crn: dict[str, dict[str, str]] = {}
    cursors: set[str] = set()
    for _ in range(_MAX_PAGES):
        result = _request(
            _SEARCH,
            "/v3/resources/search?limit=100",
            deadline,
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + token},
            body=json.dumps(query).encode("utf-8"),
        )
        items = result.get("items")
        if not isinstance(items, list) or len(items) > 100:
            raise ConfigError(_INVALID)
        for item in items:
            if not isinstance(item, dict):
                raise ConfigError(_INVALID)
            crn = _text(item.get("crn"), key, token)
            region = instance_region(crn)
            # Runtime 0.50 also excludes unallocated instances. Do not use the
            # cached backend list in extensions to authorize or list devices.
            doc = item.get("doc")
            if region and isinstance(doc, dict) and doc.get("extensions"):
                by_crn[crn] = {
                    "crn": crn,
                    "region": region,
                    "name": _text(item.get("name"), key, token),
                }
        cursor = result.get("search_cursor")
        if cursor is None or cursor == "" or not items:
            return by_crn
        if not isinstance(cursor, str) or len(cursor) > 65536 or cursor in cursors:
            raise ConfigError(_INVALID)
        cursors.add(cursor)
        query = {"search_cursor": cursor}
    raise ConfigError("IBM returned too many instances. Use a key scoped to a smaller account.")


def discover(key: str) -> list[dict[str, str]]:
    """List accessible US and European IBM Quantum instances without recording the key."""
    deadline = time.monotonic() + 45
    instances = _instances(key, _authorize(key, deadline), deadline)
    return sorted(instances.values(), key=lambda row: (row["name"].casefold(), row["crn"]))


# Runtime 0.50 can log private response details and the Cloud SDK enables
# http.client wire logging at DEBUG. Only mute the relevant IBM loggers.
_SDK_LOGGERS = (
    "ibm-cloud-sdk-core",
    "qiskit_ibm_runtime",
    "qiskit_ibm_runtime.accounts.account",
    "qiskit_ibm_runtime.api.session",
    "qiskit_ibm_runtime.qiskit_runtime_service",
)
_SDK_LOCK = Lock()
_SDK_USERS = 0
_SDK_RESTORE = ExitStack()


def _block_key_fallback(stack: ExitStack) -> None:
    """Stop Runtime before it warns with raw IAM details and retries with a bare key."""
    stack.enter_context(warnings.catch_warnings())
    warnings.filterwarnings("error", message=r"Unable to retrieve IBM Cloud access token\.")


@contextmanager
def private_sdk() -> Iterator[None]:
    """Temporarily protect IBM diagnostics, including nested and concurrent calls.

    Share process-level settings until the final caller exits. Never hold the
    lock across an SDK call, which may itself dispatch work on another thread.
    """
    global _SDK_USERS
    local_warnings = getattr(getattr(sys, "flags", None), "context_aware_warnings", False)
    with ExitStack() as local:
        if local_warnings:
            _block_key_fallback(local)
        with _SDK_LOCK:
            if not _SDK_USERS:
                if not local_warnings:
                    _block_key_fallback(_SDK_RESTORE)
                for name in _SDK_LOGGERS:
                    logger = logging.getLogger(name)
                    _SDK_RESTORE.callback(setattr, logger, "disabled", logger.disabled)
                    logger.disabled = True
            _SDK_USERS += 1
        try:
            yield
        except UserWarning as exc:
            if not str(exc).startswith("Unable to retrieve IBM Cloud access token."):
                raise
            # The original SDK warning includes raw IAM error text. It must
            # not be raised verbatim if credentials expire during a job.
            raise ConfigError("IBM authentication failed. Check access before retrying.") from None
        finally:
            with _SDK_LOCK:
                _SDK_USERS -= 1
                if not _SDK_USERS:
                    _SDK_RESTORE.close()


def _bound_service(factory: Any, instance: str, key: str) -> Any:
    """Open the exact public instance without reading or writing an SDK account."""
    with suppress(Exception), private_sdk():
        service = factory(channel="ibm_quantum_platform", token=key, instance=instance)
        if service.active_instance() == instance:
            return service
    raise ConfigError("Could not verify the linked IBM Quantum instance.")


def verify(key: str, instance: str) -> list[str]:
    """Revalidate visibility, then verify device access with the worker's SDK path."""
    if instance_region(instance) is None:
        raise ConfigError("Select an IBM Quantum instance from the list.")
    deadline = time.monotonic() + 45
    token = _authorize(key, deadline)
    if instance not in _instances(key, token, deadline):
        raise ConfigError("This instance is no longer available to this key. Refresh the list.")
    try:
        from qiskit_ibm_runtime import QiskitRuntimeService
    except ImportError:
        raise ConfigError("Install the qiskit-runtime extra in the CLI environment.") from None
    _check_endpoints()
    service = _bound_service(QiskitRuntimeService, instance, key)
    with suppress(Exception), private_sdk():
        backends = service.backends(instance=instance, simulator=False)
        names = {_text(backend.name, key, token) for backend in backends}
        if (
            names
            and all(re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", name) for name in names)
            and service.active_instance() == instance
        ):
            return sorted(names)
    # Runtime 0.50 can report an empty inventory on an authorization failure.
    raise ConfigError(
        "No accessible IBM hardware could be verified. Check this instance's "
        "backend permissions and IBM service status before retrying."
    )


def _selector(name: str) -> str:
    """Restrict keyring selectors to short, unprefixed, human-readable names."""
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", name):
        raise ConfigError(
            "Use an IBM connection name of 1 to 64 letters, digits, dots, underscores or "
            "hyphens, starting with a letter or digit."
        )
    return _PREFIX + name


def _vault(action: Literal["save", "get", "delete"], selector: str, record: str = "") -> str | None:
    """Use only the OS credential manager. Never fall back to file-based storage."""
    target = "ChemRefine/qiskit/ibm/" + selector
    with suppress(Exception):
        module, kind = _BACKENDS[sys.platform]
        vault = getattr(import_module("keyring.backends." + module), kind)()
        existing: str | None = vault.get_password(target, selector)
        if action == "save" and existing is None:
            vault.set_password(target, selector, record)
        elif action == "delete" and existing is not None:
            vault.delete_password(target, selector)
        return existing
    # OS and SDK errors may contain credentials. Never retain the original exception.
    raise ConfigError(
        "Cannot access the OS credential manager. Install keyring and unlock your "
        "Windows Credential Manager, macOS Keychain or Linux Secret Service."
    )


def connect(name: str, key: str, instance: str) -> list[str]:
    """Verify an exact instance before saving one local keyring entry under a new name."""
    selector = _selector(name)
    devices = verify(key, instance)
    record = json.dumps({"instance": instance, "key": key})
    if _vault("save", selector, record) is not None:
        raise ConfigError("IBM connection already exists. Choose a new name or disconnect it.")
    return devices


def disconnect(name: str) -> None:
    """Forget only the selected local IBM connection. Missing entries are already unlinked."""
    _vault("delete", _selector(name))


def _credentials(selector: str) -> tuple[str, str]:
    """Read both fields from one vault item without ever returning raw parser errors."""
    value = _vault("get", selector)
    if isinstance(value, str) and len(value) <= 16384:
        with suppress(ValueError, RecursionError):
            record = _object(value)
            if (
                record.keys() == {"instance", "key"}
                and instance_region(record["instance"])
                and _valid_key(record["key"])
            ):
                return record["instance"], record["key"]
    raise ConfigError("Missing or invalid saved IBM connection. Disconnect and reconnect it.")


def _check_endpoints() -> None:
    """Permit only verified IBM endpoints before opening a managed credential."""
    # Runtime reads IAM_URL directly. Global Search and Catalog also consider
    # ibm-credentials.env, the process environment and VCAP service bindings.
    with suppress(Exception):
        if os.environ.get("SSLKEYLOGFILE"):
            raise ValueError
        if os.environ.get("IAM_URL") not in (
            None,
            "",
            "https://iam.cloud.ibm.com",
            "https://iam.cloud.ibm.com/",
        ) or os.environ.get("QISKIT_FUNCTIONS_EXPERIMENTAL"):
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
        return
    raise ConfigError("Use the standard verified IBM endpoints with a managed connection.")


def runtime_service(factory: Any, **options: Any) -> Any:
    """Resolve chemrefine:NAME locally while preserving the normal SDK account interface."""
    selector = options.get("name")
    if not isinstance(selector, str) or not selector.startswith(_PREFIX):
        return factory(**options)
    _selector(selector.removeprefix(_PREFIX))
    if options.keys() - {"name", "channel", "instance"} or options.get("channel") not in (
        None,
        "ibm_quantum_platform",
    ):
        raise ConfigError("Use only an IBM Quantum Platform account and its exact instance.")
    _check_endpoints()
    instance, key = _credentials(selector)
    if options.get("instance") not in (None, instance):
        raise ConfigError("Select the exact instance linked to this IBM connection.")
    return _bound_service(factory, instance, key)
