"""Private compute profiles for one user, separate from projects and run outputs.

Inventory is offline. A service names an account in the provider's own store.
Only the explicit connection check needs to consult that account.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import socket
from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple, Self

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

from chemrefine import credential_store, io, paths, portable_files, slurm
from chemrefine.errors import ConfigError, WriteRefusedError
from chemrefine.resources import ComputeResource, HostAlias, ResourceName

_NAME = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}"
_RESERVED = "here"


class _Record(BaseModel):
    """Closed schema shared by the on-disk and HTTP representations."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid", hide_input_in_errors=True)


class Target(_Record):
    """A machine or scheduler and the run's resource ceilings."""

    name: ResourceName
    kind: Literal["local", "slurm", "ssh", "cloud", "cluster"]
    max_cores: int = Field(gt=0)
    max_gpus: int | None = Field(default=None, ge=0)
    host: HostAlias | None = None

    def to_resource(self, *, local: ComputeResource) -> ComputeResource:
        """Project a saved target, applying host limits only to local execution."""
        cpus, gpus = self.max_cores, self.max_gpus
        if self.kind == "local":
            cpus, gpus = local.limits(cpus, gpus)
        return ComputeResource(name=self.name, kind=self.kind, cpus=cpus, gpus=gpus)

    @model_validator(mode="after")
    def _check_host(self) -> Self:
        """Allow only a single SSH alias, and only for a remote machine."""
        if (self.kind in ("ssh", "cloud", "cluster")) != (self.host is not None):
            raise ValueError("Only SSH and cloud targets require an SSH alias.")
        return self


class _IBMSelectors(_Record):
    """The two references shared by provider setup and linked services."""

    account: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
    instance: str = Field(
        pattern=r"^([A-Za-z0-9]([A-Za-z0-9_. -]{0,126}[A-Za-z0-9_.-])?|"
        r"crn:v1:[A-Za-z0-9.\-_/+:]{1,505})$"
    )

    @model_validator(mode="after")
    def _explicit_instance(self) -> Self:
        """Require a specific instance for both setup and lookup."""
        if self.instance.casefold() == "auto":
            raise ValueError("Choose an explicit instance name or CRN.")
        return self


def validate_ibm_selectors(account: str, instance: str) -> None:
    """Check the account and instance before setup using the saved service schema."""
    try:
        _IBMSelectors(account=account, instance=instance)
    except ValidationError:
        raise ConfigError(
            "Provide an IBM account alias and an explicit instance name or CRN."
        ) from None


class Service(_IBMSelectors):
    """A named provider account paired with one instance name or CRN."""

    name: ResourceName
    kind: Literal["ibm"]


# Accept identifiers only, with no URL, embedded credentials, path traversal or shell syntax.
# The cloud still verifies that the image exists in the selected region.
_IMAGE_PART = r"[A-Za-z0-9][A-Za-z0-9_.-]*"
_CONTAINER = rf"{_IMAGE_PART}(?:/{_IMAGE_PART})*(?::{_IMAGE_PART})?"
_IMAGES = {
    "aws": r"ami-[a-zA-Z0-9-]+",
    "gcp": rf"projects/{_IMAGE_PART}/global/(?:images|machineImages)/{_IMAGE_PART}",
    "azure": (
        rf"{_IMAGE_PART}(?::{_IMAGE_PART}){{3}}|"
        rf"/CommunityGalleries/{_IMAGE_PART}/Images/{_IMAGE_PART}|"
        rf"/subscriptions/{_IMAGE_PART}/resourceGroups/{_IMAGE_PART}/providers/"
        rf"Microsoft\.Compute/galleries/{_IMAGE_PART}/images/{_IMAGE_PART}/versions/{_IMAGE_PART}"
    ),
    "do": _IMAGE_PART,
    "runpod": _CONTAINER,
    "oci": rf"ocid1\.image\.{_IMAGE_PART}(?::{_IMAGE_PART})?",
}


class CloudProfile(_Record):
    """A bounded on-demand request for one provider and region, with no credentials."""

    name: ResourceName
    kind: Literal["elastic"]
    provider: Literal["aws", "gcp", "azure", "do", "runpod", "oci"]
    region: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9-]{0,62}$")
    cpus: int = Field(ge=1, le=1024)
    memory_gb: int = Field(ge=1, le=16384)
    accelerator: str | None = Field(None, pattern=rf"^{_NAME}$")
    gpus: int = Field(0, ge=0, le=16)
    max_workers: int = Field(ge=1, le=256)
    max_minutes: int = Field(ge=1, le=1440)
    hourly_usd: float = Field(ge=0.000001, le=100_000, allow_inf_nan=False)
    budget_usd: float = Field(ge=0.000001, le=10_000_000, allow_inf_nan=False)
    image_id: str | None = Field(None, min_length=1, max_length=512)

    def to_resource(self) -> ComputeResource:
        """Describe one worker without the image ID, rate, budget or any launch authority."""
        return ComputeResource(
            name=self.name,
            kind=self.kind,
            cpus=self.cpus,
            gpus=self.gpus,
            memory_gb=self.memory_gb,
            accelerator=self.accelerator,
            provider=self.provider,
            region=self.region,
            max_workers=self.max_workers,
            max_minutes=self.max_minutes,
            prepared_image=self.image_id is not None,
        )

    @model_validator(mode="after")
    def _validate_resources(self) -> Self:
        """Keep GPU selections consistent and accept only provider-specific image references."""
        if (self.accelerator is None) != (self.gpus == 0):
            raise ValueError("Specify a GPU model and a positive GPU count together.")
        if self.provider == "runpod" and self.gpus == 0:
            raise ValueError("Select a GPU for a RunPod profile.")
        if self.image_id is not None:
            image = self.image_id
            if self.provider != "oci" and image.startswith("docker:"):
                pattern, image = _CONTAINER, image.removeprefix("docker:")
            else:
                pattern = _IMAGES[self.provider]
            if not re.fullmatch(pattern, image):
                raise ValueError("Invalid image identifier for this provider.")
        return self


_Profile = Annotated[Target | Service | CloudProfile, Field(discriminator="kind")]
_PROFILE: TypeAdapter[_Profile] = TypeAdapter(_Profile)


class _Store(_Record):
    """Require an explicit supported version even for an empty document."""

    version: int = Field(ge=1, le=1)
    profiles: list[_Profile]


def decode_object(data: bytes) -> dict[str, Any]:
    """Read a store or GUI request, rejecting duplicate keys and hiding parser inputs."""

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError
        return result

    try:
        obj = json.loads(data.decode("utf-8"), object_pairs_hook=unique)
        if not isinstance(obj, dict):
            raise ValueError
    except (ValueError, RecursionError):
        raise ConfigError("Expected a JSON object with unique fields.") from None
    return obj


def config_directory() -> Path:
    """Honor only an absolute XDG location, never a directory relative to the project."""
    return paths.config_home()


def _path() -> Path:
    """Location of the versioned profile store."""
    return config_directory() / "compute.json"


def check_config_directory(path: Path, *, create: bool = False) -> None:
    """Reject symlinks and directories another user could write to."""
    if create and io.absent(path):
        with io.user_write(path):
            portable_files.mkdir_private(path, parents=True, exist_ok=True)
    if not portable_files.is_private(path, directory=True, relaxed=True):
        raise ConfigError("Use a user-owned ChemRefine config directory writable only by you.")


def _read(path: Path) -> dict[str, _Profile]:
    """Read a complete snapshot. Only a missing file permits starting from scratch."""
    try:
        check_config_directory(path.parent)
        if not portable_files.is_private(path):
            raise ConfigError("Use a user-owned regular compute.json file with mode 0600.")
        data = path.read_bytes()
    except FileNotFoundError:
        return {}
    except OSError:
        raise ConfigError("Cannot read compute.json. Check the config directory.") from None

    try:
        store = _Store.model_validate(decode_object(data))
        profiles = {entry.name: entry for entry in store.profiles}
        if len(profiles) != len(store.profiles) or _RESERVED in profiles:
            raise ValueError
    except (ValueError, ConfigError):
        raise ConfigError("Invalid or unsupported compute.json. Check saved profiles.") from None
    return profiles


def _here() -> Target:
    """Restrict the built-in CPU count to the process's affinity mask when available."""
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 1
    return Target(name=_RESERVED, kind="local", max_cores=cpus)


def _check_name(name: str) -> None:
    """Validate names supplied separately from the profile, including deletions."""
    if not isinstance(name, str) or not re.fullmatch(_NAME, name):
        raise ConfigError("Invalid compute profile name.")


def get_target(name: str) -> Target:
    """Resolve a run target without consulting a provider or connecting to a host."""
    _check_name(name)
    if name == _RESERVED:
        return _here()
    entry = _read(_path()).get(name)
    if not isinstance(entry, Target):
        raise ConfigError("Unknown compute target. Choose a saved machine or scheduler.")
    return entry


def get_service(name: str) -> Service:
    """Resolve an account reference, never its credentials."""
    _check_name(name)
    entry = _read(_path()).get(name)
    if not isinstance(entry, Service):
        raise ConfigError("Unknown compute service. Choose a saved IBM connection.")
    return entry


def get_cloud(name: str) -> CloudProfile:
    """Read a saved elastic request without contacting SkyPilot or a cloud provider."""
    _check_name(name)
    entry = _read(_path()).get(name)
    if not isinstance(entry, CloudProfile):
        raise ConfigError("Unknown cloud profile. Choose a saved elastic compute profile.")
    return entry


class ServiceReference(NamedTuple):
    """An engine service name and provider type, with no private account selectors."""

    name: str
    kind: str


class ResourceInventory(NamedTuple):
    """One offline snapshot. Services have names but cannot serve as compute targets."""

    resources: tuple[ComputeResource, ...]
    services: tuple[ServiceReference, ...]
    sbatch: bool


def _current_host() -> ComputeResource:
    """Use CPU affinity and explicit GPU allocation only, never best-effort GPU guesses."""
    return ComputeResource(
        name=_RESERVED, kind="local", cpus=_here().max_cores, gpus=slurm.inherited_gpu_count()
    )


def _project(profile: Target | CloudProfile, here: ComputeResource) -> ComputeResource:
    """Normalize each profile using the same host observation."""
    if isinstance(profile, CloudProfile):
        return profile.to_resource()
    return profile.to_resource(local=here)


def get_resource(name: str) -> ComputeResource:
    """Return an immutable worker description without contacting a service or scheduler."""
    _check_name(name)
    here = _current_host()
    if name == _RESERVED:
        return here
    entry = _read(_path()).get(name)
    if not isinstance(entry, (Target, CloudProfile)):
        raise ConfigError("Unknown compute target. Choose a saved resource, not a service.")
    return _project(entry, here)


def resource_inventory() -> ResourceInventory:
    """List worker limits and service names. No credential, GPU, network or queue queries."""
    here = _current_host()
    workers = [here]
    services = []
    for profile in _read(_path()).values():
        if isinstance(profile, Service):
            services.append(ServiceReference(profile.name, profile.kind))
        else:
            workers.append(_project(profile, here))
    return ResourceInventory(tuple(workers), tuple(services), slurm.sbatch_available())


def _inventory(profiles: dict[str, _Profile]) -> dict[str, Any]:
    """Describe the exact snapshot read or written, keeping local detection separate."""
    here = _here()
    targets = [here.model_dump()]
    services: list[dict[str, Any]] = []
    clouds: list[dict[str, Any]] = []
    for entry in profiles.values():
        if isinstance(entry, Target):
            targets.append(entry.model_dump())
        elif isinstance(entry, Service):
            services.append(entry.model_dump())
        else:
            clouds.append(entry.model_dump())
    return {
        "targets": targets,
        "services": services,
        "clouds": clouds,
        "machine": {
            "hostname": socket.gethostname(),
            "cpus": here.max_cores,
            "slurm": slurm.sbatch_available(),
        },
    }


def inventory() -> dict[str, Any]:
    """Return local capabilities and saved connections without creating files."""
    return _inventory(_read(_path()))


def _update(
    name: str, entry: list[_Profile] | None, *, expected: Service | None = None
) -> dict[str, Any]:
    """Serialize edits across processes on a stable lock file, then replace atomically."""
    if name == _RESERVED:
        raise ConfigError("The built-in target cannot be changed.")
    path = _path()
    try:
        with io.user_write(path):
            check_config_directory(path.parent, create=True)
            fd = portable_files.open_private(path.with_suffix(".lock"))
            with os.fdopen(fd, "r+b") as lock:
                portable_files.lock(lock.fileno())
                profiles = _read(path)
                if entry is None:
                    if expected is not None and profiles.get(name) != expected:
                        raise ConfigError("IBM connection changed. Check the account again.")
                    removed = profiles.pop(name, None)
                    if removed is None:
                        raise ConfigError("Unknown compute profile. Refresh the list.")
                    if isinstance(removed, Service) and managed_account(removed.account):
                        # Do not lose the reference if the user's vault is locked.
                        credential_store.delete("ibm", removed.account)
                else:
                    for item in entry:
                        if item.name in profiles or item.name == _RESERVED:
                            raise ConfigError("That profile name is already in use.")
                        profiles[item.name] = item
                store = _Store(version=1, profiles=list(profiles.values()))
                io.atomic_write(path, store.model_dump_json(indent=2).encode(), mode=0o600)
    except WriteRefusedError:
        raise ConfigError("Cannot save compute.json. Check permissions and free space.") from None
    return _inventory(profiles)


def add(payload: object) -> dict[str, Any]:
    """Create a profile without replacing any existing binding or echoing invalid fields."""
    try:
        entry = _PROFILE.validate_python(payload)
    except ValidationError:
        raise ConfigError(
            "Invalid compute profile. Check the name, required fields and limits. "
            "Use saved account names only. Never enter a key or token."
        ) from None
    if isinstance(entry, Service) and managed_account(entry.account):
        raise ConfigError("Use Connect IBM Quantum to add a desktop credential.")
    return _update(entry.name, [entry])


def managed_account(account: str) -> bool:
    """Recognize an opaque desktop vault reference, distinct from a named SDK account."""
    return re.fullmatch(r"desktop-ibm-[0-9a-f]{32}", account) is not None


def connect_ibm(name: str, key: str, instance: str) -> dict[str, Any]:
    """Bind a verified IBM instance to a fresh, opaque local credential reference."""
    from chemrefine import ibm_connect

    _check_name(name)
    if name == _RESERVED or name in _read(_path()):
        raise ConfigError("Choose an unused profile name.")
    if not key or key in name or key in instance:
        raise ConfigError("Enter the API key only in the private key field.")
    account = "desktop-ibm-" + secrets.token_hex(16)
    validate_ibm_selectors(account, instance)
    devices = ibm_connect.verify(key, instance)
    record = Service(name=name, kind="ibm", account=account, instance=instance)
    credential_store.save("ibm", account, key)
    try:
        _update(name, [record])
    except Exception:
        # A duplicate name, write refusal or competing client cannot orphan the key.
        credential_store.delete("ibm", account)
        raise
    return {"name": name, "backends": devices}


def disconnect_ibm(profile: Service) -> None:
    """Remove only this exact managed service while holding the profile store lock."""
    if not managed_account(profile.account):
        raise ConfigError("Use Compute to unlink a named SDK account.")
    _update(profile.name, None, expected=profile)


def remove(name: str) -> dict[str, Any]:
    """Forget a local reference without changing any provider account or running job."""
    _check_name(name)
    return _update(name, None)


def add_hosts(prefix: str, aliases: list[str], cpus: int, gpus: int) -> list[str]:
    """Register a complete set of SSH aliases in one locked profile-store transaction."""
    if not 1 <= len(aliases) <= 256 or len({a.casefold() for a in aliases}) != len(aliases):
        raise ConfigError("Expected 1 to 256 distinct SSH aliases.")
    try:
        entries = [
            Target(
                name=f"{prefix}-{i:03d}", kind="cloud", host=alias, max_cores=cpus, max_gpus=gpus
            )
            for i, alias in enumerate(aliases)
        ]
    except ValidationError:
        raise ConfigError("Invalid SSH alias, profile prefix or resource limits.") from None
    _update(entries[0].name, list(entries))
    return [entry.name for entry in entries]
