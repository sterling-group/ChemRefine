"""Compute profile endpoints protected by the GUI's session token gate."""

from __future__ import annotations

from typing import Any, Self

from flask import Blueprint, Response, current_app, request
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from chemrefine import compute, worker_registry
from chemrefine.errors import ConfigError

routes = Blueprint("compute", __name__, url_prefix="/api/compute")


@routes.after_request
def private(response: Response) -> Response:
    """Keep account references, hostnames and device lists out of HTTP caches."""
    response.cache_control.no_store = True
    return response


@routes.get("")
def index() -> dict[str, Any]:
    """List profiles and local capabilities without any provider requests."""
    return _with_workers(compute.inventory())


def _with_workers(data: dict[str, Any]) -> dict[str, Any]:
    """Show the last verified installations for each exact profile, without logging in."""
    if current_app.config["CHEMREFINE_DESKTOP"]:
        for profile in data["targets"]:
            if profile.get("host"):
                target = compute.Target.model_validate(profile)
                entry = worker_registry.current(target)
                profile["worker_python"] = entry.python
                profile["worker_key"] = entry.key
                profile["environments"] = [
                    {
                        "key": item.key,
                        "label": (
                            f"{item.extra.replace(',', ' + ')} · {item.version} · "
                            f"{item.generation[:8] or item.wheel[:8]}"
                            if item.wheel
                            else f"Original location · {item.version}"
                        ),
                    }
                    for item in worker_registry.options(target)
                ]
    return data


@routes.post("/worker-select")
def select_worker() -> dict[str, bool]:
    """Switch the next connection without changing the worker used by any saved job."""
    body = _private_body()
    if body.keys() != {"name", "host", "key"} or not all(isinstance(v, str) for v in body.values()):
        raise ConfigError("Choose a saved worker.")
    with current_app.extensions["desktop_tools"].worker_change():
        if current_app.extensions["worker_setup"].running():
            raise ConfigError("Wait for worker setup in Compute to finish.")
        worker_registry.choose(body["name"], body["host"], body["key"])
    return {"ok": True}


@routes.get("/resources")
@routes.post("/resources")
def resources() -> dict[str, Any]:
    """Read the offline resource report, assessing a saved workflow only on POST."""
    from chemrefine.resource_report import describe

    if request.method == "POST":
        body = compute.decode_object(request.get_data())
        path = body.get("config_path")
        if (
            body.keys() != {"config_path"}
            or not isinstance(path, str)
            or not (path.strip() and path.isprintable())
        ):
            raise ConfigError("Supply only a nonempty config_path string.")
        return describe(path)
    return describe()


@routes.post("")
def create() -> dict[str, Any]:
    """Create one profile from the same schema used for saved records."""
    return _with_workers(compute.add(compute.decode_object(request.get_data())))


@routes.delete("/<name>")
def delete(name: str) -> dict[str, Any]:
    """Remove a saved reference by name."""
    return _with_workers(compute.remove(name))


@routes.post("/check")
def check() -> dict[str, Any]:
    """Query the named account only when explicitly requested."""
    from chemrefine.compute_ibm import check_ibm

    body = compute.decode_object(request.get_data())
    if body.keys() != {"name"}:
        raise ConfigError("Supply only the name of a saved service.")
    service = compute.get_service(body["name"])
    return check_ibm(service.account, service.instance)


@routes.post("/check-cloud")
def check_cloud_profile() -> dict[str, bool]:
    """Check one saved provider's compute access without launching any resources."""
    from chemrefine.cloud_provider import check_cloud

    body = compute.decode_object(request.get_data())
    if body.keys() != {"name"}:
        raise ConfigError("Supply only the name of a saved cloud profile.")
    check_cloud(compute.get_cloud(body["name"]))
    return {"ok": True}


class _Request(BaseModel):
    """Strict request bodies with no coercion, duplicate keys or echoed inputs."""

    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)

    @classmethod
    def read(cls) -> Self:
        """Validate the JSON before inspecting local inputs or contacting a provider."""
        try:
            return cls.model_validate(compute.decode_object(request.get_data()))
        except ValidationError:
            raise ConfigError(
                "Invalid cloud request. Check the required fields and values."
            ) from None


class _Plan(_Request):
    """Select a profile and an input directory for a fixed worker count."""

    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
    directory: str = Field(pattern=r"^[^\x00-\x1f]+$", max_length=4096)
    workers: int = Field(ge=1, le=256)


class _Launch(_Plan):
    """The launch must carry an explicit, single-use plan approval."""

    approve: str = Field(pattern=r"^[a-f0-9]{64}$")


class _Status(_Request):
    """Select a single local record by run ID."""

    run_id: str = Field(pattern=r"^[a-f0-9]{20}$")


class _Down(_Status):
    """The caller must confirm termination separately from choosing the run."""

    confirm: bool


@routes.post("/plan")
def plan() -> dict[str, Any]:
    """Show the files, estimate and approval for a proposed cloud run."""
    from chemrefine import cloud_run

    body = _Plan.read()
    return cloud_run.preview(body.name, body.directory, body.workers)


@routes.post("/launch")
def launch() -> dict[str, Any]:
    """Submit only the exact reviewed plan."""
    from chemrefine import cloud_run

    body = _Launch.read()
    return cloud_run.launch(body.name, body.directory, body.workers, body.approve)


@routes.post("/status")
def status() -> dict[str, Any]:
    """Read the latest local snapshot of one run."""
    from chemrefine import cloud_run

    return cloud_run.status(_Status.read().run_id)


@routes.post("/recover")
def recover() -> dict[str, Any]:
    """Request recovery of an existing run. Only its recorded workers are eligible."""
    from chemrefine import cloud_run

    return cloud_run.recover(_Status.read().run_id)


@routes.post("/down")
def down() -> dict[str, Any]:
    """Terminate one run only on an explicit boolean confirmation."""
    from chemrefine import cloud_run

    body = _Down.read()
    if not body.confirm:
        raise ConfigError("Confirm termination of this run's cloud workers.")
    return cloud_run.down(body.run_id)


@routes.get("/runs")
def runs() -> dict[str, Any]:
    """List recent cloud runs for this user."""
    from chemrefine import cloud_run

    return {"runs": cloud_run.recent()}


def _private_body(limit: int = 16384) -> dict[str, Any]:
    """Only an authenticated, same-origin desktop session can send provider keys."""
    if (
        not current_app.config["CHEMREFINE_DESKTOP"]
        or request.remote_addr != "127.0.0.1"
        or not request.host.startswith("127.0.0.1:")
        or request.origin != f"http://{request.host}"
        or request.mimetype != "application/json"
        or not 0 < (request.content_length or 0) <= limit
    ):
        raise ConfigError("Use the local ChemRefine desktop to connect an account.")
    return compute.decode_object(request.get_data(cache=False))


@routes.post("/ibm-instances")
@routes.post("/ibm-connect")
@routes.post("/cloud-connect")
def connect() -> dict[str, Any]:
    """Exchange credentials on loopback. Never return request bodies or raw provider errors."""
    from chemrefine import cloud_connect, ibm_connect

    body = _private_body()
    try:
        if request.path == "/api/compute/cloud-connect":
            return cloud_connect.handle(body)
        key = body.get("key")
        if isinstance(key, str):
            if request.path == "/api/compute/ibm-instances" and body.keys() == {"key"}:
                return {"instances": ibm_connect.discover(key)}
            if (
                request.path == "/api/compute/ibm-connect"
                and body.keys() == {"name", "key", "instance"}
                and isinstance(body["name"], str)
                and isinstance(body["instance"], str)
            ):
                return compute.connect_ibm(body["name"], key, body["instance"])
        raise ConfigError("Supply the required connection fields.")
    except ConfigError:
        raise
    except Exception:  # noqa: S110 - exclude credential-bearing diagnostics
        pass
    raise ConfigError("Connection failed. Check your network and system credential store.")


@routes.post("/ssh-check")
def check_ssh() -> dict[str, str]:
    """Run a read-only compatibility probe on an explicitly selected, saved SSH target."""
    from chemrefine import remote

    data = compute.decode_object(request.get_data())
    if data.keys() != {"name"}:
        raise ConfigError("Choose a saved SSH profile.")
    return remote.check_connection(data["name"])


@routes.get("/ssh-aliases")
def ssh_aliases() -> dict[str, list[str]]:
    """Suggest plain SSH aliases from the desktop only, without evaluating config commands."""
    from chemrefine import remote

    return {"aliases": remote.aliases() if current_app.config["CHEMREFINE_DESKTOP"] else []}


@routes.post("/slurm")
def desktop_slurm() -> dict[str, Any]:
    """Guard desktop cluster actions with the same private origin as worker setup."""
    body = _private_body()
    reply: dict[str, Any] = current_app.extensions["slurm_desk"].request(body)
    return reply


@routes.post("/worker-start")
def start_worker() -> dict[str, Any]:
    """Launch an explicitly approved setup outside the HTTP request lifetime."""
    body = _private_body()
    if (
        body.keys() - {"repair"} != {"name", "host", "confirm", "extra", "mode", "timeout_minutes"}
        or type(body.get("repair", False)) is not bool
        or body["confirm"] is not True
        or not all(isinstance(body[key], str) for key in ("name", "host", "extra", "mode"))
    ):
        raise ConfigError("Confirm the target, package source and setup options.")
    with current_app.extensions["desktop_tools"].worker_change():
        reply: dict[str, Any] = current_app.extensions["worker_setup"].start(
            body["name"],
            body["host"],
            body["extra"],
            body["mode"],
            body["timeout_minutes"],
            repair=body.get("repair", False),
        )
    return reply


@routes.post("/worker-status")
def worker_status() -> dict[str, Any]:
    """Reconnect a desktop to a specific setup or to its latest setup without replaying it."""
    body = _private_body()
    if body.keys() != {"attempt"} or not isinstance(body["attempt"], str):
        raise ConfigError("Specify a worker setup ID.")
    reply: dict[str, Any] = current_app.extensions["worker_setup"].status(body["attempt"])
    return reply


@routes.post("/install-worker")
def install_worker() -> dict[str, str]:
    """Require local desktop origin, an existing profile and explicit approval."""
    from chemrefine.worker_setup import install

    body = _private_body()
    if (
        body.keys() != {"name", "confirm", "extra"}
        or body["confirm"] is not True
        or not isinstance(body["extra"], str)
    ):
        raise ConfigError("Confirm the worker installation and choose its packages.")
    with current_app.extensions["desktop_tools"].worker_change():
        if current_app.extensions["worker_setup"].running():
            raise ConfigError("Wait for worker setup in Compute to finish.")
        return install(body["name"], confirm=True, extra=body["extra"], isolated=False)


@routes.post("/jobs")
def job_overview() -> dict[str, Any]:
    """Aggregate local receipts for the native desktop only."""
    from chemrefine.gui import jobs

    return jobs.handle(_private_body())


@routes.post("/program-pick")
def program_pick() -> dict[str, Any]:
    """Pick a local folder or preview a vendor installation step without executing it."""
    from chemrefine.gui import program_setup

    return program_setup.choose(_private_body())


@routes.post("/program-install")
def program_install() -> dict[str, Any]:
    """Keep installer questions on the authenticated desktop, separate from routine status."""
    body = _private_body()
    result: dict[str, Any] = current_app.extensions["vendor_setup"].handle(body)
    return result


@routes.post("/program-links")
def program_links() -> dict[str, Any]:
    """List or change the desktop's private installation links for a saved computer."""
    result: dict[str, Any] = current_app.extensions["desktop_tools"].connections(_private_body())
    return result


@routes.post("/tools")
def desktop_tools() -> dict[str, Any]:
    """Do not expose local maintenance to forwarded browsers or unauthenticated pages."""
    body = _private_body()
    result: dict[str, Any] = current_app.extensions["desktop_tools"].request(
        body, worker_active=current_app.extensions["worker_setup"].running
    )
    return result


@routes.post("/team-link")
def team_link() -> dict[str, Any]:
    """Keep account linking on the native, same-origin loopback session."""
    from chemrefine.team_connection import configure

    return configure(_private_body())


@routes.post("/project-tools")
def project_tools() -> dict[str, Any]:
    """Never permit a coordinator client to select a path on the service."""
    from chemrefine.gui.project_tools import handle

    return handle(_private_body())


@routes.post("/cloud-controls")
def cloud_controls() -> dict[str, Any]:
    """Expose resource reconciliation only on the native loopback session."""
    from chemrefine.cloud_controls import control

    return control(_private_body())


@routes.post("/diagnostics")
def diagnostics() -> dict[str, Any]:
    """Preview and write only an allowlisted report from this local desktop."""
    result: dict[str, Any] = current_app.extensions["diagnostics"].handle(_private_body())
    return result


@routes.post("/molecules")
def molecules() -> dict[str, Any]:
    """Only accept bounded uploads through the authenticated desktop session."""
    from chemrefine.gui.molecules import handle

    return handle(_private_body(6 * 1024 * 1024))
