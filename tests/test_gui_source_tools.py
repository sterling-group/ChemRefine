"""Desktop diagnostics remain available without a trusted installer manifest."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from test_cluster_builder import _run

from chemrefine import desktop_updates as updates
from chemrefine.gui import maintenance
from chemrefine.gui.app import create_app


@pytest.mark.parametrize("invalid", [False, True])
def test_unavailable_manifest_limits_tools_to_diagnostics(tmp_path, monkeypatch, invalid):
    """Source installs and damaged manifests must never acquire installer authority."""
    monkeypatch.setattr(updates, "sys", SimpleNamespace(prefix=tmp_path / "python"))
    if invalid:
        (tmp_path / "manifest.json").write_text('{"edition": "private"}', encoding="utf-8")
    start = Mock(side_effect=AssertionError("No maintenance jobs without an installer identity"))
    monkeypatch.setattr(maintenance.Session, "_execute", start)
    monkeypatch.setattr(updates, "configure", Mock(side_effect=AssertionError("No preferences")))
    app = create_app(token="session", desktop=True, heartbeat=lambda: None)
    client = app.test_client()
    site = "http://127.0.0.1:45001"

    def post(body):
        return client.post(
            "/api/compute/tools",
            base_url=site,
            headers={"X-ChemRefine-Token": "session", "Origin": site},
            json=body,
        )

    reply = post({"action": "status"})
    assert reply.status_code == 200 and reply.cache_control.no_store
    view = reply.get_json()
    assert not view["busy"] and not view["identity"] and not view["preferences"]
    assert not view["releases"] and not view["suites"] and view["inventory"] is None
    assert "Diagnostics" in view["message"] and "private" not in reply.text
    for body in (
        {"action": "check"},
        {"action": "settings", "channel": "preview", "mode": "notify", "confirm": True},
        {"action": "install", "extra": "pyscf", "confirm": True},
        {"action": "validate", "extra": "core", "confirm": True},
    ):
        assert post(body).status_code == 400
    start.assert_not_called()
    assert post({"action": "status"}).get_json() == view


def test_source_tools_select_diagnostics_without_settings():
    """A source session can arrive through Tools or the Home validation shortcut."""
    view = _run("""
        b.page='tools'; b.tools.tab='validate';
        b.privateRequest=async()=>({identity:null,preferences:null,message:'Diagnostics only'});
        await b.toolTask();
        send({tab:b.tools.tab,message:b.tools.message,busy:b.tools.busy});
    """)
    assert view == {"tab": "diagnostics", "message": "Diagnostics only", "busy": False}
