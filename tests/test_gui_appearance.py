"""Desktop theme preferences stay local and independent of the WebView's port."""

from __future__ import annotations

import json

import pytest
from test_gui_assets import INDEX, STATIC, _run_component_in_node

from chemrefine import paths
from chemrefine.gui import appearance
from chemrefine.gui.app import create_app

_TOKEN = {"X-ChemRefine-Token": "theme-test"}
_URL = "/api/desktop/theme"
_BASE = "http://127.0.0.1:30172"


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    return paths.config_home() / "theme"


def post(client, body, *, origin=_BASE):
    return client.post(_URL, base_url=_BASE, json=body, headers={**_TOKEN, "Origin": origin})


def test_theme_survives_private_launch_on_another_port(config):
    first = create_app(token="theme-test", desktop=True).test_client()
    assert first.get("/api/bootstrap", headers=_TOKEN).get_json()["theme"] is None
    assert not config.exists()
    reply = post(first, {"theme": "dark"})
    assert reply.cache_control.no_store and reply.get_json() == {"theme": "dark"}
    assert config.read_bytes() == b"dark"
    second = create_app(token="theme-test", desktop=True).test_client()
    fresh = second.get("/api/bootstrap", base_url="http://127.0.0.1:32498", headers=_TOKEN)
    assert fresh.get_json()["theme"] == "dark"
    assert post(second, {"theme": "light"}).get_json() == {"theme": "light"}
    assert config.read_bytes() == b"light"
    browser = create_app(token="theme-test").test_client()
    assert browser.get("/api/bootstrap", headers=_TOKEN).get_json()["theme"] is None
    assert post(browser, {"theme": "dark"}).status_code == 400
    assert config.read_bytes() == b"light"


def test_only_a_session_owner_can_set_a_single_named_theme(config):
    client = create_app(token="theme-test", desktop=True).test_client()
    assert client.post(_URL, json={"theme": "dark"}).status_code == 401
    assert post(client, {"theme": "dark"}, origin="https://example.invalid").status_code == 400
    for data in [{}, {"theme": "dark", "other": "value"}, {"theme": []}, {"theme": "other"}]:
        assert post(client, data).status_code == 400
    assert not config.exists()


def test_corrupt_or_unwritable_preference_does_not_block_startup(config, monkeypatch):
    client = create_app(token="theme-test", desktop=True).test_client()
    assert post(client, {"theme": "dark"}).status_code == 200
    config.write_bytes(b"dark\x00extraneous")
    assert appearance.preferred() is None
    monkeypatch.setattr(appearance.portable_files, "is_private", lambda *a, **k: k.get("directory"))
    assert appearance.preferred() is None
    monkeypatch.setattr(appearance.portable_files, "is_private", lambda *a, **k: False)
    assert post(client, {"theme": "light"}).status_code == 400
    assert config.read_bytes() == b"dark\x00extraneous"


def test_web_theme_is_optional_and_rapid_desktop_toggles_save_in_order():
    result = _run_component_in_node("""
    (async()=>{
      global.document={documentElement:{dataset:{}}};
      window.matchMedia=()=>({matches:true});
      const b=builder();
      b.setTheme(undefined);
      const os=document.documentElement.dataset.theme;
      await b.toggleTheme();
      const stored=JSON.stringify(localStorage._d);
      b.desktopMode=true;
      let release;
      const calls=[];
      b.api=async(method,path,body)=>{
        calls.push([method,path,body]);
        if(calls.length===1) await new Promise(resolve=>{release=resolve});
        return body;
      };
      const first=b.toggleTheme();
      await b.toggleTheme();
      release();await first;
      const final=document.documentElement.dataset.theme;
      b.api=async()=>null;
      await b.toggleTheme();
      console.log(JSON.stringify([os,stored,final,calls,b.theme,b.themeSaving,b.themeNotice]));
    })();
    """)
    os_mode, stored, final, calls, theme, saving, notice = json.loads(result)
    assert os_mode == "dark" and json.loads(stored) == {"cr-theme": "light"}
    assert final == "light"
    assert calls == [["POST", _URL, {"theme": value}] for value in ["dark", "light"]]
    assert theme == "dark" and not saving and notice
    assert 'role="switch" aria-label="Dark mode"' in INDEX.read_text(encoding="utf-8")
    assert ':root[data-theme="dark"]' in (STATIC / "theme.css").read_text(encoding="utf-8")
