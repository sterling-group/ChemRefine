"""Exercise the IBM discovery protocol with synthetic responses and no network access."""

from __future__ import annotations

import http.client
import json
import ssl
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.parse import parse_qs

import pytest

from chemrefine.engines.qiskit import ibm
from chemrefine.errors import ConfigError

_KEY = "placeholder+private&key!"
_TOKEN = "temporary.example_credential"
_AUTH = {"access_token": _TOKEN, "refresh_token": "never-return"}
_US = "crn:v1:bluemix:public:quantum-computing:us-east:a/test-account:aaaa::"
_EU = "crn:v1:bluemix:public:quantum-computing:eu-de:a/test-account:bbbb::"
_DOC = {"extensions": {"backends": ["ANY"]}}
_PAGE = {
    "items": [{"crn": _US, "doc": _DOC, "name": "lab"}, {"crn": _EU, "doc": _DOC, "name": "lab"}]
}


@pytest.fixture
def http_stub(monkeypatch):
    """Serve one canned response per connection, recording every outbound byte."""
    servers = []
    factory = Mock()
    monkeypatch.setattr(http.client, "HTTPSConnection", factory)
    monkeypatch.setattr(ibm, "_tls", lambda: ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT))

    def prepare(*responses):
        for response in responses:
            server = Mock()
            reply = server.getresponse.return_value
            if isinstance(response, Exception):
                server.request.side_effect = response
            elif isinstance(response, int):
                reply.status = response
                reply.read.side_effect = AssertionError("provider error body must never be read")
            else:
                reply.status = 200
                reply.read.return_value = (
                    response if isinstance(response, bytes) else json.dumps(response).encode()
                )
            servers.append(server)
        factory.side_effect = servers
        return factory, servers

    return prepare


def test_tls_checks_hostname_and_does_not_honor_ambient_key_logging(monkeypatch, tmp_path):
    monkeypatch.setenv("SSLKEYLOGFILE", str(tmp_path / "unwanted"))
    system = Mock(side_effect=ImportError)
    monkeypatch.setattr(ibm, "import_module", system)
    context = ibm._tls()
    assert context.check_hostname and context.verify_mode == ssl.CERT_REQUIRED
    assert not context.keylog_filename and not list(tmp_path.iterdir())
    bundled = Mock()
    monkeypatch.setattr(ibm.ssl, "SSLContext", Mock(return_value=bundled))
    client = Mock(return_value=SimpleNamespace(where=lambda: "/trusted/roots.pem"))
    monkeypatch.setattr(ibm, "import_module", client)
    assert ibm._tls() is bundled
    client.assert_called_once_with("certifi")
    bundled.load_verify_locations.assert_called_once_with(cafile="/trusted/roots.pem")


def test_discovery_uses_only_iam_and_global_search_and_filters_secrets(http_stub):
    first = {
        "items": [
            {"crn": _US, "name": "lab", "doc": {**_DOC, "token": _TOKEN}, "tags": [_KEY]},
            {"crn": _US.replace("us-east", "other"), "name": "unsupported"},
            {"crn": _US.replace("quantum-computing", "unrelated"), "name": "other"},
            {"crn": _US + "nested:resource", "name": "not an instance"},
            {"crn": _US.replace("aaaa", "cccc"), "name": "unallocated"},
            {"crn": _US.replace("aaaa", "dddd"), "name": "pending", "doc": {"extensions": {}}},
        ],
        "search_cursor": "https://not-a-destination.invalid/opaque",
    }
    factory, servers = http_stub(_AUTH, first, _PAGE)
    assert ibm.discover(_KEY) == [
        {"crn": _EU, "region": "eu-de", "name": "lab"},
        {"crn": _US, "region": "us-east", "name": "lab"},
    ]
    assert [call.args[0] for call in factory.call_args_list] == [
        "iam.cloud.ibm.com",
        "api.global-search-tagging.cloud.ibm.com",
        "api.global-search-tagging.cloud.ibm.com",
    ]
    for call, server in zip(factory.call_args_list, servers, strict=True):
        assert 0 < call.kwargs["timeout"] <= 15 and call.kwargs["context"].check_hostname
        server.set_debuglevel.assert_called_once_with(0)
        server.close.assert_called_once()
        server.getresponse.return_value.close.assert_called_once()
        server.getresponse.return_value.read.assert_called_once_with(ibm._MAX_BYTES + 1)
    auth = servers[0].request.call_args
    assert auth.args == ("POST", "/identity/token")
    assert auth.kwargs["headers"]["Content-Type"] == "application/x-www-form-urlencoded"
    assert parse_qs(auth.kwargs["body"].decode()) == {
        "grant_type": ["urn:ibm:params:oauth:grant-type:apikey"],
        "apikey": [_KEY],
    }
    for server in servers[1:]:
        args = server.request.call_args
        assert args.args == ("POST", "/v3/resources/search?limit=100")
        assert args.kwargs["headers"]["Authorization"] == f"Bearer {_TOKEN}"
        assert _KEY not in repr(args)
    assert json.loads(servers[1].request.call_args.kwargs["body"]) == {
        "query": "service_name:quantum-computing",
        "fields": ["crn", "name", "doc"],
    }
    assert json.loads(servers[2].request.call_args.kwargs["body"]) == {
        "search_cursor": first["search_cursor"]
    }


@pytest.mark.parametrize(
    "crn,host", [(_US, "quantum.cloud.ibm.com"), (_EU, "eu-de.quantum.cloud.ibm.com")]
)
def test_verify_uses_exact_region_and_crn_and_only_lists_real_hardware(http_stub, crn, host):
    devices = {
        "devices": [
            {"name": "ibm_z", "status": {"name": "online"}, "is_simulator": False},
            {"name": "ibm_a", "other": _KEY},
            {"name": "ibm_z"},
            {"name": "sim", "is_simulator": True},
            {"name": "mock", "class": "mock"},
        ]
    }
    factory, servers = http_stub(_AUTH, _PAGE, devices)
    assert ibm.verify(_KEY, crn) == ["ibm_a", "ibm_z"]
    assert factory.call_count == 3 and factory.call_args.args == (host,)
    servers[2].request.assert_called_once_with(
        "GET",
        "/api/v1/backends",
        body=None,
        headers={
            "Accept": "application/json",
            "Authorization": f"Bearer {_TOKEN}",
            "Service-CRN": crn,
            "IBM-API-Version": "2026-04-15",
        },
    )


def test_empty_inventory_is_distinct_from_failed_verification(http_stub):
    http_stub(_AUTH, {"items": []}, _AUTH, _PAGE, {"devices": []})
    assert ibm.discover(_KEY) == []
    assert ibm.verify(_KEY, _EU) == []


@pytest.mark.parametrize("key", [None, "", " ", "has space", "trailing\n", "á", "0" * 4097])
def test_invalid_keys_are_rejected_before_transport(http_stub, key):
    factory, _ = http_stub()
    with pytest.raises(ConfigError, match="key"):
        ibm.discover(key)
    factory.assert_not_called()


@pytest.mark.parametrize("instance", [None, "lab", _US + "\r\nX-Extra: injected", _US + "x" * 512])
def test_only_a_cloud_resource_name_can_select_an_instance(http_stub, instance):
    factory, _ = http_stub()
    with pytest.raises(ConfigError, match="Select"):
        ibm.verify(_KEY, instance)
    factory.assert_not_called()


def test_verify_refreshes_visibility_and_refuses_a_crn_from_another_key(http_stub):
    factory, _ = http_stub(
        _AUTH, _PAGE, _AUTH, {"items": [{"crn": _US, "doc": _DOC, "name": "lab"}]}
    )
    selection = ibm.discover(_KEY)[0]["crn"]
    with pytest.raises(ConfigError, match="Refresh"):
        ibm.verify("different-api-key", selection)
    assert factory.call_count == 4


@pytest.mark.parametrize(
    "responses,reason",
    [
        ([400], "rejected"),
        ([401], "rejected"),
        ([_AUTH, 403], "denied"),
        ([_AUTH, _PAGE, 429], "rate limit"),
        ([_AUTH, _PAGE, 503], "status"),
        ([302], "status"),
        ([_AUTH, 307], "status"),
        ([_AUTH, _PAGE, 308], "status"),
        ([TimeoutError(_KEY)], "timed out"),
        ([ssl.SSLError(_KEY)], "HTTPS"),
        ([_AUTH, http.client.InvalidURL(_TOKEN)], "HTTPS"),
        ([b'{"access_token":"a","access_token":"b"}'], "unexpected"),
        ([b"a" * (ibm._MAX_BYTES + 1)], "unexpected"),
        ([{"access_token": _KEY}], "unexpected"),
        ([{"access_token": "token\n"}], "unexpected"),
        ([{}], "unexpected"),
        ([_AUTH, {"items": None}], "unexpected"),
        ([_AUTH, {"items": [None]}], "unexpected"),
        ([_AUTH, {"items": [{}] * 101}], "unexpected"),
        ([_AUTH, {"items": [{"crn": _US, "doc": _DOC, "name": _KEY}]}], "unexpected"),
        ([_AUTH, {"items": [{"crn": _US, "doc": _DOC, "name": _TOKEN}]}], "unexpected"),
        ([_AUTH, {"items": [{"crn": _US, "doc": _DOC, "name": "invisible\u202e"}]}], "unexpected"),
        ([_AUTH, {"items": [{"crn": _US, "doc": _DOC, "name": " "}]}], "unexpected"),
        ([_AUTH, {"items": [{"crn": _US, "doc": _DOC, "name": "x" * 513}]}], "unexpected"),
        ([_AUTH, {"items": [{}]}], "unexpected"),
        ([_AUTH, {**_PAGE, "search_cursor": 123}], "unexpected"),
        ([_AUTH, {**_PAGE, "search_cursor": "x" * 65537}], "unexpected"),
        (
            [_AUTH, {**_PAGE, "search_cursor": "repeat"}, {**_PAGE, "search_cursor": "repeat"}],
            "unexpected",
        ),
        ([_AUTH, _PAGE, {}], "unexpected"),
        ([_AUTH, _PAGE, {"devices": [42]}], "unexpected"),
        ([_AUTH, _PAGE, {"devices": [{"name": "untrusted/name"}]}], "unexpected"),
        ([_AUTH, _PAGE, {"devices": [{"name": _TOKEN}]}], "unexpected"),
    ],
)
def test_errors_never_relay_credentials_or_follow_redirects(
    http_stub, responses, reason, capsys, caplog
):
    factory, servers = http_stub(*responses)
    with pytest.raises(ConfigError, match=reason) as caught:
        ibm.verify(_KEY, _US)
    assert factory.call_count == len(servers)
    assert all(server.close.call_count == 1 for server in servers)
    assert caught.value.__context__ is None
    output = repr(caught.value) + str(capsys.readouterr()) + caplog.text
    assert _TOKEN not in output and _KEY not in output


def test_search_has_response_and_time_bounds(http_stub, monkeypatch):
    monkeypatch.setattr(ibm, "_MAX_PAGES", 1)
    factory, _ = http_stub(_AUTH, {**_PAGE, "search_cursor": "continue"})
    with pytest.raises(ConfigError, match="too many"):
        ibm.discover(_KEY)
    monkeypatch.setattr(ibm, "time", SimpleNamespace(monotonic=Mock(side_effect=[0, 46])))
    with pytest.raises(ConfigError, match="timed out"):
        ibm.discover(_KEY)
    assert factory.call_count == 2


@pytest.fixture
def profile(monkeypatch):
    """No provider imports, credential manager or external service participates in this test."""
    monkeypatch.delenv("IAM_URL", raising=False)
    monkeypatch.delenv("QISKIT_FUNCTIONS_EXPERIMENTAL", raising=False)
    values: dict[tuple[str, str], str] = {}
    vault = Mock()
    vault.get_password.side_effect = lambda service, name: values.get((service, name))
    vault.set_password.side_effect = lambda service, name, value: values.update(
        {(service, name): value}
    )
    vault.delete_password.side_effect = lambda service, name: values.pop((service, name))
    settings = Mock(return_value={})
    loader = Mock(
        return_value=SimpleNamespace(
            read_external_sources=settings, Keyring=lambda: vault, WinVaultKeyring=lambda: vault
        )
    )
    monkeypatch.setattr(ibm, "import_module", loader)
    monkeypatch.setattr(ibm, "sys", SimpleNamespace(platform="linux"))
    factory = Mock()
    factory.return_value.active_instance.return_value = _US
    return SimpleNamespace(
        values=values, vault=vault, loader=loader, settings=settings, factory=factory
    )


@pytest.mark.parametrize(
    "osname,backend", [("darwin", "macOS"), ("linux", "SecretService"), ("win32", "Windows")]
)
def test_verified_connection_is_pinned_and_unlinked_locally(
    monkeypatch, profile, http_stub, osname, backend
):
    monkeypatch.setattr(ibm, "sys", SimpleNamespace(platform=osname))
    monkeypatch.setenv("IAM_URL", "https://iam.cloud.ibm.com/")
    profile.settings.side_effect = [
        {"URL": "https://api.global-search-tagging.cloud.ibm.com/"},
        {"DISABLE_SSL": "false"},
    ]
    transport, _ = http_stub(_AUTH, _PAGE, {"devices": [{"name": "ibm_a"}]})
    assert ibm.connect("Lab-1", _KEY, _US) == ["ibm_a"]
    profile.loader.assert_called_once_with("keyring.backends." + backend)
    ((target, account),) = profile.values
    assert target.endswith("/chemrefine:Lab-1") and account == "chemrefine:Lab-1"
    assert json.loads(profile.values[target, account]) == {"instance": _US, "key": _KEY}

    service = ibm.runtime_service(
        profile.factory, name=account, instance=_US, channel="ibm_quantum_platform"
    )
    assert service is profile.factory.return_value
    profile.factory.assert_called_once_with(
        channel="ibm_quantum_platform", token=_KEY, instance=_US
    )
    service.active_instance.assert_called_once_with()
    assert [call.args[0] for call in profile.settings.call_args_list] == [
        "global_search",
        "global_catalog",
    ]
    ibm.disconnect("Unknown")
    assert profile.values
    ibm.disconnect("Lab-1")
    ibm.disconnect("Lab-1")
    assert not profile.values
    profile.vault.delete_password.assert_called_once_with(target, account)
    assert transport.call_count == 3


def test_existing_connection_cannot_be_replaced_implicitly(profile, http_stub):
    http_stub(_AUTH, _PAGE, {"devices": []}, _AUTH, _PAGE, {"devices": []})
    assert ibm.connect("lab", _KEY, _US) == []
    saved = profile.values.copy()
    with pytest.raises(ConfigError, match="already exists"):
        ibm.connect("lab", "different-private-value", _EU)
    assert saved == profile.values
    profile.vault.set_password.assert_called_once()


def test_verification_failure_cannot_touch_vault(profile, http_stub):
    http_stub(_AUTH, _PAGE, 403)
    with pytest.raises(ConfigError, match="denied"):
        ibm.connect("lab", _KEY, _US)
    profile.loader.assert_not_called()


@pytest.mark.parametrize("name", [None, "", "a/b", ".a", "x\ny", "a" * 65, "chemrefine:nested"])
def test_bad_names_never_reach_keyring_or_network(profile, http_stub, name):
    transport, _ = http_stub()
    with pytest.raises(ConfigError, match="name"):
        ibm.connect(name, _KEY, _US)
    with pytest.raises(ConfigError, match="name"):
        ibm.disconnect(name)
    with pytest.raises(ConfigError, match="name"):
        ibm.runtime_service(profile.factory, name=f"chemrefine:{name or ''}")
    profile.loader.assert_not_called()
    transport.assert_not_called()


@pytest.mark.parametrize("failure", ["install", "locked", "write", "delete", "platform"])
def test_vault_errors_do_not_publish_details_or_use_fallback_storage(
    profile, http_stub, monkeypatch, failure, capsys, caplog
):
    http_stub(_AUTH, _PAGE, {"devices": []})
    if failure == "install":
        profile.loader.side_effect = ImportError(_KEY)
    elif failure == "locked":
        profile.vault.get_password.side_effect = RuntimeError(_KEY)
    elif failure == "write":
        profile.vault.set_password.side_effect = OSError(_KEY)
    elif failure == "delete":
        profile.vault.get_password.side_effect = lambda *args: _KEY
        profile.vault.delete_password.side_effect = OSError(_KEY)
    else:
        monkeypatch.setattr(ibm, "sys", SimpleNamespace(platform="unknown"))
    with pytest.raises(ConfigError, match="credential manager") as caught:
        if failure == "delete":
            ibm.disconnect("lab")
        else:
            ibm.connect("lab", _KEY, _US)
    assert caught.value.__context__ is None
    assert _KEY not in repr(caught.value) + str(capsys.readouterr()) + caplog.text
    assert not profile.values


@pytest.mark.parametrize("options", [{}, {"name": None}, {"name": "sdk", "channel": "ibm_cloud"}])
def test_native_runtime_options_are_unchanged(profile, monkeypatch, options):
    monkeypatch.setenv("IAM_URL", "https://untrusted.invalid")
    assert ibm.runtime_service(profile.factory, **options) is profile.factory.return_value
    profile.factory.assert_called_once_with(**options)
    profile.loader.assert_not_called()


@pytest.mark.parametrize(
    "failure",
    [
        "channel",
        "url",
        "token",
        "IAM_URL",
        "QISKIT_FUNCTIONS_EXPERIMENTAL",
        "global_search",
        "global_catalog",
        "ssl",
        "broken-sdk",
    ],
)
def test_untrusted_settings_refused_before_vault_lookup(profile, failure, monkeypatch):
    options = {"name": "chemrefine:lab"}
    if failure in {"channel", "url", "token"}:
        options[failure] = "unexpected"
    elif failure in {"IAM_URL", "QISKIT_FUNCTIONS_EXPERIMENTAL"}:
        monkeypatch.setenv(failure, "https://untrusted.invalid")
    elif failure in {"global_search", "global_catalog"}:
        profile.settings.side_effect = lambda name: (
            {"URL": "https://untrusted.invalid"} if name == failure else {}
        )
    elif failure == "ssl":
        profile.settings.return_value = {"DISABLE_SSL": "TrUe"}
    else:
        profile.settings.side_effect = RuntimeError(_KEY)
    with pytest.raises(ConfigError) as caught:
        ibm.runtime_service(profile.factory, **options)
    assert caught.value.__context__ is None and _KEY not in str(caught.value)
    profile.factory.assert_not_called()
    profile.vault.get_password.assert_not_called()


@pytest.mark.parametrize(
    "value",
    [
        None,
        _KEY,
        "x" * 16385,
        "[]",
        '{"key":"one","key":"two"}',
        json.dumps({"key": _KEY, "instance": _US, "url": "https://untrusted.invalid"}),
        json.dumps({"key": _KEY, "instance": _EU.replace("eu-de", "other")}),
        json.dumps({"key": "", "instance": _US}),
        json.dumps({"key": _KEY, "instance": "lab"}),
    ],
)
def test_missing_or_corrupt_keyring_data_never_reaches_provider(profile, value):
    profile.vault.get_password.side_effect = lambda *args: value
    with pytest.raises(ConfigError, match="Missing or invalid") as caught:
        ibm.runtime_service(profile.factory, name="chemrefine:lab")
    assert caught.value.__context__ is None and _KEY not in str(caught.value)
    profile.factory.assert_not_called()


@pytest.mark.parametrize("failure", ["override", "sdk", "mismatch"])
def test_runtime_instance_mismatch_and_provider_errors_are_private(profile, failure):
    options = {"name": "chemrefine:lab"}
    profile.vault.get_password.side_effect = lambda *args: json.dumps(
        {"instance": _US, "key": _KEY}
    )
    if failure == "override":
        options["instance"] = _EU
    elif failure == "sdk":
        profile.factory.side_effect = RuntimeError(_KEY)
    else:
        profile.factory.return_value.active_instance.return_value = _EU
    with pytest.raises(ConfigError, match="instance") as caught:
        ibm.runtime_service(profile.factory, **options)
    if failure == "override":
        profile.factory.assert_not_called()
    else:
        profile.factory.assert_called_once_with(
            channel="ibm_quantum_platform", token=_KEY, instance=_US
        )
    assert caught.value.__context__ is None and _KEY not in str(caught.value)
