"""Check the authenticated handoff between program discovery, Tools and Builder."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
from test_cluster_builder import _run
from test_desktop_engine_batches import G2, HEADERS, LOCAL, ORIGIN, QUAC, STATUS
from test_desktop_engine_batches import desktop as desktop

from chemrefine import compute, engine_programs
from chemrefine.gui import program_picker, program_setup

HERE = {k: v for k, v in LOCAL.items() if k != "source"}
LAB = {k: v for k, v in QUAC.items() if k != "source"}
CLUSTER = {k: v for k, v in G2.items() if k != "source"}
PICK = {"target": HERE, "program": "orca", "kind": "folder"}
ORCA = {"orca": "/opt/lab/orca"}
LINK = {"action": "link", "target": LAB, "program": "orca", "paths": ORCA, "confirm": True}
CHECK = {"action": "inspect-programs", "target": LAB, "overrides": {}, "confirm": True}


def test_guides_are_engine_owned_and_links_only_point_to_official_sites(desktop):
    guides = {row["name"]: row for row in desktop.post(STATUS)["program_guides"]}
    assert "pattern" not in guides["qchem"]
    assert guides["orca"]["url"] == "https://www.faccts.de/customer"
    assert guides["orca"]["alternative_url"] == "https://orcaforum.kofo.mpg.de/filebase/"
    assert guides["qchem"]["guide"] == "https://www.q-chem.com/install/"
    assert guides["qchem"]["alternative_url"] == "https://www.q-chem.com/try/"


def test_link_requires_current_exact_successful_lookup_and_only_remembers_paths(
    desktop, monkeypatch
):
    def links(body, code=200):
        return desktop.post(body, route="program-links", code=code)

    def saved(target=LAB):
        return links({"action": "list", "target": target})["links"]

    assert saved() == {}
    links(LINK, 400)
    lookup = Mock(
        return_value=[{"available": True, "path": ORCA["orca"], "name": "orca", "paths": ORCA}]
    )
    monkeypatch.setattr(engine_programs, "inspect_programs", lookup)
    desktop.run(CHECK)
    for change in (
        {"paths": {"orca": "/changed"}},
        {"target": CLUSTER},
        {"target": HERE},
        {"confirm": False},
        {"program": "qchem"},
        {"url": "file:///wrong"},
        {"secret": "PRIVATE"},
        {"paths": {"orca": "/opt/lab/orca", "qc": "wrong"}},
    ):
        assert "PRIVATE" not in str(links(dict(LINK, **change), 400))
    assert saved() == {}
    assert links(LINK)["links"] == saved() == {"orca": ORCA}
    assert saved(HERE) == saved(CLUSTER) == {}
    assert lookup.call_count == 1
    links(dict(LINK, action="forget", paths={"orca": "/outdated"}), 400)
    assert saved() == {"orca": ORCA}
    assert links(dict(LINK, action="forget"))["links"] == {}
    links(LINK, 400)
    assert lookup.call_count == 1
    desktop.run(CHECK)
    compute.remove(LAB["name"])
    compute.add({**LAB, "max_cores": 5})
    links(LINK, 400)
    assert saved() == {}
    desktop.run(CHECK)
    now = program_setup.time.monotonic()
    with monkeypatch.context() as m:
        m.setattr(program_setup.time, "monotonic", lambda: now + 1801)
        links(LINK, 400)
    lookup.return_value = [{"name": "orca", "available": False, "path": ""}]
    desktop.run(CHECK)
    links(LINK, 400)


def test_picker_is_local_and_only_previews_the_selected_vendor_file(desktop, monkeypatch):
    pick = Mock(side_effect=[None, "", "/opt/lab", "/downloads/qcinstall.sh"])
    preview = Mock(return_value="preview only")
    monkeypatch.setattr(program_picker, "pick", pick)
    monkeypatch.setattr(program_picker, "installer_preview", preview)

    def choose(code=200, **changes):
        return desktop.post(dict(PICK, **changes), route="program-pick", code=code)

    for target in (CLUSTER, LAB, dict(HERE, host="example.org")):
        choose(400, target=target)
    choose(400, program="unknown")
    choose(400, kind="launch")
    choose(400, command="PRIVATE")
    pick.assert_not_called()
    assert choose() == {"browse": True}
    assert choose() == {"cancelled": True}
    assert choose() == {"folder": "/opt/lab"}
    choose(400, path="relative")
    preview.assert_not_called()
    monkeypatch.setattr(program_setup.sys, "platform", "darwin")
    assert choose(program="qchem", kind="installer") == {"preview": "preview only"}
    preview.assert_called_once_with("/downloads/qcinstall.sh", r"qcinstall\.sh")
    assert pick.call_count == 4
    monkeypatch.setattr(program_setup.sys, "platform", "win32")
    choose(400, kind="installer")


@pytest.mark.parametrize(("route", "body"), [("program-pick", PICK), ("program-links", LINK)])
def test_desktop_token_and_origin_required(desktop, route, body, monkeypatch):
    pick = Mock()
    monkeypatch.setattr(program_picker, "pick", pick)
    for headers in ({}, dict(HEADERS, Origin="https://example.invalid")):
        resp = desktop.client.post(
            "/api/compute/" + route, json=body, base_url=ORIGIN, headers=headers
        )
        assert resp.status_code == (400 if headers else 401)
    pick.assert_not_called()


def test_cancelled_picker_and_late_selection_never_cross_target_boundaries():
    result = _run("""
        b.page="tools";
        b.tools.tab="engines";
        b.programSetup.active="orca";
        b.privateRequest=async (route,body)=>{calls.push(route);return {cancelled:true}};
        await b.pickProgram("orca","folder");
        const pending=deferred();
        b.privateRequest=async (route,body)=>{calls.push(route);return pending.promise};
        const request=b.pickProgram("orca","folder");
        b.engineSetup.programTarget=target.name;
        b.resetProgramSetup();
        pending.resolve({folder:"/other-machine"});
        await request;
        b.programSetup.active="orca";
        await b.pickProgram("orca","installer");
        send({paths:b.engineSetup.paths,calls,pending:b.programSetup.pending});
    """)
    assert result == {"calls": ["program-pick", "program-pick"], "paths": {}, "pending": False}


def test_builder_uses_verified_executable_and_inferred_directories_instead_of_folder():
    result = _run("""
        b.page="tools";
        const paths={qchem:"/vendor/bin/qchem",qc:"/vendor",qcaux:"/vendor/qcaux"};
        b.tools.program_fields=Object.keys(paths).map(name=>({name,program:"qchem"}));
        b.engineSetup.paths={qchem:"/vendor"};
        const row={available:true,name:"qchem",paths,path:paths.qchem};
        b.tools.program_report={target:b.programDestination(),overrides:{qchem:"/vendor"},rows:[row]};
        b.privateRequest=async (route,body)=>{
          calls.push([route,body]);return {links:{qchem:paths}}
        };
        await b.programLinks("link","qchem");
        allow=true;
        await b.programLinks("link","qchem");
        b.syncYaml=()=>{};
        b.showPage=async()=>{};
        await b.useProgram(row);
        send({paths:b.cfg.executables,calls,linked:b.programSaved("qchem")});
    """)
    assert len(result["calls"]) == 1
    assert (
        result["paths"]
        == result["linked"]
        == result["calls"][0][1]["paths"]
        == {"qchem": "/vendor/bin/qchem", "qc": "/vendor", "qcaux": "/vendor/qcaux"}
    )
