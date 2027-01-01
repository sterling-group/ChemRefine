"""Scientific role graph, provider binding and executable lowering without running jobs."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from copy import deepcopy
from importlib.resources import files

import pytest
import yaml
from pydantic import ValidationError

from chemrefine import role_actions, roles, step, workflows
from chemrefine.config import Config, StepConfig, resolve_relative_paths
from chemrefine.engines.api import get_engine, plan_inputs
from chemrefine.errors import ConfigError
from chemrefine.validate import validate_config_text

# Digests of the reviewed Phase 1 tables, in the order documented by its authors.
# Exercise the installed package, including when plans/ is absent from a wheel.
_REVIEWED = {
    "tasks": "8cee67e65e78f40c663e27420f68589de2975a4719e11fe6acc5e0d9cfeb5dfe",
    "fields": "a48052dac6de9a648ef5765e686c0b919cd3fdf231b32da8945929ad8f34a757",
    "ports": "a40314a872f82e37ec11a7a6d5fb7285ee33c96e315786362b2bc463cca1c21a",
    "handoffs": "b14b39bdb3582400954f375c8a095490c18f664af162bd738c0b67837212919e",
    "review-cases": "c654d07070352eaa739ebb088b15bbb6c0483a3a3c45d47960555fd02b4ed3a6",
}


def _node(name, role, number=None, **kwargs):
    return dict(id=name, role=role, step=number, **kwargs)


def _step(number=1, engine="orca", operation="sp", **kwargs):
    return dict(step=number, engine=engine, operation=operation, **kwargs)


def _config(nodes, steps=None, edges=(), **kwargs):
    links = [{"source": a, "target": b, "record": r} for a, b, r in edges]
    return {
        "steps": [_step()] if steps is None else steps,
        "role_plan": {"version": 1, "nodes": nodes, "links": links},
        **kwargs,
    }


def _failure(cfg, reason):
    result = roles.review(cfg)
    assert not result["ready"], result
    assert reason in " ".join(result["issues"]), result
    with pytest.raises(ConfigError):
        roles.compile_plan(cfg)


def test_installed_catalog_is_complete_independent_of_checkout():
    for table, sha in _REVIEWED.items():
        source = files("chemrefine").joinpath("data", "roles", table + ".csv")
        assert hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() == sha
    catalog = json.loads(json.dumps(roles.catalog()))
    tasks = {r["id"]: r for r in catalog["roles"]}
    records = {r["id"]: r for r in catalog["records"]}
    assert list(tasks) == [f"T{i:02d}" for i in range(1, 62)]
    assert list(records) == [f"D{i:02d}" for i in range(1, 41)]
    assert len(catalog["header"]) + sum(len(r["fields"]) for r in records.values()) == 296
    assert all(t["inputs"] and t["outputs"] for t in tasks.values())
    ports = [p for t in tasks.values() for p in t["inputs"] + t["outputs"]]
    assert len(ports) == 478 and {p["record"] for p in ports} == records.keys()
    assert len(catalog["handoffs"]) == 245
    assert len({(r["source"], r["target"]) for r in catalog["handoffs"]}) == 245
    assert all(r["source"] in tasks and r["target"] in tasks for r in catalog["handoffs"])
    assert len(catalog["cases"]) == 64
    assert Counter(c["expected"] for c in catalog["cases"]) == {
        "Proceed": 18,
        "Block": 30,
        "Withhold": 16,
    }
    assert all(
        set(r["tasks"]) <= tasks.keys() and set(r["records"]) <= records.keys()
        for r in catalog["cases"]
    )
    for task in tasks.values():
        if task["mode"] == "calculation":
            assert task["bindings"]
        else:
            assert not task["bindings"]
    assert {b["algorithm"] for b in tasks["T38"]["bindings"]} == {
        "pauli_measurement",
        "pauli_estimation",
    }
    assert {b["engine"] for b in tasks["T09"]["bindings"]} == {"orca"}
    first = roles.catalog()
    first["roles"][0]["inputs"].clear()
    first["records"][0]["fields"].clear()
    assert roles.catalog() == catalog


def test_every_prohibited_edge_is_blocked_even_when_user_assigns_an_arbitrary_record():
    blocked = [h for h in roles.catalog()["handoffs"] if h["condition"] == "Blocked"]
    assert len(blocked) == 26
    for rule in blocked:
        cfg = _config(
            [_node("a", rule["source"]), _node("b", rule["target"])], edges=[("a", "b", "D01")]
        )
        result = roles.review(cfg)
        assert result["links"][0]["issues"] == [rule["requirement"]]


def test_inference_does_not_rebind_steps_or_create_implicit_calculations():
    example = yaml.safe_load(workflows.files("pyscf-water")["input.yaml"])
    before = deepcopy(example)
    answer = roles.infer(example)
    assert [n["role"] for n in answer["nodes"]] == ["T05", "T28"]
    assert roles.review(example)["ready"] and example == before
    assert roles.compile_plan({**example, "role_plan": answer}) == before
    assert roles.infer({"steps": [_step(operation=None)]})["nodes"][0]["role"] == ""
    assert (
        roles.infer(
            {"steps": [_step(engine="qiskit", operation=None, options={"algorithm": "vqd"})]}
        )["nodes"][0]["role"]
        == "T10"
    )
    assert (
        roles.infer(
            {
                "steps": [
                    _step(
                        engine="qiskit",
                        operation="resources",
                        options={"algorithm": {"name": "pauli_resources"}},
                    )
                ]
            }
        )["nodes"][0]["role"]
        == "T46"
    )
    defaults = {
        binding["engine"]
        for task in roles.catalog()["roles"]
        for binding in task["bindings"]
        if binding["default"]
    }
    for row in workflows.search():
        cfg = yaml.safe_load(workflows.files(row["id"])["input.yaml"])
        plan = roles.infer(cfg)
        assert sum("step" in n for n in plan["nodes"]) >= len(cfg["steps"])
        # A template can specify the calculation without a corresponding YAML operation.
        # The role editor must leave those steps unassigned until the user chooses a role.
        unbound = {
            step["step"]
            for step in cfg["steps"]
            if not step.get("operation") and step["engine"] not in defaults
        }
        assert {n["step"] for n in plan["nodes"] if not n["role"]} == unbound
        report = roles.review({**cfg, "role_plan": plan})
        if unbound:
            assert row["id"] == "first-run" or row.get("paper")
            assert not report["ready"], report
        else:
            assert report["ready"], report
    cfg = {"steps": [_step(nms=True, options={"target": "ts"}, operation="opt_sp"), _step(2)]}
    assert roles.infer(cfg)["nodes"][1]["role"] == "T25"
    for bad in [None, [1]]:
        with pytest.raises(ConfigError):
            roles.infer({"steps": bad})


def test_compiled_roles_are_consumed_by_config_and_stable_across_round_trips(tmp_path):
    nodes = [
        _node("import", "T01"),
        _node("state", "T06", 1, settings={"charge": 1, "multiplicity": 2}),
        _node("energy", "T05", 1),
        _node("filter", "T28", 1, settings={"count": 3}),
        _node("report", "T31", 1),
        _node("second", "T08", 2),
    ]
    steps = [_step(), _step(2, operation="opt+sp")]
    edges = [
        ("import", "energy", "D01"),
        ("state", "energy", "D10"),
        ("energy", "filter", "D03"),
        ("filter", "second", "D01"),
    ]
    cfg = _config(nodes, steps, edges, input="water.xyz")
    original = deepcopy(cfg)
    result = roles.review(cfg)
    assert result["ready"], result
    assert all(x["status"] == "ready" for x in result["nodes"] + result["links"])
    lowered = roles.compile_plan(cfg)
    assert lowered["steps"][0] == _step(
        charge=1, multiplicity=2, sample={"method": "min", "count": 3}
    )
    assert cfg == original and "role_plan" not in lowered
    model = Config.model_validate(cfg)
    assert model.role_plan == cfg["role_plan"]
    assert model.steps[0].charge == 1 and model.steps[0].sample.count == 3
    loaded = resolve_relative_paths(model, base=tmp_path)
    assert loaded.steps[0].source_dir == tmp_path
    assert Config.model_validate(loaded) == loaded


@pytest.mark.parametrize(
    "role,settings,expected",
    [
        ("T28", {}, {"sample": {"method": "min", "count": 1}}),
        ("T29", {"window_kcalmol": 0.5}, {"sample": {"method": "max", "window_kcalmol": 0.5}}),
        (
            "T30",
            {"temperature_k": 313.15},
            {"sample": {"method": "boltzmann", "temperature_k": 313.15}},
        ),
        ("T23", {"seed": 9}, {"nms": True, "options": {"target": "random", "seed": 9}}),
        ("T24", {}, {"nms": True, "options": {"target": "minimum"}}),
        (
            "T25",
            {"ts_mode_index": 2},
            {"nms": True, "options": {"target": "ts", "ts_mode_index": 2}},
        ),
        ("T21", {}, {}),
    ],
)
def test_attachments_compile_into_one_real_step(role, settings, expected):
    cfg = _config(
        [_node("freq", "T20", 1), _node("opt", role, 1, settings=settings)],
        [_step(operation="freq")],
    )
    assert roles.compile_plan(cfg)["steps"] == [_step(operation="freq", **expected)]


def test_match_checkpoint_and_tensors_and_preserve_relative_input_paths(tmp_path):
    cfg = _config(
        [
            _node("opt", "T08", 1),
            _node(
                "load", "T33", 1, settings={"model_path": "./files/trained.pt", "task_name": "omol"}
            ),
        ],
        [_step(engine="mlip", operation="opt_sp")],
    )
    model = Config.model_validate(cfg)
    step_model = resolve_relative_paths(model, base=tmp_path).steps[0]
    assert step_model.options["model_path"] == (tmp_path / "files/trained.pt").as_posix()
    assert step_model.source_dir == tmp_path
    cfg["steps"] = [model.steps[0]]
    assert roles.review(cfg)["ready"]
    del cfg["role_plan"]["nodes"][1]["settings"]
    assert roles.review(cfg)["ready"]
    cfg = _config(
        [_node("opt", "T08", 1), _node("retain", "T34", 1, settings={"localized": True})],
        [
            _step(
                engine="pyscf-extopt",
                operation="opt_sp",
                options={"method": "hf", "basis": "sto-3g"},
            )
        ],
    )
    assert roles.compile_plan(cfg)["steps"][0]["options"] == {
        "save_tensors": True,
        "localized": True,
        "method": "hf",
        "basis": "sto-3g",
    }


@pytest.mark.parametrize(
    "node,reason",
    [
        (_node("x", "T06", 1, settings={"method": "x"}), "charge"),
        (_node("x", "T23", 1), "Normal-mode"),
        (_node("x", "T21", 1), "report"),
        (_node("x", "T33", 1), "model_path"),
        (_node("x", "T33", 1, settings={"model_path": "path"}), "cannot consume"),
        (_node("x", "T34", 1, settings={"xyz": 1}), "localized"),
        (_node("x", "T37", 1, settings={"limit": 1}), "max_bytes"),
        (_node("x", "T37", 1), "bound circuits"),
        (_node("x", "T09", 1), "multiple"),
        (_node("y", "T05", 1), "already bound"),
        (_node("x", "T61", 1), "independent"),
        (_node("x", "T26"), "Evaluate"),
        (_node("x", "T05", 2), "existing"),
        (_node("x", "T01"), "input file"),
        (_node("x", "T99"), "Choose a role"),
        (_node("x", "T05", 1, settings={"body": "ignored"}), "options"),
        (_node("x", "T06", 1, settings={"multiplicity": -2}), "settings"),
        (_node("x", "T06", 1, inputs={"D09": "unused"}), "unverified"),
        (_node("calc", "T06", 1), "unique"),
    ],
)
def test_invalid_role_bindings_are_actionable(node, reason):
    _failure(_config([_node("calc", "T05", 1), node]), reason)


def test_bad_inputs_conflicts_and_missing_owners_fail_closed():
    _failure(_config([_node("opt", "T06", 1)]), "Attach")
    _failure(_config([_node("x", "T20", 1)]), "compatible")
    _failure(_config([_node("x", "T05", 1)], multiplicity=0), "spin")
    _failure(
        _config([_node("x", "T05", 1)], [_step(engine="qiskit", options={"algorithm": "unknown"})]),
        "unsupported",
    )
    _failure(
        _config(
            [_node("first", "T05", 1), _node("sel", "T29", 1)],
            [_step(sample={"method": "min", "count": 1})],
        ),
        "conflicting",
    )
    _failure(
        _config(
            [_node("first", "T20", 1), _node("sel", "T23", 1, settings={"bad": "option"})],
            [_step(operation="freq")],
        ),
        "normal-mode settings",
    )
    _failure(
        _config(
            [_node("first", "T05", 1), _node("exp", "T37", 1)],
            [_step(engine="qiskit", options={"algorithm": "vqe", "circuit_export": None})],
        ),
        "Enable circuit",
    )
    _failure(_config([_node("a", "T05", 1)], steps=[]), "calculation")
    _failure(
        _config([_node("a", "T05", 2), _node("b", "T05", 1)], [_step(), _step(2)]),
        "execution order",
    )
    _failure(_config([_node("a", "T05", 1)], steps=[{"step": 2}]), "version")
    _failure({"steps": [_step()], "role_plan": {}}, "version")
    _failure({"steps": [_step()], "role_plan": {"version": 0, "nodes": []}}, "version")
    with pytest.raises(ValidationError):
        Config.model_validate(_config([_node("a", "T05", 1), _node("b", "T05", 1)]))


def test_typed_links_need_valid_order_and_an_implemented_transfer():
    primary = [_node("a", "T05", 1), _node("b", "T05", 2)]
    for edge, issue in [
        (("c", "b", "D01"), "earlier"),
        (("b", "a", "D01"), "earlier"),
        (("a", "b", "D40"), "emitted"),
        (("a", "b", "D21"), "No executable"),
    ]:
        _failure(_config(primary, [_step(), _step(2)], [edge]), issue)
    _failure(_config(primary, [_step(), _step(2)], [("a", "b", "D01")] * 2), "Duplicate")
    _failure(
        _config(
            [*primary, _node("c", "T05", 3)], [_step(), _step(2), _step(3)], [("a", "c", "D01")]
        ),
        "No executable",
    )
    _failure(
        _config([_node("a", "T05", 1), _node("b", "T29", 1)], edges=[("a", "b", "D03")]),
        "explicit configuration",
    )
    _failure(
        _config([_node("a", "T01"), _node("b", "T05", 1)], edges=[("a", "b", "D01")]),
        "Resolve both",
    )
    _failure(
        _config(
            [_node("start", "T01"), *primary],
            [_step(), _step(2)],
            [("start", "b", "D01")],
            input="seed.xyz",
        ),
        "Materialize",
    )


def test_checked_reviews_forward_only_the_matching_output_revision(monkeypatch):
    checks = []
    monkeypatch.setattr(
        role_actions, "validate_evidence", lambda r, e: checks.append((r, e)), raising=False
    )
    source = {"outputs": {"D34": {"revision": "parent"}}}
    target = {"inputs": {"D34": {"revision": "parent"}}}
    nodes = [
        _node("graph", "T50", evidence=source),
        _node("review", "T52", inputs=target["inputs"], evidence=target),
        _node("calculate", "T05", 1),
    ]
    cfg = _config(nodes, edges=[("graph", "review", "D34")])
    assert roles.review(cfg)["ready"]
    assert checks == [("T50", source), ("T52", target)]
    nodes[1]["settings"] = {"reason": "new"}
    _failure(cfg, "settings changed")
    nodes[1].pop("settings")
    source["outputs"]["D34"]["revision"] = "different"
    _failure(cfg, "do not match")


def _linked():
    nodes = [_node("solve", "T05", 1), _node("export", "T37", 1), _node("measure", "T38", 2)]
    steps = [
        _step(engine="qiskit", name="ground", options={"algorithm": "vqe"}),
        _step(
            2,
            "qiskit",
            "properties",
            options={
                "algorithm": {
                    "name": "pauli_measurement",
                    "options": {"observable": {"IIZZ": 1.0}, "measurement": {"shots": 1024}},
                }
            },
        ),
    ]
    return _config(nodes, steps, [("solve", "export", "D22"), ("export", "measure", "D25")])


def test_lowered_source_goes_through_the_live_provider_export_planner():
    cfg = _linked()
    result = roles.review(cfg)
    assert result["ready"], result
    opts = result["steps"][1]["options"]
    assert opts["source"] == {"step": 1}
    assert result["steps"][0]["options"]["circuit_export"] == {}
    assert "source" not in cfg["steps"][1]["options"]
    assert plan_inputs(Config.model_validate(cfg)).steps[0].options["circuit_export"] == {}
    for explicit in ["previous", {"step": "ground", "root": 0}]:
        cfg["steps"][1]["options"]["source"] = explicit
        assert roles.compile_plan(cfg)["steps"][1]["options"]["source"] == explicit
    cfg["steps"][1]["options"]["source"] = {"step": "other"}
    _failure(cfg, "existing source")
    cfg["steps"][1]["options"]["source"] = {"step": "ground", "root": 10}
    _failure(cfg, "unavailable")
    with pytest.raises(ConfigError, match="earlier calculation"):
        roles._product_link([], 2, 1)


def test_manual_and_native_ports_cannot_bypass_conversion_or_evidence():
    nodes = [_node("scan", "T14", 1), _node("opt", "T08", 2)]
    cfg = _config(
        nodes, [_step(operation="opt_sp"), _step(2, operation="opt_sp")], [("scan", "opt", "D14")]
    )
    _failure(cfg, "convert native")
    cfg = _config(
        [_node("labels", "T09", 1), _node("fit", "T32", 2)],
        [
            _step(),
            _step(
                2,
                "mlip-train",
                "train",
                options={
                    "task_name": "omol",
                    "model_name": "uma-s-1p2",
                    "device": "cpu",
                    "valid_fraction": 0.25,
                },
            ),
        ],
        [("labels", "fit", "D04")],
    )
    assert roles.review(cfg)["ready"]


@pytest.mark.parametrize(
    "engine,role,operation,template",
    [
        ("orca", "T09", "sp", "! B3LYP EnGrad"),
        ("orca", "T13", "opt_sp", "! B3LYP OptTS Freq"),
        ("orca", "T14", "opt_sp", "! B3LYP ScanTS"),
        ("orca", "T15", "opt_sp", "! B3LYP NEB-TS"),
        ("orca", "T20", "freq", "! B3LYP Freq"),
        ("orca", "T05", "sp", "! B3LYP SP"),
        ("qchem", "T13", "opt_sp", "$rem\njobtype TS\n$end"),
        ("qchem", "T20", "freq", "$rem\njobtype freq\n$end"),
        ("qchem", "T05", "sp", "$rem\njobtype sp\n$end"),
    ],
)
def test_native_template_role_agreement_before_dispatch(engine, role, operation, template):
    owner = _node("primary", role, 1)
    plan = {"nodes": [_node("state", "T06", 1), owner]}
    roles.check_template(
        plan, StepConfig(step=1, engine=engine, operation=operation), get_engine(engine), template
    )
    roles.check_template(
        None, StepConfig(step=1, engine=engine, operation=operation), get_engine(engine), template
    )


def test_template_mismatch_is_rejected_by_validator_and_real_preflight(tmp_path):
    cfg = _config([_node("sp", "T09", 1)], template_dir=str(tmp_path))
    raw = yaml.safe_dump(cfg)
    (tmp_path / "cpu.slurm.header").write_text("#!/bin/bash\n")
    (tmp_path / "step1.inp").write_text("! B3LYP SP\n# ! EnGrad\n")
    report = validate_config_text(raw, base_dir=tmp_path)
    assert not report.ok
    assert any("incompatible with T09" in issue.message for issue in report.issues)
    model = Config.model_validate(cfg)
    with pytest.raises(ConfigError, match="incompatible with T09"):
        step.preflight_batches(model, model.steps, local=True)
    (tmp_path / "step1.inp").write_text("! B3LYP EnGrad\n")
    step.preflight_batches(model, model.steps, local=True)
    assert validate_config_text(raw, base_dir=tmp_path).ok


def test_experiments_without_molecular_energies_cannot_be_used_to_rank():
    steps = [
        _step(sample="unsupported"),
        _step(2, "qiskit", "resources", options={"algorithm": "surface_code_resources"}),
    ]
    assert roles.infer({"steps": steps})["links"] == []
    cfg = _config([_node("report", "T48", 1), _node("sel", "T28", 1)], [{**steps[1], "step": 1}])
    _failure(cfg, "energy-bearing")


@pytest.mark.parametrize("bad", [True, 1.0, "1", None])
def test_ambiguous_step_numbers_and_plan_versions_are_refused(bad):
    cfg = _config([_node("energy", "T05", 1)])
    cfg["role_plan"]["version"] = bad
    assert not roles.review(cfg)["ready"]
    cfg["role_plan"]["version"] = 1
    cfg["steps"][0]["step"] = bad
    assert not roles.review(cfg)["ready"]


def test_reaction_graph_replays_whole_evidence_chain_and_rejects_mutation():
    examples = role_actions.examples()
    nodes = []
    for code in ("T56", "T57", "T58", "T59", "T60", "T61"):
        params = examples[code]
        result = role_actions.evaluate(code, params["inputs"], params["settings"])
        nodes.append(
            _node(code, code, inputs=params["inputs"], settings=params["settings"], evidence=result)
        )
    edges = [
        ("T56", "T57", "D38"),
        ("T56", "T58", "D38"),
        ("T57", "T58", "D32"),
        ("T58", "T59", "D38"),
        ("T58", "T60", "D38"),
        ("T59", "T60", "D14"),
        ("T60", "T61", "D39"),
    ]
    cfg = _config([*nodes, _node("separate", "T05", 1)], edges=edges)
    report = roles.review(cfg)
    assert report["ready"], report
    changed = deepcopy(cfg)
    changed["role_plan"]["nodes"][-3]["evidence"]["outputs"]["D39"]["value"] = 900
    assert not roles.review(changed)["ready"]


def test_invalid_draft_algorithm_cannot_prove_a_report_role():
    """A provider can reject its typed selector before a runnable binding exists."""
    step = _step(engine="qiskit", operation="resources", options={"algorithm": 123})
    assert roles.infer({"steps": [step]})["nodes"][0]["role"] == ""
