"""Exercise the installed Qiskit panel through the existing GUI builder, offline."""

from __future__ import annotations

import json
from importlib.resources import files

from test_gui_assets import STATIC, _run_component_in_node

from chemrefine.introspect import schema_document

_PANEL = files("chemrefine.engines.qiskit").joinpath("panel")


def _panel(scenario: str) -> None:
    """Stub only the DOM and API. Require completion even if a promise never resolves."""
    out = _run_component_in_node(
        _PANEL.joinpath("gui.js").read_text(encoding="utf-8")
        + f"""
        const assert = require("node:assert/strict");
        const yaml = require({json.dumps(str(STATIC / "vendor/js-yaml.min.js"))});
        const ui = builder();
        ui.schema = {json.dumps(schema_document())};
        """
        + """
        const backend = "ibm_example";
        const usage = {plan:"open",limit_reached:false,limit_ru:10,consumed_ru:2,remaining_ru:8};
        ui.savedPath = "/lab/input.yaml";
        ui.savedSource = ui.savedText = ui.yamlText = "# saved workflow";
        ui.cfg.steps = [{step:1, engine:"qiskit", operation:"sp", options:{algorithm:"vqe"}}];
        window.confirm = () => assert.fail("Unexpected generic run dialog");
        (async () => {
        """
        + scenario
        + """
        })().then(() => console.log("done"), err => {console.error(err); process.exitCode = 1;});
        """
    )
    assert out == "done"


def test_api_key_stays_out_of_builder_and_storage() -> None:
    """Only the password element and the two account requests should hold the key."""
    markup = _PANEL.joinpath("workflow.html").read_text(encoding="utf-8")
    password = markup.split('x-ref="qKey"')[0].rsplit("<input", 1)[1]
    assert 'type="password"' in password
    assert "x-model" not in password + markup.split('x-ref="qKey"')[1].split(">")[0]
    _panel("""
        ui.desktopMode=true;
        const key = "synthetic-test-value";
        const input = {value:key};
        Object.defineProperty(ui, "$refs", {value:{qKey:input, qConnect:{open:true}}});
        const privateState = () => {
          const values = Object.values(Object.getOwnPropertyDescriptors(ui))
            .filter(d => d.enumerable).map(d => d.value);
          assert(!JSON.stringify([values, localStorage, sessionStorage]).includes(key));
        };
        const calls = [];
        ui.api = async (method, path, body) => {
          assert.equal(method, "POST");
          assert.equal(path, "/api/qiskit/account");
          privateState();
          calls.push(body.action);
          assert.equal(body.api_key, key);
          if (body.action === "discover") return {instances:[{crn:"test-instance"}]};
          assert.equal(input.value, "");
          assert.equal(body.instance, "test-instance");
          assert.equal(body.name, "lab");
          return {account_name:"chemrefine:lab"};
        };
        ui.q.name = "lab";
        await ui.qAccount("discover");
        privateState();
        await ui.qAccount("connect");
        assert.equal(ui.q.account, "chemrefine:lab");
        assert.equal(input.value, "");
        assert.equal(ui.$refs.qConnect.open, false);
        window.confirm = () => false;
        await ui.qAccount("disconnect");
        assert.deepEqual(calls, ["discover", "connect"]);
        assert.equal(ui.q.account, "chemrefine:lab");
        privateState();
    """)


def test_placement_uses_schema_roles_and_saves_numeric_runtime_options() -> None:
    """A report owns its nested sampler. VQE and QNSPSA own direct provider fields."""
    _panel("""
        const [vqe] = ui.cfg.steps;
        const report = {step:2, engine:"qiskit", operation:"properties", options:{
          source:"previous", algorithm:{name:"pauli_measurement", options:{
            observable:{ZZ:1}, measurement:{shots:2048, pilot_shots:32}, sampler:"statevector"
          }}
        }};
        ui.cfg.steps.push(report);
        assert.deepEqual(ui.qRoles(report), ["sampler"]);
        assert.deepEqual(ui.qRoles(vqe), ["estimator"]);
        vqe.options.optimizer = {name:"qnspsa", options:{maxiter:10}};
        assert.deepEqual(ui.qRoles(vqe), ["sampler","estimator"]);
        const device = {name:backend, operational:true, status:"active"};
        Object.assign(ui.q, {account:"chemrefine:lab", backend});
        ui.q.inventory = {usage, backends:[device]};
        const blocked = [{plan:"paid"}, {limit_reached:true}, {remaining_ru:0}, {consumed_ru:null}];
        for (const bad of blocked) {
          ui.q.inventory.usage = {...usage, ...bad};
          ui.qPlacement(1, "sampler", true);
          assert.equal(ui.qSpec(report, "sampler"), "statevector");
        }
        ui.q.inventory.usage = usage;
        ui.qPlacement(1, "sampler", true);
        ui.qSetNumber(1, "measurement", "shots", "4096");
        ui.qPlacement(0, "estimator", false);
        assert.match(ui.qLabel(vqe, "estimator"), /FakeManilaV2/);
        const field = ui.componentFields(vqe, "estimator")
          .find(f => f.key === "optimization_level");
        ui.setComponentOption(0, "estimator", field, "2");
        ui.qPlacement(0, "estimator", true);
        ui.qPlacement(0, "sampler", false);
        const retrieve = {name:"ibm_runtime", options:{
          backend_name:backend, retrieve_job_ids:["stored"]
        }};
        ui.qSet(0, "sampler", retrieve);
        ui.qPlacement(0, "sampler", false);
        ui.qPlacement(0, "sampler", true);
        assert.match(ui.qLabel(vqe, "sampler"), /Retrieve only/);
        let saved;
        ui.api = async (method, path, body) => {
          if (path === "/api/yaml") return {yaml_text:yaml.dump(body.config)};
          if (path === "/api/roles/preview") return null;
          assert.equal(path, "/api/save");
          saved = yaml.load(body.yaml_text);
          return {path:body.path};
        };
        await ui.saveTo();
        const [direct, nested] = saved.steps.map(s => s.options);
        assert.equal(direct.estimator.options.optimization_level, 2);
        assert.equal(direct.estimator.options.backend_name, backend);
        assert(!("fake_backend" in direct.estimator.options));
        assert.deepEqual(direct.sampler, retrieve);
        assert.equal(nested.source, "previous");
        assert(!("sampler" in nested));
        const opts = nested.algorithm.options;
        assert.deepEqual(opts.observable, {ZZ:1});
        assert.deepEqual(opts.measurement, {shots:4096, pilot_shots:32});
        assert.equal(opts.sampler.options.account_name, "chemrefine:lab");
        assert.equal(opts.sampler.options.free_only, true);
        assert.equal(opts.sampler.options.resubmission_policy, "refuse_unresolved");
    """)


def test_launch_requires_current_review_and_exact_confirmation() -> None:
    """Drive the actual Run button handler with an offline review and mock live check."""
    _panel("""
        let shown = 0, refreshed = 0;
        ui.$refs = {qDialog:{
          showModal(){shown++}, close(){ui.qReview = null; ui.qConfirmation = ""}
        }};
        ui.refreshStatus = () => refreshed++;
        const calls = [];
        ui.api = async (method, path, body) => {
          assert.equal(method, "POST");
          calls.push(path);
          if (path === "/api/qiskit/launch") {
            assert.deepEqual(body, {ticket:"once", backend});
            // Consuming the ticket removes the button that supplied the Alpine scope.
            ui.$refs = {};
            return {pid:42};
          }
          assert.equal(path, "/api/qiskit/review");
          assert.equal(body.source, ui.savedSource);
          assert.equal(body.action, "run");
          return body.online ? {backend, usage, ticket:"once"} : {backend};
        };
        await ui.launch("run");
        assert.equal(shown, 1);
        assert.equal(ui.qReview.data.ticket, undefined);
        ui.qConfirmation = backend;
        await ui.qLaunch();
        ui.$refs.qDialog.close();
        await ui.qCheck();
        assert.equal(calls.length, 1);
        await ui.launch("run");
        await ui.qCheck();
        ui.qConfirmation = "different_device";
        await ui.qLaunch();
        ui.qConfirmation = backend;
        ui.yamlText += " changed";
        await ui.qLaunch();
        assert.equal(calls.length, 3);
        ui.yamlText = ui.savedText;
        await Promise.all([ui.qLaunch(), ui.qLaunch()]);
        assert.equal(calls.length, 4);
        assert.equal(calls[3], "/api/qiskit/launch");
        assert.equal(refreshed, 1);
    """)


def test_late_quantum_results_cannot_replace_new_page_or_dirty_form() -> None:
    _panel("""
        const pending = [];
        ui.api = (method, path, body) => {
          assert.equal(path, "/api/qiskit/results");
          assert.equal(method, "POST");
          return new Promise(resolve => pending.push({body, resolve}));
        };
        const first = ui.qResults("1");
        const next = ui.qResults("1", 10);
        assert.deepEqual(pending[1].body, {config_path:ui.savedPath, step:1, offset:10, limit:10});
        pending[1].resolve({offset:10, rows:[{structure_id:"11"}]});
        await next;
        pending[0].resolve({offset:0, rows:[]});
        await first;
        assert.equal(ui.qPage.offset, 10);
        const previous = ui.qResults("1");
        ui.rawEdit = true;
        await ui.qResults("1");
        pending[2].resolve({offset:0, rows:[{structure_id:"1"}]});
        await previous;
        assert.equal(ui.qPage, null);
        assert.match(ui.qResultNote, /Save/);
        assert.equal(pending.length, 3);
    """)


def test_cancelled_discovery_drops_late_reply_and_clears_password() -> None:
    """Closing connection setup can race a read-only request to IBM."""
    _panel("""
        ui.desktopMode=true;
        const input = {value:"synthetic"};
        ui.$refs = {qKey:input};
        let finish;
        ui.api = () => new Promise(resolve => { finish = resolve; });
        const pending = ui.qAccount("discover");
        ui.qClearKey();
        finish({instances:[{crn:"old-response"}]});
        await pending;
        assert.equal(input.value, "");
        assert.equal(ui.q.busy, "");
        assert.deepEqual(ui.q.choices, []);
        assert.equal(ui.q.crn, "");
    """)


def test_panel_is_local_only_and_uses_text_bindings() -> None:
    """The static documentation build never ships the connection or approval UI."""
    from chemrefine.gui.app import create_app

    client = create_app(token="test", desktop=True).test_client()
    response = client.get("/")
    page = response.text
    assert "script-src 'self' 'unsafe-eval';" in response.headers["Content-Security-Policy"]
    for name in ("gui.js", "gui.css"):
        url = "static/qiskit-panel/" + name
        assert url in page
        with client.get("/" + url) as asset:
            assert asset.data == _PANEL.joinpath(name).read_bytes()
        assert _PANEL.joinpath(name).read_text(encoding="utf-8") not in page
    assert client.get("/static/qiskit-panel/../gui.py").status_code == 404
    assert client.get("/static/qiskit-panel/workflow.html").status_code == 404
    static = (STATIC / "index.html").read_text(encoding="utf-8")
    for name in ("nav.html", "tab.html", "workflow.html", "step.html", "results.html"):
        text = _PANEL.joinpath(name).read_text(encoding="utf-8")
        assert text.split("<!-- engine-step -->")[0] in page and text not in static
        assert "x-html" not in text
    assert "/api/qiskit/" not in static


def test_parent_energies_cannot_outlive_the_selected_quantum_result() -> None:
    """Reject late CSV replies after changing the report selection or saving another file."""
    _panel("""
        const pending = [];
        ui.api = (method, path, body) => {
          if (path === "/api/save") return {path:"/lab/second.yaml"};
          assert.equal(path, "/api/results");
          return new Promise(resolve => pending.push(resolve));
        };
        const first = ui.loadResults("1");
        const next = ui.loadResults("2");
        pending[1]({rows:[{Conformer:"next"}]});
        await next;
        pending[0]({rows:[{Conformer:"first"}]});
        await first;
        assert.equal(ui.runResults.rows[0].Conformer,"next");
        await ui.saveTo();
        assert.equal(ui.runResults,null);
        assert.equal(ui.resultsStep,"");
    """)


def test_startup_keeps_polling_through_retry_until_driver_fails_before_lock() -> None:
    """The first poll can fail or precede the lock. Neither permits a duplicate launch."""
    _panel("""
        const timers = new Set();
        global.setTimeout = fn => { timers.add(fn); return fn; };
        global.clearTimeout = fn => timers.delete(fn);
        const tick = async () => {
          assert.equal(timers.size, 1);
          await [...timers][0]();
        };
        ui.$refs = {qDialog:{close(){ui.qReview = null;}}};
        ui.qReview = {
          snapshot:{config_path:ui.savedPath,source:ui.savedSource},
          data:{ticket:"once",backend}, launch:true
        };
        ui.qConfirmation = backend;
        ui.runResults = ui.qPage = {rows:[{old:true}]};
        const statuses = [
          null,
          {},
          {driver:{pid:42,phase:"starting"},running:true,holder:null},
          {driver:{pid:42,phase:"failed",exit_code:2},running:false,holder:null,
           log_tail:["Instance changed. Review again."]},
        ];
        let launches = 0, oldResults;
        ui.api = async (method, path, body) => {
          if (path === "/api/qiskit/launch") {
            launches++;
            return {pid:42,log:"/lab/log"};
          }
          if (path === "/api/status") return statuses.shift();
          if (path === "/api/failures") return {failures:[]};
          if (path === "/api/results") return new Promise(resolve => {oldResults = resolve;});
          assert.fail(path);
        };
        const old = ui.loadResults("1");
        await ui.qLaunch();
        oldResults({rows:[{old:true}]});
        await old;
        assert.equal(ui.runStatus.driver.phase,"starting");
        assert(ui.statusIssue);
        assert.equal(ui.runResults,null);
        assert.equal(ui.qPage,null);
        await ui.launch("resume");
        await tick();
        assert.match(ui.statusIssue,/Retrying/);
        await tick();
        assert.equal(ui.statusIssue,"");
        assert.equal(ui.runStatus.driver.phase,"starting");
        await ui.qResults("1");
        assert.match(ui.qResultNote,/refresh/);
        await ui.launch("run");
        await tick();
        assert.equal(launches,1);
        assert.equal(ui.runStatus.driver.phase,"failed");
        assert.equal(ui.runStatus.driver.exit_code,2);
        assert.deepEqual(ui.runStatus.log_tail,["Instance changed. Review again."]);
        assert.equal(timers.size,0);
    """)


def test_status_refresh_ignores_overtaken_replies_and_updates_completed_results() -> None:
    """Late status and failures must not undo a new launch, a newer refresh or Save As."""
    _panel("""
        const requests = [];
        const timers = new Set();
        global.setTimeout = fn => { timers.add(fn); return fn; };
        global.clearTimeout = fn => timers.delete(fn);
        const status = phase => ({driver:{pid:7,phase},running:phase!=="finished"});
        ui.api = async (method, path, body) => {
          if (path === "/api/results") return {rows:[{current:true}]};
          if (path === "/api/save") return {path:"/lab/different.yaml"};
          return new Promise(resolve => requests.push({path, resolve}));
        };
        const original = ui.refreshStatus();
        const newer = ui.refreshStatus();
        requests[1].resolve(status("running"));
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(requests[2].path, "/api/failures");
        requests[0].resolve({running:false});
        await original;
        assert.equal(ui.runStatus.driver.phase,"running");
        assert.equal(timers.size,1);
        await ui.loadResults("1");
        assert.equal(ui.runResults,null);
        const final = ui.refreshStatus();
        requests[3].resolve(status("finished"));
        await new Promise(resolve => setImmediate(resolve));
        requests[4].resolve({failures:[]});
        await final;
        requests[2].resolve({failures:["old"]});
        await newer;
        assert.equal(ui.runStatus.driver.phase,"finished");
        assert.deepEqual(ui.runResults.rows,[{current:true}]);
        assert.deepEqual(ui.runFailures.failures,[]);
        assert.equal(timers.size,0);
        const late = ui.refreshStatus();
        await ui.saveTo();
        requests[5].resolve(status("running"));
        await late;
        assert.equal(ui.runStatus,null);
        assert.equal(ui.runFailures,null);
        assert.equal(timers.size,0);
    """)


def test_desktop_review_cannot_launch_without_both_tickets_or_with_profile_override():
    """Endpoint approval never substitutes for the desktop review of executable inputs."""
    _panel("""
        ui.desktopMode = true;
        ui.$refs = {qDialog: {close() {}, showModal() {}}};
        ui.refreshStatus = () => {};
        const pending = [];
        ui.api = async (method, path, body) => {
          if (path === "/api/qiskit/review")
            return body.online
              ? {backend, usage, ticket:"once", trust:{ticket:"file-approval"}}
              : {backend};
          assert.equal(path,"/api/qiskit/launch");
          pending.push(body);
          return {pid:71};
        };
        ui.compute.selected="cluster";
        await ui.launch("run");
        assert.match(ui.flash,/local dispatch/);
        assert.equal(ui.qReview,null);
        ui.compute.selected="";
        await ui.launch("run");
        await ui.qCheck();
        ui.qConfirmation=backend;
        const trust=ui.qReview.data.trust;
        ui.qReview.data.trust=null;
        await ui.qLaunch();
        assert.equal(pending.length,0);
        ui.qReview.data.trust=trust;
        ui.compute.selected="cluster";
        await ui.qLaunch();
        assert.equal(pending.length,0);
        ui.compute.selected="";
        await ui.qLaunch();
        assert.deepEqual(pending,[{ticket:"once", backend, approval:"file-approval"}]);
    """)


def test_empty_draft_keeps_existing_workflows_and_never_submits():
    """Initializing a new local task and switching providers only edit the empty draft."""
    _panel("""
        const saved=JSON.stringify(ui.cfg);
        ui.qStart();
        assert.equal(JSON.stringify(ui.cfg),saved);
        const calls=[];
        ui.api=async (method,path,body)=>{
          calls.push(path);
          if (path==="/api/roles/preview") return null;
          assert.equal(path,"/api/yaml");
          return {yaml_text:yaml.dump(body.config)};
        };
        ui.savedPath=null;
        ui.cfg={steps:[]};ui.rawEdit=true;
        ui.qStart();
        assert.equal(ui.cfg.steps.length,0);
        ui.rawEdit=false;
        ui.qStart();
        ui.qStart();
        assert.equal(ui.qTasks().length,1);
        const [task]=ui.cfg.steps;
        assert.equal(task.engine,"qiskit");
        assert.equal(task.operation,"sp");
        assert.equal(task.options.algorithm,"vqe");
        assert.equal(task.options.estimator,"statevector");
        ui.qPlacement(0,"estimator",false);
        assert.match(ui.qLabel(task,"estimator"),/FakeManilaV2/);
        ui.qIdeal(0,"estimator");
        assert.equal(ui.qLabel(task,"estimator"),"statevector");
        await ui.emitYaml();
        assert.ok(calls.includes("/api/yaml"));
    """)


def test_untrusted_gui_cannot_request_account_changes_and_leaving_clears_keys():
    """Only the desktop exposes key entry, and closing its tab clears the temporary field."""
    _panel("""
        const input={value:"synthetic"}, toggle={open:true};
        ui.$refs={qKey:input,qConnect:toggle};
        ui.api=()=>assert.fail("unexpected provider operation");
        await ui.qAccount("connect");
        await ui.qAccount("disconnect");
        await ui.qAccount("discover");
        ui.desktopMode=true;
        ui.tabs.left="quantum";
        ui.showTab("left","builder");
        assert.equal(input.value,"");
        assert.equal(toggle.open,false);
    """)
