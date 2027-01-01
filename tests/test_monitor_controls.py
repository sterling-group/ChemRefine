"""Exercise the live desktop controls with deterministic readings and clocks only."""

from test_cluster_builder import _run

_MONITOR = """
    b.page="monitor";
    const fake=new Map();
    let tick=0;
    global.setTimeout=global.setInterval=(fn,ms)=>{
        fake.set(++tick,{fn,ms});
        return tick;
    };
    global.clearTimeout=global.clearInterval=k=>fake.delete(k);
    const timers=()=>Array.from(fake.values(),t=>t.ms).sort((a,b)=>a-b);
    const fire=async(ms)=>{
        const [k,t]=Array.from(fake).find(([k,t])=>t.ms===ms);
        fake.delete(k); await t.fn();
    };
    const snap=(fields={})=>({
        run_id:"run1",step:1,structure_id:"0",running:true,
        frames:[{id:0},{id:1}],steps:[{step:1,structures:["0","1"]}],
        series:{energy:[-10,-12,-11]},
        recovery:{action:null,target:null},...fields
    });
    const local={system:"Linux",total:16384,used:8192,gpus:[]};
    const remote={system:"Slurm",jobs:[]};
    const labels={key:"a",kind:"slurm",run_id:"abcdef12345",path:"PRIVATE",state:"running"};
"""


def test_selection_rejects_old_snapshots_and_pausing_clears_timers():
    data = _run(
        _MONITOR
        + """
        const slow=deferred();
        let reply=snap();
        b.api=async(m,url,body)=>{
            calls.push([m,url,body]);
            return body.config_path==="old"?slow.promise:reply;
        };
        const old=b.monitorSelect("old");
        await b.monitorSelect("new",1,"0");
        const first=[b.monitor.path,b.monitor.frame,b.monitorStructures(),timers()];
        slow.resolve(snap({run_id:"stale",step:7}));
        await old;
        const good=b.monitor.snapshot.run_id;
        b.monitorFrame(0);
        reply=snap({frames:[{id:0},{id:1},{id:2}]});
        await fire(5000);
        const frozen=b.monitor.frame;
        b.monitorPlay();
        const during=timers();
        reply=snap({run_id:"run2",running:false,frames:[0,1,2,3]});
        await fire(5000);
        const changed=[b.monitor.frame,b.monitor.following,b.monitor.playing,timers()];
        b.monitorToggle();
        const paused=timers();
        reply=null;
        await b.monitorSample();
        send({calls,first,good,frozen,during,changed,paused,
              failed:[b.monitor.snapshot,b.monitor.at,b.monitor.busy,b.monitor.error,timers()]});
    """
    )
    assert data["first"] == ["new", 1, ["0", "1"], [5000]]
    assert data["calls"][0] == ["POST", "/api/monitor/inspect", {"config_path": "old"}]
    assert all(
        row
        == ["POST", "/api/monitor/inspect", {"config_path": "new", "step": 1, "structure_id": "0"}]
        for row in data["calls"][1:]
    )
    assert data["good"] == "run1" and data["frozen"] == 0
    assert data["during"] == [450, 5000]
    assert data["changed"] == [3, True, False, [15000]]
    assert data["paused"] == []
    assert data["failed"][:3] == [None, None, False]
    assert data["failed"][3] and not data["failed"][4]


def test_remote_resources_require_explicit_opt_in_and_stop_when_unwatched():
    data = _run(
        _MONITOR
        + """
        const slow=deferred();
        b.monitor.targets=[target,{name:"extra",kind:"ssh"}];
        b.api=async(m,url,body)=>{
            calls.push([m,url,body]);
            if(body.name==="extra")return slow.promise;
            return body.name==="here"?local:remote;
        };
        await b.monitorWatch("here");
        await b.monitorWatch("not-saved");
        await b.monitorWatch(target.name);
        const denied=[calls.length,prompts.length,timers()];
        allow=true;
        await b.monitorWatch(target.name);
        await b.monitorWatch(target.name);
        await fire(45000);
        const active=[b.monitor.machines.map(m=>m.name),timers(),prompts.length];
        const pending=b.monitorWatch("extra");
        b.monitorUnwatch("extra");
        slow.resolve(remote);await pending;
        b.monitorUnwatch(target.name);
        const remaining=[b.monitor.machines.map(m=>m.name),timers()];
        await b.showPage("builder");
        await b.monitorWatch("here");
        send({calls,denied,active,remaining,left:[b.monitor.machines,timers()]});
    """
    )
    assert data["denied"] == [1, 1, [8000]]
    assert data["active"] == [["here", "Ganymede2"], [8000, 45000], 2]
    assert data["remaining"] == [["here"], [8000]]
    assert data["left"] == [[], []]
    assert data["calls"] == [
        ["POST", "/api/monitor/resources", {"name": name, "connect": name != "here"}]
        for name in ["here", "Ganymede2", "Ganymede2", "extra"]
    ]


def test_only_workflow_receipts_are_selected_and_remote_profiles_never_auto_connect():
    data = _run(
        _MONITOR
        + """
        const stale=deferred();
        let leave=false;
        b.api=async(m,url,body)=>{
            calls.push([url,body]);
            if(url==="/api/compute")return {targets:[target,{name:"cloud",kind:"cloud"}]};
            if(url==="/api/compute/jobs")return {rows:[
                labels,{path:"first",kind:"local"},{path:"first",kind:"local"},
                {path:"second",kind:"local"}]};
            if(leave)return stale.promise;
            return url==="/api/monitor/inspect"?snap():local;
        };
        await b.showPage("monitor");
        await Promise.resolve();
        const selected=[b.monitor.jobs.map(j=>j.path),
                        b.monitor.path,b.monitor.targets.map(t=>t.name)];
        leave=true;
        const pending=b.monitorSample();
        await b.showPage("builder");
        stale.resolve(snap({run_id:"discard"}));
        await pending;
        send({selected,calls,prompts,left:[b.page,b.monitor.busy,b.monitor.machines,timers()],
            stale:b.monitor.snapshot?.run_id==="discard"});
    """
    )
    assert data["selected"] == [["first", "second"], "first", ["Ganymede2"]]
    assert not data["prompts"] and not data["stale"]
    assert data["left"] == ["builder", False, [], []]
    assert [v for url, v in data["calls"] if url == "/api/monitor/resources"] == [
        {"name": "here", "connect": False}
    ]
    assert all(
        url
        in {"/api/compute", "/api/compute/jobs", "/api/monitor/inspect", "/api/monitor/resources"}
        for url, _ in data["calls"]
    )


def test_late_job_list_and_probe_cannot_revive_a_closed_view():
    data = _run(
        _MONITOR
        + """
        const gate=deferred(),card=deferred();
        b.api=async(m,url,body)=>{
            calls.push(url);
            if(url==="/api/monitor/resources")return card.promise;
            if(url==="/api/compute/jobs")return gate.promise;
            return {targets:[target]};
        };
        const first=b.openMonitor();
        await b.showPage("builder");
        card.resolve(local);
        gate.resolve({rows:[{path:"old",kind:"local"}]});
        await first;
        send({calls,jobs:b.monitor.jobs,targets:b.monitor.targets,
            cards:b.monitor.machines,timers:timers(),page:b.page});
    """
    )
    assert data["page"] == "builder"
    assert not (data["jobs"] or data["targets"] or data["cards"] or data["timers"])
    assert "/api/monitor/inspect" not in data["calls"]


def test_job_alerts_emit_only_after_first_snapshot_and_never_expose_paths():
    data = _run(
        _MONITOR
        + """
        const native=[];
        window.Notification=class {
            static permission="default";
            static async requestPermission(){return "granted";}
            constructor(title,info){native.push([title,info.body]);}
        };
        let reply={rows:[labels,{...labels,key:"prior",state:"failed"}]};
        b.api=async(m,url,body)=>{calls.push([m,url,body]);return reply;};
        await b.toggleDeskAlerts();
        const before=[native.length,b.alertDesk.messages.length,timers()];
        await b.showPage("builder");
        reply={rows:[{...labels,state:"completed"}]};await fire(15000);
        await fire(15000);
        reply={rows:[{...labels,state:"unresolved",attention:true}]};await fire(15000);
        const messages=b.alertDesk.messages.map(r=>r.message),banner=b.alertDesk.banner;
        reply=null;await fire(15000);
        const problem=b.alertDesk.error;
        await b.toggleDeskAlerts();
        send({before,calls,messages,banner,native,problem,after:[timers(),b.alertDesk.banner]});
    """
    )
    assert data["before"] == [0, 0, [15000]]
    assert data["calls"] == [["POST", "/api/compute/jobs", {"action": "list"}]] * 5
    assert len(data["native"]) == len(data["messages"]) == 2
    assert data["messages"][0] == data["banner"] and "unresolved" in data["banner"]
    assert "completed" in data["messages"][1] and "PRIVATE" not in str(data)
    assert data["problem"] and data["after"] == [[], None]


def test_disabled_alerts_retire_delayed_replies_and_denied_native_permission():
    data = _run(
        _MONITOR
        + """
        const pending=deferred();
        window.Notification=class {
            static permission="denied";
            constructor(){throw new Error('unapproved');}
        };
        b.api=async(m,url,body)=>{
            calls.push(url);return calls.length===1?{rows:[labels]}:pending.promise;
        };
        await b.toggleDeskAlerts();
        const old=fire(15000);
        await b.toggleDeskAlerts();
        pending.resolve({rows:[{...labels,state:"completed"}]});
        await old;
        send({enabled:b.alertDesk.enabled,permission:b.alertDesk.permission,
            messages:b.alertDesk.messages,timers:timers()});
    """
    )
    assert not data["enabled"] and data["permission"] == "denied"
    assert data["messages"] == data["timers"] == []


def test_recovery_rechecks_same_run_and_only_returns_to_the_existing_review_form():
    data = _run(
        _MONITOR
        + """
        const action={action:"rerun-errors",target:3};
        let reply=snap({running:false,recovery:action,step:3});
        b.api=async(m,url,body)=>{calls.push([m,url]);return reply;};
        b.monitor.auto=false;
        b.savedPath="/test/input.yaml";
        await b.monitorSelect(b.savedPath);
        reply=snap({...reply,run_id:"different"});
        await b.monitorRecovery();
        const changed=[b.page,b.monitor.message];
        b.dirty=()=>false;
        b.actionSpec=()=>({label:"Rerun errors"});
        b.$nextTick=()=>{};
        await b.monitorRecovery();
        send({changed,page:b.page,target:b.runTarget,flash:b.flash,calls});
    """
    )
    assert data["changed"][0] == "monitor" and data["changed"][1]
    assert data["page"] == "builder" and data["target"] == "3"
    assert "Rerun errors" in data["flash"]
    assert data["calls"] == [["POST", "/api/monitor/inspect"]] * 3


def test_chart_preserves_gaps_and_zeroes():
    data = _run(
        _MONITOR
        + """
        const m=b.monitor;
        m.snapshot=snap({series:{energy:[0,null,2,3],scf:[0],gradient:[null]}});
        const chart=b.monitorChart();
        m.metric="scf";
        const flat=b.monitorChart();
        m.metric="gradient";
        send({chart,flat,missing:b.monitorChart(),zero:b.monitorLast("scf")});
    """
    )
    assert data["chart"]["n"] == 4 and data["chart"]["count"] == 3
    assert data["chart"]["path"].count("M") == 2 and data["chart"]["chosen"]["i"] == 3
    assert data["flat"]["chosen"]["x"] == 250 and data["flat"]["chosen"]["y"] == 80
    assert data["missing"] is None and data["zero"] == "0"


def test_builder_and_public_playground_never_start_monitoring():
    data = _run(
        _MONITOR
        + """
        b.api=async(m,url,body)=>{calls.push(url);};
        b.monitor.path="private";
        for(const [desktop,playground] of [[false,false],[true,true],[false,true]]){
            b.desktopMode=desktop; b.staticMode=playground;
            await b.watchWorkflow("unexpected");
            await b.openMonitor();
            await b.monitorSample();
            await b.monitorWatch("here");
            b.alertDesk.enabled=true;await b.checkDeskAlerts();
        }
        send({calls,prompts,path:b.monitor.path,timers:timers()});
    """
    )
    assert data["path"] == "private" and not (data["calls"] or data["timers"] or data["prompts"])
