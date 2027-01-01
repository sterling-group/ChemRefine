"""Multi-target engine selection and external-program actions in the desktop client."""

from test_cluster_builder import _run


def test_installs_only_reviewed_combinations_on_the_selected_machines():
    result = _run("""
      b.page="tools";
      b.tools.inventory={local:true,packages:[{extra:"pyscf"},{extra:"qiskit"}]};
      b.compute.targets.push({name:"QUAC",host:"alias",kind:"ssh"});
      b.toolTask=async body=>calls.push(body);
      b.setupPickVisible();
      b.setupPickVisible();
      const setup=b.engineSetup;
      setup.targets=["here","QUAC",target.name];
      setup.layout="combined";
      await b.runEngineBatch(true);
      await b.runEngineBatch(false);
      const cancelled=calls.length;
      allow=true;
      await b.runEngineBatch(false);
      b.tools.engine_batch={selection:calls[0].selection};
      b.tools.engine_review="checked";
      setup.layout="separate";
      await b.runEngineBatch(true);
      const separate=b.setupCount();
      setup.layout="combined";
      setup.sources["host-QUAC"]="offline";
      await b.runEngineBatch(true);
      delete setup.sources["host-QUAC"];
      await b.runEngineBatch(true);
      await b.runEngineBatch(true);
      send({calls,cancelled,separate,count:b.setupCount(),prompts});
    """)
    assert result["cancelled"] == 0
    assert result["count"] == "3 environments"
    assert result["separate"] == "6 environments"
    check, install = result["calls"]
    assert check["action"] == "check-engines"
    assert check["selection"]["extras"] == ["pyscf", "qiskit"]
    assert {t["host"] for t in check["selection"]["targets"]} == {"", "g2", "alias"}
    assert install == {**check, "action": "install-engines", "review": "checked"}
    assert "Download on host" in result["prompts"][-1]


def test_external_program_paths_are_reviewed_and_scoped_to_the_destination():
    result = _run("""
      b.page="tools";
      const setup=b.engineSetup;
      setup.programTarget=target.name;
      setup.targets=[target.name];
      setup.paths={qchem:"/opt/qchem"};
      b.tools.program_fields=["qchem","qc","qcaux"].map(name=>({name,program:"qchem"}));
      const row={name:"qchem",path:"/opt/qchem",available:true};
      b.tools.program_report={target,overrides:{...setup.paths},rows:[row]};
      b.cfg.executables={orca:"/keep",qc:"/old",qcaux:"/old/aux"};
      b.showPage=async page=>calls.push(page);
      b.syncYaml=()=>{};
      await b.useProgram(row);
      const before=b.cfg.executables;
      allow=true;
      setup.paths.qchem="/different";
      await b.useProgram(row);
      setup.paths.qchem=row.path;
      await b.useProgram(row);
      b.api=async()=>({targets:[{...target,host:"changed"}]});
      await b.refreshCompute();
      await b.useProgram(row);
      send({before,after:b.cfg.executables,calls,setup,prompts});
    """)
    assert result["before"]["qc"] == "/old"
    assert result["after"] == {"orca": "/keep", "qchem": "/opt/qchem"}
    assert result["calls"] == ["builder"]
    assert "Clear qcaux" in result["prompts"][-1]
    assert result["setup"]["targets"] == []
    assert result["setup"]["paths"] == {}
    assert result["setup"]["programTarget"] == "here"
