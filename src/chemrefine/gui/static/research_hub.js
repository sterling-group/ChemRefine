// biome-ignore lint/correctness/noUnusedVariables: desktop entry point
function researchHub() {
  const blank = () => ({
    metal: "Ni, Pd, Pt",
    ligand: "dppe, dmpe",
    group: "keep",
    spin: "1, 3",
    target: "barrier",
    noise: 0.1,
    count: 4,
    acquisition: "improvement",
    observations: "",
  });
  const copy = (x) => JSON.parse(JSON.stringify(x));
  const tabs = {
    overview: "Overview",
    discover: "Discovery",
    queue: "Experiments",
    audit: "Validation",
    advice: "Assistant",
  };
  const sources = {
    sketch: "Builder molecule",
    archive: "Results archive",
    transfer: "Hydrogen transfer",
    path: "Mode or IRC",
    network: "Reaction network",
    screen: "Catalyst screen",
    orbitals: "Frontier orbitals",
    electronic: "Electronic result",
    modeling: "Modeling",
    protocol: "Protocols",
    metalLab: "Metal lab",
    flow: "Workflow canvas",
    landscape: "Energy surfaces",
    spectroscopy: "Spectroscopy",
    atomistic: "Molecular dynamics",

    mechanism: "Mechanisms",
    bonding: "Bond analysis",
    dynamics: "Dynamics",
    audit: "Validation",
    paper: "Publication",
    note: "Notebook entry",
    experiment: "Experiment",
  };
  let monitor = null,
    machine = null,
    last = 0;
  const dl = (text, file, kind = "application/json") => {
    const a = document.createElement("a"),
      url = URL.createObjectURL(new Blob([text], { type: kind }));
    a.href = url;
    a.download = file;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1200);
  };
  const figure = (canvas, points, title, xlabel, ylabel, front = false) => {
    if (!canvas || !points.length) return;
    canvas.width = 1800;
    canvas.height = 936;
    const c = canvas.getContext("2d");
    c.scale(2, 2);
    c.fillStyle = "#fff";
    c.fillRect(0, 0, 900, 468);
    const range = (ys) => {
      const lo = Math.min(...ys),
        hi = Math.max(...ys),
        pad = (hi - lo) * 0.07 || 0.5;
      return [lo - pad, hi + pad];
    };
    const [x0, x1] = range(points.map((d) => d.x)),
      [y0, y1] = range(points.map((d) => d.y).concat(front ? [] : [0]));
    const x = (v) => 90 + (755 * (v - x0)) / (x1 - x0),
      y = (v) => 389 - (305 * (v - y0)) / (y1 - y0);
    c.font = "bold 21px system-ui";
    c.fillStyle = "#193852";
    c.fillText(title, 35, 35, 800);
    c.font = "14px system-ui";
    c.fillText(ylabel, 34, 62);
    c.textAlign = "center";
    c.fillText(xlabel, 461, 453);
    for (let i = 0; i <= 5; i++) {
      const k = 90 + 151 * i,
        l = 389 - 61 * i;
      c.strokeStyle = "#dbe5ed";
      c.beginPath();
      c.moveTo(k, 84);
      c.lineTo(k, 389);
      c.moveTo(90, l);
      c.lineTo(845, l);
      c.stroke();
      c.textAlign = "right";
      c.fillText(Number((y0 + (i * (y1 - y0)) / 5).toPrecision(4)).toString(), 82, l + 5);
      c.textAlign = "center";
      c.fillText(Number((x0 + (i * (x1 - x0)) / 5).toPrecision(4)).toString(), k, 415);
    }
    c.lineWidth = 2;
    c.strokeStyle = front ? "#17847b" : "#425871";
    c.beginPath();
    if (front) {
      for (const p of points.filter((v) => v.front).sort((a, b) => a.x - b.x))
        c.lineTo(x(p.x), y(p.y));
    } else {
      c.moveTo(90, y(0));
      c.lineTo(845, y(0));
    }
    c.stroke();
    for (const p of points) {
      c.fillStyle = p.flag ? "#b44920" : p.front ? "#08796f" : "#4279bd";
      c.beginPath();
      c.arc(x(p.x), y(p.y), 5, 0, Math.PI * 2);
      c.fill();
      if (points.length <= 18) c.fillText(p.name, x(p.x), y(p.y) - 9, 122);
    }
  };
  return {
    hub: {
      tab: "overview",
      creating: false,
      newName: "Catalyst study",
      checked: null,
      tabs,
      sources,
      list: [],
      id: "",
      project: null,
      name: "",
      text: "",
      dirty: false,
      error: "",
      busy: false,
      notice: "",
      link: "",
      filter: "",
      focus: "",
      record: "note",
      label: "",
      note: "",
      folder: "~",
      proof: null,
      d: blank(),
      view: null,
      page: 0,
      search: "",
      sample: false,
      catalog: [],
      progress: "",
      poseIssues: [],
      selected: [],
      program: {
        title: "Spin and geometry screen",
        basis: "def2-SVP",
        method: "PBE",
        relax: false,
        steps: 20,
        seconds: 300,
        conformers: 1,
        reuse: true,
      },
      spins: "",
      review: null,
      status: null,
      runs: [],
      reading: null,
      disk: null,
      live: false,
      machineError: "",
      validation: {
        csv: "case,method,version,quantity,unit,value,reference,source,converged,s2,multiplicity\n",
        baseline: "",
        tolerance: 0.05,
      },
      audit: null,
      question: "",
      purpose: "evidence",
      use: [],
      response: null,
      submission: null,
      external: false,
      quote: "",
      unknown: false,
    },
    hubStop() {
      clearTimeout(monitor);
      clearTimeout(machine);
      this.hub.live = false;
      last++;
    },
    async hubTask(fn) {
      const h = this.hub;
      if (h.busy) return;
      h.error = h.notice = "";
      h.busy = true;
      try {
        await fn(h);
      } catch (e) {
        h.error = e.message;
      } finally {
        h.busy = false;
      }
    },
    hubPost(route, data = {}) {
      return this.studioPost("hub/" + route, data);
    },
    async hubOpen() {
      await this.hubTask(async (h) => {
        h.list = (await this.hubPost("project", { action: "list" })).items;
        if (!h.id && h.list.length)
          await this.hubInstall(
            await this.hubPost("project", { action: "open", id: h.list[0].id }),
          );
      });
      await this.hubTab(this.hub.tab);
    },
    async hubInstall(p) {
      const h = this.hub;
      if (h.id !== p.id) {
        Object.assign(h, {
          use: [],
          link: "",
          focus: "",
          response: null,
          submission: null,
          runs: [],
          review: null,
          status: null,
          unknown: false,
          filter: "",
          audit: null,
          view: null,
          d: blank(),
          selected: [],
          catalog: [],
          validation: {
            ...h.validation,
            csv: h.validation.csv.split("\n")[0] + "\n",
            baseline: "",
          },
          live: false,
        });
        this.hubStop();
      }
      Object.assign(h, {
        id: p.id,
        project: p,
        name: p.name,
        text: p.manuscript,
        proof: null,
        dirty: false,
      });
      h.list = (await this.hubPost("project", { action: "list" })).items;
      this.navStudy?.(p);
    },
    async hubProject(action, id) {
      const h = this.hub;
      if (
        h.dirty &&
        action !== "edit" &&
        !window.confirm("Discard unsaved manuscript or title edits?")
      )
        return;
      let name = h.name;
      if (action === "new") {
        name = h.newName;
        if (!name?.trim()) return;
      }
      if (
        action === "recover" &&
        !window.confirm("Open the preceding project revision as a new copy?")
      )
        return;
      await this.hubTask(async (s) => {
        const p = await this.hubPost("project", {
          action,
          id: id || s.id,
          name,
          version: s.project?.version,
          manuscript: s.text,
          confirm: action === "recover",
        });
        await this.hubInstall(p);
        s.creating = false;
        s.notice = "Saved on this computer · revision " + p.version;
      });
      if (h.tab === "queue") await this.hubTab("queue");
    },
    async hubJump() {
      const map = {
        results: "archive",
        pathways: this.way.tab === "transfer" ? "transfer" : "path",
        sketch: this.ms.tool === "electronic" ? "electronic" : "sketch",
        screening: "screen",
        publication: "paper",
        network: "network",
        orbitals: "orbitals",
        mechanisms: "mechanism",
        protocols: "protocol",
        "metal-lab": "metalLab",
        flow: "flow",
        landscape: "landscape",
        spectroscopy: "spectroscopy",
        atomistic: "atomistic",

        modeling: "modeling",
        bonding: "bonding",
        dynamics: "dynamics",
      };
      this.hub.record = map[this.page] || "note";
      this.hub.tab = "overview";
      await this.showPage("hub");
    },
    async hubTab(tab) {
      const h = this.hub;
      this.hubStop();
      h.tab = tab;
      if (tab === "audit")
        await this.hubTask(async () => {
          h.checked = await this.hubPost("audit", { history: true });
        });
      if (tab === "queue") {
        if (!h.catalog.length && this.ms.g.symbols.length) this.hubSeeds("sketch");
        if (h.project)
          await this.hubTask(async () => {
            h.runs = (await this.hubPost("campaign", { action: "list", project: h.id })).items;
          });
        await this.hubReceipts();
        if (h.status?.id) await this.hubRefresh(h.status.id);
      }
      if (tab === "discover" || tab === "audit") this.$nextTick(() => this.hubPlot());
    },
    hubRows() {
      const h = this.hub;
      return (h.project?.entries || []).filter(
        (e) =>
          (!h.link || h.link === e.structure) &&
          (!h.filter ||
            [e.label, e.kind, e.id].join(" ").toLowerCase().includes(h.filter.toLowerCase())),
      );
    },
    hubFocus() {
      return this.hubRows().find((x) => x.id === this.hub.focus) || this.hubRows()[0];
    },
    hubName(id) {
      return this.hub.project?.structures.find((s) => s.id === id)?.label || "Project";
    },
    hubView() {
      return JSON.stringify(this.hubFocus()?.data, null, 2)?.slice(0, 12000);
    },
    async hubChange(action, args) {
      const h = this.hub;
      if (!h.project) throw new Error("Create or select a study first.");
      if (h.dirty) throw new Error("Save the edited manuscript and title first.");
      const p = await this.hubPost("project", {
        action,
        id: h.id,
        version: h.project.version,
        ...args,
      });
      await this.hubInstall(p);
      h.filter = h.focus = "";
      h.notice = "Saved to " + p.name + " · revision " + p.version;
    },
    async hubCapture(kind = this.hub.record, arg = null) {
      await this.hubTask(async (h) => {
        const item = (data, label = h.sources[kind]) => [{ kind, label, data }];
        let items = [],
          fresh;
        if (kind === "sketch" && this.ms.g.symbols.length)
          fresh = { label: this.ms.name, graph: this.ms.g, layout: this.ms.assembly?.layout };
        if (kind === "transfer" && this.way.tab === "transfer" && this.way.data?.id)
          items = item({ id: this.way.data.id }, "H₃ · " + this.way.data.origin);
        if (kind === "path" && this.way.data?.verdict && !this.way.changed)
          items = item(this.way.data, this.pathInfo());
        if (kind === "archive" && this.catalog.selected)
          items = item(
            { revision: this.catalog.selected, step: this.catalog.stepIndex + 1 },
            this.catalog.detail?.summary?.label || "Archived stage",
          );
        if (kind === "screen" && this.sc.table.length)
          items = item({
            rows: this.sc.table,
            models: this.sc.models.map((m) => ({
              formula: m.formula,
              percent: m.values.steric.percent,
              warnings: m.values.warnings,
              graph: m.graph,
              layout: m.layout,
            })),
          });
        if (kind === "network" && this.net.view)
          items = item({ spec: this.networkDraft(), view: this.net.view }, this.net.spec.title);
        if (kind === "paper") items = item(this.pub.spec, this.pub.spec.title);
        if (kind === "electronic" && this.es.result)
          items = item(this.es.result, this.es.mode + " · " + this.es.result.settings.method);
        if (kind === "orbitals" && this.fo.result)
          items = item({
            gap: this.fo.result.gap_ev,
            levels: this.fo.result.levels,
            source: this.fo.result.source_sha256,
          });
        if (kind === "modeling") items = this.modelingRecords();
        if (kind === "protocol") items = this.protocolRecords?.() || [];
        if (kind === "metalLab") items = this.metalLabRecords?.() || [];
        if (kind === "flow") items = this.flowRecords?.() || [];
        if (kind === "landscape") items = this.landscapeRecords?.() || [];
        if (kind === "spectroscopy") items = this.spectroscopyRecords?.() || [];
        if (kind === "atomistic") items = this.atomisticRecords?.() || [];

        if (kind === "bonding") items = this.bondingRecords();
        if (kind === "mechanism") items = this.mechanismRecords();
        if (kind === "dynamics") items = this.dynamicsRecords();
        if (kind === "audit" && h.audit) items = item(h.audit);
        if (kind === "discovery" && h.view)
          items = item(
            { plan: h.d, signature: h.view.signature, sample: h.sample },
            "Candidate design" + (h.sample ? " · illustrative" : ""),
          );
        if (kind === "campaign" && h.status) items = item({ id: h.status.id }, h.status.title);
        if (kind === "receipt" && arg)
          items = item({ key: arg.key }, arg.kind + " · " + arg.run_id);
        if (["note", "experiment"].includes(kind) && h.note.trim())
          items = item({ text: h.note }, h.label || h.sources[kind]);
        if (!fresh && !items.length)
          throw new Error("Open the source workspace and prepare a result before capturing it.");
        await this.hubChange("capture", { items, new: fresh, structure: h.link });
        if (fresh) h.link = h.project.last_structure;
        if (["note", "experiment"].includes(kind)) h.label = h.note = "";
      });
    },
    hubRemove(row) {
      if (window.confirm("Unlink this record? The original data stay in their workspace."))
        return this.hubTask(() => this.hubChange("unlink", { entry: row.id, confirm: true }));
    },
    async hubExport() {
      await this.hubTask(async (h) => {
        if (h.dirty) throw new Error("Save manuscript changes first.");
        const params = { id: h.id, version: h.project.version };
        if (!h.proof) {
          h.proof = await this.hubPost("export", params);
          return;
        }
        const r = await this.hubPost("export", {
          ...params,
          action: "save",
          approval: h.proof.approval,
          confirm: true,
          folder: h.folder,
        });
        h.proof = null;
        h.notice = "Exported to " + r.path;
      });
    },
    async hubStructure(s) {
      if (!s || this.ms.loading || this.ms.busy || this.ms.saving || this.elRunning()) return;
      if (!window.confirm("Replace the active builder structure? You can undo this in 3D builder."))
        return;
      await this.hubTask(async () => {
        let assembly = null,
          report = null;
        if (s.layout) {
          report = await this.studioPost("catalyst/preview", {
            action: "inspect",
            layout: s.layout,
            graph: s.graph,
          });
          const { layout, analysis, coordination_approval, cautions } = report;
          assembly = { layout, analysis, coordination_approval, cautions };
        }
        report ||= await this.studioPost("sketch/edit", { action: "inspect", graph: s.graph });
        this.studioCommit(copy(report.graph), {
          name: s.label,
          fit: true,
          assembly,
          report,
          topologyReplaced: true,
        });
        await this.showPage("sketch");
      });
    },
    async hubReopen(e) {
      if (!e) return;
      const h = this.hub;
      if (e.kind === "transfer") {
        await this.deskRun(e.data);
        return;
      }
      if (e.kind === "archive") {
        Object.assign(this.catalog, {
          query: e.data.revision,
          engine: "",
          evidence: "",
          selected: e.data.revision,
        });
        await this.showPage("results");
        if (this.catalog.selected === e.data.revision) this.catalog.stepIndex = e.data.step - 1;
        return;
      }
      if (e.kind === "network") {
        this.networkRestore(e.data.spec);
        await this.showPage("network");
        return;
      }
      if (e.kind === "paper") {
        this.pubTouch();
        this.pub.spec = copy(e.data);
        await this.showPage("publication");
        return;
      }
      if (e.kind === "campaign") {
        await this.hubTab("queue");
        await this.hubRefresh(e.data.id);
        return;
      }
      if (e.kind === "receipt") {
        await this.showPage("jobs");
        return;
      }
      if (e.kind === "audit") {
        h.audit = e.data;
        await this.hubTab("audit");
        return;
      }
      if (e.kind === "discovery") {
        h.d = copy(e.data.plan);
        h.sample = e.data.sample;
        await this.hubTab("discover");
        await this.hubRank();
        return;
      }
      if (e.kind === "screen") {
        this.hubSeeds("saved", e.data);
        await this.hubTab("queue");
        return;
      }
      this.pubNote(e.label, JSON.stringify(e.data).slice(0, 4400) + "\nRecord " + e.id);
    },
    async hubObservation(id, barrier, selectivity, source) {
      const h = this.hub;
      if (h.sample || !h.view) throw new Error("Select a measured design first.");
      const row = h.view.rows.find((v) => v.id === id);
      if (!row || !source || source.length > 180)
        throw new Error("Recheck candidate and reference.");
      if (
        (row.barrier != null || row.selectivity != null) &&
        !window.confirm("Replace this observation?")
      )
        return;
      const csv = h.view.csv
        .split("\n")
        .map((line) =>
          line.startsWith(id + ",")
            ? [
                id,
                row.metal,
                row.ligand,
                row.group,
                row.spin,
                barrier,
                selectivity ?? "",
                JSON.stringify(source.replaceAll(",", " · ")),
              ].join(",")
            : line,
        )
        .join("\n");
      h.d.observations = csv;
      this.hubDesignChange();
      await this.hubRank();
    },
    hubDesignChange() {
      this.hub.view = null;
      this.hub.poseIssues = [];
      this.hub.page = 0;
    },
    async hubScreen() {
      if (this.page !== "hub") await this.showPage("hub");
      const h = this.hub;
      const rows = this.sc.table.filter((x) => !x.error && x.model != null && x.spin);
      if (!rows.length) {
        h.error = "Generate valid variants with explicit spin multiplicities in Catalyst lab.";
        return;
      }
      this.hubDesignChange();
      h.sample = false;
      const axis = (key) => [...new Set(rows.map((x) => x[key]))].join(", ");
      Object.assign(h.d, {
        metal: axis("metal"),
        ligand: axis("ligand"),
        group: axis("substitution"),
        spin: axis("spin"),
        observations: "",
      });
      this.hubSeeds("screen");
      await this.hubTab("discover");
      await this.hubRank();
    },
    async hubRank(sample = false) {
      await this.hubTask(async (h) => {
        if (sample) {
          h.d = blank();
          h.sample = true;
          const plan = await this.hubPost("discovery", h.d);
          const example = [
            [84, 81],
            [75, 67],
            [77, 93],
            [94, 54],
            [88, 75],
            [71, 39],
          ];
          h.d.observations =
            plan.csv.split("\n")[0] +
            "\n" +
            plan.rows
              .slice(0, 6)
              .map((v, i) =>
                [v.id, v.metal, v.ligand, v.group, v.spin, ...example[i], "Illustration"].join(","),
              )
              .join("\n");
        }
        const submitted = JSON.stringify(h.d);
        h.view = null;
        const result = await this.hubPost("discovery", h.d);
        if (submitted !== JSON.stringify(h.d)) return;
        h.view = result;
        h.page = 0;
        h.search = "";
        this.$nextTick(() => this.hubPlot());
      });
    },
    hubMatch(row) {
      return this.hub.catalog.find(
        (c) => c.key === JSON.stringify([row.metal, row.ligand, row.group, String(row.spin)]),
      );
    },
    async hubBuildPoses() {
      if (!this.sc.plan || !this.hub.view || this.hub.sample) return;
      await this.hubTask(async (h) => {
        const plan = copy(this.sc.plan),
          signature = h.view.signature;
        h.poseIssues = [];
        h.review = null;
        h.spins = "";
        const requests = h.view.rows.filter((r) => r.rank && !this.hubMatch(r)).slice(0, 12);
        if (!requests.length) {
          h.notice = "All recommended candidates have a linked structure.";
          return;
        }
        try {
          for (const [i, r] of requests.entries()) {
            h.progress = "Fitting candidate " + (i + 1) + " / " + requests.length;
            try {
              const result = await this.studioPost("screening/preview", {
                ...plan,
                metals: [r.metal],
                ligands: [r.ligand],
                groups: [r.group],
                spins: [Number(r.spin)],
              });
              if (signature !== h.view?.signature) throw new Error("Design changed.");
              const v = result.rows[0],
                model = result.models[v.model];
              if (v.error || !model)
                throw new Error(v.error || "Could not construct this geometry.");
              const seed = {
                index: h.catalog.length,
                key: JSON.stringify([r.metal, r.ligand, r.group, String(r.spin)]),
                label: [r.metal, r.ligand, r.group].join(" · "),
                graph: model.graph,
                layout: model.layout,
                spin: v.spin,
                buried: model.values.steric.percent,
                warnings: model.values.warnings,
              };
              h.catalog.push(seed);
              if (seed.warnings?.length)
                h.poseIssues.push(seed.label + " · " + seed.warnings.join(" "));
            } catch (err) {
              h.poseIssues.push(r.id + " · " + err.message);
            }
          }
          h.notice = "Review linked structures and any warnings before planning the batch.";
        } finally {
          h.progress = "";
        }
      });
    },
    hubCandidates() {
      const h = this.hub;
      return (h.view?.rows || []).filter(
        (v) =>
          !h.search ||
          [v.metal, v.ligand, v.group, v.spin, v.id]
            .join(" ")
            .toLowerCase()
            .includes(h.search.toLowerCase()),
      );
    },
    async hubPick() {
      const h = this.hub;
      if (h.sample) return;
      h.review = null;
      h.spins = "";
      h.selected = h.view.rows
        .filter((v) => v.rank)
        .map((v) => this.hubMatch(v)?.index)
        .filter((x) => x !== undefined);
      if (!h.selected.length) {
        h.error =
          "No suggested case has a matching screened structure. Generate matching variants in Catalyst lab first.";
        return;
      }
      await this.hubTab("queue");
    },
    hubDownload(kind) {
      const h = this.hub;
      if (kind === "csv") dl(h.view.csv, "experiment-input.csv", "text/csv");
      else if (kind === "plan") dl(JSON.stringify(h.response.plan, null, 2), "review-plan.json");
      else dl(JSON.stringify(kind === "audit" ? h.audit : h.view, null, 2), "analysis.json");
    },
    hubPlot() {
      const h = this.hub;
      if (h.tab === "discover" && h.view)
        figure(
          this.$refs.rhPareto,
          h.view.rows
            .filter((r) => r.barrier != null && r.selectivity != null)
            .map((r) => ({
              x: r.barrier,
              y: r.selectivity,
              front: r.pareto,
              name: r.metal + " " + r.ligand + " M" + r.spin,
            })),
          "Observed performance · " + (h.sample ? "illustrative data" : "supplied data"),
          "Activation barrier (kJ/mol)",
          "Selectivity (%)",
          true,
        );
      if (h.tab === "audit" && h.audit)
        figure(
          this.$refs.rhError,
          h.audit.rows.map((r, i) => ({
            x: i + 1,
            y: r.error,
            flag: !!r.issues.length,
            name: r.case,
          })),
          "Signed residuals",
          "Observation",
          "Calculated − reference (" + h.audit.unit + ")",
        );
    },
    hubSeeds(key, data = null) {
      const h = this.hub;
      const record = data || { rows: this.sc.table, models: this.sc.models };
      h.review = null;
      h.selected = [];
      h.spins = "";
      const m = this.ms,
        structures = h.project?.structures || [];
      let seeds = [];
      if (key === "screen" || key === "saved") {
        seeds = record.rows
          .filter((r) => !r.error && r.model != null && r.spin)
          .map((r) => {
            const c = record.models[r.model];
            return {
              key: JSON.stringify([r.metal, r.ligand, r.substitution, String(r.spin)]),
              label: [r.metal, r.ligand, r.substitution].join(" · "),
              spin: r.spin,
              buried: c.values?.steric?.percent ?? c.percent,
              warnings: c.values?.warnings || c.warnings || [],
              graph: c.graph,
              layout: c.layout,
            };
          });
      } else if (key === "sketch" && m.g.symbols.length)
        seeds = [{ label: m.name, graph: m.g, layout: m.assembly?.layout || null }];
      else if (key === "project") seeds = structures.filter((s) => !h.link || s.id === h.link);
      else if (key === "water")
        seeds = [
          {
            label: "Water",
            graph: {
              symbols: ["O", "H", "H"],
              positions: [
                [0, 0, 0],
                [0.757, 0.586, 0],
                [-0.757, 0.586, 0],
              ],
              bonds: [
                [0, 1, 1],
                [0, 2, 1],
              ],
              multiplicity: 1,
            },
          },
        ];
      h.catalog = seeds.map((v, i) => ({
        ...v,
        index: i,
        spin: v.spin || v.graph.multiplicity || null,
      }));
      h.selected = h.catalog.slice(0, 32).map((v) => v.index);
      h.error = h.catalog.length
        ? ""
        : "No matching structure with explicit spin. Check Catalyst lab, Builder or project selection.";
    },
    hubSeedList() {
      const h = this.hub;
      const spin = h.spins.trim()
        ? h.spins
            .trim()
            .split(/[\s,]+/)
            .map(Number)
        : null;
      return h.catalog
        .filter((c) => h.selected.includes(c.index))
        .flatMap((c) =>
          (spin || [c.spin]).map((s) => ({
            graph: c.graph,
            layout: c.layout || null,
            label: c.label.slice(0, 100),
            spin: s,
          })),
        );
    },
    async hubCampaign(action = "review", id = "") {
      await this.hubTask(async (h) => {
        clearTimeout(monitor);
        if (action === "bundle") {
          const approval = h.review.approval;
          h.review = null;
          const reply = await this.hubPost("campaign", {
            action,
            approval,
            confirm: true,
            folder: h.folder,
          });
          h.notice = "Saved array in " + reply.path + ". No job submitted.";
          await this.hubRefresh(reply.id);
          return;
        }
        if (action === "pause") {
          await this.hubPost("campaign", { action, id, confirm: true });
          h.notice = "Stopping the current task. Completed stages are saved.";
          await this.hubRefresh(id);
          return;
        }
        if (action === "start") {
          const token = h.review.approval;
          h.review = null;
          const res = await this.hubPost("campaign", { action, approval: token, confirm: true });
          h.status = null;
          await this.hubRefresh(res.id);
          return;
        }
        if (!h.id) throw new Error("Select a study before planning calculations.");
        h.review = null;
        const seeds = this.hubSeedList();
        if (
          action === "review" &&
          (!seeds.length ||
            seeds.some((s) => !s.spin || s.spin < 1 || s.spin > 21 || !Number.isInteger(s.spin)))
        )
          throw new Error("Select structures and give each a multiplicity from 1 to 21.");
        const req =
          action === "resume"
            ? { action, id }
            : { action, plan: { ...h.program, seeds, project: h.id } };
        const stamp = JSON.stringify([h.program, h.selected, h.spins, h.catalog]);
        const reply = await this.hubPost("campaign", req);
        if (stamp !== JSON.stringify([h.program, h.selected, h.spins, h.catalog]))
          throw new Error("The batch changed. Review the new inputs.");
        h.review = reply;
      });
    },
    async hubCollect(e) {
      const files = Array.from(e.target.files);
      e.target.value = "";
      if (
        !files.length ||
        !window.confirm(
          "Import only records you trust from the original scheduler job. Checkpoints are checksummed, not signed. Continue?",
        )
      )
        return;
      await this.hubTask(async (h) => {
        if (files.length > 128 || files.reduce((s, f) => s + f.size, 0) > 20 * 1024 ** 2)
          throw new Error("Choose up to 128 receipts under 20 MiB combined.");
        const records = await Promise.all(files.map((f) => f.text()));
        const id = h.status.id;
        await this.hubPost("campaign", { action: "collect", records, id, confirm: true });
        await this.hubRefresh(id);
      });
    },
    async hubRefresh(id) {
      const h = this.hub,
        seq = ++last;
      clearTimeout(monitor);
      try {
        const reply = await this.hubPost("campaign", { action: "status", id });
        if (seq !== last || h.id !== reply.project) return;
        h.status = reply;
        if (reply.active && this.page === "hub" && h.tab === "queue")
          monitor = setTimeout(() => this.hubRefresh(id), 2300);
        else h.runs = (await this.hubPost("campaign", { action: "list", project: h.id })).items;
      } catch (e) {
        h.error = e.message;
      }
    },
    async hubGeometry(stage) {
      const s = this.hub.status;
      const reply = await this.hubPost("campaign", {
        action: "record",
        id: s.id,
        index: stage.index,
      });
      const g = reply.config.graph;
      if (reply.positions) g.positions = reply.positions;
      await this.hubStructure({ label: stage.label, graph: g, layout: reply.config.layout });
    },
    async hubReceipts() {
      const h = this.hub;
      try {
        h.disk = await this.hubPost("receipts");
      } catch (e) {
        h.machineError = e.message;
      }
    },
    async hubResources() {
      const h = this.hub;
      clearTimeout(machine);
      h.live = !h.live;
      if (!h.live) return;
      const tick = async () => {
        try {
          h.reading = await this.studioPost("monitor/resources", { name: "here", connect: false });
          h.machineError = "";
          await this.hubReceipts();
          if (h.live && this.page === "hub") machine = setTimeout(tick, 10000);
        } catch (e) {
          h.live = false;
          h.reading = null;
          h.machineError = e.message;
        }
      };
      await tick();
    },
    async hubCheck(key) {
      const h = this.hub;
      await this.hubTask(async () => {
        h.audit = null;
        const req =
          key === "reference"
            ? { example: true }
            : key === "studies"
              ? {
                  archive: {
                    rows: this.studies.checks,
                    field: this.studies.field,
                    confirmed: this.studies.confirmed,
                  },
                }
              : h.validation;
        h.audit = await this.hubPost("audit", req);
        this.$nextTick(() => this.hubPlot());
      });
    },
    hubExample() {
      const h = this.hub;
      h.validation.csv =
        h.validation.csv.split("\n")[0] +
        "\n" +
        ["alpha", "beta", "gamma", "delta", "epsilon"]
          .flatMap((name, i) => {
            const ref = 12.4 + i * 0.8;
            return ["A", "B"].map((version, j) =>
              [
                name,
                "Trial",
                version,
                "reaction energy",
                "kcal/mol",
                (ref + Math.cos(i + j) * (1 + j * 0.5)).toFixed(3),
                ref.toFixed(1),
                "Illustration",
                "yes",
                "0",
                "1",
              ].join(","),
            );
          })
          .join("\n");
      h.validation.baseline = "A";
      this.hubCheck("csv");
    },
    async hubAdvice() {
      await this.hubTask(async (h) => {
        const request = {
          purpose: h.purpose,
          question: h.question,
          entries: [...h.use],
          external: h.external,
          id: h.id,
        };
        h.response = h.submission = null;
        const result = await this.hubPost("assistant", request);
        h.response = { ...result, request };
        h.unknown = false;
      });
    },
    async hubSwarm(action) {
      await this.hubTask(async (h) => {
        if (
          action === "send" &&
          (h.unknown ||
            !window.confirm(
              "Import this exact text as an unapproved QUAC Swarm plan? This saves it to the configured ledger without dispatching.",
            ))
        )
          return;
        h.unknown = true;
        h.submission = await this.hubPost("assistant", {
          action,
          confirm: true,
          request: h.response.request,
          approval: h.response.approval,
        });
      });
    },
    hubFormat(v, d = 3) {
      return Number.isFinite(v) ? v.toFixed(d) : "—";
    },
    hubCI(s, k) {
      return s?.intervals?.[k]?.map((x) => x.toFixed(3)).join(" to ") || "Insufficient pairs";
    },
    hubEntry(e) {
      return e ? [e.label, e.kind, e.id.slice(0, 12)].join(" · ") : "";
    },
    hubInsert(text) {
      if (text) {
        this.hub.text += "\n\n" + text;
        this.hub.dirty = true;
        this.hubTab("overview");
      }
    },
  };
}
