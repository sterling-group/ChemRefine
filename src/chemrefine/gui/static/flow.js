// biome-ignore lint/correctness/noUnusedVariables: composed in app.js
function flowStudio() {
  const types = {
    input: "Structure",
    embed: "Conformers",
    relax: "Relax",
    energy: "Force field",
    filter: "Select",
    branch: "Decision",
    merge: "Merge",
    states: "Electronic energy",
    report: "Report",
  };
  const clone = (x) => JSON.parse(JSON.stringify(x));
  const node = (kind, id, x, y) => ({
    kind,
    id,
    x,
    y,
    title: types[kind],
    metric: "count",
    threshold: 2,
    count: 4,
    window: 12,
    method: "HF",
    basis: "STO-3G",
    spin: 1,
  });
  const diagram = (graph) => ({
    version: 1,
    name: "Conformer screen",
    seconds: 300,
    graph,
    nodes: [
      node("input", "seed", 28, 110),
      node("embed", "generate", 249, 110),
      node("relax", "optimize", 470, 110),
      { ...node("filter", "rank", 691, 110), count: 3 },
      node("branch", "compare", 691, 279),
      { ...node("report", "ensemble", 460, 365), title: "Ensemble" },
      { ...node("report", "single", 922, 365), title: "Single structure" },
    ],
    edges: [
      ["seed", "generate"],
      ["generate", "optimize"],
      ["optimize", "rank"],
      ["rank", "compare"],
      ["compare", "ensemble", "yes"],
      ["compare", "single", "no"],
    ].map(([source, target, port = "out"]) => ({ source, target, port })),
  });
  let dragging,
    redraw,
    seq = 0,
    poll,
    live,
    stable = "",
    undo = [],
    redo = [];
  const snap = (g) => JSON.stringify(g);
  const limited = (a, k) => {
    a.push(k);
    if (a.length > 50) a.shift();
  };
  const active = (f) => (f.mode === "local" ? f.doc : f.builder);
  const refresh = (vm) => vm.$nextTick?.(() => vm.flowPaint());
  return {
    flow: {
      types,
      doc: null,
      builder: null,
      selected: "",
      port: "",
      from: "",
      target: "",
      tool: "relax",
      mode: "local",
      zoom: 1,
      busy: false,
      wire: null,
      review: null,
      status: null,
      detail: null,
      position: 0,
      canUndo: false,
      canRedo: false,
      live: false,
      filePath: "",
      message: "",
      error: "",
      configStamp: "",
      modified: false,
      detached: false,
    },
    flowRecords() {
      const f = this.flow;
      if (f.mode !== "local" || !f.doc || f.detached || !f.status?.id) return [];
      return [
        {
          label: f.doc.name,
          kind: "flow",
          data: { diagram: this.flowDraft(), evidence: clone(f.status) },
        },
      ];
    },
    flowDraft() {
      const d = this.flow.doc;
      if (!d) return null;
      return { ...clone(d), graph: { ...clone(d.graph), hints: null } };
    },
    flowRestore(data) {
      const f = this.flow;
      if (f.status?.state === "running") return;
      if (
        data &&
        (!Array.isArray(data.nodes) ||
          data.nodes.length > 48 ||
          !data.graph?.symbols ||
          !Array.isArray(data.edges))
      )
        return;
      this.flowStop();
      undo = [];
      redo = [];
      stable = data ? snap(data) : "";
      Object.assign(f, {
        mode: "local",
        doc: data ? clone(data) : null,
        selected: data?.nodes?.[0]?.id || "",
        wire: null,
        review: null,
        status: null,
        detail: null,
        position: 0,
        canUndo: false,
        canRedo: false,
        live: false,
        error: "",
        message: "",
        detached: false,
        modified: false,
      });
      refresh(this);
    },
    flowStop() {
      clearTimeout(poll);
      clearTimeout(live);
      clearTimeout(redraw);
      this.flow.live = false;
      dragging = null;
    },
    async flowOpen() {
      const f = this.flow;
      if (!f.doc && f.mode === "local") {
        try {
          const { graph } = await this.studioPost("flow/seed", {});
          this.flowRestore(diagram(graph));
        } catch (e) {
          f.error = e.message;
        }
      }
      if (f.status?.state === "running") await this.flowStatus();
      refresh(this);
    },
    flowGraph() {
      return active(this.flow);
    },
    flowSelected() {
      return this.flowGraph()?.nodes.find((n) => n.id === this.flow.selected);
    },
    flowEdit() {
      const f = this.flow;
      if (!f.doc || f.mode !== "local") return;
      const state = snap(f.doc);
      if (state !== stable) {
        if (stable) limited(undo, stable);
        redo = [];
        stable = state;
        Object.assign(f, {
          canUndo: !!undo.length,
          canRedo: false,
          review: null,
          status: null,
          detail: null,
          modified: true,
          error: "",
          message: "",
          position: 0,
          detached: false,
        });
      }
      refresh(this);
    },
    flowUndo(forward = false) {
      const f = this.flow,
        source = forward ? redo : undo,
        dest = forward ? undo : redo;
      if (f.busy || f.mode !== "local" || f.status?.state === "running" || !source.length) return;
      limited(dest, stable);
      stable = source.pop();
      f.doc = JSON.parse(stable);
      Object.assign(f, {
        selected: f.doc.nodes[0].id,
        wire: null,
        canUndo: !!undo.length,
        canRedo: !!redo.length,
        review: null,
        status: null,
        detail: null,
        error: "",
        modified: true,
      });
      refresh(this);
    },
    flowBusy() {
      return this.flow.busy || this.flow.status?.state === "running";
    },
    flowAdd(kind, x = 0, y = 0) {
      const f = this.flow,
        d = f.doc;
      if (this.flowBusy() || f.mode !== "local" || !d || !types[kind] || kind === "input") return;
      if (d.nodes.length >= 48) {
        f.error = "Use up to 48 nodes.";
        return;
      }
      let i = 1;
      while (d.nodes.some((n) => n.id === kind + i)) i++;
      const offset = d.nodes.length;
      const fresh = node(
        kind,
        kind + i,
        Math.max(8, Math.min(4920, Math.round(x || 35 + (offset % 4) * 218))),
        Math.max(8, Math.min(3440, Math.round(y || 510 + 126 * Math.floor((offset - 7) / 4)))),
      );
      const prior = this.flowSelected();
      d.nodes.push(fresh);
      if (prior && prior.kind !== "branch" && f.auto)
        d.edges.push({ source: prior.id, target: fresh.id, port: "out" });
      f.selected = fresh.id;
      this.flowEdit();
      this.$nextTick(() =>
        this.$refs.flowBoard
          ?.querySelector('[data-key="' + fresh.id + '"]')
          ?.scrollIntoView?.({ block: "nearest", inline: "nearest" }),
      );
    },
    flowRemove() {
      const f = this.flow,
        d = f.doc;
      if (
        !this.flowSelected() ||
        this.flowSelected().kind === "input" ||
        f.mode !== "local" ||
        this.flowBusy()
      )
        return;
      d.nodes = d.nodes.filter((n) => n.id !== f.selected);
      d.edges = d.edges.filter((e) => e.source !== f.selected && e.target !== f.selected);
      f.selected = d.nodes[0].id;
      f.wire = null;
      this.flowEdit();
    },
    flowPort(n, port) {
      if (this.flowBusy() || this.flow.mode !== "local") return;
      this.flow.wire = { source: n.id, port };
      this.flow.message = "Choose the destination node.";
    },
    flowLink(id) {
      const f = this.flow,
        d = f.doc,
        wire = f.wire;
      if (!wire || f.mode !== "local" || this.flowBusy()) return;
      const target = d.nodes.find((n) => n.id === id);
      f.wire = null;
      f.message = f.error = "";
      if (
        !target ||
        !d.nodes.some((n) => n.id === wire.source) ||
        target.kind === "input" ||
        wire.source === id
      ) {
        f.error = "Choose a downstream operation.";
        return;
      }
      const seen = new Set();
      const leadsTo = (x) => {
        if (x === wire.source) return true;
        if (seen.has(x)) return false;
        seen.add(x);
        return d.edges.some((e) => e.source === x && leadsTo(e.target));
      };
      if (leadsTo(id)) {
        f.error = "This connection would create a cycle.";
        return;
      }
      if (
        target.kind !== "merge" &&
        d.edges.some((e) => e.target === id && e.source !== wire.source)
      ) {
        f.error = "Disconnect the existing input first or insert a merge.";
        return;
      }
      d.edges = d.edges.filter((e) => e.target !== id || e.source !== wire.source);
      d.edges.push({ ...wire, target: id });
      this.flowEdit();
    },
    flowUnlink(e) {
      const f = this.flow;
      if (this.flowBusy() || f.mode !== "local") return;
      f.doc.edges = f.doc.edges.filter((v) => v.source !== e.source || v.target !== e.target);
      this.flowEdit();
    },
    flowDrop(e) {
      const box = this.$refs.flowBoard.getBoundingClientRect();
      this.flowAdd(
        e.dataTransfer.getData("text/plain"),
        (e.clientX - box.left) / this.flow.zoom - 80,
        (e.clientY - box.top) / this.flow.zoom - 40,
      );
    },
    flowDrag(n, e) {
      if (this.flowBusy() || e.button !== 0 || this.flow.wire) return;
      dragging = { node: n, x: e.clientX, y: e.clientY, px: n.x, py: n.y };
      e.currentTarget.setPointerCapture?.(e.pointerId);
    },
    flowDragMove(e) {
      if (!dragging) return;
      const d = dragging;
      d.node.x = Math.max(4, Math.min(5000, Math.round(d.px + (e.clientX - d.x) / this.flow.zoom)));
      d.node.y = Math.max(4, Math.min(3500, Math.round(d.py + (e.clientY - d.y) / this.flow.zoom)));
      this.flowPaint();
    },
    flowDragEnd() {
      if (!dragging) return;
      dragging = null;
      if (this.flow.mode === "local") this.flowEdit();
      refresh(this);
    },
    flowSize() {
      const nodes = this.flowGraph()?.nodes || [];
      return {
        w: Math.max(845, ...nodes.map((n) => n.x + 211)),
        h: Math.max(475, ...nodes.map((n) => n.y + 143)),
      };
    },
    flowFit() {
      const w = this.$refs.flowWindow?.clientWidth || 900;
      this.flow.zoom = Math.max(0.42, Math.min(1, (w - 10) / this.flowSize().w));
      refresh(this);
    },
    flowName(id) {
      return this.flowGraph()?.nodes?.find((n) => n.id === id)?.title || id;
    },
    flowNode(n) {
      if (!n) return null;
      return this.flow.mode === "local" ? this.flow.status?.nodes?.[n.id] : n;
    },
    flowPaint() {
      const d = this.flowGraph(),
        canvas = this.$refs?.flowEdges;
      if (!canvas || !d || this.page !== "flow") return;
      const { w, h } = this.flowSize(),
        scale = Math.min(2, 4096 / w, 3072 / h);
      canvas.width = Math.round(w * scale);
      canvas.height = Math.round(h * scale);
      const c = canvas.getContext("2d");
      c.scale(scale, scale);
      for (const e of d.edges) {
        const a = d.nodes.find((n) => n.id === e.source),
          b = d.nodes.find((n) => n.id === e.target);
        if (!a || !b) continue;
        const accepted = e.port === "yes",
          rejected = e.port === "no";
        c.strokeStyle = c.fillStyle = accepted
          ? "#119886"
          : rejected
            ? "#d77d32"
            : this.theme === "dark"
              ? "#8cb4d9"
              : "#698fad";
        c.lineWidth = 2.3;
        c.setLineDash(this.flowNode(a)?.port && this.flowNode(a).port !== e.port ? [5, 5] : []);
        c.beginPath();
        const x = a.x + 178,
          y = a.y + (accepted ? 57 : rejected ? 85 : 66),
          u = b.x - 2,
          v = b.y + 43;
        c.moveTo(x, y);
        if (u - x < 24) {
          const middle = (a.y + b.y + 108) / 2;
          c.bezierCurveTo(x + 44, y, x + 34, middle, x + 10, middle);
          c.lineTo(u - 22, middle);
          c.bezierCurveTo(u - 44, middle, u - 47, v, u, v);
        } else c.bezierCurveTo(x + (u - x) * 0.5, y, u - (u - x) * 0.5, v, u, v);
        c.stroke();
        c.beginPath();
        c.moveTo(u, v);
        c.lineTo(u - 9, v + 5);
        c.lineTo(u - 9, v - 5);
        c.fill();
      }
    },
    async flowInspect(key) {
      const f = this.flow;
      if (f.wire) {
        this.flowLink(key);
        return;
      }
      f.selected = key;
      f.detail = null;
      f.position = 0;
      const info = f.status?.nodes?.[key];
      if (f.mode !== "local" || !info?.count || f.detached) return;
      const id = f.status.id;
      try {
        const detail = await this.studioPost("flow/read", { id, node: key });
        if (f.status?.id !== id || f.selected !== key) return;
        f.detail = detail;
        this.flowPosition(0);
      } catch (e) {
        f.error = e.message;
      }
    },
    flowPosition(i) {
      this.flow.position = i;
      this.$nextTick(() => {
        const f = this.flow,
          v = f.detail?.rows?.[i];
        if (v) this.drawMolecule("flowScene", { ...f.doc.graph, positions: v.positions }, true);
      });
    },
    async flowUse() {
      const f = this.flow,
        r = f.detail?.rows?.[f.position];
      if (!r || this.ms.busy || this.ms.loading || this.elRunning()) return;
      const value = await this.studioPost("sketch/edit", {
        action: "inspect",
        graph: {
          ...f.doc.graph,
          positions: r.positions,
          multiplicity: r.multiplicity ?? f.doc.graph.multiplicity,
        },
      });
      if (!window.confirm("Replace the 3D draft with this workflow geometry?")) return;
      this.studioCommit(value.graph, {
        fit: true,
        report: value,
        name: this.flowSelected()?.title,
        topologyReplaced: true,
      });
      await this.showPage("sketch");
    },
    flowNote() {
      const f = this.flow,
        n = this.flowSelected(),
        value = this.flowNode(n);
      if (!value?.values?.length) return;
      this.pubNote(
        n.title,
        [
          f.doc.name,
          "Input " + value.fingerprint,
          ...value.values.map(
            (v) =>
              v.label +
              " · " +
              (v.energy == null ? "Geometry" : v.model + " · " + v.energy.toFixed(5) + " kJ/mol"),
          ),
        ].join("\n"),
      );
    },
    async flowReview(target = null) {
      const f = this.flow;
      if (this.flowBusy()) return;
      f.busy = true;
      f.error = f.message = "";
      f.review = null;
      f.wire = null;
      try {
        const stamp = snap(f.doc),
          r = await this.studioPost("flow/review", { diagram: f.doc, target });
        if (stamp === snap(f.doc)) f.review = { ...r, stamp };
      } catch (e) {
        f.error = e.message;
      } finally {
        f.busy = false;
      }
    },
    async flowStart() {
      const f = this.flow,
        r = f.review;
      if (!r || r.stamp !== snap(f.doc) || this.flowBusy()) return;
      f.busy = true;
      f.review = f.detail = null;
      try {
        const job = await this.studioPost("flow/start", { approval: r.approval, confirm: true });
        f.status = { id: job.id, state: "running", nodes: {} };
        f.detached = false;
        await this.flowStatus();
      } catch (e) {
        f.error = e.message;
      } finally {
        f.busy = false;
      }
    },
    async flowStatus(stop = false) {
      clearTimeout(poll);
      const f = this.flow,
        id = f.status?.id;
      if (!id) return;
      try {
        if (stop) await this.studioPost("flow/cancel", { id, confirm: true });
        const r = await this.studioPost("flow/status", {});
        if (r.id !== id || f.status?.id !== id) return;
        f.status = r;
        f.error = r.error || "";
        this.flowPaint();
        if (r.state === "running" && this.page === "flow")
          poll = setTimeout(() => this.flowStatus(), 550);
        else if (r.state !== "running") await this.flowInspect(f.selected);
      } catch (e) {
        f.error = e.message;
      }
    },
    async flowExample() {
      if (this.flowBusy() || (this.flow.modified && !window.confirm("Replace this local diagram?")))
        return;
      this.flowRestore(null);
      await this.flowOpen();
    },
    flowFromBuilder() {
      if (this.flowBusy() || !this.ms.g.symbols.length) return;
      this.flow.doc.graph = { ...clone(this.ms.g), hints: null };
      this.flowEdit();
      this.flow.message = "Source replaced by " + this.ms.name + ".";
    },
    async flowTemplate(e) {
      const f = this.flow;
      if (this.flowBusy()) return;
      f.busy = true;
      try {
        let d = this.flowDraft();
        if (e) {
          const file = e.target.files[0];
          e.target.value = "";
          if (!file) return;
          if (file.size > 2 * 1024 * 1024) throw Error("Use a diagram under 2 MiB.");
          d = JSON.parse(await file.text());
        }
        const r = await this.studioPost("flow/validate", { diagram: d });
        if (e) {
          if (!f.modified || window.confirm("Replace the current local graph with this template?"))
            this.flowRestore(r.diagram);
          return;
        }
        const link = document.createElement("a");
        const url = URL.createObjectURL(
          new Blob([JSON.stringify(r.diagram, null, 2)], { type: "application/json" }),
        );
        link.href = url;
        link.download = "workflow-graph.json";
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
        f.message = "Template prepared with the source geometry. No results or approvals included.";
      } catch (err) {
        f.error = err.message;
      } finally {
        f.busy = false;
      }
    },
    async flowImportBuilder() {
      if (this.page !== "flow") await this.showPage("flow");
      const f = this.flow;
      if (this.page !== "flow" || this.flowBusy()) return;
      if (this.rawEdit || !this.cfg?.steps?.length) {
        f.error = "Finish editing and add a calculation step in Builder.";
        return;
      }
      f.error = "";
      f.busy = true;
      try {
        const stamp = JSON.stringify(this.cfg);
        const response = await this.studioPost("roles/preview", { config: this.cfg });
        if (stamp !== JSON.stringify(this.cfg)) throw Error("The Builder workflow changed.");
        const steps = this.cfg.steps;
        if (steps.length > 96) throw Error("Display up to 96 workflow steps at once.");
        const cols = Math.max(2, Math.min(5, Math.ceil(Math.sqrt(steps.length))));
        const nodes = steps.map((s, i) => {
          const step = Number(s.step ?? i + 1),
            roles = response.nodes.filter((n) => n.step === step);
          return {
            id: "step" + step,
            step,
            title: s.name || s.operation || "Step " + step,
            kind: s.engine || "Unassigned",
            state: roles.some((n) => n.status !== "ready") ? "review" : "planned",
            roles: roles.map((n) => this.roleName(n.role)),
            x: 24 + 220 * (i % cols),
            y: 30 + 146 * Math.floor(i / cols),
          };
        });
        const edges = nodes
          .slice(1)
          .map((v, i) => ({ source: nodes[i].id, target: v.id, port: "out" }));
        for (const e of response.links) {
          const a = response.nodes.find((n) => n.id === e.source)?.step,
            b = response.nodes.find((n) => n.id === e.target)?.step;
          if (
            a &&
            b &&
            a !== b &&
            !edges.some((x) => x.source === "step" + a && x.target === "step" + b)
          )
            edges.push({ source: "step" + a, target: "step" + b, port: e.record });
        }
        f.builder = {
          nodes,
          edges,
          name: this.savedPath || "Unsaved Builder steps",
          issues: response.issues,
        };
        f.mode = "builder";
        f.selected = nodes[0].id;
        f.wire = null;
        f.message = "";
        f.filePath = this.savedPath && !this.dirty() ? this.savedPath : "";
        f.configStamp = stamp;
        this.$nextTick(() => this.flowFit());
      } catch (e) {
        f.error = e.message;
      } finally {
        f.busy = false;
      }
    },
    async flowWatch() {
      const f = this.flow;
      clearTimeout(live);
      f.live = !f.live;
      const token = ++seq;
      const tick = async () => {
        if (!f.live || this.page !== "flow" || token !== seq) return;
        try {
          if (
            this.dirty() ||
            f.filePath !== this.savedPath ||
            JSON.stringify(this.cfg) !== f.configStamp
          )
            throw Error("Reimport the saved workflow before monitoring it.");
          const d = await this.studioPost("monitor/inspect", { config_path: f.filePath });
          if (token !== seq || !f.live) return;
          if (
            d.changed ||
            d.steps.length !== f.builder.nodes.length ||
            d.steps.some((n, i) => n.engine !== f.builder.nodes[i].kind)
          )
            throw Error("Saved workflow changed. Reopen it in Builder.");
          for (const n of f.builder.nodes)
            n.state = d.attempts.filter((a) => a.step === n.step).at(-1)?.state || "no receipt";
          f.message =
            "Latest saved execution · " + d.state + " · " + new Date().toLocaleTimeString();
          if (d.running) live = setTimeout(tick, 7000);
          else f.live = false;
        } catch (e) {
          f.error = e.message;
          f.live = false;
        }
      };
      await tick();
    },
    async flowStep() {
      const f = this.flow;
      if (
        this.dirty() ||
        f.filePath !== this.savedPath ||
        f.configStamp !== JSON.stringify(this.cfg)
      ) {
        f.error = "Save the workflow and import again first.";
        return;
      }
      const step = this.flowSelected()?.step;
      await this.showPage("builder");
      this.runTarget = String(step);
      this.showTab("left", "builder");
      this.showTab("right", "plan");
      this.$nextTick?.(() => {
        const r = document.getElementById("run");
        if (r) {
          r.open = true;
          r.scrollIntoView?.({ block: "nearest" });
        }
      });
    },
  };
}
