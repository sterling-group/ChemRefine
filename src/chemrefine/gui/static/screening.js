// One explicit source per screen. Preview calls never touch the editor or launch a calculation.
"use strict";
// biome-ignore lint/correctness/noUnusedVariables: included by the desktop workspace
function catalystScreening() {
  const clone = (x) => JSON.parse(JSON.stringify(x));
  const letters = "ABCDEFGH";
  const defaults = () => ({
    metals: [],
    oxidation: "",
    site: "",
    ligands: ["keep"],
    hydrogen: "",
    groups: ["keep"],
    spins: "",
    axis: 0,
    mask: "",
    radius: 3.5,
    scale: 1,
    include_h: true,
    pi_ratio: 0,
    grid: 80,
  });
  const blank = () => ({
    source: null,
    library: null,
    options: defaults(),
    example: "palladium",
    rev: -1,
    busy: "",
    error: "",
    message: "",
    table: [],
    models: [],
    plan: null,
    key: "",
    approval: "",
    selected: 0,
    reference: 0,
    sort: "id",
    probe: "",
    compare: false,
    highlight: false,
    accepted: false,
    labels: false,
  });
  const sites = (g) => g.sites.map((i) => letters[i]).join("·");
  const number = (x) => (x === "" || x == null ? null : Number(x));
  const toPlan = (o) => ({
    ...o,
    oxidation: number(o.oxidation),
    hydrogen: number(o.hydrogen),
    site: number(o.site),
    axis: number(o.axis),
    mask: number(o.mask),
    radius: number(o.radius),
    scale: number(o.scale),
    grid: number(o.grid),
    pi_ratio: number(o.pi_ratio),
    spins: o.spins.trim()
      ? o.spins
          .trim()
          .split(/[,\s]+/)
          .map(Number)
      : [],
  });
  const ramps = [
    [68, 1, 84],
    [71, 45, 123],
    [59, 82, 139],
    [44, 114, 142],
    [33, 145, 140],
    [40, 174, 128],
    [94, 201, 98],
    [173, 220, 48],
    [253, 231, 37],
  ];
  function color(p) {
    const x = p * 0.08,
      i = Math.min(7, Math.floor(x));
    return (
      "rgb(" +
      ramps[i].map((a, j) => Math.round(a + (x - i) * (ramps[i + 1][j] - a))).join(",") +
      ")"
    );
  }
  function map(canvas, steric) {
    if (!canvas) return;
    const n = steric.n,
      w = 960,
      step = w / n;
    canvas.width = w;
    canvas.height = w;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#f5f8fc";
    ctx.fillRect(0, 0, w, w);
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) {
        const value = steric.map[i][j];
        if (value == null) continue;
        ctx.fillStyle = color(value);
        ctx.fillRect(j * step, w - (i + 1) * step, step, step);
      }
    ctx.lineWidth = 3;
    for (const [dx, dy] of [
      [1, 0],
      [0, 1],
    ]) {
      ctx.beginPath();
      ctx.moveTo(((1 - dx) * w) / 2, ((1 - dy) * w) / 2);
      ctx.lineTo(((1 + dx) * w) / 2, ((1 + dy) * w) / 2);
      ctx.strokeStyle = "#ffffffd9";
      ctx.stroke();
    }
    for (const [key, p] of Object.entries(steric.quadrants)) {
      const right = key[1] === "E",
        x = right ? w - 18 : 18,
        y = key[0] === "N" ? 45 : w - 70;
      ctx.textAlign = right ? "right" : "left";
      ctx.fillStyle = "#143453";
      ctx.font = "bold 38px sans-serif";
      ctx.fillText(key, x, y);
      ctx.font = "bold 41px sans-serif";
      ctx.fillText(p.toFixed(1) + "%", x, y + 46);
    }
  }
  let cameras = [],
    drag = null,
    serial = 0,
    pending = null;
  return {
    sc: blank(),
    screeningDraft() {
      return {
        example: this.sc.example,
        options: clone(this.sc.options),
        source: this.sc.source?.key || "",
      };
    },
    screeningRestore(draft) {
      serial++;
      cameras = [];
      this.sc = blank();
      pending = null;
      if (!draft || !draft.options || typeof draft.options.spins !== "string") return;
      const o = defaults();
      for (const k of Object.keys(o)) {
        const v = draft.options[k];
        if (Array.isArray(o[k])) {
          if (Array.isArray(v) && v.every((it) => typeof it === "string")) o[k] = v.slice(0, 7);
        } else if (
          typeof v === typeof o[k] ||
          (["string", "number"].includes(typeof v) && typeof o[k] === "number")
        )
          o[k] = v;
      }
      if (typeof draft.example === "string") this.sc.example = draft.example;
      pending = { source: draft.source, options: o };
    },
    screeningPanel() {
      return this.$refs?.scMap?.toDataURL("image/png");
    },
    async screeningOpen() {
      const s = this.sc;
      if (s.busy) return;
      if (s.source) {
        this.$nextTick?.(() => this.scPaint());
        return;
      }
      const start = ++serial;
      try {
        s.busy = "Reading catalyst templates…";
        s.library = this.ct.library || (await this.studioPost("catalyst/library", {}));
        if (start !== serial) return;
        const useBuilder = this.ms.assembly?.analysis?.contacts?.length;
        const key =
          pending?.source &&
          [...s.library.examples, ...s.library.clusters].some((x) => x.id === pending.source)
            ? pending.source
            : useBuilder
              ? "builder"
              : "palladium";
        s.busy = "";
        await this.scLoad(key, key === "palladium" && !pending);
      } catch (e) {
        s.error = e.message;
      } finally {
        if (start === serial) s.busy = "";
      }
    },
    async scLoad(key, demo = false) {
      const s = this.sc,
        m = this.ms;
      if (s.busy) return;
      const start = ++serial;
      s.error = s.message = "";
      try {
        s.busy = "Preparing a local copy…";
        let host;
        const rev = m.rev;
        if (key === "builder") {
          if (!m.assembly?.analysis?.contacts?.length || this.ct.trial)
            throw Error("Commit a coordinated structure in Catalyst first.");
          host = { graph: m.g, layout: m.assembly.layout, analysis: m.assembly.analysis };
        } else {
          host = await this.studioPost("catalyst/preview", { action: "example", example: key });
          if (!host.coordination_approval || !host.approval)
            throw Error("Review this structure in Catalyst first.");
        }
        if (start !== serial) return;
        const info = host.analysis,
          options = defaults();
        options.metals = [info.metal];
        if (demo)
          Object.assign(options, {
            metals: ["Pd", "Pt", "Ni"],
            site: "0",
            ligands: ["keep", "dmpe"],
            mask: "0",
            spins: "1, 3",
          });
        if (pending?.source === key) Object.assign(options, pending.options);
        pending = null;
        const source = clone({
          key,
          graph: host.graph,
          layout: host.layout,
          info,
          name:
            key === "builder"
              ? m.name
              : [...s.library.examples, ...s.library.clusters].find((x) => x.id === key)?.name ||
                key,
        });
        Object.assign(s, {
          source,
          options,
          rev,
          table: [],
          models: [],
          plan: null,
          key: "",
          approval: "",
          accepted: false,
        });
        if (key !== "builder") s.example = key;
        s.busy = "";
        await this.scRun();
      } catch (e) {
        s.error = e.message;
      } finally {
        if (start === serial) s.busy = "";
      }
    },
    scExchangeable() {
      return (
        this.sc.source?.info.groups.filter(
          (g) =>
            g.nuclei.length === 1 &&
            g.sites.length <= 2 &&
            g.bindings.every((x) => x.kind === "sigma"),
        ) || []
      );
    },
    scSites: sites,
    scChoices() {
      const target = this.scExchangeable().find((g) => g.sites[0] === number(this.sc.options.site));
      return (this.sc.library?.ligands || []).filter((l) => l.denticity === target?.sites.length);
    },
    scHydrogens() {
      const g = this.sc.source?.graph;
      if (!g) return [];
      const rows = [];
      for (const [a, b, order] of g.bonds) {
        if (order !== 1) continue;
        const [c, h] = g.symbols[a] === "C" ? [a, b] : [b, a];
        if (g.symbols[c] === "C" && g.symbols[h] === "H" && !g.isotopes?.[h] && !g.charges?.[h])
          rows.push({ id: h, name: "C" + (c + 1) + " – H" + (h + 1) });
      }
      return rows;
    },
    scTotal() {
      const p = toPlan(this.sc.options);
      const n = Math.max(1, p.metals.length) * p.ligands.length * p.groups.length;
      return { n, rows: n * Math.max(1, p.spins.length) };
    },
    scChange(field, value) {
      const arr = this.sc.options[field];
      this.sc.options[field] = arr.includes(value)
        ? arr.filter((x) => x !== value)
        : [...arr, value];
    },
    scFresh() {
      return !!this.sc.approval && this.sc.key === JSON.stringify(toPlan(this.sc.options));
    },
    async scRun() {
      const s = this.sc;
      if (s.busy || !s.source) return;
      const current = ++serial;
      s.error = s.message = "";
      s.accepted = false;
      try {
        const opts = toPlan(s.options);
        if (!opts.groups.length || !opts.ligands.length || !opts.metals.length)
          throw Error("Keep at least one option in each set.");
        if (opts.spins.some((x) => !Number.isInteger(x) || x < 1 || x > 21))
          throw Error("Enter integer multiplicities from 1 to 21.");
        const key = JSON.stringify(opts),
          plan = clone({ ...opts, graph: s.source.graph, layout: s.source.layout });
        s.busy = "Building and measuring structures…";
        const result = await this.studioPost("screening/preview", plan);
        if (serial !== current || key !== JSON.stringify(toPlan(s.options))) return;
        const table = result.rows.map((x, id) => ({ ...x, id })),
          selected = Math.max(
            0,
            table.findIndex((r) => !r.error),
          );
        Object.assign(s, {
          table,
          selected,
          reference: selected,
          models: result.models,
          approval: result.approval,
          compare: false,
          plan,
          key,
          sort: "id",
          probe: "",
        });
        if (table.every((r) => r.error))
          s.error = "No valid states. Review the diagnostics and change your choices.";
        cameras = [];
        this.$nextTick?.(() => this.scPaint());
      } catch (e) {
        s.error = e.message;
      } finally {
        if (serial === current) s.busy = "";
      }
    },
    scRow() {
      return this.sc.table[this.sc.selected];
    },
    scModel(i = this.sc.selected) {
      return this.sc.models[this.sc.table[i]?.model];
    },
    scValues(i = this.sc.selected) {
      return this.scModel(i)?.values;
    },
    scName(i = this.sc.selected) {
      const row = this.sc.table[i];
      if (!row) return "";
      const target = this.sc.source.info.groups.find((g) => g.sites.includes(this.sc.plan.site));
      const ligand =
        row.ligand === "keep"
          ? target?.name || "Original ligands"
          : this.sc.library.ligands.find((x) => x.id === row.ligand)?.name;
      return [
        row.metal,
        ligand,
        row.substitution !== "keep" ? row.substitution : "",
        row.spin ? "M " + row.spin : "",
      ]
        .filter(Boolean)
        .join(" · ");
    },
    scSorted() {
      const s = this.sc;
      if (s.sort === "id") return s.table;
      const value = (id) =>
        s.sort === "contacts"
          ? this.scModel(id)?.contacts.count
          : this.scValues(id)?.steric.percent;
      const dir = s.sort === "high" ? -1 : 1;
      return [...s.table].sort(
        (a, b) => Number(!!a.error) - Number(!!b.error) || dir * (value(a.id) - value(b.id)),
      );
    },
    scDelta(id) {
      const x = this.scValues(id)?.steric.percent,
        y = this.scValues(this.sc.reference)?.steric.percent;
      return x == null || y == null
        ? "—"
        : id === this.sc.reference
          ? "Ref"
          : (x > y ? "+" : "") + (x - y).toFixed(2);
    },
    scPick(i) {
      if (this.sc.busy || this.sc.table[i].error) return;
      Object.assign(this.sc, { selected: i, accepted: false, message: "", probe: "" });
      this.$nextTick?.(() => this.scPaint(true));
    },
    scPaint(fit = false) {
      if (this.page !== "screening" || !this.scModel() || !this.$refs) return;
      for (const n of this.sc.compare ? [0, 1] : [0]) {
        const m = this.scModel(n ? this.sc.reference : this.sc.selected);
        if (!m) continue;
        map(n ? this.$refs.scRefMap : this.$refs.scMap, m.values.steric);
        cameras[n] ||= molecularScene();
        if (!cameras[n].ready || fit) {
          cameras[n].coordination(m.graph, !cameras[n].ready);
          cameras[n].ready = true;
        }
      }
      this.scDraw();
    },
    scDraw() {
      if (this.page !== "screening") return;
      for (const n of this.sc.compare ? [0, 1] : [0]) {
        const m = this.scModel(n ? this.sc.reference : this.sc.selected);
        if (!m) continue;
        cameras[n]?.paint(
          n ? this.$refs.scRefModel : this.$refs.scModel,
          m.graph,
          {
            style: "ball",
            hydrogens: true,
            selection: [],
            labels: this.sc.labels,
            metalAtoms: [m.values.center],
            highlight: this.sc.highlight ? m.values.steric.ids : [],
            tool: "orbit",
          },
          this.chemistry,
        );
      }
    },
    scDrag(e) {
      if (e.type === "pointerdown") {
        drag = [e.clientX, e.clientY];
        e.currentTarget.setPointerCapture(e.pointerId);
        return;
      }
      if (!drag || !e.buttons) return;
      for (const c of cameras) c.spin(e.clientX - drag[0], e.clientY - drag[1]);
      drag = [e.clientX, e.clientY];
      this.scDraw();
    },
    scCamera(action) {
      if (!action) {
        cameras = [];
        this.scPaint();
        return;
      }
      for (const c of cameras) c.zoom(action);
      this.scDraw();
    },
    scProbe(e) {
      const box = e.currentTarget.getBoundingClientRect(),
        s = this.scValues().steric;
      const x = Math.floor(((e.clientX - box.left) * s.n) / box.width),
        y = s.n - 1 - Math.floor(((e.clientY - box.top) * s.n) / box.height);
      const p = s.map[y]?.[x],
        fmt = (i) => ((i + 0.5 - s.n / 2) * s.step).toFixed(2);
      this.sc.probe =
        p == null ? "" : "x " + fmt(x) + " Å · y " + fmt(y) + " Å · " + p.toFixed(1) + "% filled";
    },
    scLevels() {
      const levels = this.scValues()?.field?.levels || [],
        fill = this.scRow()?.populations || [];
      let i = 0;
      return levels
        .map((level) => ({
          ...level,
          mixText: Object.entries(level.mix)
            .filter(([, v]) => v > 0.005)
            .map(([k, v]) => k + " " + Math.round(v * 100) + "%")
            .join(" · "),
          electrons: Array.from({ length: level.count }, () => ["", "↑", "↑↓"][fill[i++]] || ""),
        }))
        .reverse();
    },
    async scApply() {
      const s = this.sc,
        m = this.ms,
        row = this.scRow();
      if (s.busy || !s.accepted || !this.scFresh() || row?.error || !this.scModel()) return;
      const fresh = () =>
        m.rev === s.rev &&
        !m.loading &&
        !m.busy &&
        !m.saving &&
        !this.ct.trial &&
        this.scFresh() &&
        row.id === s.selected &&
        s === this.sc;
      s.error = s.message = "";
      try {
        if (!fresh()) throw Error("The builder changed or has a preview. Reload the source first.");
        const { graph, layout } = clone(this.scModel());
        graph.multiplicity = row.spin;
        s.busy = "Checking the candidate in Catalyst…";
        const v = await this.studioPost("catalyst/preview", { action: "inspect", graph, layout });
        if (!fresh() || this.page !== "screening") return;
        const { analysis, coordination_approval, cautions, layout: frame, ...report } = v;
        if (!coordination_approval || !report.approval)
          throw Error("This candidate needs further review.");
        if (
          cautions.length &&
          !window.confirm(cautions.join("\n") + "\nUse this starting geometry?")
        )
          return;
        m.initial = true;
        await this.showPage("sketch");
        if (!fresh() || this.page !== "sketch") return;
        this.studioCommit(clone(report.graph), {
          report: clone(report),
          name: this.scName(),
          assembly: clone({ analysis, layout: frame, coordination_approval, cautions }),
          topologyReplaced: true,
          fit: true,
          pins: [],
        });
        this.studioTool("catalyst");
        this.ct.tab = "inspect";
        this.ct.notice = "Candidate loaded. Undo restores the previous structure.";
        s.accepted = false;
      } catch (e) {
        s.error = e.message;
      } finally {
        s.busy = "";
      }
    },
    scReport() {
      if (!this.scFresh() || !this.scModel() || this.scRow()?.error) return;
      const p = this.sc.plan,
        v = this.scValues();
      const caption =
        v.steric.percent.toFixed(2) +
        "% buried · " +
        p.radius +
        " Å · RDKit vdW x " +
        p.scale +
        (p.include_h ? " with H" : " without H") +
        " · " +
        (p.mask == null ? "all bound ligands" : "ligand at " + letters[p.mask]) +
        " · +z along " +
        letters[p.axis] +
        " · occupied chord 0% purple to 100% yellow · grid " +
        p.grid +
        "² · geometry only";
      this.pubCanvas(this.$refs.scMap, this.scName(), caption);
      this.sc.message = this.pub?.message || "Added the selected map to the report.";
    },
    async scExport() {
      const s = this.sc;
      if (s.busy || !this.scFresh() || this.scRow()?.error || !this.ms.folder?.trim()) return;
      s.error = s.message = "";
      s.busy = "Saving figures, structures and tables…";
      try {
        const data = await this.studioPost("screening/export", {
          plan: s.plan,
          approval: s.approval,
          selected: s.selected,
          confirm: true,
          folder: this.ms.folder.trim(),
        });
        s.message = "Saved " + data.files.length + " files in " + data.path;
      } catch (e) {
        s.error = e.message;
      } finally {
        s.busy = "";
      }
    },
  };
}
