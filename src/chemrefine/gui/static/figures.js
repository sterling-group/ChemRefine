// Figure drafts contain archive references, never user-supplied energies or active job handles.
// biome-ignore lint/correctness/noUnusedVariables: app.js calls this classic script
function figureStudio() {
  let timer;
  let sequence = 0;
  let moving = null;
  function numbers(text) {
    if (!text.trim()) return null;
    const values = text.trim().split(/[\s,]+/);
    if (!values.every((v) => /^[1-9]\d{0,3}$/.test(v)))
      throw new Error("Use atom row numbers starting at 1, separated by spaces or commas.");
    return values.map(Number);
  }
  const pathName = (i) => `Path ${String.fromCharCode(65 + i)}`;
  function ref(s) {
    return { revision: s.revision, step: s.step, index: s.index };
  }
  function copy(value) {
    return JSON.parse(JSON.stringify(value));
  }
  function source(summary, stage, row, index) {
    return {
      revision: summary.revision,
      step: stage.number,
      index,
      name: summary.label,
      id: row.structure_id,
      method: [stage.engine, stage.algorithm, stage.xc, stage.basis].filter(Boolean).join(" · "),
      fingerprint: stage.fingerprint,
      symbols: row.symbols,
      atoms: row.atom_ids,
      geometry:
        row.symbols.length <= 1500
          ? { symbols: row.symbols, positions_angstrom: row.positions_angstrom }
          : null,
    };
  }
  const emptyFit = () => ({
    fixed: null,
    mobile: null,
    mode: "auto",
    mapping: "",
    confirmed: false,
    subset: "",
    pair: "",
    yaw: 0,
    pitch: 0,
    labels: false,
    arrows: true,
  });
  return {
    figure: {
      mode: "",
      busy: false,
      saving: false,
      preview: null,
      message: "",
      error: "",
      titles: { reaction: "Reaction energy profile", overlay: "Structure overlay" },
      field: "energy_hartree",
      unit: "kcal",
      reference: "first",
      reviewed: false,
      paths: [{ name: "Path A", points: [] }],
      path: 0,
      index: 0,
      drag: null,
      fit: emptyFit(),
      format: "all",
      folder: "~",
    },
    figureRoles: [
      { value: "reactant", title: "Reactant" },
      { value: "intermediate", title: "Intermediate" },
      { value: "ts", title: "Transition state" },
      { value: "product", title: "Product" },
    ],
    figureColors: ["#087f83", "#c45426", "#644cad"],
    figureOpen(mode) {
      if (!this.desktopMode || this.staticMode || this.figure.saving) return;
      this.stopSeries();
      moving = null;
      const d = this.figure;
      d.mode = mode;
      d.preview = null;
      d.drag = null;
      d.message = "";
      if (
        mode === "overlay" &&
        !d.fit.fixed &&
        !d.fit.mobile &&
        this.analysis.baseline &&
        this.resultRow()
      ) {
        this.figureUsePin();
      } else this.figureRefresh();
      if (mode) this.$nextTick?.(() => this.$refs?.figureBox?.scrollIntoView({ block: "nearest" }));
    },
    figureSource() {
      const s = this.resultStep(),
        r = this.resultRow();
      if (!s || !r || this.catalog.loading) return null;
      return source(this.catalog.detail.summary, s, r, this.catalog.rowIndex);
    },
    figureState() {
      const d = this.figure;
      return d.paths[d.path]?.points[d.index];
    },
    figurePath() {
      const d = this.figure;
      return d.paths[d.path];
    },
    figurePoint() {
      const d = this.figure;
      return d.preview?.result?.paths?.[d.path]?.points?.[d.index];
    },
    figureFocus(path, index) {
      const d = this.figure;
      if (!d.paths[path]) return;
      d.path = path;
      d.index = Math.min(Math.max(0, index), Math.max(0, d.paths[path].points.length - 1));
      this.$nextTick?.(() => {
        const g = this.figureState()?.source.geometry;
        if (g) this.plotGeometry("figureImage", g, true);
      });
    },
    figureEditPath(action) {
      const d = this.figure;
      if (action === "remove") {
        if (d.paths.length === 1) return;
        d.paths.splice(d.path, 1);
        this.figureFocus(Math.min(d.paths.length - 1, d.path), 0);
      } else {
        if (d.paths.length >= 3) return;
        const choices = [0, 1, 2].map(pathName);
        const name = choices.find((v) => !d.paths.some((p) => p.name === v));
        d.paths.push({ name, points: action === "copy" ? copy(this.figurePath().points) : [] });
        this.figureFocus(d.paths.length - 1, 0);
      }
      this.figureRefresh(true);
    },
    figureAdd(replace = false) {
      const s = this.figureSource();
      if (!s) return;
      const d = this.figure,
        list = this.figurePath().points;
      if (replace && list[d.index]) {
        list[d.index].source = s;
      } else {
        if (list.length >= 12) return;
        const role = !list.length
          ? "reactant"
          : this.resultRow().imaginary_freqs?.length === 1
            ? "ts"
            : "product";
        const prev = list.at(-1);
        if (prev?.role === "product" && prev.label === "P") {
          prev.role = "intermediate";
          prev.label = `Int ${list.filter((p) => p.role === "intermediate").length}`;
        }
        const label =
          role === "ts"
            ? `TS ${list.filter((p) => p.role === "ts").length + 1}`
            : role === "reactant"
              ? "R"
              : "P";
        list.push({ source: s, label, role });
        d.index = list.length - 1;
      }
      this.figureFocus(d.path, d.index);
      this.figureRefresh(true);
    },
    figureMove(from, to) {
      const d = this.figure,
        list = this.figurePath().points;
      if (
        !Number.isInteger(from) ||
        !list[from] ||
        !Number.isInteger(to) ||
        to < 0 ||
        to >= list.length
      )
        return;
      list.splice(to, 0, list.splice(from, 1)[0]);
      this.figureFocus(d.path, to);
      this.figureRefresh(true);
    },
    figureDrop(index) {
      this.figureMove(this.figure.drag, index);
      this.figure.drag = null;
    },
    figureRemove(i) {
      const d = this.figure;
      this.figurePath().points.splice(i, 1);
      this.figureFocus(d.path, i);
      this.figureRefresh(true);
    },
    figureUsePin() {
      const pin = this.analysis.baseline,
        current = this.figureSource();
      if (!pin || !current || !Number.isInteger(pin.index)) return;
      this.figure.fit = {
        ...emptyFit(),
        fixed: source(pin.summary, pin.step, pin.row, pin.index),
        mobile: current,
      };
      this.figureMapping();
    },
    figureCompareFirst() {
      const d = this.figure;
      if (d.saving || !d.index || !this.figureState()) return;
      d.fit = {
        ...emptyFit(),
        fixed: this.figurePath().points[0].source,
        mobile: this.figureState().source,
      };
      this.figureMapping(false);
      this.figureOpen("overlay");
    },
    figureSetFit(key) {
      const s = this.figureSource();
      if (!s) return;
      this.figure.fit[key] = s;
      this.figureMapping();
    },
    figureMapping(refresh = true) {
      const f = this.figure.fit;
      f.mode = f.mobile?.atoms && f.fixed?.atoms ? "auto" : "manual";
      f.confirmed = false;
      f.pair = "";
      f.subset = "";
      f.mapping =
        f.fixed && f.fixed.symbols.length <= 1500
          ? f.fixed.symbols.map((_, i) => i + 1).join(", ")
          : "";
      if (refresh) this.figureRefresh();
    },
    figureFitRows() {
      const f = this.figure.fit;
      if (!f.fixed || !f.mobile) return [];
      let map;
      try {
        map = numbers(f.mapping);
      } catch {
        return [];
      }
      return f.fixed.symbols.slice(0, 1500).map((s, i) => {
        const j = map?.[i];
        return `${i + 1} ${s} → ${j || "?"} ${f.mobile.symbols[j - 1] || "?"}`;
      });
    },
    figureSpinStart(e) {
      if (this.figure.mode !== "overlay" || !this.figure.preview || this.figure.saving) return;
      const f = this.figure.fit;
      moving = { x: e.clientX, y: e.clientY, yaw: f.yaw, pitch: f.pitch };
      e.currentTarget.setPointerCapture?.(e.pointerId);
    },
    figureSpin(e) {
      if (!moving) return;
      const f = this.figure.fit;
      f.yaw = Math.round(((((moving.yaw + e.clientX - moving.x) % 360) + 540) % 360) - 180);
      f.pitch = Math.max(-90, Math.min(90, Math.round(moving.pitch - e.clientY + moving.y)));
      this.figureRefresh(false, 150);
    },
    figureSpinEnd() {
      if (!moving) return;
      moving = null;
      this.figureRefresh();
    },
    figureResetView() {
      this.figure.fit.yaw = 0;
      this.figure.fit.pitch = 0;
      this.figureRefresh();
    },
    figureSpec() {
      const d = this.figure,
        kind = d.mode,
        title = d.titles[kind]?.trim();
      if (kind === "reaction") {
        if (!d.paths.some((p) => p.points.length)) return null;
        if (d.paths.some((p) => !p.points.length))
          throw new Error("Add a state to each path or remove the empty path.");
        return {
          kind,
          title,
          field: d.field,
          unit: d.unit,
          reference: d.reference,
          reviewed_steps: d.reviewed,
          paths: d.paths.map((p) => ({
            name: p.name.trim(),
            points: p.points.map((x) => ({
              ...ref(x.source),
              label: x.label.trim(),
              role: x.role,
            })),
          })),
        };
      }
      if (kind !== "overlay") return null;
      const f = d.fit;
      if (!f.fixed || !f.mobile) return null;
      const mapping = f.mode === "manual" ? numbers(f.mapping) : null;
      if (f.mode === "manual" && (!f.confirmed || !mapping))
        throw new Error("Check the paired atom rows, then confirm the correspondence.");
      return {
        kind,
        title,
        fixed: ref(f.fixed),
        mobile: ref(f.mobile),
        mapping,
        confirm_mapping: f.mode === "manual" && f.confirmed,
        subset: numbers(f.subset),
        pair: numbers(f.pair),
        arrows: f.arrows,
        labels: f.labels,
        yaw: Number(f.yaw),
        pitch: Number(f.pitch),
      };
    },
    figureRefresh(reset = false, delay = 0) {
      const d = this.figure;
      const seq = ++sequence;
      clearTimeout(timer);
      d.message = "";
      d.error = "";
      d.busy = false;
      if (reset) d.reviewed = false;
      if (d.mode !== "overlay" || !delay) d.preview = null;
      if (!this.desktopMode || this.staticMode || !d.mode) return;
      let spec;
      try {
        spec = this.figureSpec();
      } catch (e) {
        d.error = e.message;
        d.preview = null;
        return;
      }
      if (!spec) {
        d.preview = null;
        return;
      }
      d.busy = true;
      const send = async () => {
        const { data, error } = await this.catalogPost("figure", { spec });
        if (seq !== sequence) return;
        d.busy = false;
        d.preview = null;
        if (!data?.image || !data.approval) {
          d.error = error;
          return;
        }
        d.preview = { ...data, spec };
        if (d.mode === "reaction") this.figureFocus(d.path, d.index);
      };
      if (delay) timer = setTimeout(send, delay);
      else return send();
    },
    figureChange() {
      this.$nextTick(() => this.figureRefresh(false, 280));
    },
    figureWidth() {
      const paths = this.figure.paths;
      const steps = Math.max(...paths.map((p) => p.points.length));
      return `${Math.max(490, steps * paths.length * 65)}px`;
    },
    figureEnergy(v) {
      if (!Number.isFinite(v)) return "—";
      return (v > 0 ? "+" : "") + v.toFixed(this.figure.unit === "ha" ? 6 : 2);
    },
    figureDescription(source) {
      return source
        ? `${source.name} · step ${source.step} · ${source.id}`
        : "Choose an archived structure";
    },
    figureSpot(spot) {
      const p = this.figure.preview?.result?.paths?.[spot.path],
        point = p?.points[spot.index];
      return p && point
        ? p.name +
            " · " +
            point.label +
            " · " +
            this.figureEnergy(point.value) +
            " " +
            this.figure.preview.result.unit
        : "";
    },
    figureShifts() {
      const r = this.figure.preview?.result;
      return (r?.displacements || [])
        .map((distance, i) => ({
          index: i + 1,
          current: r.mapping[i],
          symbol: r.symbols[i],
          distance,
        }))
        .sort((a, b) => b.distance - a.distance)
        .slice(0, 6);
    },
    async figureExport() {
      const d = this.figure,
        preview = d.preview;
      if (d.saving || d.busy || !preview || !this.desktopMode || this.staticMode) return;
      let same = false;
      try {
        same = JSON.stringify(preview.spec) === JSON.stringify(this.figureSpec());
      } catch {
        same = false;
      }
      if (!same) {
        this.figureRefresh();
        return;
      }
      const folder = d.folder.trim() || "~";
      if (
        !window.confirm(
          "Save " +
            (d.format === "all" ? "SVG, PDF and PNG" : d.format.toUpperCase()) +
            " plus CSV and JSON in a new folder inside " +
            folder +
            "? The files include archived source IDs and scientific data.",
        )
      )
        return;
      d.saving = true;
      d.message = "";
      d.error = "";
      try {
        const { data, error } = await this.catalogPost("figure/export", {
          spec: preview.spec,
          approval: preview.approval,
          format: d.format,
          folder,
          confirm: true,
        });
        if (data?.path) d.message = `Saved ${data.files.length} files in ${data.path}`;
        else d.error = error;
      } finally {
        d.saving = false;
      }
    },
  };
}
