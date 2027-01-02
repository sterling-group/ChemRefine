// biome-ignore lint/correctness/noUnusedVariables: app.js composes this Alpine mixin.
function bondingStudio() {
  const methods = [
    {
      key: "strain",
      title: "Activation strain",
      description: "Separate deformation from interaction along a two-fragment reaction path.",
      help: "Enter electronic energies in hartree. A and B are isolated fragments frozen at each path geometry. Use fixed relaxed references and a monotone coordinate.",
      sample: `coordinate,ab_ha,a_ha,b_ha,a_ref_ha,b_ref_ha
0,-150.000,-100,-50,-100,-50
1,-149.999,-99.998,-49.998,-100,-50
2,-149.993,-99.991,-49.995,-100,-50
3,-149.982,-99.980,-49.988,-100,-50
4,-149.978,-99.971,-49.981,-100,-50
5,-149.985,-99.965,-49.979,-100,-50
6,-150.001,-99.961,-49.977,-100,-50
7,-150.009,-99.960,-49.976,-100,-50`,
      together: [1, 2, 3],
      unit: "kcal/mol",
    },
    {
      key: "eda",
      title: "Energy decomposition · EDA",
      description: "Compare four signed components against the reported interaction energy.",
      help: "Use kcal/mol throughout. Include dispersion as zero only if absent or already counted in the other terms. Check fragment states and the decomposition scheme before comparing.",
      sample: `state,electrostatic,pauli,orbital,dispersion,interaction
Approach,-8,9,-3,-0.8,-2.8
Contact,-15,22,-12,-1.1,-6.1
Compressed,-24,46,-18,-2,2.01`,
      together: [2, 3, 4, 5],
      unit: "kcal/mol",
    },
    {
      key: "nocv",
      title: "ETS-NOCV channels",
      description: "Compare the eigenvalue magnitudes and orbital energy of deformation pairs.",
      help: "Export one row per complementary pair from a single ETS-NOCV calculation. Keep the reported energy sign. Select 3D fields to inspect a matching deformation density.",
      sample: `channel,nu,orbital_kcal
σ donation,0.47,-15.1
π backdonation 1,0.18,-3.7
π backdonation 2,0.11,-1.8
Polarization,0.05,-0.7`,
    },
    {
      key: "nbo",
      title: "NBO donor–acceptor",
      description:
        "Find the largest reported second-order stabilization and inspect its energy gap.",
      help: "Paste a single NBO second-order block with numbered donor / acceptor rows or use the table below. E(2) is in kcal/mol, the gap and Fock element in hartree. Requires external NBO results.",
      sample: `donor,acceptor,e2_kcal,gap_ha,fock_ha
LP(1) O2,BD*(1) C1-H3,6.42,0.86,0.0663
BD(1) C1-H4,BD*(1) O2-H5,3.21,1.17,0.0547
LP(2) O2,RY*(1) C1,1.16,1.49,0.0371`,
    },
    {
      key: "qtaim",
      title: "QTAIM critical points",
      description:
        "Classify supplied stationary points and calculate Laplacians and bond ellipticities.",
      help: "Enter electron density in e/bohr³ and three ordered Hessian eigenvalues in e/bohr⁵ from a verified topology analysis. The table cannot locate paths or integrate basins.",
      sample: `point,rho,lambda1,lambda2,lambda3
C1-O2,0.32,-0.72,-0.65,0.54
O2···H3,0.018,-0.022,-0.019,0.108
Ring 1,0.014,-0.015,0.011,0.03`,
    },
    {
      key: "fukui",
      title: "Condensed Fukui indices",
      description: "Compare local electron addition, removal and the dual descriptor.",
      help: "Supply net atomic charges for every atom at the same geometry and with the same partition. q_minus is for N−1 electrons, q_n for N and q_plus for N+1. Include hydrogens.",
      sample: `atom,q_minus,q_n,q_plus
C1,0.51,0.27,-0.22
O2,0.15,-0.41,-0.70
H3,0.17,0.07,-0.04
H4,0.17,0.07,-0.04`,
      together: [1, 2, 3],
    },
    {
      key: "occupations",
      title: "Multireference · occupations",
      description:
        "Inspect spin-summed natural occupations and quadratic unpaired-electron contributions.",
      help: "Use correlated spatial natural occupations from a common density, one orbital per line. Retain the same orbital scope in comparisons. Record how the natural orbitals were obtained.",
      sample: `orbital,occupation
1,1.998
2,1.951
3,1.623
4,0.377
5,0.049
6,0.002`,
    },
    {
      key: "cc",
      title: "Multireference · T1 and D1",
      description: "Track reported coupled-cluster singles diagnostics across states.",
      help: "Use T1 and D1 from the original output. Keep the reference type, frozen cores and amplitude normalization consistent. Check natural occupations and state character separately.",
      sample: `state,t1,d1
Reactant,0.012,0.032
Saddle,0.031,0.073
Product,0.015,0.041`,
      together: [1, 2],
    },
  ];
  const volumes = [
    {
      key: "nci",
      title: "NCI · reduced density gradient",
      help: "Use a total electron density in e/bohr³. The gradient and density Hessian are evaluated on the sampled grid. Compare grid resolutions before interpreting small features.",
      source: ["Density"],
    },
    {
      key: "igmh",
      title: "IGMH · interfragment δg",
      help: "Supply δg inter in e/bohr⁴ and signed density in e/bohr³, or derive them from two Hirshfeld fragment density grids of the full system. The partition must already be available.",
      source: ["δg inter", "sign(λ₂)ρ"],
      derive: ["Hirshfeld density A", "Hirshfeld density B"],
    },
    ...["elf", "lol"].map((key) => ({
      key,
      title: key === "elf" ? "ELF · electron localization" : "LOL · localized orbital locator",
      help: "Import a dimensionless field in [0, 1]. To derive it, use real closed-shell densities in atomic units and positive kinetic density τ = ½ Σ nᵢ |∇φᵢ|² on the same grid.",
      source: [key.toUpperCase()],
      derive: ["Total density", "Positive kinetic density"],
    })),
    {
      key: "nocv",
      title: "ETS-NOCV · deformation density",
      help: "Supply a signed pair deformation density in e/bohr³. Check the sign convention with the source. Integrated gain and loss are rectangular grid sums and depend on box size.",
      source: ["Pair Δρ"],
    },
  ];
  const scene = visualStudio("bonding");
  const adapter = (vm) => ({
    ...scene,
    visuals: vm.bonding.field,
    get page() {
      return vm.page;
    },
    desktopMode: vm.desktopMode,
    staticMode: vm.staticMode,
    $refs: {
      get fieldScene() {
        return vm.$refs?.bondScene;
      },
      get fieldSlice() {
        return vm.$refs?.bondSlice;
      },
    },
    $nextTick: () => vm.$nextTick(),
    loadViewerLib: () => vm.loadViewerLib(),
    api: (...args) => vm.api(...args),
  });
  let serial = 0,
    files = [];
  const tab = (method) => ({
    text: method.sample,
    origin: "Synthetic example",
    result: null,
    baseline: null,
    filter: "",
    offset: 0,
    column: method.together ? 0 : 1,
  });
  const tables = () => Object.fromEntries(methods.map((m) => [m.key, tab(m)]));
  const prefs = (p) => ({
    view: p?.view === "field" ? "field" : "table",
    kind: methods.some((m) => m.key === p?.kind) ? p.kind : "strain",
    volume: volumes.some((m) => m.key === p?.volume) ? p.volume : "nci",
  });
  const caption = (result) => `${result.origin} · SHA-256 ${result.digest}`;
  const format = (value) =>
    value == null ? "—" : typeof value === "number" ? String(Number(value.toPrecision(6))) : value;
  const pageSize = 12;
  const palette = ["#087975", "#b04b15", "#315ca6", "#86449e"];
  function shorten(ctx, s, width) {
    let label = String(s);
    if (ctx.measureText(label).width <= width) return label;
    while (label && ctx.measureText(`${label}…`).width > width) label = label.slice(0, -1);
    return `${label}…`;
  }

  // Use the same high-resolution pixels on screen and in a publication panel.
  function plot(canvas, spec) {
    if (!canvas || !spec?.rows.length) return;
    const c = canvas.getContext("2d"),
      width = 800,
      height = 430,
      { rows, series, mode } = spec;
    canvas.width = width * 3;
    canvas.height = height * 3;
    c.scale(3, 3);
    c.fillStyle = "#ffffff";
    c.fillRect(0, 0, width, height);
    c.font = "600 16px sans-serif";
    c.fillStyle = "#15344d";
    c.fillText(shorten(c, spec.title, width - 36), 18, 28);
    let cursor = 18;
    c.font = "13px sans-serif";
    for (const [i, name] of series.entries()) {
      c.fillStyle = mode === "scatter" ? ["#b42f22", "#245baa"][i] : palette[i];
      c.fillRect(cursor, 48, 13, 4);
      c.fillStyle = "#274461";
      const text = shorten(c, name, Math.floor(740 / series.length) - 34);
      c.fillText(text, cursor + 19, 54);
      cursor += c.measureText(text).width + 42;
    }
    const xs = rows.map((r, i) => (mode === "bars" ? i : Number(r[0]))),
      ys = rows.flatMap((r) => r.slice(1)).filter(Number.isFinite),
      minX = Math.min(...xs),
      maxX = Math.max(...xs),
      minY = Math.min(0, ...ys),
      high = Math.max(0, ...ys),
      maxY = high === minY ? 1 : high,
      left = 94,
      right = 775,
      top = 78,
      bottom = mode === "bars" ? 321 : 364,
      group = (right - left) / xs.length,
      x = (n) =>
        mode === "bars"
          ? left + group * (n + 0.5)
          : left + (right - left) * (maxX === minX ? 0.5 : (n - minX) / (maxX - minX)),
      y = (v) => bottom - ((v - minY) / (maxY - minY)) * (bottom - top);
    c.lineWidth = 1;
    c.font = "12px sans-serif";
    c.textAlign = "right";
    for (let i = 0; i <= 5; i++) {
      const value = minY + ((maxY - minY) * i) / 5;
      c.fillStyle = "#3a5168";
      c.fillText(Number(value.toPrecision(4)).toString(), left - 11, y(value) + 4);
      c.fillStyle = "#e0e7ec";
      c.fillRect(left, y(value), right - left, 1);
    }
    c.fillStyle = "#7c93a5";
    c.fillRect(left, y(0), right - left, 1);
    if (mode === "bars") {
      const bar = Math.min(80, (group * 0.77) / series.length);
      for (const [i, row] of rows.entries()) {
        for (const [j, v] of row.slice(1).entries()) {
          if (!Number.isFinite(v)) continue;
          c.fillStyle = palette[j];
          c.fillRect(x(i) + bar * (j - series.length / 2), y(0), bar - 1, y(v) - y(0));
        }
        c.save();
        c.translate(x(i) + 4, bottom + 16);
        c.rotate(-0.61);
        c.fillStyle = "#274461";
        c.fillText(shorten(c, row[0], 124), 0, 0);
        c.restore();
      }
      return;
    }
    c.textAlign = "center";
    c.fillStyle = "#3a5168";
    const steps = minX === maxX ? 0 : 5;
    for (let i = 0; i <= steps; i++) {
      const v = minX + (i * (maxX - minX)) / (steps || 1);
      c.fillText(Number(v.toPrecision(4)).toString(), x(v), bottom + 22);
    }
    c.fillText(spec.axis, (left + right) / 2, bottom + 50);
    if (mode === "scatter") {
      for (const [a, b] of rows) {
        c.fillStyle = a < 0 ? "#b42f22a0" : "#245baa90";
        c.fillRect(x(a) - 1.3, y(b) - 1.3, 2.6, 2.6);
      }
      return;
    }
    for (const [j] of series.entries()) {
      c.lineWidth = 2.4;
      c.strokeStyle = palette[j];
      c.fillStyle = palette[j];
      c.beginPath();
      let connect = false;
      for (const row of rows) {
        const v = row[j + 1];
        if (!Number.isFinite(v)) {
          connect = false;
          continue;
        }
        if (connect) c.lineTo(x(Number(row[0])), y(v));
        else c.moveTo(x(Number(row[0])), y(v));
        connect = true;
      }
      c.stroke();
      if (rows.length < 80)
        for (const row of rows)
          if (Number.isFinite(row[j + 1])) {
            c.beginPath();
            c.arc(x(Number(row[0])), y(row[j + 1]), 3.4, 0, 2 * Math.PI);
            c.fill();
          }
    }
  }

  return {
    bonding: {
      ...prefs(),
      methods,
      volumes,
      tables: tables(),
      field: scene.visuals,
      derive: false,
      files: [],
      plot: null,
      busy: "",
      error: "",
    },
    bondingDraft() {
      return prefs(this.bonding);
    },
    bondingRestore(data) {
      serial++;
      this.bondingClearField();
      Object.assign(this.bonding, prefs(data), {
        tables: tables(),
        busy: "",
        error: "",
        derive: false,
      });
    },
    bondingRecords() {
      const state = this.bonding,
        records = [];
      for (const m of methods) {
        const table = state.tables[m.key];
        for (const [suffix, data] of [
          ["", table.result],
          [" · reference", table.baseline],
        ]) {
          if (data) records.push({ kind: "bonding", label: m.title + suffix, data });
        }
      }
      const f = state.field,
        info = f.info;
      if (info)
        records.unshift({
          kind: "bonding",
          label: this.bondingVolume().title,
          data: {
            kind: info.kind,
            source: info.source,
            digest: info.digest,
            secondDigest: info.second_digest || info.potential_digest || null,
            shape: info.shape,
            spacingAngstrom: info.units,
            method: info.method,
            minimum: info.minimum,
            maximum: info.maximum,
            gain: info.gain ?? null,
            loss: info.loss ?? null,
            negativeExcess: info.negative_excess ?? null,
            view: f.view,
            level: f.level,
            span: f.span,
            plane: f.plane,
          },
        });
      return records.slice(0, 16);
    },
    bondingMethod() {
      return methods.find((m) => this.bonding.kind === m.key);
    },
    bondingVolume() {
      return volumes.find((m) => this.bonding.volume === m.key);
    },
    bondingGridNames() {
      const m = this.bondingVolume();
      return this.bonding.derive && m.derive ? m.derive : m.source;
    },
    bondingTable() {
      return this.bonding.tables[this.bonding.kind];
    },
    bondingValue: format,
    async bondingOpen() {
      if (!this.desktopMode || this.staticMode || this.page !== "bonding") return;
      const b = this.bonding,
        t = this.bondingTable();
      if (b.busy) return;
      if (b.view === "field") {
        if (b.field.info) return this.bondingDraw();
        if (b.volume === "nci" && !b.files.length) return this.bondingField("demo");
      } else if (!t.result && t.origin === "Synthetic example") return this.bondingAnalyze();
      else await this.bondingPaint();
    },
    async bondingSelect(view, key) {
      const b = this.bonding;
      if (b.busy || b.field.saving) return;
      b.error = "";
      b.view = view;
      if (view === "table") b.kind = key;
      else if (key !== b.volume) {
        this.bondingClearField();
        b.volume = key;
        b.derive = false;
      }
      await this.bondingOpen();
    },
    bondingEdit(text, origin = "Edited table") {
      const t = this.bondingTable();
      this.bonding.error = "";
      Object.assign(t, {
        text,
        origin: text === this.bondingMethod().sample ? "Synthetic example" : origin,
        result: null,
        filter: "",
        offset: 0,
      });
    },
    async bondingExample() {
      this.bondingEdit(this.bondingMethod().sample);
      await this.bondingAnalyze();
    },
    async bondingRead(input) {
      const file = input.files?.[0],
        b = this.bonding;
      if (!file || b.busy) return;
      input.value = "";
      const ticket = ++serial;
      b.busy = "Reading table…";
      try {
        if (!file.size || file.size > 512 * 1024) throw new Error("Use a table up to 512 KiB.");
        const text = await file.text();
        if (ticket !== serial) return;
        this.bondingEdit(text, "Imported table");
      } catch (e) {
        if (ticket === serial) b.error = e.message;
        return;
      } finally {
        if (ticket === serial) b.busy = "";
      }
      await this.bondingAnalyze();
    },
    async bondingAnalyze() {
      const b = this.bonding,
        t = this.bondingTable(),
        m = this.bondingMethod();
      if (b.busy || !t.text.trim()) return;
      const ticket = ++serial,
        text = t.text;
      b.error = "";
      b.busy = "Checking table…";
      t.result = null;
      try {
        const data = await this.studioPost("bonding/table", { kind: m.key, text });
        if (ticket !== serial || t.text !== text) return;
        t.result = { ...data, origin: t.origin };
        t.filter = "";
        t.offset = 0;
        t.column = t.baseline
          ? data.numeric.includes(t.column)
            ? t.column
            : 1
          : m.together
            ? 0
            : 1;
        await this.bondingPaint();
      } catch (e) {
        if (ticket === serial) b.error = e.message;
      } finally {
        if (ticket === serial) b.busy = "";
      }
    },
    bondingPin() {
      const t = this.bondingTable();
      t.baseline = t.baseline ? null : t.result;
      if (t.baseline && !t.column) t.column = 1;
      return this.bondingPaint();
    },
    bondingFiltered() {
      const t = this.bondingTable(),
        query = t.filter.trim().toLowerCase();
      return (t.result?.rows || []).filter((row) => String(row[0]).toLowerCase().includes(query));
    },
    bondingRows() {
      const t = this.bondingTable();
      return this.bondingFiltered().slice(t.offset, t.offset + pageSize);
    },
    bondingDisplayRows() {
      const t = this.bondingTable();
      if (!t.baseline || !t.column) return this.bondingRows();
      const compare = this.bondingCompare();
      return this.bondingRows().map((row) => [...row, ...compare[`#${row[0]}`]]);
    },
    bondingHeadings() {
      const t = this.bondingTable(),
        cols = t.result?.columns || [];
      if (t.baseline && t.column) return [...cols, `Ref. ${cols[t.column]}`, "Δ"];
      return cols;
    },
    bondingCompare() {
      const t = this.bondingTable(),
        keyed = new Map(t.baseline?.rows.map((row) => [row[0], row]));
      const values = {};
      for (const row of this.bondingRows()) {
        const ref = keyed.get(row[0])?.[t.column],
          current = row[t.column];
        values[`#${row[0]}`] = [
          ref,
          Number.isFinite(ref) && Number.isFinite(current) ? current - ref : null,
        ];
      }
      return values;
    },
    bondingPage(direction) {
      const t = this.bondingTable();
      t.offset = direction ? Math.max(0, t.offset + pageSize * direction) : 0;
      return this.bondingPaint();
    },
    bondingSpec() {
      const t = this.bondingTable(),
        r = t.result,
        m = this.bondingMethod();
      if (!r) return null;
      const line = m.key === "strain",
        rows = line ? r.rows : this.bondingRows(),
        cols = t.column ? [t.column] : m.together,
        keyed = new Map(t.baseline?.rows.map((row) => [row[0], row])),
        compare = !!t.baseline && !!t.column,
        names = cols.map((i) => r.columns[i]);
      return {
        mode: line ? "lines" : "bars",
        title: [m.title, m.unit, compare ? names[0] : ""].filter(Boolean).join(" · "),
        axis: "Reaction coordinate · supplied units",
        rows: rows.map((row) => [
          row[0],
          ...cols.map((i) => row[i]),
          ...(compare ? [keyed.get(row[0])?.[t.column]] : []),
        ]),
        series: compare ? ["Current", "Reference"] : names,
      };
    },
    async bondingPaint() {
      await this.$nextTick();
      if (this.page !== "bonding" || this.bonding.view !== "table") return;
      plot(this.$refs?.bondPlot, this.bondingSpec());
    },
    bondingReport(note = false) {
      const t = this.bondingTable(),
        r = t.result,
        m = this.bondingMethod();
      if (!r) return;
      const reference = t.baseline && t.column ? ` · reference ${caption(t.baseline)}` : "",
        details = `${caption(r) + reference} · ${r.note}`;
      if (note)
        return this.pubNote(
          m.title,
          Object.entries(r.metrics)
            .map(([k, v]) => `${k} ${format(v)}`)
            .join(" · ") +
            "\n" +
            details,
        );
      const spec = this.bondingSpec();
      if (!spec.rows.length) return;
      plot(this.$refs.bondPlot, spec);
      return this.pubCanvas(
        this.$refs.bondPlot,
        m.title,
        `Showing ${spec.rows.length} of ${r.rows.length} rows · ${details}`,
      );
    },
    bondingClearField() {
      const b = this.bonding;
      files = [];
      adapter(this).visualResetField();
      Object.assign(b, { files: [], plot: null, error: "" });
    },
    bondingFile(input, index) {
      const b = this.bonding,
        file = input.files?.[0];
      if (!file || b.busy || b.field.saving) return;
      input.value = "";
      adapter(this).visualResetField();
      b.plot = null;
      b.error = "";
      files[index] = null;
      b.files[index] = "";
      if (!file.size || file.size > 24 * 1024 * 1024) {
        b.error = "Choose a nonempty text cube up to 24 MiB.";
        return;
      }
      files[index] = file;
      b.files[index] = file.name;
    },
    async bondingField(source) {
      const b = this.bonding,
        ctx = adapter(this);
      if (b.busy || b.field.saving) return;
      const ticket = ++serial;
      b.error = "";
      b.busy = "Evaluating grid…";
      ctx.visualResetField();
      b.plot = null;
      try {
        const body = { kind: b.volume };
        if (source === "demo") body.demo = true;
        else if (source === "lab") body.lab = this.lab.series.token;
        else {
          if (!this.bondingGridNames().every((_, i) => files[i]))
            throw new Error("Select each required cube first.");
          body.cube = await files[0].text();
          if (files[1]) body.partner = await files[1].text();
          if (b.derive && b.volume === "igmh") body.fragments = true;
        }
        if (ticket !== serial) return;
        const data = await this.studioPost("bonding/field", body);
        if (ticket !== serial) return;
        b.plot = data.scatter;
        await ctx.visualMount(data);
        if (ticket === serial) this.bondingScatter();
      } catch (e) {
        if (ticket === serial) b.error = e.message;
      } finally {
        if (ticket === serial) b.busy = "";
      }
    },
    bondingScatter() {
      const b = this.bonding;
      if (!b.plot?.points.length) return;
      const nci = b.volume === "nci";
      plot(this.$refs?.bondScatter, {
        mode: "scatter",
        title: nci ? "NCI · reduced gradient ≤ 2.5" : "IGMH · δg inter > 0 (e/bohr⁴)",
        rows: b.plot.points,
        axis: "sign(λ₂)ρ · e/bohr³",
        series: ["Negative curvature", "Positive or zero curvature"],
      });
    },
    async bondingDraw(reset = false) {
      await this.$nextTick();
      if (this.bonding.view !== "field") return;
      this.bondingScatter();
      return adapter(this).visualDraw(reset);
    },
    bondingSave() {
      return adapter(this).visualSave();
    },
    bondingFieldReport(scatter = false) {
      const b = this.bonding,
        f = b.field,
        info = f.info;
      if (!info) return;
      const title = this.bondingVolume().title,
        input = info.second_digest || info.potential_digest,
        map = b.plot ? " · red negative, blue positive sign(λ₂)ρ" : "",
        view = scatter
          ? `${b.plot.points.length} sampled grid points`
          : f.view === "slice"
            ? `XY plane ${f.plane + 1}`
            : `Isovalue ${format(f.level)}`;
      const canvas = scatter ? this.$refs.bondScatter : adapter(this).visualCanvas();
      if (!canvas) {
        b.error = "Wait for the updated view before publishing.";
        return;
      }
      return this.pubCanvas(
        canvas,
        title,
        [info.source, view + map, info.method, info.digest, input].filter(Boolean).join(" · "),
      );
    },
  };
}
