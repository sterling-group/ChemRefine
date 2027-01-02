// biome-ignore lint/correctness/noUnusedVariables: the desktop composes this Alpine mixin.
function orbitalLab() {
  const scene = visualStudio("orbital-lab");
  const labels = {
    density: "Electron density",
    spin: "Spin density",
    esp: "Electrostatic potential",
  };
  const adapter = (vm) => ({
    ...scene,
    visuals: vm.lab.field,
    get page() {
      return vm.page;
    },
    desktopMode: vm.desktopMode,
    staticMode: vm.staticMode,
    $refs: {
      get fieldScene() {
        return vm.$refs?.labScene;
      },
      get fieldSlice() {
        return vm.$refs?.labSlice;
      },
    },
    $nextTick: () => vm.$nextTick(),
    loadViewerLib: () => vm.loadViewerLib(),
    api: (...args) => vm.api(...args),
  });
  // Never put approvals, field grids or external matrix contents in project drafts.
  const prefs = (p = {}) => {
    const pick = (v, values) => (values.includes(v) ? v : values[0]);
    return {
      grid: pick(p.grid, [48, 32, 64]),
      depth: pick(p.depth, [3, 1, 2, 4, 5, 6]),
      method: pick(p.method, ["HF", "PBE"]),
      basis: pick(p.basis, ["STO-3G", "def2-SVP"]),
      potential: p.potential !== false,
      unit: pick(p.unit, ["eV", "Ha"]),
      root: pick(p.root, [0, 1, 2, 3, 4, 5]),
      multiplicity: pick(p.multiplicity, [1, 2, 3, 4, 5, 6, 7]),
      windowSize: pick(p.windowSize, [5, 7, 10, 14]),
    };
  };
  let origin = "",
    serial = 0,
    review = null,
    linked = null;
  const clear = (vm) => {
    serial++;
    origin = "";
    linked = null;
    adapter(vm).visualResetField();
    Object.assign(vm.lab, {
      source: "",
      mode: "levels",
      title: "",
      levels: null,
      spin: 0,
      index: null,
      series: null,
      transition: null,
      pair: 0,
      fieldKey: "",
      caption: "",
      message: "",
      error: "",
    });
  };
  const mount = async (vm, result) => {
    clear(vm);
    const l = vm.lab;
    Object.assign(l, {
      source: result.source,
      title: result.levels.title,
      levels: result.levels,
      series: result,
      transition: result.transition,
    });
    await vm.labChannel(0, true);
  };
  return {
    lab: {
      ...prefs(),
      source: "",
      busy: "",
      field: scene.visuals,
      levels: null,
      spin: 0,
      index: null,
      series: null,
      transition: null,
      pair: 0,
      mode: "levels",
      title: "",
      caption: "",
      fieldKey: "",
      message: "",
      error: "",
      matrix: "0.60, 0\n0, 0.80",
      review: null,
      matrixOpen: false,
    },
    orbitalLabDraft() {
      return prefs(this.lab);
    },
    orbitalLabRestore(data) {
      if (!data || typeof data !== "object") return;
      Object.assign(this.lab, prefs(data), { review: null });
      review = null;
    },
    orbitalLabOpen() {
      if (!this.desktopMode || this.staticMode || this.page !== "orbital-lab") return;
      const l = this.lab;
      if (!l.source && !l.busy) return this.labExample("water");
      if (l.field.info) this.$nextTick(() => this.labDraw());
    },
    async labExample(example) {
      const l = this.lab;
      if (l.busy || l.field.saving) return;
      l.busy = "Opening offline example…";
      l.error = "";
      try {
        await mount(this, await this.studioPost("orbital-lab/example", { example }));
      } catch (e) {
        l.error = e.message;
      } finally {
        l.busy = "";
      }
    },
    async labFromOrbitals() {
      const f = this.fo,
        l = this.lab;
      if (f.busy || l.busy || l.field.saving) return;
      if (!f.result) return this.showPage("orbital-lab");
      const spin = f.spin,
        index = f.index;
      clear(this);
      origin = f.approval;
      Object.assign(l, { source: "frontier", title: f.result.title, levels: f.result });
      await this.showPage("orbital-lab");
      return this.labChannel(spin, true, index);
    },
    async labFromVisuals() {
      const l = this.lab;
      if (this.visuals.busy || l.busy || l.field.saving) return;
      const data = this.visualSnapshot();
      if (!data) return this.showPage("orbital-lab");
      clear(this);
      l.source = "visuals";
      l.title = this.visuals.cubeName || "Imported cube";
      linked = data;
      await this.showPage("orbital-lab");
      return this.labField("linked", this.visualName(), true);
    },
    labSpec() {
      const l = this.lab;
      return {
        ...this.frontierSpec(),
        method: l.method,
        basis: l.basis,
        multiplicity: l.multiplicity,
        lab: { grid: l.grid, depth: l.depth, root: l.root, potential: l.potential },
      };
    },
    labReviewed() {
      return (
        !!this.lab.review && this.frontierCanRun() && review?.key === JSON.stringify(this.labSpec())
      );
    },
    async labCalculate(run) {
      const l = this.lab;
      if (l.busy || l.field.saving || !this.frontierCanRun() || (run && !this.labReviewed()))
        return;
      const spec = this.labSpec(),
        key = JSON.stringify(spec);
      if (
        run &&
        !window.confirm(
          "Calculate molecular fields on this computer using the reviewed geometry and settings?",
        )
      )
        return;
      const approval = review?.approval;
      l.busy = run ? "Calculating the reviewed state…" : "Checking the basis and local engine…";
      l.review = null;
      review = null;
      l.error = "";
      try {
        if (run) {
          const result = await this.studioPost("orbital-lab/run", {
            ...spec,
            confirm: true,
            approval,
          });
          await mount(this, result);
          if (key !== JSON.stringify(this.labSpec()))
            l.message = "Showing the reviewed geometry. Builder settings have changed.";
        } else {
          const data = await this.studioPost("orbital-lab/review", spec);
          if (key !== JSON.stringify(this.labSpec()))
            throw new Error("Builder changed. Review again.");
          review = { key, approval: data.approval };
          l.review = [
            data.engine + " " + data.engine_version,
            data.method + " / " + data.basis,
            data.atoms + " atoms",
            data.electrons + " electrons",
            data.ao_count + " basis functions",
            data.grid + "³ grid",
            data.cores + " cores",
            data.timeout_s + " s limit",
          ].join(" · ");
        }
      } catch (e) {
        l.error = e.message;
      } finally {
        l.busy = "";
      }
    },
    labCurrent() {
      return this.lab.levels?.channels[this.lab.spin];
    },
    labChannel(spin, reset = false, index = null) {
      const l = this.lab;
      l.spin = spin;
      const c = this.labCurrent();
      if (!c) return;
      return this.labPick(c.levels.find((v) => v.index === index) || c.homo || c.levels[0], reset);
    },
    labJump(step) {
      const levels = this.labCurrent()?.levels || [],
        i = levels.findIndex((v) => v.index === this.lab.index);
      if (levels[i + step]) return this.labPick(levels[i + step]);
    },
    labEnergy(value) {
      return Number.isFinite(value) ? value.toFixed(this.lab.unit === "eV" ? 3 : 5) : "—";
    },
    labGap() {
      const c = this.labCurrent(),
        unit = this.lab.unit;
      const value = unit === "eV" ? c?.gap_ev : c?.gap_ha;
      return Number.isFinite(value) ? this.labEnergy(value) + " " + unit : "Undetermined";
    },
    labRows() {
      const c = this.labCurrent(),
        l = this.lab;
      if (!c) return [];
      const n = l.windowSize,
        pos = c.levels.findIndex((v) => v.index === l.index);
      const start = Math.max(0, Math.min(pos - Math.floor(n / 2), c.levels.length - n));
      const rows = c.levels.slice(start, start + n).reverse();
      const high = rows[0].energy_ev,
        low = rows[rows.length - 1].energy_ev;
      return rows.map((v, i) => ({
        ...v,
        y: high === low ? 50 : 6 + (88 * (high - v.energy_ev)) / (high - low),
        target: ((i + 0.5) * 100) / rows.length,
        arrow:
          v.occupation === 2
            ? "↑↓"
            : v.occupation === 1
              ? c.spin === "beta"
                ? "↓"
                : "↑"
              : v.occupation === 0
                ? "—"
                : "≈",
        label: v.role === "homo" || v.role === "lumo" ? v.role.toUpperCase() : v.role,
        display: this.labEnergy(l.unit === "eV" ? v.energy_ev : v.energy_ha),
      }));
    },
    labPick(row, reset = false) {
      if (!row) return;
      const l = this.lab,
        c = this.labCurrent();
      l.index = row.index;
      const name = [
        c.spin === "restricted" ? "" : c.spin,
        "MO " + row.index,
        row.role === "lumo" || row.role === "homo" ? row.role.toUpperCase() : "",
        row.energy_ev.toFixed(3) + " eV",
      ]
        .filter(Boolean)
        .join(" · ");
      // A degenerate partner takes the same role but has its own coefficients.
      const role = ["homo", "lumo"].find((r) => row.index === c[r]?.index);
      return this.labField(
        l.source === "frontier" ? role || "" : c.spin + "-" + row.index,
        name,
        reset,
      );
    },
    labFields() {
      return Object.keys(labels)
        .filter((k) => this.lab.series?.available.includes(k))
        .map((key) => ({ key, label: labels[key] }));
    },
    labPair(i, side = "hole") {
      this.lab.pair = i;
      if (this.lab.source === "matrix") return;
      return this.labField(side + "-" + i, "NTO " + (i + 1) + " · " + side);
    },
    labVector(side) {
      const l = this.lab,
        pair = l.transition?.pairs[l.pair];
      if (!pair) return [];
      const virtual = side === "particle";
      const offset = l.source === "matrix" ? 1 : virtual ? l.transition.matrix.length : 0;
      return pair[side]
        .map((value, i) => ({
          mo: (l.source === "matrix" ? (virtual ? "V" : "O") : "MO ") + (i + offset),
          value,
          weight: value * value,
        }))
        .sort((a, b) => b.weight - a.weight)
        .filter((v) => v.weight > 1e-8);
    },
    async labMatrix() {
      const l = this.lab;
      if (l.busy || l.field.saving) return;
      l.busy = "Decomposing transition…";
      l.error = "";
      try {
        const text = l.matrix;
        const result = await this.studioPost("orbital-lab/matrix", { matrix: text });
        if (l.matrix !== text)
          throw new Error("Matrix changed. Decompose the current matrix again.");
        clear(this);
        l.mode = "pairs";
        l.source = "matrix";
        l.title = "Imported transition matrix";
        l.transition = result;
        l.matrixOpen = false;
      } catch (e) {
        l.error = e.message;
      } finally {
        l.busy = "";
      }
    },
    async labField(key, caption, reset = false) {
      const l = this.lab,
        ctx = adapter(this),
        ticket = ++serial;
      ctx.visualResetField();
      l.error = l.message = "";
      l.caption = caption;
      l.fieldKey = key;
      l.field.busy = true;
      try {
        let data;
        if (l.source === "visuals") data = linked;
        else if (l.source === "frontier") {
          if (!key || !origin || origin !== this.fo.approval)
            throw new Error("Reopen a calculated HOMO or LUMO from Orbitals to link its grid.");
          const cube = await this.frontierLabCube(this.labCurrent().spin, key);
          if (!cube || origin !== this.fo.approval)
            throw new Error("No linked grid for this table. Use a calculated HOMO or LUMO.");
          if (ticket !== serial) return;
          data = await this.studioPost("visuals/field", { kind: key, cube });
        } else {
          if (!l.series?.available.includes(key))
            throw new Error(
              "No grid for this selection. The level table is complete. Increase the sampled depth for more orbitals.",
            );
          data = await this.studioPost("orbital-lab/field", { key, token: l.series.token });
        }
        if (ticket !== serial) return;
        await ctx.visualMount(data, reset);
      } catch (e) {
        if (ticket === serial) l.field.error = e.message;
      } finally {
        if (ticket === serial) l.field.busy = false;
      }
    },
    async labDraw(reset = false) {
      await this.$nextTick();
      return adapter(this).visualDraw(reset);
    },
    labSaveView() {
      return adapter(this).visualSave();
    },
    async labSaveSeries() {
      const l = this.lab,
        folder = l.field.folder.trim() || "~";
      if (!l.field.info || l.field.busy || l.busy || !l.series || l.field.saving) return;
      if (
        !window.confirm(
          "Save the selected cube, orbital table and calculation record in a new folder inside " +
            folder +
            "?",
        )
      )
        return;
      l.busy = "Saving fields…";
      l.message = l.error = "";
      try {
        const r = await this.studioPost("orbital-lab/export", {
          token: l.series.token,
          key: l.fieldKey,
          folder,
          confirm: true,
        });
        l.message = "Saved " + r.files.length + " files in " + r.path;
      } catch (e) {
        l.error = e.message;
      } finally {
        l.busy = "";
      }
    },
    labSummary() {
      const l = this.lab,
        s = l.series?.settings;
      if (!s)
        return l.source === "matrix"
          ? "Real coefficients in an orthonormal MO basis"
          : l.source === "visuals"
            ? "Imported field · supplied units"
            : l.source === "frontier"
              ? "Snapshot from Orbitals"
              : "";
      return [
        (l.source === "example" ? "Reference" : "Local") +
          " · " +
          s.engine +
          " " +
          s.engine_version,
        s.method + " / " + s.basis,
        s.electrons + " e⁻",
        "charge " + s.charge,
        "multiplicity " + s.multiplicity,
        "⟨S²⟩ " + s.s2.toFixed(4),
        s.energy_hartree.toFixed(8) + " Ha",
      ].join(" · ");
    },
    labReport() {
      const l = this.lab,
        v = l.field;
      l.error = "";
      let canvas;
      try {
        canvas = adapter(this).visualCanvas();
      } catch {
        l.error = "Could not capture this view. Check the graphics context or try a slice.";
        return;
      }
      if (!canvas) {
        l.error = "Refresh the selected field before using the image.";
        return;
      }
      const unit =
        l.source === "visuals"
          ? ""
          : /^(esp|density|spin)$/.test(v.kind)
            ? " e/bohr³"
            : " bohr⁻³ᐟ²";
      const caption = [
        this.labSummary(),
        v.info.shape.join(" × "),
        "Field " + v.info.digest?.slice(0, 12),
        v.view === "surface" ? "Contour " + v.level + unit : "Z plane " + (v.plane + 1),
        v.kind === "esp" || v.view === "slice"
          ? "Color ±" + v.span + (v.kind === "esp" && l.source !== "visuals" ? " Ha/e" : unit)
          : "",
        /^(particle|hole)-/.test(l.fieldKey)
          ? "S" +
            l.transition.root +
            " · " +
            l.transition.energy_ev.toFixed(4) +
            " eV · pair weight " +
            (100 * l.transition.pairs[l.pair].weight).toFixed(2) +
            "%"
          : "",
      ]
        .filter(Boolean)
        .join(" · ");
      this.pubCanvas(canvas, l.title + " · " + l.caption, caption);
    },
    labReportTransition() {
      const l = this.lab,
        t = l.transition,
        p = t?.pairs[l.pair];
      if (!p) return;
      const text = [
        this.labSummary(),
        t.root ? "S" + t.root + " · " + t.energy_ev.toFixed(4) + " eV" : t.digest,
        "Normalized weight " + (p.weight * 100).toFixed(4) + "%",
        p.degenerate ? "Degenerate pair. Interpret the shared subspace." : "",
        ...["hole", "particle"].map(
          (side) =>
            side +
            " · " +
            this.labVector(side)
              .slice(0, 5)
              .map((r) => r.mo + " " + r.value.toFixed(4))
              .join(", "),
        ),
      ]
        .filter(Boolean)
        .join("\n");
      this.pubNote(l.title + " · NTO " + (l.pair + 1), text);
    },
  };
}
