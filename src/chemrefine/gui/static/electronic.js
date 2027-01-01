"use strict";

// A review belongs to one exact input. A completed job belongs to its snapshot,
// even if the user has been editing another structure while the solver ran.
// biome-ignore lint/correctness/noUnusedVariables: included by moleculeStudio
function electronicStudio() {
  const copy = (x) => JSON.parse(JSON.stringify(x));
  const frame = (f) => (f ? [f.geometry, f.vectors, f.occupied, f.labels] : null);
  const inputKey = (graph, layout) =>
    JSON.stringify([
      graph.symbols,
      graph.positions,
      graph.bonds,
      graph.charges,
      graph.isotopes,
      graph.dative,
      graph.haptic?.map((h) => [h.metal, h.atoms]),
      graph.multiplicity,
      graph.connectivity,
      frame(layout),
      layout?.focus,
      layout?.peers?.map(frame),
    ]);
  const title = { optimize: "Optimize", search: "Spin search", exchange: "Coupling" };
  let generation = 0,
    tracking = 0,
    timer,
    animation,
    reviewed = null,
    sourceKey = "",
    historyRequest = 0;
  const reset = () => ({
    review: null,
    error: "",
    message: "",
    picking: false,
    applied: "",
    view: false,
  });
  return {
    es: {
      ...reset(),
      modes: title,
      mode: "optimize",
      version: -1,
      method: "PBE",
      basis: "def2-SVP",
      stability: true,
      relax: false,
      limit: 40,
      mult: 1,
      candidates: [],
      centers: [],
      frozen: [],
      atom: "",
      progress: null,
      job: null,
      history: [],
      result: null,
      working: "",
      offline: false,
      selected: 0,
      step: 0,
      color: true,
      playing: false,
      comparing: "",
      comparison: null,
      pair: null,
      showResults: false,
    },
    elFormat(x, n = 3) {
      return Number.isFinite(x) ? x.toFixed(n) : "—";
    },
    elAtom(i, graph = this.ms.g) {
      return (graph.symbols[i] || "") + (i + 1);
    },
    elElectronCount() {
      const g = this.ms.g;
      return (
        g.symbols.reduce((v, s) => v + (this.chemistry.elements[s]?.[0] || 0), 0) -
        g.charges.reduce((a, b) => a + b, 0)
      );
    },
    elChoices() {
      const e = this.elElectronCount();
      return Array.from({ length: 21 }, (_, i) => i + 1).filter(
        (m) => m - 1 <= e && (e - m + 1) % 2 === 0,
      );
    },
    elDefaults() {
      const e = this.es;
      const options = this.elChoices();
      const metals = this.ms.g.symbols.flatMap((s, i) =>
        this.complexMetal({ symbols: [s] }) ? [{ atom: i, twice: "" }] : [],
      );
      const mult = this.ms.g.multiplicity;
      const candidates = options.slice(0, 3);
      if (mult && !candidates.includes(mult)) candidates.push(mult);
      Object.assign(e, {
        version: this.ms.rev,
        mult: mult ?? (metals.length ? "" : options[0]),
        candidates,
        centers: metals.length <= 4 ? metals : [],
        frozen: [],
        atom: "",
        pair: null,
      });
    },
    elReset() {
      const e = this.es;
      this.elHalt();
      generation++;
      reviewed = null;
      Object.assign(e, reset(), {
        version: -1,
        comparison: null,
        comparing: "",
        showResults: false,
      });
    },
    elEnter(mode) {
      const e = this.es;
      if (e.version !== this.ms.rev) this.elDefaults();
      if (mode && mode !== e.mode) this.elMode(mode);
      this.elHistory();
    },
    elOpen(mode) {
      if (this.designPreview() || this.ms.loading || this.ms.busy || this.ct.busy) return;
      if (this.page !== "sketch") this.showPage("sketch");
      if (this.ms.tool !== "electronic") this.studioTool("electronic");
      if (mode && this.es.mode !== mode) this.elMode(mode);
    },
    elChange() {
      this.es.review = null;
      reviewed = null;
      generation++;
      this.es.error = this.es.message = "";
    },
    elMode(mode) {
      this.elChange();
      this.elHalt();
      Object.assign(this.es, {
        mode,
        showResults: false,
        view: false,
        picking: false,
        atom: "",
        pair: null,
      });
      this.studioPaint();
    },
    elRunning() {
      return this.es.job?.phase === "running";
    },
    elReady() {
      const m = this.ms,
        e = this.es;
      if (
        !m.report?.approval ||
        m.report.implicit_h ||
        m.loading ||
        m.busy ||
        !m.g.symbols.length ||
        m.g.symbols.length > 120
      )
        return false;
      if (e.mode === "exchange")
        return e.centers.length >= 2 && e.centers.every((row) => row.twice > 0);
      const relax = e.mode === "optimize" || e.relax;
      if (
        relax &&
        (e.frozen.length >= m.g.symbols.length ||
          !Number.isInteger(e.limit) ||
          e.limit < 1 ||
          e.limit > 100)
      )
        return false;
      return e.mode === "search" ? e.candidates.length >= 2 : this.elChoices().includes(e.mult);
    },
    elToggle(m) {
      const e = this.es;
      this.elChange();
      if (e.candidates.includes(m)) e.candidates = e.candidates.filter((n) => n !== m);
      else if (e.candidates.length < 8) e.candidates = [...e.candidates, m].sort((a, b) => a - b);
      else e.error = "Choose at most eight multiplicities.";
    },
    elPick(i) {
      const e = this.es;
      if (
        i == null ||
        i === "" ||
        e.showResults ||
        e.working ||
        this.elRunning() ||
        !this.ms.g.symbols[+i]
      )
        return;
      i = Number(i);
      e.atom = "";
      this.elChange();
      if (e.mode === "exchange") {
        if (e.centers.some((v) => v.atom === i)) e.centers = e.centers.filter((v) => v.atom !== i);
        else if (e.centers.length < 4) e.centers.push({ atom: i, twice: "" });
        else e.error = "Remove a selected site before choosing another.";
      } else if (e.mode === "optimize" || e.relax) {
        if (e.frozen.includes(i)) e.frozen = e.frozen.filter((k) => k !== i);
        else e.frozen.push(i);
      }
      this.studioPaint();
    },
    elSpec() {
      const m = this.ms,
        e = this.es,
        ex = e.mode === "exchange",
        relax = !ex && (e.mode === "optimize" || e.relax);
      return copy({
        graph: m.g,
        layout: m.assembly?.layout || null,
        mode: ex ? "exchange" : "states",
        method: e.method,
        basis: e.basis,
        stability: e.stability,
        relax,
        max_steps: relax ? e.limit : 40,
        frozen: relax ? e.frozen : [],
        multiplicities: ex ? [] : e.mode === "search" ? e.candidates : [e.mult],
        centers: ex ? e.centers.map((a) => a.atom) : [],
        spins: ex ? e.centers.map((a) => Number(a.twice)) : [],
      });
    },
    async elReview() {
      const e = this.es;
      if (!this.elReady() || this.elRunning() || e.working) return;
      this.elChange();
      e.working = "Checking basis and electron count…";
      const current = generation,
        plan = this.elSpec();
      try {
        const v = await this.studioPost("electronic/review", plan);
        if (current !== generation || JSON.stringify(plan) !== JSON.stringify(this.elSpec()))
          return;
        e.review = v;
        reviewed = plan;
        this.$nextTick?.(() => {
          if (this.page === "sketch" && this.ms.tool === "electronic" && current === generation)
            this.$refs?.esReview?.scrollIntoView({ block: "nearest" });
        });
      } catch (err) {
        if (current === generation) e.error = err.message;
      } finally {
        e.working = "";
      }
    },
    async elRun() {
      const e = this.es;
      if (e.working || this.elRunning()) return;
      if (!reviewed || !e.review || JSON.stringify(reviewed) !== JSON.stringify(this.elSpec())) {
        this.elChange();
        e.error = "Review this geometry and the selected calculations again.";
        return;
      }
      const spec = { ...reviewed, approval: e.review.approval, confirm: true };
      const current = generation;
      e.working = "Starting locally…";
      e.error = "";
      e.review = null;
      reviewed = null;
      try {
        const status = await this.studioPost("electronic/start", spec);
        e.showResults = false;
        e.view = false;
        this.elTrack(status, current);
      } catch (err) {
        e.error = err.message;
        await this.elHistory();
      } finally {
        e.working = "";
      }
    },
    async elHistory() {
      const e = this.es,
        seq = ++historyRequest;
      try {
        const info = await this.studioPost("electronic/recent", {});
        if (seq !== historyRequest) return;
        e.history = info.jobs;
        const active = info.jobs.find((j) => j.phase === "running");
        if (active && (!this.elRunning() || e.offline)) this.elTrack(active, generation);
        else if (e.offline && this.elRunning()) {
          const terminal = info.jobs.find((j) => j.id === e.job.id);
          e.offline = false;
          e.error = "";
          e.job = terminal || null;
          if (terminal?.phase === "complete") await this.elResults(terminal.id);
          else e.message = terminal?.error || "Check the retained session jobs.";
        }
      } catch (err) {
        if (seq === historyRequest) e.error = err.message;
      }
    },
    elTrack(status, sourceGeneration) {
      clearTimeout(timer);
      const e = this.es,
        token = ++tracking;
      historyRequest++;
      e.job = status;
      e.offline = false;
      const tick = async () => {
        if (token !== tracking) return;
        try {
          const data = await this.studioPost("electronic/status", { id: status.id });
          if (token !== tracking) return;
          e.job = data;
          e.offline = false;
          if (data.phase === "running") {
            timer = setTimeout(tick, 1250);
            return;
          }
          if (data.phase === "complete" && sourceGeneration === generation)
            await this.elResults(data.id);
          else if (data.phase === "failed") e.error = data.error;
          else if (data.phase === "cancelled")
            e.message = "Calculation cancelled. The input is unchanged.";
          else e.message = "Results available in session history.";
          await this.elHistory();
        } catch (err) {
          if (token === tracking) {
            e.error = err.message;
            e.offline = true;
          }
        }
      };
      timer = setTimeout(tick, 350);
    },
    async elCancel() {
      const e = this.es;
      if (!this.elRunning() || e.working) return;
      const id = e.job.id;
      e.working = "Stopping the worker…";
      try {
        const status = await this.studioPost("electronic/cancel", { id });
        if (e.job?.id === id) this.elTrack(status, generation);
      } catch (err) {
        e.error = err.message;
      } finally {
        e.working = "";
      }
    },
    elHalt() {
      clearInterval(animation);
      this.es.playing = false;
    },
    elSame() {
      const m = this.ms;
      return !!this.es.result && sourceKey === inputKey(m.g, m.assembly?.layout);
    },
    elRow() {
      return this.es.result?.rows[this.es.selected];
    },
    elRank() {
      return this.es.result?.analysis.ranking.find((r) => r.row === this.es.selected);
    },
    elIsFit() {
      return !!this.es.result?.analysis.exchange;
    },
    elFrame() {
      return this.elRow()?.trajectory[this.es.step];
    },
    elShowing() {
      return (
        this.page === "sketch" &&
        this.ms.tool === "electronic" &&
        this.es.showResults &&
        this.es.view &&
        this.elSame()
      );
    },
    elPreviewGraph() {
      const m = this.ms,
        row = this.elRow();
      return this.elShowing() && row
        ? { ...m.g, positions: this.elFrame()?.positions || row.positions }
        : m.g;
    },
    elScene() {
      const e = this.es;
      if (this.page !== "sketch" || this.ms.tool !== "electronic") return {};
      if (!e.showResults)
        return {
          selection:
            e.mode === "exchange"
              ? e.centers.map((a) => a.atom)
              : e.mode === "optimize" || e.relax
                ? e.frozen
                : [],
        };
      if (!this.elShowing()) return {};
      const r = this.elRow(),
        ex = e.result.analysis.exchange;
      const atoms = e.result.source.spec.centers;
      return {
        selection: e.pair ? [e.pair.i, e.pair.j] : atoms,
        spinMap:
          e.color && r?.converged && e.step === Math.max(0, r.trajectory.length - 1)
            ? r.populations
            : null,
        couplings: ex?.pairs,
        activePair: e.pair,
      };
    },
    elSpinScale() {
      const row = this.elRow();
      return Math.max(0.01, ...(row?.populations || []).map((x) => Math.abs(x)));
    },
    elChangeRow(i) {
      const e = this.es;
      this.elHalt();
      e.selected = i;
      e.step = Math.max(0, this.elRow().trajectory.length - 1);
      e.view = this.elSame();
      e.pair = null;
      this.studioPaint();
    },
    elStep(i) {
      this.es.view = this.elSame();
      this.es.step = Number(i);
      this.studioPaint();
    },
    elPlay() {
      const e = this.es;
      if (e.playing) {
        this.elHalt();
        return;
      }
      if (!this.elSame() || this.elRow().trajectory.length < 2) return;
      e.playing = true;
      this.elStep(0);
      animation = setInterval(() => {
        if (
          this.page !== "sketch" ||
          this.ms.tool !== "electronic" ||
          !this.elShowing() ||
          e.step + 1 >= this.elRow().trajectory.length
        ) {
          this.elHalt();
          return;
        }
        this.elStep(e.step + 1);
      }, 420);
    },
    elTrace(key) {
      const values = (this.elRow()?.trajectory || []).map((pt) => pt[key]);
      if (!values.length) return "";
      const lo = Math.min(...values),
        range = Math.max(...values) - lo || 1;
      return values
        .map(
          (v, i) =>
            (i ? "L" : "M") +
            (1000 * i) / Math.max(1, values.length - 1) +
            " " +
            (152 - (144 * (v - lo)) / range),
        )
        .join(" ");
    },
    elPickPoint(event) {
      const r = event.currentTarget.getBoundingClientRect(),
        n = this.elRow().trajectory.length;
      this.elHalt();
      this.elStep(
        Math.max(0, Math.min(n - 1, Math.round(((event.clientX - r.left) * (n - 1)) / r.width))),
      );
    },
    elSiteOrder() {
      const source = this.es.result?.source;
      return (source?.spec.centers || []).map((i) => this.elAtom(i, source.graph)).join(" · ");
    },
    elPattern(row) {
      return row.pattern.length
        ? row.pattern.map((a) => (a > 0 ? "↑" : "↓")).join(" ")
        : "M = " + row.multiplicity;
    },
    elStateWidth(row) {
      const max = Math.max(...this.es.result.analysis.ranking.map((r) => r.delta_kcal || 0));
      return Math.max(1, (100 * (row.delta_kcal || 0)) / (max || 1)) + "%";
    },
    elMomentRows() {
      const e = this.es;
      return (this.elRow()?.populations || [])
        .map((v, i) => ({ i, value: v, symbol: e.result.source.graph.symbols[i] }))
        .sort((a, b) => Math.abs(b.value) - Math.abs(a.value));
    },
    elPairLabel(pair) {
      const g = this.es.result.source.graph;
      return this.elAtom(pair.i, g) + " – " + this.elAtom(pair.j, g);
    },
    elPair(pair) {
      this.es.pair = this.es.pair?.i === pair.i && this.es.pair?.j === pair.j ? null : pair;
      this.studioPaint();
    },
    async elResults(id) {
      const e = this.es;
      if (e.working) return;
      const current = ++generation;
      this.elHalt();
      e.review = null;
      e.working = "Reading calculation…";
      e.error = e.message = "";
      try {
        const data = await this.studioPost("electronic/results", { id });
        if (generation !== current) return;
        sourceKey = inputKey(data.source.graph, data.source.layout);
        e.result = data;
        e.comparison = null;
        e.comparing = "";
        e.showResults = true;
        e.applied = "";
        const choice =
          data.analysis.ranking.find((r) => r.eligible && (!data.analysis.exchange || r.row > 0)) ||
          data.analysis.ranking[0];
        this.elChangeRow(choice.row);
      } catch (err) {
        e.error = err.message;
      } finally {
        e.working = "";
      }
    },
    async elCompare() {
      const e = this.es,
        id = e.result.id,
        other = e.comparing;
      e.comparison = null;
      e.error = "";
      if (!other) return;
      try {
        const v = await this.studioPost("electronic/compare", { id, other });
        if (e.result?.id === id && other === e.comparing) e.comparison = v;
      } catch (err) {
        if (other === e.comparing) e.error = err.message;
      }
    },
    elReturn() {
      this.elHalt();
      this.elChange();
      Object.assign(this.es, {
        view: false,
        showResults: false,
        comparison: null,
        comparing: "",
        message: "",
      });
      this.studioPaint();
    },
    async elUse(levels = false) {
      const e = this.es,
        m = this.ms;
      if (
        e.working ||
        e.applied ||
        !this.elSame() ||
        this.elIsFit() ||
        !this.elRank()?.eligible ||
        m.busy ||
        m.saving
      )
        return;
      const rev = m.rev,
        selected = e.selected,
        result = e.result;
      const spec = { id: result.id, row: selected, graph: m.g, layout: m.assembly?.layout || null };
      this.elHalt();
      e.error = "";
      e.working = levels ? "Opening levels…" : "Checking final coordinates…";
      try {
        const data = await this.studioPost("electronic/" + (levels ? "levels" : "apply"), spec);
        if (
          m.rev !== rev ||
          m.busy ||
          m.saving ||
          m.tool !== "electronic" ||
          this.page !== "sketch" ||
          e.selected !== selected ||
          !e.showResults ||
          !this.elSame()
        )
          return;
        if (levels) {
          await this.frontierAnalyze(
            data.table,
            (result.source.formula + " · M = " + data.multiplicity).slice(0, 50),
            "ha",
            "state",
            data,
          );
          await this.showPage("orbitals");
          return;
        }
        const { graph, analysis, layout, coordination_approval, cautions } = data.report;
        const notes = [...(cautions || [])];
        if (data.changed_contacts.length)
          notes.push(
            data.changed_contacts.length +
              " existing contacts changed by more than 25%. Inspect connectivity.",
          );
        if (notes.length && !window.confirm(notes.join("\n") + "\nApply the selected final state?"))
          return;
        const pins = copy(this.ds.pins);
        this.studioCommit(graph, {
          name: m.name,
          assembly: layout ? { analysis, layout, coordination_approval, cautions } : null,
          report: data.report,
          pins,
          fit: true,
        });
        this.fo.multiplicity = graph.multiplicity;
        this.elDefaults();
        e.applied =
          "Applied M = " +
          graph.multiplicity +
          " · " +
          result.settings.method +
          " / " +
          result.settings.basis;
        e.message = e.applied + ". Undo restores the previous structure.";
        m.message = e.message;
        this.studioTool("orbit");
      } catch (err) {
        if (m.rev === rev) e.error = err.message;
      } finally {
        e.working = "";
      }
    },
    async elExport() {
      const e = this.es;
      if (!e.result || e.working) return;
      e.working = "Saving calculation…";
      e.error = e.message = "";
      try {
        const r = await this.studioPost("electronic/export", {
          id: e.result.id,
          folder: this.ms.folder,
          confirm: true,
        });
        e.message = "Saved " + r.files.length + " files in " + r.path;
      } catch (err) {
        e.error = err.message;
      } finally {
        e.working = "";
      }
    },
    elCoreSummary() {
      return (this.es.review?.ecp || []).map((a) => a.symbol + " " + a.core_electrons).join(", ");
    },
    elIncluded(i) {
      return this.es.centers.some((v) => v.atom === i);
    },
    async elCopper() {
      const e = this.es,
        m = this.ms;
      if (m.busy || m.loading || m.saving || e.working || this.elRunning()) return;
      const revision = m.rev;
      e.working = "Building the two-site example…";
      try {
        const v = await this.studioPost("catalyst/preview", {
          action: "example",
          example: "cu-dimer",
        });
        if (
          m.rev !== revision ||
          m.tool !== "electronic" ||
          m.saving ||
          m.busy ||
          this.page !== "sketch"
        )
          return;
        const { layout, analysis, coordination_approval, cautions } = v;
        this.studioCommit(v.graph, {
          report: v,
          name: "Copper chloride dimer",
          fit: true,
          assembly: { layout, analysis, coordination_approval, cautions },
        });
        this.elDefaults();
        this.elMode("exchange");
        for (const site of e.centers) site.twice = 1;
        Object.assign(e, { method: "HF", basis: "STO-3G", stability: true });
        this.studioFit();
      } catch (err) {
        if (revision === m.rev) e.error = err.message;
      } finally {
        e.working = "";
      }
    },
    elBadge() {
      const e = this.es;
      if (this.elRunning()) return e.job.method + " · " + (e.job.progress?.phase || "Starting…");
      return (
        e.applied ||
        (this.elSame()
          ? e.result.analysis.summary
          : "Relax a geometry, search spin states or fit magnetic exchange.")
      );
    },
    async elExample() {
      const m = this.ms,
        e = this.es;
      if (m.busy || m.saving || m.loading || this.elRunning() || e.working) return;
      this.studioCommit(
        {
          symbols: ["H", "H"],
          charges: [0, 0],
          isotopes: [0, 0],
          positions: [
            [-1, 0, 0],
            [1, 0, 0],
          ],
          bonds: [[0, 1, 1]],
          connectivity: "explicit",
        },
        { name: "Stretched H₂", fit: true },
      );
      this.elDefaults();
      this.elMode("exchange");
      Object.assign(e, {
        method: "HF",
        basis: "def2-SVP",
        centers: [
          { atom: 0, twice: 1 },
          { atom: 1, twice: 1 },
        ],
        stability: true,
      });
      this.studioPaint();
    },
  };
}

// The curved strokes are fit annotations, never extra chemical bonds.
function exchangeOverlay(ctx, atoms, pairs, selected, w, h) {
  ctx.save();
  ctx.font = "600 12px system-ui";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  const scale = Math.max(0.01, ...pairs.map((p) => Math.abs(p.j_cm)));
  for (const [k, p] of pairs.entries()) {
    const a = atoms[p.i],
      b = atoms[p.j],
      dx = b.x - a.x,
      dy = b.y - a.y;
    const d = Math.hypot(dx, dy) || 1;
    const mx = (a.x + b.x) / 2,
      my = (a.y + b.y) / 2;
    const bend = (k % 2 === 0 ? -1 : 1) * Math.min(115, Math.max(68, d * 0.48));
    const x = mx - (bend * dy) / d,
      y = my + (bend * dx) / d;
    const focus = !selected || (selected.i === p.i && selected.j === p.j);
    const color = p.kind === "unresolved" ? "#516677" : p.j_cm > 0 ? "#007880" : "#b64715";
    ctx.globalAlpha = focus ? 1 : 0.24;
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5 + (2 * Math.abs(p.j_cm)) / scale;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.quadraticCurveTo(x, y, b.x, b.y);
    ctx.setLineDash([5, 4]);
    ctx.stroke();
    ctx.setLineDash([]);
    if (focus && (selected || pairs.length <= 3)) {
      const tx = Math.min(w - 66, Math.max(66, (mx + x) / 2)),
        ty = Math.min(h - 22, Math.max(22, (my + y) / 2));
      ctx.lineWidth = 5;
      ctx.strokeStyle = "#fff";
      ctx.fillStyle = color;
      const label = "J = " + (p.j_cm > 0 ? "+" : "") + p.j_cm.toFixed(2) + " cm⁻¹";
      ctx.strokeText(label, tx, ty);
      ctx.fillText(label, tx, ty);
    }
  }
  ctx.restore();
}
