"use strict";

// biome-ignore lint/correctness/noUnusedVariables: classic script composed into the desktop
function metalLabStudio() {
  const copy = (x) => JSON.parse(JSON.stringify(x));
  const modes = {
    states: "Oxidation & spin",
    isomers: "Coordination isomers",
    scan: "Spin crossover",
    mecp: "MECP search",
    active: "Active space",
    binding: "Ligand binding",
    "soc-input": "SOC input",
    soc: "SOC analysis",
  };
  const help = {
    states:
      "Balance formal charges, then couple the local spins. Transfer a hypothesis to a matching sketch to calculate its energy.",
    isomers: "Count distinct arrangements of monodentate ligands. Rotations preserve handedness.",
    scan: "Move a ligand along a bond and evaluate two spin states at each distance. Use a sampled point as a crossing seed.",
    mecp: "Minimize the mean electronic energy subject to equal spin-state energies. Start close to a crossing.",
    active:
      "Project HF orbitals onto selected atomic valence shells with AVAS. Inspect the proposal before requesting a small CASSCF calculation.",
    binding:
      "Separate the complex into a ligand and the remaining atoms. Evaluate all three energies at the same level of theory.",
    "soc-input":
      "Prepare a standalone spin–orbit coupling input for a closed-shell singlet. Run the input in the compatible external program.",
    soc: "Read a Cartesian singlet–triplet SOCME table. Include the title, units, Z X Y header and rows only.",
  };
  const initial = () => ({
    mode: "states",
    metals: "Fe",
    ligands: "0 0 0 0 -1 -1",
    charge: 0,
    geometry: "octahedral",
    labels: "NH3 NH3 NH3 NH3 Cl Cl",
    xyz: "3\nMethylene · small spin example\nC 0 0 0\nH 0.87 0 0.68\nH -0.87 0 0.68",
    multiplicity: 1,
    other: 3,
    method: "HF",
    basis: "STO-3G",
    anchor: 1,
    moving: "2",
    start: 0.85,
    end: 1.8,
    count: 7,
    ligand: "2",
    ligand_charge: 0,
    ligand_spin: 2,
    residue_spin: 2,
    targets: "C 2p",
    threshold: 0.2,
    optimize: false,
    roots: 5,
    block: "",
    source: "",
  });
  const local = ["mecp", "scan", "active", "binding"];
  const list = (s) =>
    s
      .trim()
      .split(/[\s,]+/)
      .filter(Boolean)
      .map(Number);
  const plain = (symbols, positions) =>
    [
      symbols.length,
      "Metal lab · Å",
      ...symbols.map((s, i) => [s, ...positions[i]].join(" ")),
    ].join("\n");
  const magnetic = (graph, studio) =>
    graph.symbols.flatMap((s, i) => (studio.complexMetal({ symbols: [s] }) ? [i] : []));
  const modeLabels = {
    states: ["Oxidation", "Ligand q", "d count", "Local 2S", "Total M"],
    isomers: ["Sites in order", "Form", "Trans pairs", "Mirror"],
    scan: ["r / Å", "A / kJ mol⁻¹", "B / kJ mol⁻¹", "B − A"],
    mecp: ["Step", "A / kJ mol⁻¹", "B / kJ mol⁻¹", "B − A"],
    active: ["Block", "Index", "Projection", "Selected"],
    binding: ["Species", "Charge", "M", "Energy / Eₕ", "⟨S²⟩"],
    soc: ["Pair", "Z (Re, Im)", "X (Re, Im)", "Y (Re, Im)", "Norm", "RMS"],
  };
  let timer,
    sequence = 0,
    poll = 0;
  return {
    mlab: {
      p: initial(),
      modes,
      help,
      local,
      modeLabels,
      review: null,
      result: null,
      selected: 0,
      job: null,
      recent: [],
      error: "",
      busy: false,
    },
    metalLabDraft() {
      return copy(this.mlab.p);
    },
    metalLabRestore(data) {
      const m = this.mlab;
      if (this.metalLabLocked()) throw new Error("Wait for the local calculation to finish.");
      this.metalLabEdit();
      const p = initial();
      for (const k of Object.keys(p)) if (typeof data?.[k] === typeof p[k]) p[k] = data[k];
      if (!Object.hasOwn(modes, p.mode)) p.mode = "states";
      m.p = p;
    },
    metalLabRecords() {
      const r = this.mlab.result;
      return r
        ? [{ label: `${modes[r.mode]} · ${r.summary}`, kind: "metal-lab", data: copy(r) }]
        : [];
    },
    metalLabLocked() {
      return this.mlab.busy || this.mlab.job?.phase === "running";
    },
    metalLabEdit() {
      sequence++;
      Object.assign(this.mlab, { review: null, error: "", result: null, selected: 0 });
    },
    metalLabMode(key) {
      if (this.metalLabLocked()) return;
      this.metalLabEdit();
      this.mlab.p.mode = key;
      if (key === "active") this.mlab.p.method = "HF";
      if (key === "soc-input") this.mlab.p.multiplicity = 1;
      if (key === "isomers" || key === "states") this.metalLabRun();
    },
    metalLabStop() {
      clearTimeout(timer);
      poll++;
    },
    async metalLabOpen() {
      const m = this.mlab;
      if (m.busy) return;
      try {
        m.recent = (await this.studioPost("metal-lab/recent", {})).jobs;
        const running = m.recent.find((j) => j.phase === "running");
        if (running || m.job?.phase === "running") {
          m.job = running || m.job;
          await this.metalLabPoll();
        } else if (!m.result && !m.review && !m.error && ["states", "isomers"].includes(m.p.mode)) {
          await this.metalLabRun();
        } else this.metalLabSchedule();
      } catch (e) {
        m.error = e.message;
      }
    },
    metalLabPlan() {
      const {
        mode,
        metals,
        ligands,
        charge,
        geometry,
        labels,
        xyz,
        multiplicity,
        other,
        method,
        basis,
        anchor,
        moving,
        start,
        end,
        count,
        targets,
        threshold,
        optimize,
        ligand,
        ligand_charge,
        ligand_spin,
        residue_spin,
        roots,
        source,
        block,
      } = this.mlab.p;
      if (mode === "states") return { metals, ligands, charge };
      if (mode === "isomers") return { geometry, labels };
      if (mode === "soc") return { source, block };
      const seed = { xyz, charge, multiplicity };
      if (mode === "soc-input") return { ...seed, roots };
      const base = { ...seed, mode, method, basis };
      if (mode === "scan")
        return { ...base, other, anchor, moving: list(moving), start, end, count };
      if (mode === "mecp") return { ...base, other };
      if (mode === "active")
        return { ...base, targets: targets.split(",").map((v) => v.trim()), threshold, optimize };
      return { ...base, ligand: list(ligand), ligand_charge, ligand_spin, residue_spin };
    },
    async metalLabRun(start = false) {
      if (this.metalLabLocked()) return;
      const m = this.mlab,
        ticket = m.review,
        stamp = sequence;
      if (start && !ticket) return;
      const mode = m.p.mode,
        review = local.includes(mode);
      m.review = m.result = null;
      m.error = "";
      m.busy = true;
      m.selected = 0;
      try {
        const plan = this.metalLabPlan();
        if (start) {
          m.job = await this.studioPost("metal-lab/start", {
            plan,
            approval: ticket.approval,
            confirm: true,
          });
          await this.metalLabPoll();
        } else {
          const result = await this.studioPost(`metal-lab/${review ? "review" : mode}`, plan);
          if (stamp !== sequence || JSON.stringify(plan) !== JSON.stringify(this.metalLabPlan()))
            return;
          if (review) m.review = result;
          else {
            m.result = result;
            this.metalLabSchedule();
          }
        }
      } catch (e) {
        m.error = e.message;
      } finally {
        m.busy = false;
      }
    },
    async metalLabPoll(cancel = false) {
      this.metalLabStop();
      const m = this.mlab,
        id = m.job?.id,
        token = poll;
      if (!id) return;
      try {
        const next = await this.studioPost(`metal-lab/${cancel ? "cancel" : "status"}`, { id });
        if (token !== poll || id !== m.job?.id) return;
        m.job = next;
        if (next.phase === "running") {
          if (this.page === "metal-lab") timer = setTimeout(() => this.metalLabPoll(), 950);
          return;
        }
        m.busy = true;
        try {
          m.recent = (await this.studioPost("metal-lab/recent", {})).jobs;
          if (next.phase === "complete") await this.metalLabLoad(id);
          else m.error = next.error || "Calculation cancelled.";
        } finally {
          m.busy = false;
        }
      } catch (e) {
        m.error = e.message;
      }
    },
    async metalLabLoad(id) {
      const m = this.mlab;
      if (m.job?.phase === "running") return;
      m.busy = true;
      try {
        const result = await this.studioPost("metal-lab/result", { id });
        this.metalLabEdit();
        for (const [k, v] of Object.entries(result.plan))
          m.p[k] = Array.isArray(v) ? v.join(k === "targets" ? ", " : " ") : v;
        m.result = result;
        if (result.profile) {
          m.selected =
            result.mode === "mecp"
              ? result.profile.length - 1
              : result.profile.reduce(
                  (k, p, i, a) => (Math.abs(p.gap) < Math.abs(a[k].gap) ? i : k),
                  0,
                );
        }
        this.metalLabSchedule();
      } catch (e) {
        m.error = e.message;
      } finally {
        m.busy = false;
      }
    },
    metalLabFrom(source) {
      const m = this.mlab,
        g = source === "sketch" ? this.ms.g : this.md?.graph;
      if (
        !g?.symbols.length ||
        g.isotopes?.some(Boolean) ||
        (source === "modeling" && this.md.cell) ||
        (source === "sketch" && this.ms.report?.implicit_h)
      ) {
        m.error = "Choose an isolated non-isotopic structure with all hydrogens explicit.";
        return;
      }
      const p = m.p;
      if (p.mode === "soc-input" && g.multiplicity && g.multiplicity !== 1) {
        m.error = "The SOC input requires a closed-shell singlet sketch.";
        return;
      }
      this.metalLabEdit();
      p.xyz = plain(g.symbols, g.positions);
      p.charge = (g.charges || []).reduce((a, b) => a + b, 0);
      if (g.multiplicity) p.multiplicity = g.multiplicity;
      if (p.mode === "states") {
        const sites = magnetic(g, this);
        if (!sites.length) {
          m.error = "No metal centers found in the sketch.";
          return;
        }
        p.metals = sites.map((i) => g.symbols[i]).join(" ");
        // Connected nonmetal components give formal ligand charges only when
        // the sketch already specifies the ionic fragments and every H.
        const unseen = new Set(g.symbols.map((_, i) => i).filter((i) => !sites.includes(i))),
          charges = [];
        while (unseen.size) {
          const queue = [unseen.values().next().value];
          let q = 0;
          while (queue.length) {
            const i = queue.pop();
            if (!unseen.delete(i)) continue;
            q += g.charges?.[i] || 0;
            for (const [a, b] of g.bonds) if (i === a || i === b) queue.push(i === a ? b : a);
          }
          charges.push(q);
        }
        p.ligands = charges.join(" ");
      }
    },
    metalLabTransfer(exchange) {
      const m = this.mlab,
        r = m.result,
        row = r.rows[m.selected],
        g = this.ms.g;
      const sites = magnetic(g, this);
      if (
        !this.ms.report?.approval ||
        this.ms.report.implicit_h ||
        this.ms.busy ||
        this.ms.loading ||
        this.ct.busy ||
        this.designPreview() ||
        this.es.working ||
        this.elRunning() ||
        this.ms.report.charge !== r.plan.charge ||
        sites.length !== r.sites.length ||
        sites.some((i, k) => g.symbols[i] !== r.sites[k])
      ) {
        m.error =
          "Prepare a reviewed sketch with the same metal order, charge and explicit hydrogens. Finish any active work in the editor.";
        return;
      }
      const centers = sites
        .map((atom, i) => ({ atom, twice: row.twice[i] }))
        .filter((s) => s.twice > 0);
      const candidates = [
        ...new Set(
          r.rows
            .filter(
              (x) =>
                x.oxidation.join() === row.oxidation.join() &&
                x.ligand_charges.join() === row.ligand_charges.join(),
            )
            .flatMap((x) => x.multiplicities),
        ),
      ].sort((a, b) => a - b);
      if (
        candidates.some((n) => !this.elChoices().includes(n)) ||
        (!exchange && (candidates.length < 2 || candidates.length > 8)) ||
        (exchange && centers.length < 2)
      ) {
        m.error = exchange
          ? "Choose at least two magnetic centers and check the sketch electron count."
          : "Select two to eight allowed multiplicities in the sketch solver.";
        return;
      }
      this.elOpen(exchange ? "exchange" : "search");
      this.elChange();
      this.es.showResults = false;
      if (exchange) this.es.centers = centers;
      else this.es.candidates = candidates;
    },
    metalLabFrame() {
      const m = this.mlab,
        r = m.result;
      if (!r?.profile) return "";
      const point =
        r.mode === "scan" ? r.evidence.rows[m.selected * 2] : r.evidence.rows[m.selected][0];
      return plain(point.symbols, point.positions);
    },
    metalLabSeed() {
      const xyz = this.metalLabFrame();
      this.metalLabMode("mecp");
      this.mlab.p.xyz = xyz;
    },
    metalLabTable() {
      const m = this.mlab,
        r = m.result;
      if (!r) return [];
      if (r.mode === "states")
        return r.rows.map((a) => [
          a.oxidation.join(" / "),
          a.ligand_charges.join(" "),
          a.d.join(" / "),
          a.twice.join(" / "),
          a.multiplicities.join(", "),
        ]);
      if (r.mode === "isomers")
        return r.rows.map((a) => [
          a.sites.join(" · "),
          a.name || "—",
          a.trans.join(", ") || "—",
          a.index === a.mirror ? "Self" : `#${a.mirror}`,
        ]);
      if (r.mode === "soc")
        return r.rows.map((a) => [
          `T${a.triplet} / S${a.singlet}`,
          a.z.join(", "),
          a.x.join(", "),
          a.y.join(", "),
          a.norm_cm.toFixed(4),
          a.rms_cm.toFixed(4),
        ]);
      if (r.profile)
        return r.profile.map((a) => [
          a.x.toFixed(r.mode === "scan" ? 3 : 0),
          a.a.toFixed(4),
          a.b.toFixed(4),
          a.gap.toPrecision(5),
        ]);
      if (r.mode === "binding")
        return r.evidence.rows.map((a, i) => [
          ["Complex", "Remainder", "Ligand"][i],
          a.charge,
          a.multiplicity,
          a.energy.toFixed(9),
          a.s2.toFixed(4),
        ]);
      const s = r.evidence?.selection;
      return s
        ? [
            ...s.occupied_weights.map((v, i) => [
              v == null ? "Singly occupied" : "Occupied",
              i + 1,
              v == null ? "Retained" : v.toFixed(5),
              v == null || v >= r.plan.threshold ? "Yes" : "No",
            ]),
            ...s.virtual_weights.map((v, i) => [
              "Virtual",
              i + 1,
              v.toFixed(5),
              v >= r.plan.threshold ? "Yes" : "No",
            ]),
          ]
        : [];
    },
    metalLabDetail() {
      const m = this.mlab,
        r = m.result;
      if (!r) return "";
      const s = r.evidence?.selection,
        c = s?.casscf;
      if (r.mode === "states")
        return `Metal order · ${r.sites.join(" / ")} · charge ${r.plan.charge}`;
      if (r.mode === "isomers") return `${r.plan.geometry} · arrangement ${m.selected + 1}`;
      if (r.mode === "soc") return `${r.plan.source} · norm and triplet RMS in cm⁻¹`;
      if (r.mode === "mecp")
        return (
          "B − A " +
          r.gap_eh.toExponential(3) +
          " Eₕ · tangent gradient " +
          (r.residual == null ? "undefined" : r.residual.toExponential(3)) +
          " Eₕ/Å · normal " +
          r.normal.toExponential(3) +
          " Eₕ/Å"
        );
      if (r.mode === "scan")
        return r.crossings.length
          ? `Estimated crossings · ${r.crossings.map((x) => x.toFixed(4)).join(", ")} Å`
          : "No bracket in this range.";
      if (r.mode === "binding")
        return `Binding ${r.binding_kj.toFixed(3)} kJ/mol · complex minus fragments`;
      if (s)
        return (
          s.alpha +
          " α · " +
          s.beta +
          " β · " +
          s.core +
          " core orbitals · " +
          s.determinants +
          " determinants · HF " +
          r.evidence.rows[0].energy.toFixed(8) +
          " Eₕ" +
          (c
            ? " · CASSCF " +
              c.energy.toFixed(8) +
              " Eₕ · ⟨S²⟩ " +
              c.s2.toFixed(4) +
              " · natural occupations " +
              c.occupations.map((v) => v.toFixed(4)).join(", ")
            : "")
        );
      return "";
    },
    metalLabCaption() {
      const r = this.mlab.result;
      if (!r) return "";
      return [
        this.metalLabDetail(),
        r.evidence
          ? r.plan.method +
            " / " +
            r.plan.basis +
            " · " +
            r.evidence.engine +
            " " +
            r.evidence.engine_version
          : "",
        r.warning,
        `Input SHA-256 ${r.digest}`,
      ]
        .filter(Boolean)
        .join(" · ");
    },
    metalLabPanel(chart) {
      const m = this.mlab,
        r = m.result,
        caption = this.metalLabCaption();
      if (chart) {
        this.metalLabPaint();
        this.pubCanvas(this.$refs.metalLabPlot, r.summary, caption);
      } else {
        const selected = this.metalLabTable()[m.selected];
        this.pubNote(
          `${modes[r.mode]} · ${r.summary}`,
          [
            caption,
            selected
              ? m.modeLabels[r.mode].map((name, i) => `${name} ${selected[i]}`).join(" · ")
              : "",
          ]
            .filter(Boolean)
            .join("\n"),
        );
      }
    },
    metalLabSchedule() {
      this.$nextTick?.(() => requestAnimationFrame(() => this.metalLabPaint()));
    },
    metalLabPaint() {
      const m = this.mlab,
        r = m.result,
        canvas = this.$refs?.metalLabPlot;
      if (this.page !== "metal-lab" || !canvas?.clientWidth || (!r?.profile && !r?.vectors)) return;
      const w = Math.max(300, canvas.clientWidth),
        h = 276,
        dark = this.theme === "dark",
        ctx = canvas.getContext("2d"),
        ink = dark ? "#e6f1ff" : "#193d59",
        line = dark ? "#37546b" : "#dbe7ee",
        colors = dark ? ["#5be2ca", "#ffbc79"] : ["#007b71", "#b04c10"];
      canvas.width = w * 2;
      canvas.height = h * 2;
      ctx.scale(2, 2);
      ctx.fillStyle = dark ? "#162637" : "#f8fbfd";
      ctx.fillRect(0, 0, w, h);
      ctx.textAlign = "center";
      ctx.font = "600 13px system-ui";
      if (r.vectors) {
        const row = r.rows[m.selected],
          cx = w / 2,
          cy = h / 2;
        // Orthogonal axonometric projection with a depth cue for receding sites.
        const sites = r.vectors.map(([x, y, z], i) => ({
          x: cx + 102 * (0.866 * x - 0.5 * y),
          y: cy + 102 * (0.25 * x + 0.433 * y - 0.866 * z),
          depth: 0.433 * x + 0.75 * y + 0.5 * z,
          label: row.sites[i],
          index: i + 1,
        }));
        sites.sort((a, b) => a.depth - b.depth);
        for (const site of sites) {
          ctx.strokeStyle = ink;
          ctx.lineWidth = site.depth > 0 ? 3 : 1.6;
          ctx.setLineDash(site.depth > 0 ? [] : [4, 3]);
          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.lineTo(site.x, site.y);
          ctx.stroke();
        }
        const labels = [...new Set(row.sites)].sort();
        for (const p of [...sites, { x: cx, y: cy, label: "M" }]) {
          ctx.fillStyle = p.index ? colors[labels.indexOf(p.label) % 2] : ink;
          const length = Math.min(72, ctx.measureText(p.label).width + 24);
          ctx.beginPath();
          ctx.roundRect(p.x - length / 2, p.y - 14, length, 28, 14);
          ctx.fill();
          ctx.fillStyle = dark ? "#142231" : "white";
          ctx.fillText(p.label, p.x, p.y + 4, length - 10);
          if (p.index) {
            ctx.fillStyle = ink;
            ctx.fillText(String(p.index), p.x, p.y - 19);
          }
        }
        return;
      }
      const points = r.profile,
        max = Math.max(1e-5, ...points.flatMap((a) => [a.a, a.b]));
      const x = (i) => 67 + (i * (w - 89)) / Math.max(1, points.length - 1),
        y = (v) => 225 - (170 * v) / max;
      ctx.fillStyle = ink;
      ctx.textAlign = "left";
      ctx.fillText("ΔE · kJ/mol", 8, 22);
      ctx.textAlign = "right";
      for (let k = 0; k <= 4; k++) {
        const v = (max * k) / 4;
        ctx.fillStyle = line;
        ctx.fillRect(62, y(v), w - 75, 1);
        ctx.fillStyle = ink;
        ctx.fillText(v.toFixed(max < 1 ? 4 : 1), 56, y(v) + 4);
      }
      ctx.fillStyle = ink;
      ctx.fillRect(x(m.selected), 44, 1, 183);
      ctx.textAlign = "center";
      const format = (v) => v.toFixed(r.mode === "scan" ? 2 : 0);
      ctx.fillText(format(points[0].x), x(0), 246);
      if (points.length > 1) ctx.fillText(format(points.at(-1).x), x(points.length - 1), 246);
      ctx.fillText(r.mode === "scan" ? "Distance / Å" : "Search step", w / 2, 266);
      for (const [k, key] of ["a", "b"].entries()) {
        ctx.strokeStyle = ctx.fillStyle = colors[k];
        ctx.lineWidth = 2.4;
        ctx.setLineDash(k ? [6, 3] : []);
        ctx.beginPath();
        points.forEach((p, i) => {
          ctx.lineTo(x(i), y(p[key]));
        });
        ctx.stroke();
        points.forEach((p, i) => {
          ctx.beginPath();
          ctx.arc(x(i), y(p[key]), i === m.selected ? 5 : 2.5, 0, 2 * Math.PI);
          ctx.fill();
        });
        ctx.fillText(
          `${k ? "B" : "A"} · M ${k ? r.plan.other : r.plan.multiplicity}`,
          w - 124 + k * 81,
          22,
        );
      }
    },
  };
}
