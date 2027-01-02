"use strict";

// biome-ignore lint/correctness/noUnusedVariables: classic script composed by the desktop builder
function modelingStudio() {
  const clone = (x) => JSON.parse(JSON.stringify(x));
  const cam = molecularScene();
  const blank = () => ({
    symbols: [],
    positions: [],
    bonds: [],
    charges: [],
    isotopes: [],
    connectivity: "explicit",
  });
  const emptyReport = () => ({
    layout: [],
    stereo: [],
    wedges: [],
    warnings: [],
    can_edit: true,
    contacts: { count: 0, pairs: [] },
  });
  const input = (m) => ({ graph: m.graph, cell: m.cell });
  const snapshot = (m) => clone({ ...input(m), constraints: m.constraints });
  const point = (event) => {
    const box = event.currentTarget.getBoundingClientRect();
    return [event.clientX - box.left, event.clientY - box.top];
  };
  const axes = () => {
    const r = cam.distance;
    return [cam.move(r, 0, 0), cam.move(0, -r, 0), cam.move(0, 0, r)];
  };
  const dot = (u, v) => u.reduce((sum, x, i) => sum + x * v[i], 0);
  const corners = (cell) =>
    Array.from({ length: 8 }, (_, i) =>
      [0, 1, 2].map((k) => cell.reduce((s, v, j) => s + ((i >> j) & 1) * v[k], 0)),
    );
  let fittingCell = false;
  const fit = (m) => {
    fittingCell = !!m.cell;
    cam.fit(m.cell ? { positions: corners(m.cell) } : m.graph);
  };
  const undo = [],
    redo = [];
  let generation = 0,
    drag = null,
    stroke = null,
    ready = false,
    queued = false;
  let points = [],
    scale = 1;
  function lattice(canvas, m) {
    const ctx = canvas.getContext("2d");
    const origin = cam.world(0, 0);
    const [u, v] = axes();
    const vertices = corners(m.cell).map((p) => {
      const rel = p.map((x, i) => x - origin[i]);
      return [dot(rel, u) * cam.distance, -dot(rel, v) * cam.distance];
    });
    ctx.save();
    ctx.globalCompositeOperation = "destination-over";
    for (const [i, p] of vertices.entries()) {
      for (let j = 0; j < 3; j++) {
        if (i & (1 << j)) continue;
        ctx.strokeStyle = i === 0 ? ["#cc4936", "#138b68", "#3574cc"][j] : "#7996a9";
        ctx.lineWidth = i === 0 ? 2.5 : 1.3;
        ctx.beginPath();
        ctx.moveTo(...p);
        ctx.lineTo(...vertices[i + (1 << j)]);
        ctx.stroke();
      }
    }
    ctx.restore();
  }
  function drawSheet(canvas, m) {
    if (!canvas) return;
    const { width: w, height: h } = canvas.getBoundingClientRect();
    if (!w || !h) return;
    canvas.width = Math.round(w * 2);
    canvas.height = Math.round(h * 2);
    const ctx = canvas.getContext("2d");
    ctx.scale(2, 2);
    const g = m.graph;
    const xy = m.info.layout.length === g.symbols.length ? m.info.layout : g.positions;
    const ext = [0, 1].map((k) => {
      const a = xy.map((p) => p[k]);
      return a.length ? [Math.min(...a), Math.max(...a)] : [0, 0];
    });
    scale = Math.max(
      1,
      Math.min(
        50,
        (w - 50) / (ext[0][1] - ext[0][0] || 1),
        (h - 48) / (ext[1][1] - ext[1][0] || 1),
      ),
    );
    points = xy.map((p) =>
      [0, 1].map(
        (i) => (i ? h : w) / 2 + (i ? -1 : 1) * scale * (p[i] - (ext[i][0] + ext[i][1]) / 2),
      ),
    );
    ctx.strokeStyle = ctx.fillStyle = "#2e495e";
    ctx.lineWidth = 1.8;
    const line = (a, b) => {
      ctx.beginPath();
      ctx.moveTo(...a);
      ctx.lineTo(...b);
      ctx.stroke();
    };
    for (const [i, j, order] of g.bonds) {
      const wedge = m.info.wedges.find(([a, b]) => (a === i && b === j) || (a === j && b === i));
      const a = points[wedge?.[0] ?? i],
        b = points[wedge?.[1] ?? j];
      const dx = b[0] - a[0],
        dy = b[1] - a[1],
        d = Math.hypot(dx, dy) || 1;
      const offset = (p, k) => [p[0] - (k * dy) / d, p[1] + (k * dx) / d];
      if (wedge?.[2]) {
        for (let k = 1; k < 10; k++) {
          const c = [a[0] + (dx * k) / 10, a[1] + (dy * k) / 10];
          line(offset(c, -k * 0.55), offset(c, k * 0.55));
        }
      } else if (wedge) {
        ctx.beginPath();
        ctx.moveTo(...a);
        ctx.lineTo(...offset(b, 6));
        ctx.lineTo(...offset(b, -6));
        ctx.fill();
      } else {
        const n = Math.ceil(order);
        for (let k = 0; k < n; k++) {
          const gap = 4 * (k - (n - 1) / 2);
          if (order === 1.5 && k) ctx.setLineDash([3, 3]);
          line(offset(a, gap), offset(b, gap));
          ctx.setLineDash([]);
        }
      }
    }
    if (stroke?.active && stroke.atom >= 0) {
      ctx.strokeStyle = "#138b68";
      line(points[stroke.atom], stroke.end);
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = "600 12px system-ui";
    for (const [i, p] of points.entries()) {
      const on = m.selection.includes(i);
      ctx.beginPath();
      ctx.arc(...p, on ? 11 : 9, 0, 2 * Math.PI);
      ctx.fillStyle = on ? "#067674" : "#ffffff";
      ctx.fill();
      const s = g.symbols[i];
      ctx.fillStyle = on
        ? "#ffffff"
        : { O: "#c33228", N: "#245cca", H: "#667889", F: "#1a7256", Cl: "#1a7256" }[s] || "#203d56";
      const q = g.charges[i];
      ctx.fillText((g.isotopes[i] || "") + s + (q > 0 ? `+${q}` : q || ""), ...p);
    }
    if (!xy.length) {
      ctx.fillStyle = "#526577";
      ctx.fillText("Click here to start a drawing", w / 2, h / 2);
    }
  }
  const hit2 = (p) => points.findIndex((q) => Math.hypot(q[0] - p[0], q[1] - p[1]) <= 12);
  function state() {
    return {
      graph: blank(),
      cell: null,
      info: emptyReport(),
      constraints: [],
      selection: [],
      target: "",
      operations: null,
      tolerance: 0.1,
      labels: false,
      live: true,
      tab: "Edit",
      mode: "move",
      element: "C",
      order: 1,
      ink: "draw",
      busy: "",
      error: "",
      note: "",
      canUndo: false,
      canRedo: false,
      solvent: "water",
      count: 5,
      thickness: 3,
      seed: 42,
      repeat: [1, 1, 1],
      cif: "",
      kind: "png",
      width: 2048,
      folder: "~",
      source: -1,
    };
  }
  function remember(m) {
    undo.push(snapshot(m));
    if (undo.length > 40) undo.shift();
    redo.length = 0;
    m.canUndo = true;
    m.canRedo = false;
  }
  function setModel(m, result, options) {
    const { graph, cell, note, ...info } = result;
    if (options.remember !== false) remember(m);
    Object.assign(m, {
      graph,
      cell: cell || null,
      info: { ...emptyReport(), ...info },
      selection: options.keepSelection ? m.selection : [],
      operations: null,
      error: "",
      constraints: options.constraints ?? m.constraints,
      note: options.note || note || "",
      target: "",
    });
    if ((m.kind === "cif" && !m.cell) || (m.kind === "torsion" && m.cell)) m.kind = "png";
    if (options.fit) fit(m);
    if (info.field) {
      m.note =
        info.field +
        " · " +
        (info.converged ? "Converged" : "Iteration limit reached") +
        " · Verify before calculation.";
    }
    ready = true;
  }
  return {
    md: state(),
    modelingDraft() {
      return this.md.graph.symbols.length ? snapshot(this.md) : null;
    },
    modelingRecords() {
      const data = this.modelingDraft();
      if (!data) return [];
      if (data.graph.hints) delete data.graph.hints;
      return [
        { label: data.cell ? "Periodic structure" : "Molecular model", kind: "modeling", data },
      ];
    },
    modelingRestore(data) {
      generation++;
      ready = false;
      drag = stroke = null;
      undo.length = redo.length = 0;
      this.md = state();
      if (data?.graph?.symbols?.length) {
        this.md.graph = clone(data.graph);
        this.md.cell = clone(data.cell || null);
        this.md.constraints = clone(data.constraints || []);
      }
    },
    async modelingOpen() {
      const m = this.md;
      drag = stroke = null;
      if (
        !ready &&
        !m.busy &&
        this.ms.loading &&
        !m.graph.symbols.length &&
        !this.ms.g.symbols.length
      ) {
        const token = ++generation;
        m.busy = "loading";
        const until = Date.now() + 2000;
        while (this.ms.loading && !this.ms.g.symbols.length && Date.now() < until) {
          await new Promise((resolve) => setTimeout(resolve, 50));
          if (token !== generation) return;
        }
        m.busy = "";
      }
      if (!ready && !m.busy) {
        if (m.graph.symbols.length)
          await this.modelingRun("inspect", {}, { remember: false, fit: true });
        else if (this.ms.g.symbols.length) await this.modelingUse(false);
        else {
          ready = true;
          m.tab = "Draw";
          m.source = this.ms.rev;
          fit(m);
        }
      }
      this.$nextTick?.(() => this.modelingPaint());
    },
    async modelingUse(save = true) {
      const m = this.md;
      if (m.busy || !this.ms.g.symbols.length) return;
      const revision = this.ms.rev;
      if (
        await this.modelingRun(
          "inspect",
          { graph: clone(this.ms.g), cell: null },
          { remember: save, fit: true, constraints: [] },
        )
      ) {
        m.source = revision;
        m.tab = "Edit";
      }
    },
    modelingApply() {
      const m = this.md,
        b = this.ms;
      if (!m.graph.symbols.length || m.cell || m.busy || b.busy || b.loading || b.saving) return;
      if (
        (m.source !== b.rev || b.assembly) &&
        !window.confirm(
          "Replace the builder graph and clear its assembly layout? Undo is available in the builder.",
        )
      )
        return;
      this.studioCommit(clone(m.graph), {
        fit: true,
        name: "Modeling draft",
        topologyReplaced: true,
      });
      m.source = b.rev;
      this.showPage("sketch");
    },
    async modelingRun(action, extra = {}, options = {}) {
      const m = this.md;
      if (m.busy) return false;
      const token = ++generation;
      drag = stroke = null;
      m.busy = action;
      m.error = m.note = "";
      try {
        let response;
        if (["generate", "remove-h", "add-h"].includes(action)) {
          const next = await this.studioPost("sketch/edit", { graph: m.graph, action });
          response = await this.studioPost("modeling/inspect", { graph: next.graph });
        } else
          response = await this.studioPost(
            `modeling/${action}`,
            action === "cif" ? extra : { ...input(m), ...extra },
          );
        if (token !== generation) return false;
        if (action === "export") {
          m.note = `Saved ${response.files.join(" and ")} in ${response.path}`;
        } else if (response.operations) m.operations = response.operations;
        else setModel(m, response, options);
        this.modelingPaint();
        this.deskChanged?.();
        return true;
      } catch (e) {
        if (token === generation) m.error = e.message;
        return false;
      } finally {
        if (token === generation) m.busy = "";
      }
    },
    modelingReset() {
      const m = this.md;
      if (m.busy) return;
      setModel(m, { graph: blank() }, { fit: true, constraints: [] });
      m.tab = "Draw";
      m.ink = "draw";
      this.modelingPaint();
    },
    async modelingUndo(forward = false) {
      const m = this.md,
        stack = forward ? redo : undo;
      if (m.busy || !stack.length) return;
      const previous = snapshot(m),
        target = stack.at(-1);
      const options = { fit: true, remember: false, constraints: target.constraints };
      if (target.graph.symbols.length) {
        if (!(await this.modelingRun("inspect", input(target), options))) return;
      } else setModel(m, { graph: blank() }, options);
      stack.pop();
      (forward ? undo : redo).push(previous);
      m.canUndo = !!undo.length;
      m.canRedo = !!redo.length;
      this.modelingPaint();
    },
    modelingPaint() {
      if (queued || this.page !== "modeling") return;
      queued = true;
      requestAnimationFrame(() => {
        queued = false;
        const m = this.md,
          canvas = this.$refs?.mdScene;
        if (!canvas || this.page !== "modeling") return;
        const g = drag?.preview || m.graph;
        const annotations = m.constraints.map(({ ids }) => ({
          ...probeValue(g.positions, ids),
          color: "#067674",
        }));
        if (m.selection.length >= 2 && !m.cell)
          annotations.push({ ...probeValue(g.positions, m.selection), color: "#955391" });
        const options = {
          selection: m.selection,
          annotations,
          labels: m.labels,
          axes: true,
          hydrogens: true,
          style: "ball",
          drafting: !!drag,
          freezeScale: !!drag,
        };
        cam.paint(canvas, g, options, this.chemistry);
        if (m.cell && fittingCell) {
          fittingCell = false;
          const { width, height } = canvas.getBoundingClientRect();
          const center = cam.world(width / 2, height / 2);
          const radius = Math.max(
            ...corners(m.cell).map((c) => Math.hypot(...c.map((v, i) => v - center[i]))),
          );
          cam.zoom(Math.min(1, (0.44 * Math.min(width, height)) / (radius * cam.distance)));
          cam.paint(canvas, g, options, this.chemistry);
        }
        if (m.cell) lattice(canvas, m);
        if (m.tab === "Draw") drawSheet(this.$refs.mdDrawing, m);
      });
    },
    modelingView(factor) {
      if (factor) cam.zoom(factor);
      else fit(this.md);
      this.modelingPaint();
    },
    modelingAtoms(ids) {
      return ids.map((i) => this.md.graph.symbols[i] + (i + 1)).join(" – ");
    },
    modelingVector(vector, digits = 3) {
      return vector.map((x) => x.toFixed(digits)).join("  ");
    },
    modelingResidual(item) {
      const p = probeValue(this.md.graph.positions, item.ids);
      if (p.value == null) return "Undefined · Review geometry";
      let delta = p.value - item.target;
      if (item.ids.length === 4) delta = ((delta + 540) % 360) - 180;
      return `Target ${item.target}${p.unit} · Actual ${p.text} · Δ ${delta.toFixed(3)}${p.unit}`;
    },
    modelingCoordinate(axis, raw) {
      const m = this.md,
        graph = clone(m.graph),
        i = m.selection[0];
      if (i == null || !raw.trim() || !Number.isFinite(Number(raw))) return;
      graph.positions[i][axis] = Number(raw);
      return this.modelingRun(
        "inspect",
        { graph },
        { keepSelection: true, note: "Updated Cartesian coordinates without relaxation." },
      );
    },
    modelingMeasure(ids) {
      if (ids.length < 2) return "";
      return probeValue(this.md.graph.positions, ids).text;
    },
    modelingSelect(ids) {
      const m = this.md;
      m.selection = [...ids];
      const value = ids.length >= 2 ? probeValue(m.graph.positions, ids).value : null;
      m.target = value == null ? "" : Number(value.toFixed(4));
      this.modelingPaint();
    },
    modelingPick(i) {
      const ids = this.md.selection;
      this.modelingSelect(
        i == null
          ? []
          : ids.includes(i)
            ? ids.filter((j) => j !== i)
            : ids.length === 4
              ? [i]
              : [...ids, i],
      );
    },
    modelingStart(e) {
      if (this.md.busy || drag || e.button !== 0) return;
      const [x, y] = point(e);
      drag = { ...cam.hit(x, y), id: e.pointerId, x, y, sx: x, sy: y };
      e.currentTarget.setPointerCapture(e.pointerId);
    },
    async modelingLive(handle) {
      if (handle.waiting || handle !== drag) return;
      handle.waiting = true;
      try {
        while (handle === drag && handle.updated) {
          handle.updated = false;
          const result = await this.studioPost("modeling/relax", {
            graph: clone(handle.preview),
            constraints: this.md.constraints,
            pin: handle.atom,
            preview: true,
          });
          if (handle !== drag) break;
          const current = handle.preview.positions[handle.atom];
          handle.preview.positions = result.positions;
          handle.preview.positions[handle.atom] = current;
          this.modelingPaint();
        }
      } catch (e) {
        if (handle === drag) this.md.error = e.message;
      } finally {
        handle.waiting = false;
      }
    },
    modelingMove(e) {
      const h = drag,
        m = this.md;
      if (!h || h.id !== e.pointerId) return;
      const [x, y] = point(e);
      if (!h.active && Math.hypot(x - h.sx, y - h.sy) < 4) return;
      h.active = true;
      if (h.atom != null && m.mode === "move") {
        h.preview ||= clone(m.graph);
        const shift = e.shiftKey ? cam.move(0, 0, h.sy - y) : cam.move(x - h.sx, y - h.sy, 0);
        h.preview.positions[h.atom] = m.graph.positions[h.atom].map((v, i) => v + shift[i]);
        if (m.live && m.info.can_edit && !m.info.implicit && m.graph.symbols.length > 1) {
          h.updated = true;
          this.modelingLive(h);
        }
      } else cam.spin(x - h.x, y - h.y);
      h.x = x;
      h.y = y;
      this.modelingPaint();
    },
    modelingEnd(e) {
      const h = drag,
        m = this.md;
      if (!h || h.id !== e.pointerId) return;
      drag = null;
      this.modelingPaint();
      if (e.type !== "pointerup") return;
      if (h.preview) {
        if (m.live && m.info.can_edit && !m.info.implicit && m.graph.symbols.length > 1)
          return this.modelingRelax(h.atom, h.preview);
        return this.modelingRun(
          "inspect",
          { graph: h.preview },
          { keepSelection: true, note: "Moved the atom without relaxation." },
        );
      }
      if (h.active) return;
      if (h.bond != null) this.modelingSelect(m.graph.bonds[h.bond].slice(0, 2));
      else this.modelingPick(h.atom);
    },
    modelingRelax(pin = null, graph = this.md.graph) {
      return this.modelingRun(
        "relax",
        { graph, pin, constraints: this.md.constraints },
        { keepSelection: true },
      );
    },
    modelingConstrain() {
      const m = this.md,
        ids = m.selection.slice();
      const target = Number(m.target),
        range = { 2: [0.32, 20], 3: [1, 179], 4: [-180, 180] }[ids.length];
      if (
        !range ||
        m.target === "" ||
        m.target == null ||
        !Number.isFinite(target) ||
        target < range[0] ||
        target > range[1]
      ) {
        m.error = "Choose 0.32–20 Å, 1–179° or a dihedral between −180° and 180°.";
        return;
      }
      const remaining = m.constraints.filter(
        (c) => ![ids.join(), ids.slice().reverse().join()].includes(c.ids.join()),
      );
      if (remaining.length >= 12) {
        m.error = "Keep up to 12 targets.";
        return;
      }
      remember(m);
      m.constraints = [...remaining, { ids, target }];
      m.error = "";
      m.note = "Target set. Relax to fit the active constraints.";
      this.modelingSelect([]);
    },
    modelingDrop(i) {
      remember(this.md);
      this.md.constraints.splice(i, 1);
      this.modelingPaint();
    },
    modelingSheet(e) {
      const m = this.md;
      if (m.busy || !m.info.can_edit) return;
      const p = point(e);
      if (e.type === "pointerdown") {
        e.currentTarget.setPointerCapture(e.pointerId);
        stroke = { atom: hit2(p), start: p, id: e.pointerId };
        return;
      }
      const h = stroke;
      if (!h || h.id !== e.pointerId) return;
      if (e.type === "pointermove") {
        h.end = p;
        h.active = Math.hypot(p[0] - h.start[0], p[1] - h.start[1]) > 5;
        this.modelingPaint();
        return;
      }
      stroke = null;
      this.modelingPaint();
      if (e.type !== "pointerup") return;
      const g = clone(m.graph),
        i = h.atom,
        j = hit2(p);
      const edge = g.bonds.findIndex(([a, b]) => {
        const q = points[a],
          r = points[b],
          x = r[0] - q[0],
          y = r[1] - q[1];
        const t = ((p[0] - q[0]) * x + (p[1] - q[1]) * y) / (x * x + y * y || 1);
        return t > 0 && t < 1 && Math.hypot(q[0] + t * x - p[0], q[1] + t * y - p[1]) < 7;
      });
      if (m.ink === "select") {
        if (i < 0 && edge >= 0) this.modelingSelect(g.bonds[edge].slice(0, 2));
        else this.modelingPick(i < 0 ? null : i);
        return;
      }
      if (m.ink === "erase") {
        if (i >= 0) {
          if (g.symbols.length === 1) return this.modelingReset();
          for (const key of ["symbols", "positions", "charges", "isotopes"]) g[key].splice(i, 1);
          const next = (n) => (n > i ? n - 1 : n);
          g.bonds = g.bonds
            .filter(([a, b]) => a !== i && b !== i)
            .map(([a, b, k]) => [next(a), next(b), k]);
        } else if (edge >= 0) g.bonds.splice(edge, 1);
        else return;
      } else if (i >= 0 && !h.active) {
        g.symbols[i] = m.element;
        g.isotopes[i] = g.charges[i] = 0;
      } else if (i >= 0 && j >= 0) {
        if (i === j) return;
        const existing = g.bonds.find(([a, b]) => (i === a && j === b) || (i === b && j === a));
        if (existing) existing[2] = m.order;
        else g.bonds.push([i, j, m.order]);
      } else if (i < 0 && edge >= 0) g.bonds[edge][2] = m.order;
      else {
        const at = g.symbols.length;
        const offset = i < 0 ? [0, 0, 0] : [p[0] - points[i][0], points[i][1] - p[1], 0];
        const radius = (s) => this.chemistry.elements[s]?.[1] || 0.72;
        const length =
          i < 0 ? 0 : (radius(g.symbols[i]) + radius(m.element)) / (Math.hypot(...offset) || 1);
        const coords =
          i < 0
            ? [at ? Math.max(...g.positions.map((v) => v[0])) + 2 : 0, 0, 0]
            : g.positions[i].map((v, k) => v + offset[k] * length);
        g.positions.push(coords);
        g.charges.push(0);
        g.isotopes.push(0);
        g.symbols.push(m.element);
        if (i >= 0) g.bonds.push([i, at, m.order]);
      }
      delete g.hints;
      delete g.multiplicity;
      return this.modelingRun(
        "inspect",
        { graph: g },
        {
          fit: true,
          constraints: [],
          note: "Topology updated. Generate 3D and review stereo, charge, spin and contacts.",
        },
      );
    },
    async modelingFile(e) {
      const m = this.md,
        file = e.target.files?.[0];
      e.target.value = "";
      if (!file) return;
      if (file.size > 524288) {
        m.error = "Use a CIF up to 512 KiB.";
        return;
      }
      try {
        m.cif = await file.text();
        await this.modelingCrystal();
      } catch (err) {
        m.error = err.message;
      }
    },
    modelingCrystal() {
      return this.modelingRun(
        "cif",
        { text: this.md.cif, repeat: this.md.repeat },
        { fit: true, constraints: [] },
      );
    },
    modelingExport() {
      const m = this.md;
      return this.modelingRun("export", {
        kind: m.kind,
        folder: m.folder.trim(),
        confirm: true,
        camera: axes(),
        width: m.width,
        torsion: m.kind === "torsion" ? m.selection : null,
      });
    },
  };
}
