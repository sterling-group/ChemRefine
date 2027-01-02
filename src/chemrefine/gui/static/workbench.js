"use strict";

// Each workspace owns its cameras and history. Large grids and file bodies never
// go through Alpine's reactive dependency graph or into browser storage.
// biome-ignore lint/correctness/noUnusedVariables: called from builder
function moleculeStudio() {
  const copy = (value) => JSON.parse(JSON.stringify(value));
  const empty = () => ({
    symbols: [],
    positions: [],
    charges: [],
    isotopes: [],
    bonds: [],
    connectivity: "explicit",
  });
  const depth = molecularDepth();
  const views = { home: molecularScene(depth), sketch: molecularScene(depth) };
  const undo = [],
    redo = [];
  let gesture = null,
    painting = false,
    reference = null,
    checkTimer,
    importID = 0;
  const snapshot = (m, pins) => ({
    graph: copy(m.g),
    name: m.name,
    example: m.example,
    pins: copy(pins),
    assembly: copy(m.assembly),
  });
  const bound = (stack, item) => {
    stack.push(item);
    if (stack.length > 60) stack.shift();
  };
  const point = (e) => {
    const box = e.currentTarget.getBoundingClientRect();
    return [e.clientX - box.left, e.clientY - box.top];
  };
  const tools = {
    electronic: [
      "States",
      "Choose a multiplicity or local spins. Drag to rotate.",
      "M2 16h8m4 0h8M2 8h8m4 0h8M12 2v20",
    ],
    orbit: [
      "Orbit",
      "Drag to rotate. Click an atom or bond to inspect it.",
      "M4 12a8 8 0 1 0 2-5 M3 3v5h5 M9 12a3 3 0 1 0 6 0 3 3 0 1 0-6 0",
    ],
    draw: [
      "Draw",
      "Click to add an atom. Drag from an atom to make a bond. Click a bond to change its order.",
      "M4 16 16 4l4 4L8 20H4ZM13 7l4 4",
    ],
    move: [
      "Move",
      "Drag an atom to move it. Hold Shift to move in depth.",
      "M3 12h18M6 9l-3 3 3 3M18 9l3 3-3 3M12 3v18M9 6l3-3 3 3M9 18l3 3 3-3",
    ],
    measure: [
      "Measure",
      "Select a bond or pick 2, 3 or 4 atoms for distance, angle or dihedral.",
      "M3 15 15 3l6 6L9 21ZM7 11l2 2M10 8l3 3M13 5l2 2",
    ],
    catalyst: [
      "Catalyst",
      "Pick numbered sites in donor order. Drag to rotate the coordination sphere.",
      "M12 2 3 7v10l9 5 9-5V7ZM3 7l9 5 9-5M12 12v10M12 2v10l-9 5m9-5 9 5",
    ],
    fragment: [
      "Fragments",
      "Select a hydrogen or its parent. Drag to inspect the proposed attachment.",
      "M12 2 4 7v10l8 5 8-5V7ZM12 7v10M7 12h10",
    ],
    torsion: [
      "Torsion",
      "Pick a central bond or four connected atoms in order. Drag to orbit.",
      "M3 16l5-5 8 2 5-5M9 5a8 8 0 0 1 9 4M8 19a8 8 0 0 0 9-2M5 8l4-3-1-4",
    ],
    erase: [
      "Erase",
      "Click an atom or bond to remove it. Undo restores the previous geometry.",
      "M3 14 14 3l7 7-10 10H9ZM7 10l7 7M9 20h12",
    ],
  };
  function resetCamera(g) {
    for (const camera of Object.values(views)) camera.fit(g);
  }
  return {
    ...frontierStudio(),
    ...designStudio(),
    ...catalystStudio(),
    ...electronicStudio(),
    ms: {
      assembly: null,
      g: empty(),
      rev: 0,
      initial: false,
      loading: false,
      name: "New molecule",
      example: false,
      style: "ball",
      labels: false,
      hydrogens: true,
      selection: [],
      bond: null,
      hover: null,
      tool: "orbit",
      tools,
      element: "C",
      order: 1,
      canUndo: false,
      canRedo: false,
      report: null,
      error: "",
      message: "",
      busy: false,
      smiles: "",
      folder: "~",
      saving: false,
      palette: ["H", "C", "N", "O", "F", "P", "S", "Cl", "Br"],
    },
    async studioPost(route, body) {
      let reason = "";
      const reply = await this.api("POST", "/api/" + route, body, {
        quiet: true,
        onFailure: (e) => {
          reason = e.error;
        },
      });
      if (!reply)
        throw new Error(
          reason || "Couldn’t reach the local workspace. Reopen ChemRefine and try again.",
        );
      return reply;
    },
    openWorkbench() {
      if (!this.ms.initial && !this.ms.loading) this.studioExample();
      this.$nextTick?.(() => this.studioPaint());
    },
    studioLeave() {
      this.elHalt();
      gesture = null;
      this.stopTour();
      this.ds.wide = false;
      this.ms.hover = null;
    },
    async studioExample() {
      const m = this.ms;
      if (m.loading || m.busy || m.saving || this.fo.busy) return;
      m.loading = true;
      m.error = "";
      const rev = m.rev;
      try {
        reference ||= await this.studioPost("reference", {});
        if (m.rev !== rev) return;
        if (!m.example) {
          this.studioCommit(copy(reference.graph), {
            name: "Nicotinamide",
            example: true,
            remember: m.initial,
            fit: true,
          });
        }
        await this.frontierAnalyze(
          reference.result.table,
          "Nicotinamide",
          "ha",
          "example",
          reference.result,
        );
      } catch (e) {
        m.error = e.message;
      } finally {
        m.loading = false;
        m.initial = true;
      }
    },
    studioPaint() {
      if (!views[this.page] || painting) return;
      painting = true;
      const paint = () => {
        painting = false;
        const m = this.ms,
          cam = views[this.page];
        if (!cam) return;
        const canvas = this.page === "home" ? this.$refs?.studioHome : this.$refs?.studioSketch;
        if (!canvas) return;
        const active = gesture?.page === this.page ? gesture : null;
        const graph = active?.preview || this.designView();
        const opts = this.studioOptions(graph);
        opts.hover = m.hover;
        opts.freezeScale = !!active;
        opts.drafting = !!active?.drag || this.ds.playing;
        cam.paint(canvas, graph, opts, this.chemistry, active?.line);
      };
      if (typeof requestAnimationFrame === "function") requestAnimationFrame(paint);
      else paint();
    },
    studioOptions(graph) {
      const m = this.ms,
        d = this.ds;
      const tool = this.page === "home" && m.tool !== "measure" ? "orbit" : m.tool;
      let selection = m.selection;
      if (tool === "torsion") selection = d.ids;
      if (tool === "fragment")
        selection = d.placement ? [d.placement.placement.site] : d.site == null ? [] : [d.site];
      const annotations = this.probeList(graph);
      return {
        style: m.style,
        hydrogens: m.hydrogens,
        labels: m.labels,
        axes: d.axes,
        annotations,
        selection,
        tool,
        bond: m.bond,
        newAtoms: tool === "fragment" ? d.placement?.placement.added : null,
        ...this.metalRepresentation(),
        ...this.elScene(),
      };
    },
    studioWide() {
      this.ds.wide = !this.ds.wide;
      this.$nextTick(() => this.studioPaint());
    },
    studioAlign(axis) {
      views[this.page]?.align(this.designView(), axis);
      this.studioPaint();
    },
    studioFrame(graph, reset = false) {
      views.sketch.fit(graph, reset);
      this.studioPaint();
    },
    metalFrame(reset = true) {
      views.sketch.coordination(this.metalGraph(), reset, this.ct.shell);
      this.studioPaint();
    },
    async studioCapture() {
      const d = this.ds,
        m = this.ms;
      if (
        d.printing ||
        !this.designView().symbols.length ||
        d.waiting ||
        d.pointBusy ||
        this.ct.busy
      )
        return;
      this.stopTour();
      const graph = this.designView(),
        opts = this.studioOptions(graph);
      const box = (
        this.page === "home" ? this.$refs.studioHome : this.$refs.studioSketch
      ).getBoundingClientRect();
      const canvas = document.createElement("canvas");
      const camera = views[this.page];
      d.output = "Rendering…";
      d.printing = true;
      const rev = m.rev;
      try {
        camera.paint(
          canvas,
          graph,
          { ...opts, box, resolution: d.edge / Math.max(box.width, box.height), paper: d.paper },
          this.chemistry,
        );
        const { width, height } = canvas;
        const rgba = this.visualPixels(canvas);
        const result = await this.studioPost("scene/export", {
          graph,
          style: m.style,
          hydrogens: m.hydrogens,
          labels: opts.labels,
          shell_only: !!opts.shellOnly,
          probes: opts.annotations.map((p) => p.ids),
          preview: this.designPreview(),
          folder: m.folder,
          confirm: true,
          width,
          height,
          rgba,
        });
        if (rev === m.rev)
          d.output = "Saved " + width + " × " + height + " PNG and measurements in " + result.path;
      } catch (e) {
        if (m.rev === rev) d.output = e.message;
      } finally {
        canvas.width = 1;
        d.printing = false;
        this.studioPaint();
      }
    },
    studioTrack() {
      views.sketch.track(
        this.ms.g,
        this.ds.ids,
        this.ds.scan?.points.map((p) => p.positions) || [],
      );
    },
    studioFit() {
      if (this.page === "sketch" && this.ms.tool === "catalyst" && !this.ct.picking)
        this.metalFrame();
      else if (this.page === "sketch" && this.ms.tool === "torsion" && this.ds.ids.length === 4)
        this.studioTrack();
      else if (this.ms.assembly) views[this.page]?.coordination(this.ms.g);
      else views[this.page]?.fit(this.designView());
      this.studioPaint();
    },
    studioZoom(factor) {
      views[this.page]?.zoom(factor);
      this.studioPaint();
    },
    studioTool(tool) {
      const m = this.ms;
      if (tool === m.tool && tool !== "measure") return;
      if (this.complexMetal() && ["draw", "erase", "torsion", "fragment"].includes(tool)) {
        m.error =
          "Edit organic groups on the free ligand. Use Catalyst to change the coordination sphere.";
        return;
      }
      if (m.tool === "catalyst") this.metalExit();
      if (m.tool === "electronic") this.elHalt();
      gesture = null;
      this.designPickTool(tool);
      m.tool = tool;
      if (tool === "catalyst") this.metalEnter();
      if (tool === "electronic") this.elEnter();
      m.hover = m.bond = null;
      this.studioPaint();
    },
    studioFormula() {
      const f = this.ms.report?.formula || "";
      const suffix = f.match(/([+-])(\d*)$/);
      const root = suffix ? f.slice(0, -suffix[0].length) : f;
      return (
        root.replace(/[0-9]/g, (n) => "₀₁₂₃₄₅₆₇₈₉"[+n]) +
        (suffix
          ? suffix[2].replace(/\d/g, (n) => "⁰¹²³⁴⁵⁶⁷⁸⁹"[+n]) + (suffix[1] === "+" ? "⁺" : "⁻")
          : "")
      );
    },
    studioLabel(i) {
      return (this.ms.g.symbols[i] || "") + (i + 1);
    },
    studioSelected() {
      const m = this.ms;
      return m.selection.length === 1 ? m.selection[0] : null;
    },
    studioPick(i) {
      const m = this.ms;
      if (this.page === "sketch" && m.tool === "fragment") {
        this.fragmentSite(i);
        return;
      }
      if (this.page === "sketch" && m.tool === "torsion") {
        this.torsionPick(i);
        return;
      }
      m.bond = null;
      if (i == null) m.selection = [];
      else if (m.tool !== "measure") m.selection = [i];
      else if (m.selection.includes(i)) m.selection = m.selection.filter((n) => n !== i);
      else if (m.selection.length === 4) m.selection = [i];
      else m.selection.push(i);
      this.studioPaint();
    },
    studioMeasure() {
      const m = this.ms;
      const indices = m.g.bonds[m.bond]?.slice(0, 2) || m.selection;
      return this.measureAtoms(indices.map((i) => m.g.positions[i]));
    },
    // Isolate the fragment across the selected edge. Rings have no movable side.
    studioFragment() {
      const m = this.ms,
        edge = m.g.bonds[m.bond];
      if (!edge) return [];
      const [start, end] = edge;
      const neighbours = m.g.symbols.map(() => []);
      m.g.bonds.forEach(([i, j], id) => {
        if (id === m.bond) return;
        neighbours[i].push(j);
        neighbours[j].push(i);
      });
      const group = new Set([end]);
      for (const node of group) {
        for (const next of neighbours[node]) {
          if (next === start) return [];
          group.add(next);
        }
      }
      return [...group];
    },
    studioLength(value) {
      const m = this.ms,
        side = this.studioFragment();
      if (!side.length || !(value >= 0.32 && value <= 25)) return;
      const g = copy(m.g),
        [a, b] = g.bonds[m.bond];
      const delta = g.positions[b].map((x, k) => x - g.positions[a][k]);
      const length = Math.hypot(...delta);
      if (length < 1e-8) {
        m.error = "Separate overlapping atoms before adjusting the length.";
        return;
      }
      for (const i of side)
        g.positions[i] = g.positions[i].map((x, k) => x + delta[k] * (value / length - 1));
      this.studioCommit(g, { bond: m.bond });
    },
    studioDown(e) {
      const m = this.ms;
      if (gesture || !e.isPrimary || e.button > 1) return;
      const [x, y] = point(e),
        cam = views[this.page],
        on = cam.hit(x, y);
      const tool =
        e.altKey || e.button === 1
          ? "pan"
          : (this.page === "home" && m.tool !== "measure") || m.busy || m.loading || m.saving
            ? "orbit"
            : m.tool;
      gesture = {
        ...on,
        rev: m.rev,
        tool,
        page: this.page,
        id: e.pointerId,
        x,
        y,
        sx: x,
        sy: y,
        drag: false,
      };
      e.currentTarget.setPointerCapture(e.pointerId);
      e.currentTarget.focus({ preventScroll: true });
    },
    studioMove(e) {
      const cam = views[this.page],
        m = this.ms;
      if (!cam) return;
      const [x, y] = point(e),
        g = gesture;
      if (!g) {
        const i = e.type === "pointerleave" ? null : (cam.hit(x, y).atom ?? null);
        if (m.hover !== i) {
          m.hover = i;
          this.studioPaint();
        }
        return;
      }
      if (g.id !== e.pointerId || g.page !== this.page) return;
      if (!g.drag && Math.hypot(x - g.sx, y - g.sy) < 4) return;
      g.drag = true;
      if (g.tool === "pan") cam.pan(x - g.x, y - g.y);
      else if (g.tool === "move" && g.atom != null) {
        g.preview ||= copy(m.g);
        const shift = e.shiftKey ? cam.move(0, 0, g.sy - y) : cam.move(x - g.sx, y - g.sy, 0);
        g.preview.positions[g.atom] = m.g.positions[g.atom].map((p, j) => p + shift[j]);
      } else if (g.tool === "draw" && g.atom != null) {
        g.line = { from: g.atom, x, y };
        m.hover = cam.hit(x, y).atom ?? null;
      } else cam.spin(x - g.x, y - g.y);
      g.x = x;
      g.y = y;
      this.studioPaint();
    },
    studioUp(e) {
      const g = gesture,
        m = this.ms;
      if (!g || e.pointerId !== g.id) return;
      gesture = null;
      this.studioPaint();
      if (e.type !== "pointerup" || g.rev !== m.rev || g.page !== this.page || g.tool === "pan")
        return;
      if (g.preview) {
        this.studioCommit(g.preview, { select: g.atom });
        return;
      }
      if (g.drag && !g.line) return;
      if (g.tool === "electronic") {
        this.elPick(g.atom);
        return;
      }
      if (g.tool === "catalyst") {
        this.metalHit(g);
        return;
      }
      if (g.contact) {
        if (this.page === "sketch" && m.tool !== "measure") this.studioTool("measure");
        m.selection = g.contact;
        m.bond = null;
        return;
      }
      if (g.tool === "draw") {
        if (g.bond != null) this.studioOrder(g.bond, m.order);
        else if (g.atom != null && !g.drag) this.studioPick(g.atom);
        else {
          const cam = views[this.page],
            [x, y] = point(e),
            target = cam.hit(x, y).atom;
          if (g.atom != null && target != null) this.studioJoin(g.atom, target);
          else this.studioAdd(cam.world(x, y, m.g.positions[g.atom]), g.atom);
        }
      } else if (g.tool === "erase") this.studioErase(g.atom, g.bond);
      else if (g.tool === "fragment") {
        const placement = this.ds.placement?.placement;
        const i = placement ? placement.mapping.indexOf(g.atom) : g.atom;
        if (i !== -1) this.fragmentSite(i);
      } else if (g.tool === "torsion" && g.bond != null) this.torsionBond(g.bond);
      else if (g.tool === "measure" && g.bond != null) m.selection = m.g.bonds[g.bond].slice(0, 2);
      else if (g.bond != null && g.tool !== "measure") {
        m.bond = g.bond;
        m.selection = [];
      } else this.studioPick(g.atom);
    },
    studioKeys(e) {
      const m = this.ms;
      if (e.key === "Escape") {
        if (this.ds.wide) {
          this.studioWide();
          return;
        }
        gesture = null;
        this.studioPick(null);
        return;
      }
      if (e.key === "Delete" || e.key === "Backspace") {
        if (
          this.page === "sketch" &&
          !this.complexMetal() &&
          !["torsion", "fragment", "catalyst", "electronic"].includes(m.tool)
        )
          this.studioErase(this.studioSelected(), m.bond);
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z" && this.page === "sketch")
        this.studioUndo(e.shiftKey);
      else if (e.key === "+" || e.key === "=" || e.key === "-")
        this.studioZoom(e.key === "-" ? 0.86 : 1.16);
      else if (e.key === "Home") this.studioFit();
      else if (e.key.startsWith("Arrow")) {
        views[this.page]?.spin(
          { ArrowLeft: -13, ArrowRight: 13 }[e.key] || 0,
          { ArrowUp: -13, ArrowDown: 13 }[e.key] || 0,
        );
        this.studioPaint();
      } else return;
      e.preventDefault();
    },
    studioTopology(graph) {
      delete graph.hints;
      if (graph.connectivity === "none" && graph.bonds.length) graph.connectivity = "inferred";
      if (!graph.symbols.length) graph.connectivity = "explicit";
    },
    studioCommit(graph, opts = {}) {
      const m = this.ms;
      if (m.busy || m.saving) return;
      clearTimeout(checkTimer);
      gesture = null;
      if (opts.remember !== false) {
        bound(undo, snapshot(m, this.ds.pins));
        redo.length = 0;
      }
      this.elReset();
      this.designReset(
        opts.fit || opts.topologyReplaced || m.g.symbols.length !== graph.symbols.length,
      );
      if (opts.pins) this.ds.pins = opts.pins;
      this.metalReset();
      if (m.tool === "catalyst" && !opts.stayMetal && !opts.assembly) m.tool = "orbit";
      if (["torsion", "fragment"].includes(m.tool)) m.tool = "orbit";
      if (opts.topology) this.studioTopology(graph);
      m.rev++;
      importID++;
      Object.assign(m, {
        g: graph,
        assembly: opts.assembly || null,
        initial: true,
        example: !!opts.example,
        name: opts.name || "Edited structure",
        report: opts.report || null,
        selection: opts.select != null ? [opts.select] : [],
        bond: opts.bond ?? null,
        hover: null,
        canUndo: !!undo.length,
        canRedo: !!redo.length,
        error: "",
        message: "",
      });
      this.frontierInvalidate();
      if (m.tool === "electronic") this.elDefaults();
      if (m.tool === "catalyst" && m.assembly) {
        this.metalState();
        this.ct.tab = this.metalFree().length ? "ligand" : "inspect";
      }
      this.fo.multiplicity = 1;
      if (opts.fit || !graph.symbols.length) resetCamera(graph);
      else views.home.fit(graph);
      if (m.assembly) views.home.coordination(graph);
      if (m.tool === "catalyst" && m.assembly) this.metalFrame(!!opts.fit);
      if (!opts.report && graph.symbols.length)
        checkTimer = setTimeout(() => this.studioCheck(), 110);
      this.studioPaint();
    },
    studioUndo(forward = false) {
      const stack = forward ? redo : undo,
        m = this.ms;
      if (!stack.length || m.loading || m.busy || m.saving) return;
      bound(forward ? undo : redo, snapshot(m, this.ds.pins));
      const old = stack.pop();
      this.studioCommit(old.graph, { ...old, fit: true, remember: false });
      if (old.example && reference)
        this.frontierAnalyze(
          reference.result.table,
          "Nicotinamide",
          "ha",
          "example",
          reference.result,
        );
    },
    studioNew() {
      if (this.ms.busy || this.ms.saving || this.ms.loading) return;
      this.studioCommit(empty(), { fit: true, name: "New molecule" });
      Object.assign(this.ms, { hydrogens: true, style: "ball", order: 1, element: "C" });
      this.studioTool("draw");
      if (this.page !== "sketch") this.showPage("sketch");
    },
    studioAdd(pos, from) {
      const m = this.ms,
        g = copy(m.g);
      if (g.symbols.length >= 256) {
        m.error = "The builder holds up to 256 atoms.";
        return;
      }
      const i = g.symbols.length;
      g.symbols.push(m.element);
      g.positions.push(pos);
      g.charges.push(0);
      g.isotopes.push(0);
      if (from != null) g.bonds.push([from, i, m.order]);
      if (m.element === "H") m.hydrogens = true;
      this.studioCommit(g, { topology: true, select: i });
    },
    studioJoin(i, j) {
      if (i === j) return;
      const m = this.ms,
        g = copy(m.g);
      const found = g.bonds.findIndex(([a, b]) => (a === i && b === j) || (b === i && a === j));
      if (found !== -1) {
        this.studioOrder(found, m.order);
        return;
      }
      g.bonds.push([i, j, m.order]);
      this.studioCommit(g, { topology: true, bond: g.bonds.length - 1 });
    },
    studioOrder(i, order) {
      const g = copy(this.ms.g);
      if (!g.bonds[i]) return;
      if (g.bonds[i][2] === order) {
        this.ms.bond = i;
        this.ms.selection = [];
        this.studioPaint();
        return;
      }
      g.bonds[i][2] = order;
      this.studioCommit(g, { topology: true, bond: i });
    },
    studioErase(i, bond) {
      if (this.complexMetal()) return;
      const g = copy(this.ms.g);
      if (i != null) {
        for (const col of ["symbols", "positions", "isotopes", "charges"]) g[col].splice(i, 1);
        const renumber = (j) => (j > i ? j - 1 : j);
        g.bonds = g.bonds
          .filter(([a, b]) => a !== i && b !== i)
          .map(([a, b, k]) => [renumber(a), renumber(b), k]);
      } else if (bond != null) g.bonds.splice(bond, 1);
      else return;
      this.studioCommit(g, { topology: true });
    },
    studioChange(key, val) {
      const i = this.studioSelected(),
        g = copy(this.ms.g);
      if (i == null || val === "") return;
      if (key === "element") {
        if (g.symbols[i] === val) return;
        g.symbols[i] = val;
        g.isotopes[i] = 0;
      } else if (key === "charge") {
        if (!Number.isInteger(+val) || Math.abs(+val) > 8) return;
        g.charges[i] = +val;
      } else if (!Number.isFinite(+val) || Math.abs(+val) > 10000) return;
      else g.positions[i][key] = +val;
      this.studioCommit(g, { topology: typeof key === "string", select: i });
    },
    studioVerify() {
      if (
        window.confirm(
          "I have checked every bond order and formal charge. Use these connections for chemical operations?",
        )
      )
        this.studioCommit({ ...copy(this.ms.g), connectivity: "explicit" }, { name: this.ms.name });
    },
    async studioCheck() {
      const m = this.ms,
        rev = m.rev;
      if (!m.g.symbols.length || m.busy) return;
      try {
        const value = await this.studioPost("sketch/edit", { action: "inspect", graph: m.g });
        if (rev === m.rev && !m.busy) m.report = value;
      } catch (e) {
        if (rev === m.rev && !m.busy) m.error = e.message;
      }
    },
    async studioTransform(action, format = "", text = "", name = "") {
      const m = this.ms;
      if (m.loading || m.busy || m.saving) return;
      m.error = m.message = "";
      m.busy = true;
      const rev = m.rev;
      try {
        const value =
          action === "import"
            ? await this.studioPost("sketch/import", { text, format })
            : await this.studioPost("sketch/edit", { action, graph: m.g });
        if (rev !== m.rev) return;
        m.busy = false;
        this.studioCommit(value.graph, {
          name: name || (m.example ? "Edited structure" : m.name),
          report: value,
          pins: action === "clean" ? copy(this.ds.pins) : [],
          fit: true,
        });
        this.studioTool("orbit");
        m.hydrogens = true;
        m.message = value.force_field ? "Relaxed with " + value.force_field + "." : "";
      } catch (e) {
        m.error = e.message;
      } finally {
        m.busy = false;
      }
    },
    async studioFile(file) {
      if (!file) return;
      const id = ++importID;
      if (file.size > 4 * 1024 ** 2) {
        this.ms.error = "Choose a structure smaller than 4 MiB.";
        return;
      }
      try {
        const text = await file.text();
        if (id === importID)
          await this.studioTransform(
            "import",
            file.name.split(".").pop().toLowerCase(),
            text,
            file.name.slice(0, 50),
          );
      } catch {
        this.ms.error = "Could not read the structure.";
      }
    },
    async studioSave() {
      const m = this.ms;
      if (m.saving || m.busy || this.designPreview() || !m.report?.approval) return;
      m.saving = true;
      m.message = m.error = "";
      try {
        const reply = await this.studioPost("sketch/export", {
          graph: m.report.graph,
          approval: m.report.approval,
          folder: m.folder,
          confirm: true,
        });
        m.message = "Saved " + reply.files.length + " files in " + reply.path;
      } catch (e) {
        m.error = e.message;
      } finally {
        m.saving = false;
      }
    },
    studioFromFrame() {
      const f = this.currentFrame(),
        m = this.ms;
      if (!f || m.busy || m.loading || m.saving) return;
      if (f.symbols.length > 256) {
        this.molecule.error = "The builder holds up to 256 atoms.";
        return;
      }
      const zeros = f.symbols.map(() => 0);
      this.studioCommit(
        {
          ...empty(),
          symbols: copy(f.symbols),
          positions: copy(f.positions),
          charges: zeros,
          isotopes: zeros.slice(),
          connectivity: "none",
        },
        { name: "Frame " + (this.molecule.index + 1), fit: true },
      );
      this.studioTool("orbit");
      m.hydrogens = true;
      m.message =
        "Coordinates only. Assign formal charges and check bonds. Source charge " +
        f.charge +
        ", multiplicity " +
        f.multiplicity +
        ".";
      this.showPage("sketch");
    },
    async studioSend() {
      const m = this.ms;
      if (!this.metalCanSend()) {
        m.error = this.designPreview()
          ? "Finish the preview before copying the structure."
          : "Set a spin multiplicity in Catalyst before copying to Molecules.";
        return;
      }
      if (!m.report?.approval || m.report.implicit_h || this.molecule.busy) return;
      if (
        this.molecule.frames.length &&
        !window.confirm(
          "Replace all frames in Molecules with these coordinates? The 3D builder keeps the bond graph.",
        )
      )
        return;
      const electrons =
        m.g.symbols.reduce((t, s) => t + this.chemistry.elements[s][0], 0) - m.report.charge;
      const frame = {
        symbols: copy(m.g.symbols),
        positions: copy(m.g.positions),
        charge: m.report.charge,
        multiplicity: m.g.multiplicity ?? (electrons % 2 ? 2 : 1),
      };
      await this.showPage("molecules");
      if (this.page === "molecules") {
        this.acceptFrames([frame], m.name);
        this.molecule.message =
          m.g.multiplicity != null
            ? "Coordinates, charge and declared multiplicity copied. Bond data stays in the builder."
            : "Coordinates and total charge copied. Check the suggested spin multiplicity before use.";
      }
    },
  };
}

function frontierStudio() {
  let pendingImport = false;
  let ticket = 0,
    fileID = 0,
    spec = null,
    calculation = null,
    reviewed = null;
  const label = (c) => c.method + " / " + c.basis;
  const state = () => ({
    result: null,
    approval: "",
    image: "",
    spots: [],
    source: "",
    description: "",
    spin: 0,
    index: null,
    error: "",
    message: "",
    review: null,
    busy: "",
  });
  return {
    fo: {
      ...state(),
      mode: "calculate",
      text: "",
      title: "Frontier orbitals",
      unit: "ev",
      window: 4,
      folder: "~",
      method: "PBE",
      basis: "def2-SVP",
      multiplicity: 1,
      filename: "",
      pins: [],
    },
    frontierInvalidate() {
      pendingImport = false;
      ticket++;
      spec = calculation = reviewed = null;
      Object.assign(this.fo, state());
    },
    frontierChannel() {
      return this.fo.result?.channels[this.fo.spin] || null;
    },
    frontierChoice() {
      const f = this.fo;
      return this.frontierChannel()?.levels.find((v) => v.index === f.index);
    },
    frontierPick(spin, idx = null) {
      const f = this.fo;
      f.spin = f.result.channels.findIndex((c) => c.spin === spin);
      const c = this.frontierChannel();
      f.index = idx ?? c.homo?.index ?? c.levels[0].index;
    },
    frontierRows() {
      const c = this.frontierChannel();
      if (!c) return [];
      const full = c.spin === "restricted" ? 2 : 1,
        n = this.fo.result.window;
      let i = c.levels.findIndex((v) => v.occupation < full);
      if (i === -1) i = c.count;
      return c.levels.slice(Math.max(0, i - n), i + n).reverse();
    },
    frontierGap(value, digits = 3) {
      return !Number.isFinite(value)
        ? "—"
        : value !== 0 && Math.abs(value) < 10 ** -digits
          ? value.toExponential(2)
          : value.toFixed(digits);
    },
    frontierName() {
      const f = this.fo;
      return f.result?.title + (f.description ? " · " + f.description : "");
    },
    frontierPin() {
      const c = this.frontierChannel(),
        f = this.fo;
      if (c?.gap_ev == null) return;
      const row = {
        id: f.result.source_sha256 + "-" + c.spin + "-" + this.frontierName(),
        name: this.frontierName(),
        spin: c.spin,
        gap: c.gap_ev,
      };
      f.pins = [row, ...f.pins.filter((r) => r.id !== row.id)].slice(0, 6);
    },
    async frontierAnalyze(text, title, unit, source, calc = null) {
      const f = this.fo;
      this.frontierInvalidate();
      const id = ticket,
        body = { text, title: title.trim(), unit, window: f.window };
      if (calc?.provenance) body.provenance = calc.provenance;
      f.busy = "Reading energy levels…";
      pendingImport = source === "import";
      try {
        const reply = await this.studioPost("frontier/analyze", body);
        if (id !== ticket) return;
        spec = body;
        calculation = calc;
        Object.assign(f, reply, { source, description: calc ? label(calc) : reply.result.source });
        this.frontierPick(f.result.channels[0].spin);
      } catch (e) {
        if (id === ticket) f.error = e.message;
      } finally {
        if (id === ticket) f.busy = "";
      }
    },
    frontierRefresh() {
      if (spec && !this.fo.busy)
        this.frontierAnalyze(spec.text, spec.title, spec.unit, this.fo.source, calculation);
    },
    frontierInput() {
      fileID++;
      this.fo.filename = "";
      if (pendingImport || this.fo.source === "import") this.frontierInvalidate();
    },
    async frontierFile(file) {
      if (!file) return;
      this.frontierInput();
      const f = this.fo,
        id = fileID;
      f.text = "";
      if (file.size > 8 * 1024 ** 2) {
        f.error = "Choose a table or output up to 8 MiB.";
        return;
      }
      try {
        const text = await file.text();
        if (id !== fileID) return;
        f.text = text;
        f.filename = file.name;
        f.title = file.name.replace(/\.[^.]+$/, "").slice(0, 50) || "Frontier orbitals";
        f.error = "";
      } catch {
        if (id === fileID) f.error = "Could not read the selected file.";
      }
    },
    frontierCanRun() {
      const m = this.ms;
      return (
        !!m.report?.approval &&
        !m.report.implicit_h &&
        m.g.symbols.length <= 24 &&
        !this.complexMetal() &&
        !m.loading &&
        !m.busy
      );
    },
    frontierSpec() {
      const m = this.ms,
        f = this.fo;
      return {
        symbols: m.g.symbols,
        positions: m.g.positions,
        charge: m.report?.charge,
        multiplicity: f.multiplicity,
        method: f.method,
        basis: f.basis,
      };
    },
    async frontierRun(run) {
      const f = this.fo;
      if (f.busy || !this.frontierCanRun()) return;
      const body = this.frontierSpec(),
        key = JSON.stringify(body);
      const approval = f.review?.approval;
      f.review = null;
      f.error = f.message = "";
      if (run && (!approval || reviewed !== key)) {
        f.error = "Review these settings again.";
        return;
      }
      const id = ++ticket;
      f.busy = run ? "Solving orbitals on this computer…" : "Checking the local engine…";
      try {
        if (!run) {
          const reply = await this.studioPost("orbital-run/review", body);
          if (id === ticket && key === JSON.stringify(this.frontierSpec())) {
            f.review = reply;
            reviewed = key;
          }
          return;
        }
        const calc = await this.studioPost("orbital-run/run", { ...body, approval, confirm: true });
        if (id !== ticket) return;
        const name = (this.ms.name + " · " + this.ms.report.formula).slice(0, 50);
        await this.frontierAnalyze(calc.table, name, "ha", "local", calc);
      } catch (e) {
        if (id === ticket) f.error = e.message;
      } finally {
        if (id === ticket) f.busy = "";
      }
    },
    frontierMeta() {
      return calculation
        ? calculation.engine +
            " " +
            calculation.engine_version +
            " · " +
            calculation.electrons +
            " electrons · multiplicity " +
            calculation.multiplicity +
            " · " +
            calculation.energy_hartree.toFixed(7) +
            " Ha"
        : "";
    },
    async frontierLabCube(spin, role) {
      if (!calculation || !["homo", "lumo"].includes(role)) return "";
      return this.fo.source === "example"
        ? (await this.studioPost("reference", { role })).cube
        : calculation.channels.find((v) => v.spin === spin)?.cubes?.[role];
    },
    async frontierCube(role) {
      const f = this.fo;
      if (f.busy || !calculation || this.visuals.busy || this.visuals.saving) return;
      const id = ++ticket,
        page = this.page,
        c = this.frontierChannel();
      f.busy = "Opening signed surface…";
      f.error = "";
      try {
        const text = await this.frontierLabCube(c.spin, role);
        if (id !== ticket || this.page !== page || this.frontierChannel()?.spin !== c.spin) return;
        if (!text) throw new Error("This level has no signed orbital grid.");
        const origin = f.source === "example" ? "Example" : "Local";
        const label = [
          origin,
          f.result.title,
          f.description,
          c.spin,
          "MO " + c[role].index,
          this.frontierGap(c[role].energy_ev) + " eV",
        ].join(" · ");
        await this.visualLinked(role, [f.result.title, c.spin, role].join("-") + ".cube", text, {
          kind: role,
          label,
          approval: f.approval,
        });
      } catch (e) {
        if (id === ticket) f.error = e.message;
      } finally {
        if (id === ticket) f.busy = "";
      }
    },
    async frontierSave() {
      const f = this.fo;
      if (f.busy || !spec || !f.approval) return;
      const id = ++ticket;
      f.busy = "Exporting figures…";
      f.error = f.message = "";
      try {
        const result = await this.studioPost("frontier/export", {
          spec,
          approval: f.approval,
          folder: f.folder,
          confirm: true,
        });
        if (id === ticket) f.message = "Saved " + result.files.length + " files in " + result.path;
      } catch (e) {
        if (id === ticket) f.error = e.message;
      } finally {
        if (id === ticket) f.busy = "";
      }
    },
  };
}
