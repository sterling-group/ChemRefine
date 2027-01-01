"use strict";

// All measurements use Angstrom coordinates, never projected pixels. The sign
// convention follows the right-handed rotation of D around the B → C vector.
function probeValue(positions, ids) {
  const [a, b, c, d] = ids.map((i) => positions[i]);
  const diff = (x, y) => x.map((q, i) => q - y[i]);
  const dot = (x, y) => x.reduce((s, q, i) => s + q * y[i], 0);
  const cross = ([i, j, k], [x, y, z]) => [j * z - k * y, k * x - i * z, i * y - j * x];
  const norm = (p) => Math.hypot(...p);
  const out = (kind, value, unit, other = "") => ({
    ids,
    kind,
    value,
    unit,
    other,
    text:
      value == null
        ? "Undefined"
        : value.toFixed(unit === "Å" ? 4 : 2) + (unit === "Å" ? " Å" : "°"),
  });
  const u = diff(a, b);
  if (!c) return out("Distance", norm(u), "Å", (norm(u) * 100).toFixed(2) + " pm");
  const v = diff(c, b),
    n = cross(u, v);
  if (!d)
    return out(
      "Angle",
      norm(u) * norm(v) > 1e-10 ? (Math.atan2(norm(n), dot(u, v)) * 180) / Math.PI : null,
      "°",
      "End to end " + norm(diff(c, a)).toFixed(4) + " Å",
    );
  const m = cross(diff(d, c), v);
  if (norm(n) * norm(m) < 1e-10) return out("Dihedral", null, "°");
  const angle = (Math.atan2(dot(cross(n, m), v) / norm(v), dot(n, m)) * 180) / Math.PI;
  return out(
    "Dihedral",
    angle,
    "°",
    "D to ABC plane " + (Math.abs(dot(n, diff(d, a))) / norm(n)).toFixed(4) + " Å",
  );
}

// Split at the proposed axis, keeping the entire D fragment rigid. The server
// validates the full quartet and computes energies independently of this preview.
function rotationSide(graph, b, c) {
  const adj = graph.symbols.map(() => []);
  let found = false;
  for (const [i, j, order] of graph.bonds) {
    if ((i === b && j === c) || (i === c && j === b)) {
      found = order === 1;
      continue;
    }
    adj[i].push(j);
    adj[j].push(i);
  }
  if (!found) return [];
  const side = new Set([c]);
  for (const i of side)
    for (const j of adj[i]) {
      if (j === b) return [];
      side.add(j);
    }
  return [...side];
}
function bondTargets(graph) {
  const neighbours = graph.symbols.map(() => []);
  for (const [i, j] of graph.bonds) {
    neighbours[i].push(j);
    neighbours[j].push(i);
  }
  const heavy = (i) => graph.symbols[i] !== "H";
  function terminals(i, other) {
    return neighbours[i]
      .filter((a) => a !== other)
      .sort((x, y) => Number(heavy(y)) - Number(heavy(x)));
  }
  const targets = [];
  for (const [b, c, k] of graph.bonds) {
    if (
      k !== 1 ||
      neighbours[b].length < 2 ||
      neighbours[c].length < 2 ||
      !rotationSide(graph, b, c).length
    )
      continue;
    const a = terminals(b, c)[0],
      d = terminals(c, b)[0];
    targets.push([a, b, c, d]);
  }
  return targets.sort((p, q) => q.filter(heavy).length - p.filter(heavy).length);
}
function poseAt(graph, ids, angle) {
  if (ids.length !== 4 || new Set(ids).size !== 4) return null;
  const [a, b, c, d] = ids;
  const adjacent = (i, j) =>
    graph.bonds.some(([x, y]) => (i === x && j === y) || (i === y && j === x));
  if (!adjacent(a, b) || !adjacent(c, d)) return null;
  const side = rotationSide(graph, b, c),
    initial = probeValue(graph.positions, ids).value;
  if (!side.includes(d) || initial == null) return null;
  const delta = ((angle - initial) * Math.PI) / 180,
    co = Math.cos(delta),
    si = Math.sin(delta);
  const pos = graph.positions.slice(),
    o = pos[b];
  const axis = pos[c].map((v, k) => v - o[k]);
  const [i, j, k] = axis.map((q) => q / Math.hypot(...axis));
  for (const index of side) {
    if (index === c) continue;
    const [x, y, z] = pos[index].map((v, r) => v - o[r]),
      t = (1 - co) * (x * i + y * j + z * k);
    pos[index] = [
      x * co + si * (j * z - k * y) + t * i + o[0],
      y * co + si * (k * x - i * z) + t * j + o[1],
      z * co + si * (i * y - j * x) + t * k + o[2],
    ];
  }
  return pos;
}

// biome-ignore lint/correctness/noUnusedVariables: used by the classic workbench script
function designStudio() {
  let generation = 0,
    placementID = 0,
    pointID = 0;
  let previewTimer, pointTimer, playTimer, reviewKey;
  const copy = (x) => JSON.parse(JSON.stringify(x));
  const probeColors = [
    "#036963",
    "#81439f",
    "#2859a1",
    "#a54523",
    "#236f49",
    "#875215",
    "#514aba",
    "#ac335b",
  ];
  const clearScan = () => ({
    scan: null,
    baseScan: null,
    quantumScan: null,
    point: null,
    energy: null,
    points: null,
    review: null,
    busy: "",
    angle: 0,
    playing: false,
    pointBusy: false,
  });
  return {
    ds: {
      pins: [],
      axes: true,
      wide: false,
      fragment: "methyl",
      fragments: [],
      custom: "*OC",
      filter: "",
      category: "All",
      site: null,
      placement: null,
      turn: 0,
      waiting: false,
      fetching: false,
      axesList: [],
      ids: [],
      mode: "rigid",
      step: 15,
      ...clearScan(),
      error: "",
      note: "",
      method: "HF",
      basis: "STO-3G",
      spin: 1,
      edge: 4096,
      paper: false,
      output: "",
      printing: false,
    },
    designReset(clearPins) {
      const d = this.ds;
      generation++;
      placementID++;
      pointID++;
      this.stopTour();
      clearTimeout(pointTimer);
      clearTimeout(previewTimer);
      if (clearPins) d.pins = [];
      Object.assign(d, clearScan(), {
        ids: [],
        axesList: [],
        site: null,
        turn: 0,
        waiting: false,
        placement: null,
        error: "",
        note: "",
        output: "",
        spin: 1,
      });
    },
    designPickTool(tool) {
      const d = this.ds,
        m = this.ms,
        sel = m.selection.slice(),
        edge = m.bond;
      this.stopTour();
      if (tool !== "fragment") this.cancelPlacement();
      if (tool !== "torsion") {
        d.points = null;
        d.energy = null;
        pointID++;
        clearTimeout(pointTimer);
        d.pointBusy = false;
      }
      d.error = d.note = d.output = "";
      if (tool === "fragment") {
        d.site = sel.length === 1 ? sel[0] : d.site;
        this.fragmentLibrary();
      }
      if (tool === "torsion") {
        const axes = bondTargets(m.g);
        d.axesList = axes;
        const picked = m.g.bonds[edge];
        const matching = picked && axes.find(([, b, c]) => picked[0] === b && picked[1] === c);
        if (sel.length === 4 && m.tool === "measure") this.torsionSelect(sel);
        else if (matching) this.torsionSelect(matching);
        else if (!d.ids.length && axes.length) this.torsionSelect(axes[0]);
        else if (d.scan) this.chooseAngle(d.point ?? 0);
      }
      if (tool === "measure" && m.tool !== "measure") {
        const pair = m.g.bonds[edge];
        if (pair && m.tool === "orbit") m.selection = pair.slice(0, 2);
        else if (m.tool === "torsion") m.selection = d.ids.slice();
        else m.selection = [];
      } else m.selection = [];
    },
    designOpen(tool) {
      if (this.ms.busy || this.ms.loading) return;
      this.studioTool(tool);
      if (this.page !== "sketch") this.showPage("sketch");
    },
    studioBondPick(value) {
      const m = this.ms;
      m.bond = value === "" ? null : Number(value);
      m.selection = [];
      if (m.tool === "measure" && m.bond != null) {
        m.selection = m.g.bonds[m.bond].slice(0, 2);
        m.bond = null;
      }
      this.studioPaint();
    },
    async butaneExample() {
      const prev = this.ms.rev;
      await this.studioTransform("import", "smiles", "CCCC", "Butane");
      if (this.ms.rev === prev + 1 && this.ms.name === "Butane") this.studioTool("torsion");
    },
    torsionSet(k, value) {
      const ids = [...this.ds.ids];
      if (value === "") {
        this.torsionSelect(ids.slice(0, k));
        return;
      }
      if (ids.some((atom, i) => atom === Number(value) && i !== k)) {
        this.ds.error = "Select four different atoms.";
        return;
      }
      ids[k] = Number(value);
      this.torsionSelect(ids);
    },
    designView() {
      const d = this.ds,
        m = this.ms;
      if (this.page === "sketch") {
        if (m.tool === "electronic") return this.elPreviewGraph();
        if (m.tool === "catalyst") return this.ct.picking ? this.ct.saved.graph : this.metalGraph();
        if (m.tool === "fragment" && d.placement) return d.placement.graph;
        if (m.tool === "torsion" && d.points) return { ...m.g, positions: d.points };
      }
      return m.g;
    },
    designPreview() {
      return (
        this.page === "sketch" &&
        (this.elShowing() ||
          (this.ms.tool === "catalyst" && (this.ct.picking || !!this.ct.trial)) ||
          (this.ms.tool === "fragment" && !!this.ds.placement) ||
          (this.ms.tool === "torsion" && !!this.ds.points))
      );
    },
    probeColor(i) {
      return probeColors[i];
    },
    probeTitle(ids) {
      return ids.map((i) => this.studioLabel(i)).join(" – ");
    },
    activeProbe() {
      const m = this.ms;
      if (m.tool === "torsion" && this.page === "sketch") return this.ds.ids;
      if (m.tool === "measure") return m.selection;
      if (m.g.bonds[m.bond]) return m.g.bonds[m.bond].slice(0, 2);
      return [];
    },
    probeRead(ids = this.activeProbe(), g = this.designView()) {
      if (!ids || ids.length < 2 || ids.some((i) => !g.positions[i])) return null;
      return probeValue(g.positions, ids);
    },
    probePin() {
      const d = this.ds,
        ids = this.activeProbe();
      if (ids.length < 2 || d.pins.length >= 8 || !this.probeRead()) return;
      if (!d.pins.some((p) => p.join() === ids.join())) d.pins.push([...ids]);
      if (this.ms.tool === "measure") this.ms.selection = [];
      this.studioPaint();
    },
    probeDelete(i) {
      this.ds.pins.splice(i, 1);
      this.studioPaint();
    },
    probeSelect(ids) {
      this.studioTool("measure");
      this.ms.selection = ids.slice();
      this.studioPaint();
    },
    probeList(graph) {
      if (this.ms.tool === "catalyst" && this.designPreview()) return [];
      const d = this.ds,
        active = this.activeProbe();
      if (this.page === "sketch" && this.ms.tool === "fragment" && d.placement) return [];
      const probes = d.pins.map((ids, i) => ({
        ...this.probeRead(ids, graph),
        color: probeColors[i],
      }));
      if (active.length >= 2 && !probes.some((p) => p.ids.join() === active.join())) {
        const value = this.probeRead(active, graph);
        if (value) probes.push({ ...value, color: "#006d73" });
      }
      return probes;
    },
    async fragmentLibrary() {
      const d = this.ds;
      if (d.fetching || d.fragments.length) return;
      d.fetching = true;
      try {
        d.fragments = (await this.studioPost("fragments/library", {})).fragments;
      } catch (e) {
        if (this.ms.tool === "fragment") d.error = e.message;
      } finally {
        d.fetching = false;
      }
    },
    fragmentList() {
      const d = this.ds;
      return d.fragments.filter(
        (f) =>
          (d.category === "All" || f.category === d.category) &&
          (f.name + " " + f.formula + " " + f.smiles)
            .toLowerCase()
            .includes(d.filter.trim().toLowerCase()),
      );
    },
    fragmentName() {
      const d = this.ds;
      return d.fragments.find((f) => f.id === d.fragment)?.name || "Custom group";
    },
    cancelPlacement() {
      const d = this.ds;
      clearTimeout(previewTimer);
      placementID++;
      d.waiting = false;
      d.placement = null;
      d.turn = 0;
      this.studioPaint();
    },
    fragmentSite(i) {
      this.cancelPlacement();
      const d = this.ds;
      d.site = i;
      d.error = "";
      if (i != null) this.fragmentPose();
    },
    fragmentSelect(id) {
      this.cancelPlacement();
      this.ds.fragment = id;
      if (this.ds.site != null && id !== "custom") this.fragmentPose();
    },
    fragmentPose(delayed = false) {
      const d = this.ds,
        m = this.ms;
      clearTimeout(previewTimer);
      const id = ++placementID;
      d.waiting = false;
      // Keep the last frame on screen while the slider is moving. Commits and
      // image export stay disabled until the exact requested pose arrives.
      if (!delayed) d.placement = null;
      d.error = d.note = "";
      this.studioPaint();
      if (m.tool !== "fragment" || d.site == null) return;
      const spec = { graph: m.g, fragment: d.fragment, angle: d.turn, site: d.site };
      if (d.fragment === "custom") spec.smiles = d.custom.trim();
      d.waiting = true;
      const fetchPose = async () => {
        try {
          const data = await this.studioPost("fragments/preview", spec);
          if (id !== placementID) return;
          d.placement = data;
          if (!delayed) this.studioFrame(data.graph);
        } catch (e) {
          if (id === placementID) {
            d.placement = null;
            d.error = e.message;
          }
        } finally {
          if (id === placementID) {
            d.waiting = false;
            this.studioPaint();
          }
        }
      };
      if (delayed) previewTimer = setTimeout(fetchPose, 130);
      else return fetchPose();
    },
    fragmentCommit() {
      const d = this.ds,
        p = d.placement;
      if (!p?.approval || d.waiting || this.ms.busy || this.ms.saving) return;
      const name = this.fragmentName() + " derivative";
      const pins = d.pins
        .map((ids) => ids.map((i) => p.placement.mapping[i]))
        .filter((ids) => ids.every((i) => i != null));
      this.studioCommit(copy(p.graph), {
        report: p,
        name,
        select: p.placement.anchor,
        topologyReplaced: true,
      });
      d.pins = pins;
      this.ms.tool = "orbit";
      this.ms.message = name + " · Check the new geometry before calculation.";
      this.studioPaint();
    },
    stopTour() {
      clearInterval(playTimer);
      if (this.ds.playing) this.studioPaint();
      this.ds.playing = false;
    },
    torsionSelect(ids) {
      const d = this.ds;
      if (d.busy) return;
      if (ids.join() === d.ids.join() && d.scan) {
        this.chooseAngle(d.point ?? 0);
        return;
      }
      this.stopTour();
      clearTimeout(pointTimer);
      pointID++;
      generation++;
      Object.assign(d, clearScan(), { ids: [...ids], error: "", note: "" });
      if (d.ids.length === 4) {
        const start = this.probeRead(ids, this.ms.g)?.value;
        if (start == null || !poseAt(this.ms.g, ids, start))
          d.error =
            "Choose a connected quartet around a non-ring single bond with defined end planes.";
        else {
          d.angle = Number(((start + 360) % 360).toFixed(2));
          this.studioTrack();
        }
      }
      this.studioPaint();
    },
    torsionPick(i) {
      const d = this.ds;
      this.torsionSelect(
        i == null
          ? []
          : d.ids.length === 4
            ? [i]
            : d.ids.includes(i)
              ? d.ids.filter((j) => i !== j)
              : [...d.ids, i],
      );
    },
    torsionBond(index) {
      const d = this.ds,
        edge = this.ms.g.bonds[index];
      const found = d.axesList.find(([, b, c]) => edge[0] === b && edge[1] === c);
      if (!found) {
        d.error = "Choose a non-ring single bond with atoms on both sides.";
        return;
      }
      this.torsionSelect(found);
    },
    torsionAngle(value) {
      const d = this.ds;
      if (d.busy || d.ids.length !== 4 || value === "" || !(+value >= 0 && +value <= 360)) return;
      this.stopTour();
      clearTimeout(pointTimer);
      const id = ++pointID;
      const positions = poseAt(this.ms.g, d.ids, +value);
      if (!positions) {
        d.error = "This quartet cannot rotate independently.";
        return;
      }
      const spec = { graph: this.ms.g, atoms: d.ids, angle: +value };
      Object.assign(d, {
        angle: +value,
        points: positions,
        energy: null,
        point: null,
        error: "",
        note: "",
        pointBusy: true,
      });
      this.studioPaint();
      pointTimer = setTimeout(async () => {
        if (id !== pointID) return;
        try {
          const v = await this.studioPost("torsion/point", spec);
          if (id !== pointID) return;
          d.energy = v;
          d.points = v.positions;
          this.studioPaint();
        } catch (e) {
          if (id === pointID) d.error = e.message;
        } finally {
          if (id === pointID) d.pointBusy = false;
        }
      }, 120);
    },
    torsionReset() {
      const d = this.ds;
      clearTimeout(pointTimer);
      this.stopTour();
      pointID++;
      d.point = null;
      d.energy = d.points = null;
      d.pointBusy = false;
      d.angle = Number((((this.probeRead()?.value || 0) + 360) % 360).toFixed(2));
      this.studioPaint();
    },
    async torsionScan() {
      const d = this.ds,
        m = this.ms;
      if (d.busy || m.busy || d.ids.length !== 4) return;
      const id = ++generation;
      this.torsionReset();
      d.scan = d.baseScan = d.quantumScan = null;
      d.error = d.note = "";
      d.busy = "Computing " + 360 / d.step + " geometries…";
      d.review = null;
      try {
        const result = await this.studioPost("torsion/scan", {
          graph: m.g,
          atoms: d.ids,
          mode: d.mode,
          step: d.step,
        });
        if (id !== generation) return;
        d.baseScan = d.scan = result;
        this.studioTrack();
        if (m.tool === "torsion") this.chooseAngle(this.scanMinimum());
      } catch (e) {
        if (id === generation) d.error = e.message;
      } finally {
        if (id === generation) d.busy = "";
      }
    },
    fragmentCategories() {
      return [...new Set(this.ds.fragments.map((f) => f.category))];
    },
    hasRotation() {
      return this.ds.axesList.some((axis) => axis.join() === this.ds.ids.join());
    },
    scanMinimum() {
      const p = this.ds.scan.points;
      return p.reduce((idx, t, i) => (t.energy < p[idx].energy ? i : idx), 0);
    },
    comparison() {
      const d = this.ds;
      if (!d.quantumScan) return null;
      return d.scan?.mode === "quantum" ? d.baseScan : d.quantumScan;
    },
    compareScan() {
      const other = this.comparison();
      if (!other || this.ds.busy) return;
      this.stopTour();
      this.ds.scan = other;
      this.ds.note = "";
      this.chooseAngle(this.ds.point ?? this.scanMinimum());
    },
    scanRange(scan = this.ds.scan) {
      return Math.max(...(scan?.points || []).map((p) => p.relative), 0);
    },
    scanMax() {
      return Math.max(this.scanRange(), this.scanRange(this.comparison()));
    },
    scanStep(delta) {
      const d = this.ds,
        n = d.scan.points.length;
      this.chooseAngle(((d.point ?? 0) + delta + n) % n);
    },
    chooseAngle(index) {
      const d = this.ds,
        p = d.scan?.points[index];
      if (!p) return;
      clearTimeout(pointTimer);
      pointID++;
      Object.assign(d, {
        point: index,
        points: p.positions,
        energy: p,
        angle: p.angle,
        pointBusy: false,
      });
      this.studioPaint();
    },
    scanPlay() {
      const d = this.ds;
      if (d.playing) {
        this.stopTour();
        return;
      }
      if (!d.scan) return;
      d.playing = true;
      playTimer = setInterval(() => {
        if (this.page !== "sketch" || this.ms.tool !== "torsion" || !d.scan) {
          this.stopTour();
          return;
        }
        this.scanStep(1);
      }, 450);
    },
    scanCurve(scan = this.ds.scan) {
      const p = scan?.points || [];
      const peak = this.scanMax() || 1;
      return [...p, ...p.slice(0, 1)]
        .map(
          (v, i) =>
            (i ? "L" : "M") + (1000 * i) / p.length + " " + (200 - (192 * v.relative) / peak),
        )
        .join(" ");
    },
    curvePick(e) {
      if (!this.ds.scan || (e.type === "pointermove" && !e.buttons)) return;
      if (e.type === "pointerdown") e.currentTarget.setPointerCapture(e.pointerId);
      this.stopTour();
      const r = e.currentTarget.getBoundingClientRect(),
        n = this.ds.scan.points.length;
      this.chooseAngle(
        Math.max(0, Math.min(n, Math.round(((e.clientX - r.left) * n) / r.width))) % n,
      );
    },
    torsionApply() {
      const d = this.ds;
      if (!d.points || !d.energy || d.busy || d.pointBusy || this.ms.saving) return;
      const graph = copy(this.ms.g),
        ids = [...d.ids];
      graph.positions = copy(d.points);
      this.studioCommit(graph, { name: "Conformer · " + d.angle + "°" });
      this.ms.tool = "measure";
      this.ms.selection = ids;
      this.studioPaint();
    },
    async saveScan() {
      const d = this.ds;
      if (d.busy || !d.scan) return;
      const id = ++generation;
      this.stopTour();
      d.busy = "Saving profile…";
      d.error = d.note = "";
      try {
        const result = await this.studioPost("torsion/export", {
          scan: d.scan,
          graph: this.ms.g,
          folder: this.ms.folder,
          confirm: true,
        });
        if (id === generation) d.note = "Saved " + result.files.length + " files in " + result.path;
      } catch (e) {
        if (id === generation) d.error = e.message;
      } finally {
        if (id === generation) d.busy = "";
      }
    },
    async refineScan(run) {
      const d = this.ds;
      if (!d.baseScan || d.busy) return;
      const args = {
        scan: d.baseScan,
        graph: this.ms.g,
        method: d.method,
        basis: d.basis,
        multiplicity: d.spin,
      };
      const key = JSON.stringify(args);
      const approval = d.review?.approval;
      d.review = null;
      d.error = d.note = "";
      if (run && (!approval || key !== reviewKey)) {
        d.error = "Review the current profile and settings again.";
        return;
      }
      this.stopTour();
      const id = ++generation;
      d.busy = run
        ? "Solving " + args.scan.points.length + " single points…"
        : "Checking local engine…";
      try {
        if (!run) {
          const info = await this.studioPost("scan-quantum/review", args);
          if (generation === id) {
            d.review = info;
            reviewKey = key;
          }
        } else {
          const result = await this.studioPost("scan-quantum/run", {
            ...args,
            approval,
            confirm: true,
          });
          if (generation !== id) return;
          d.scan = d.quantumScan = result;
          if (this.ms.tool === "torsion") this.chooseAngle(this.scanMinimum());
        }
      } catch (e) {
        if (id === generation) d.error = e.message;
      } finally {
        if (id === generation) d.busy = "";
      }
    },
  };
}

// Project only the annotations. Distances, angles and signed torsions always
// come from the original 3D points, including during a drag or a scan.
function measurementOverlay(ctx, all, w, h, probes) {
  const boxes = [];
  const coordinates = (i) => [all[i].x, all[i].y];
  ctx.save();
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.font = "600 12px system-ui";
  ctx.lineJoin = "round";
  for (const p of probes) {
    const { ids, color } = p;
    const path = ids.map(coordinates);
    ctx.strokeStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(...path[0]);
    for (const pt of path.slice(1)) ctx.lineTo(...pt);
    ctx.setLineDash([5, 4]);
    ctx.stroke();
    ctx.setLineDash([]);
    let [x, y] = path[1];
    if (path.length === 3) {
      const angle = ([i, j]) => Math.atan2(j - y, i - x);
      const a = angle(path[0]),
        b = angle(path[2]),
        s = Math.atan2(Math.sin(b - a), Math.cos(b - a));
      const r = Math.max(20, all[ids[1]].r + 10);
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.arc(x, y, r, a, a + s, s < 0);
      ctx.closePath();
      ctx.fillStyle = color + "26";
      ctx.fill();
      ctx.beginPath();
      ctx.arc(x, y, r, a, a + s, s < 0);
      ctx.stroke();
      x += (r + 14) * Math.cos(a + s / 2);
      y += (r + 14) * Math.sin(a + s / 2);
    } else {
      const [a, b] = path.length === 2 ? path : path.slice(1, 3);
      x = (a[0] + b[0]) / 2;
      y = (a[1] + b[1]) / 2;
      if (path.length === 4) {
        for (const [i, j, k] of [
          [0, 1, 2],
          [1, 2, 3],
        ]) {
          ctx.beginPath();
          ctx.moveTo(...path[i]);
          ctx.lineTo(...path[j]);
          ctx.lineTo(...path[k]);
          ctx.closePath();
          ctx.fillStyle = color + "26";
          ctx.fill();
        }
      }
    }
    const len = (ctx.measureText?.(p.text)?.width || 70) / 2 + 10;
    // Place annotations in screen space without obscuring other labels or
    // atom centres. The numbers always refer to the unprojected coordinates.
    let px = x,
      py = y,
      cost = Infinity;
    for (const radius of [26, 44, 65, 92, 116]) {
      for (let j = 0; j < 12; j++) {
        const u = Math.max(
          len + 6,
          Math.min(w - len - 6, x + radius * Math.sin((j * Math.PI) / 6)),
        );
        const v = Math.max(18, Math.min(h - 18, y - radius * Math.cos((j * Math.PI) / 6)));
        let score = radius;
        if ((v < 48 && u < 285) || (v > h - 48 && (u < 82 || u > w - 180))) score += 300;
        for (const [a, b, s] of boxes)
          if (Math.abs(u - a) < s + len + 6 && Math.abs(v - b) < 28) score += 5000;
        for (const atom of all) {
          const dx = Math.max(0, Math.abs(u - atom.x) - len),
            dy = Math.max(0, Math.abs(v - atom.y) - 11);
          if (dx * dx + dy * dy < (atom.r + 4) ** 2) score += 175;
        }
        if (score < cost) {
          cost = score;
          px = u;
          py = v;
        }
      }
      if (cost === radius) break;
    }
    boxes.push([px, py, len, color, p.text]);
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(px, py);
    ctx.stroke();
  }
  for (const [px, py, len, color, text] of boxes) {
    ctx.strokeStyle = color;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(px - len, py - 11, len * 2, 22, 5);
    else ctx.rect(px - len, py - 11, len * 2, 22);
    ctx.fillStyle = "#ffffff";
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = color;
    ctx.fillText(text, px, py + 1);
  }
  ctx.restore();
}
