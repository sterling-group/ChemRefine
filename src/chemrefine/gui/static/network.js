"use strict";

// biome-ignore lint/correctness/noUnusedVariables: mixed into the desktop builder
function reactionNetwork() {
  const copy = (x) => JSON.parse(JSON.stringify(x));
  const base = (label, energy, entropy = 0) => ({
    label,
    energy,
    entropy,
    degeneracy: 1,
    molecules: 1,
  });
  const state = (label, energy, entropy = 0, product = false) => ({
    ...base(label, energy, entropy),
    product,
  });
  const link = (label, source, target, energy, entropy = 0, reverse = false) => ({
    ...base(label, energy, entropy),
    source,
    target,
    reverse,
    transmission: 1,
  });
  const blank = () => ({
    title: "New network",
    kind: "gibbs",
    unit: "kcal",
    states: [state("Reactant", 0)],
    links: [],
    start: 0,
    temperature: 298.15,
    sweep_end: null,
    correction: "none",
    pressure_bar: 1.01325,
    molarity: 1,
    reset_seconds: null,
    profile: null,
    reviewed: false,
    example: false,
  });
  const sample = () => ({
    ...blank(),
    title: "Competing reaction channels",
    kind: "hs",
    example: true,
    states: [
      state("Reactant", 0),
      state("Bound", -2, -8),
      state("Product A", -9, 5, true),
      state("Product B", -6, 2, true),
    ],
    links: [
      link("Binding", 0, 1, 9, -9, true),
      link("Route A", 1, 2, 13, -11),
      link("Route B", 1, 3, 15, 5),
    ],
    sweep_end: 430,
    reset_seconds: 0,
  });
  const types = {
    gibbs: "Gibbs energy",
    hs: "Enthalpy and entropy",
    electronic: "Electronic energy",
    enthalpy: "Enthalpy",
    zpe: "Energy + ZPE",
  };
  const unitNames = { kcal: "kcal/mol", kj: "kJ/mol", ha: "Ha" };
  const format = (v, n = 3) =>
    Number.isFinite(v)
      ? Math.abs(v) >= 10000 || (v !== 0 && Math.abs(v) < 0.001)
        ? v.toExponential(2)
        : v.toFixed(n)
      : "—";
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  let revision = 0,
    scheduled,
    drag,
    scene,
    request = 0;
  function positions(spec) {
    const distance = spec.states.map(() => -1);
    const queue = [spec.start];
    distance[spec.start] = 0;
    while (queue.length) {
      const i = queue.shift();
      for (const e of spec.links) {
        const j = e.source === i ? e.target : e.reverse && e.target === i ? e.source : -1;
        if (distance[j] !== -1) continue;
        distance[j] = distance[i] + 1;
        queue.push(j);
      }
    }
    const max = Math.max(0, ...distance);
    const col = spec.states.map((s, i) => (s.product ? max + 1 : Math.max(0, distance[i])));
    const levels = [...new Set(col)].sort((a, b) => a - b);
    const heights = levels.map((x) => col.filter((value) => value === x).length);
    const width = Math.max(704, 174 * levels.length),
      height = Math.max(312, 98 * Math.max(...heights));
    const list = col.map((v, i) => {
      const j = levels.indexOf(v),
        k = col.slice(0, i).filter((x) => x === v).length;
      return { x: ((j + 0.5) * width) / levels.length, y: ((k + 0.5) * height) / heights[j] };
    });
    return { width, height, list };
  }
  function draw(net, canvas, dark, record) {
    const { width, height, list } = positions(net.spec);
    const px = record
      ? Math.min(2, Math.sqrt(9e6 / (width * height)))
      : Math.min(3, Math.max(1, window.devicePixelRatio || 1), Math.sqrt(9e6 / (width * height)));
    canvas.width = Math.round(width * px);
    canvas.height = Math.round(height * px);
    canvas.style.aspectRatio = width + " / " + height;
    canvas.style.minWidth = width + "px";
    const g = canvas.getContext("2d");
    g.scale(px, px);
    const amount = net.view?.kinetics;
    const points = list.map((p, i) => net.layout[i] || p);
    const text = dark ? "#eaf5ff" : "#162f47",
      muted = dark ? "#acc4dd" : "#425e78",
      teal = dark ? "#76e0da" : "#006f70",
      accent = dark ? "#ffc080" : "#994700",
      line = dark ? "#8ca6be" : "#627d96";
    const fill = dark ? "#142536" : "#fff",
      paper = dark ? "#0f1b28" : "#f5f9fb";
    g.fillStyle = paper;
    g.fillRect(0, 0, width, height);
    g.lineCap = "round";
    g.lineJoin = "round";
    g.textAlign = "center";
    g.textBaseline = "middle";
    const card = (x, y, w, h, r = 9) => {
      g.beginPath();
      g.roundRect(x - w / 2, y - h / 2, w, h, r);
      g.fill();
      g.stroke();
    };
    const shorten = (s, max) => {
      let v = s;
      while (v && g.measureText(v).width > max) v = v.slice(0, -1);
      return v === s ? s : v + "…";
    };
    const norm = (x, y) => {
      const d = Math.hypot(x, y) || 1;
      return [x / d, y / d];
    };
    const parallel = new Map();
    const pair = (e) => [e.source, e.target].sort((a, b) => a - b).join("/");
    net.spec.links.forEach((e, k) => {
      const key = pair(e);
      if (!parallel.has(key)) parallel.set(key, []);
      parallel.get(key).push(k);
    });
    const tags = [],
      paths = [];
    const edge = (node, center) => {
      const dx = center.x - node.x,
        dy = center.y - node.y,
        ratio = 1 / Math.max(Math.abs(dx) / 64, Math.abs(dy) / 31, 0.01);
      return { x: node.x + ratio * dx, y: node.y + ratio * dy };
    };
    const head = (tip, q) => {
      const [dx, dy] = norm(tip.x - q.x, tip.y - q.y);
      g.beginPath();
      g.moveTo(tip.x - 10 * dx + dy * 5, tip.y - 10 * dy - dx * 5);
      g.lineTo(tip.x, tip.y);
      g.lineTo(tip.x - 10 * dx - dy * 5, tip.y - 10 * dy + dx * 5);
      g.stroke();
    };
    for (const [k, e] of net.spec.links.entries()) {
      const a = points[e.source],
        b = points[e.target];
      if (!a || !b) continue;
      const [dx, dy] = norm(b.x - a.x, b.y - a.y);
      const group = parallel.get(pair(e));
      let bend = (group.indexOf(k) - (group.length - 1) / 2) * 92 * (e.source < e.target ? 1 : -1);
      if (
        group.length === 1 &&
        Math.abs(b.x - a.x) > (width / Math.max(1, new Set(list.map((p) => p.x)).size)) * 1.35
      )
        bend = (a.y >= height / 2 ? -1 : 1) * 150;
      const mid = { x: (a.x + b.x) / 2 - dy * bend, y: (a.y + b.y) / 2 + dx * bend };
      const from = edge(a, mid),
        to = edge(b, mid);
      const event = amount?.steps[k]?.forward?.events;
      const active = !record && net.selection === "step" && net.index === k;
      g.strokeStyle = active ? accent : amount && event >= 0.5 ? teal : line;
      g.lineWidth = active ? 3.5 : amount ? 1.5 + Math.min(event || 0, 1) * 1.5 : 2;
      if (e.energy == null) g.setLineDash([5, 4]);
      g.beginPath();
      g.moveTo(from.x, from.y);
      g.quadraticCurveTo(mid.x, mid.y, to.x, to.y);
      g.stroke();
      g.setLineDash([]);
      head(to, mid);
      if (e.reverse) head(from, mid);
      const point = {
        x: clamp(0.25 * (from.x + 2 * mid.x + to.x), 20, width - 20),
        y: clamp(0.25 * (from.y + 2 * mid.y + to.y), 14, height - 14),
      };
      paths.push({ ...point, k, active });
    }
    for (const p of paths) {
      g.fillStyle = fill;
      g.strokeStyle = p.active ? accent : line;
      g.lineWidth = 1.3;
      card(p.x, p.y, 32, 22, 8);
      g.font = "bold 11px system-ui";
      g.fillStyle = p.active ? accent : muted;
      g.fillText("‡" + (p.k + 1), p.x, p.y);
      tags.push(p);
    }
    for (const [i, { x, y }] of points.entries()) {
      const s = net.spec.states[i],
        active = !record && net.selection === "state" && i === net.index;
      const color = s.product ? accent : teal;
      g.fillStyle = fill;
      g.strokeStyle = active ? color : line;
      g.lineWidth = active ? 2.7 : 1;
      card(x, y, 126, 60);
      g.font = "bold 12px system-ui";
      g.fillStyle = text;
      g.fillText(shorten(i + 1 + "  " + (s.label || "State"), 107), x, y - 12);
      g.font = "600 12px system-ui";
      g.fillStyle = color;
      const note =
        s.product && amount
          ? format(amount.selectivity[i] * 100, 2) + "%"
          : net.view
            ? format(net.view.energies[i], net.spec.unit === "ha" ? 6 : 2) + " " + net.view.unit
            : s.product
              ? "Product"
              : net.spec.start === i
                ? "Start"
                : "State";
      g.fillText(note, x, y + 12, 111);
      g.fillStyle = color;
      g.beginPath();
      g.arc(x - 54, y, 2, 0, Math.PI * 2);
      g.fill();
    }
    if (!record) scene = { width, height, points, tags };
  }
  return {
    net: {
      spec: sample(),
      view: null,
      busy: false,
      error: "",
      message: "",
      approval: "",
      folder: "~",
      selection: "state",
      index: 0,
      layout: {},
      tab: "map",
      point: 0,
      saving: false,
    },
    netFmt: format,
    netUnit() {
      return unitNames[this.net.spec.unit];
    },
    netKind() {
      return types[this.net.spec.kind];
    },
    netThermal() {
      return ["gibbs", "hs"].includes(this.net.spec.kind);
    },
    netTyped() {
      return this.net.spec.kind === "hs"
        ? "H"
        : this.net.spec.kind === "gibbs"
          ? "G"
          : { electronic: "E", zpe: "E + ZPE", enthalpy: "H" }[this.net.spec.kind];
    },
    netBaseline() {
      return this.netThermal() ? "G" : this.netTyped();
    },
    netState(i) {
      const row = this.net.spec.states[i];
      return row ? i + 1 + " · " + row.label : "—";
    },
    netSelected() {
      const d = this.net;
      return (d.selection === "state" ? d.spec.states : d.spec.links)[d.index];
    },
    netBusy() {
      return this.net.busy || this.net.saving;
    },
    netSelect(kind, i) {
      const d = this.net;
      d.selection = kind;
      d.index = i;
      this.netPaint();
    },
    netMetric() {
      return this.net.spec.reset_seconds === null ? "Inverse passage time" : "Turnover frequency";
    },
    netPaint() {
      if (this.page !== "network") return;
      this.$nextTick?.(() => {
        const canvas = this.$refs?.netMap;
        if (canvas && this.page === "network") draw(this.net, canvas, this.theme === "dark", false);
      });
    },
    netCoords(event) {
      const b = event.currentTarget.getBoundingClientRect();
      return {
        x: ((event.clientX - b.left) * scene.width) / b.width,
        y: ((event.clientY - b.top) * scene.height) / b.height,
      };
    },
    netDown(e) {
      if (!scene || e.button !== 0) return;
      const pos = this.netCoords(e),
        i = scene.points.findIndex(
          (p) => Math.abs(pos.x - p.x) <= 64 && Math.abs(pos.y - p.y) <= 31,
        );
      if (i < 0) {
        const sel = scene.tags.find(
          (p) => Math.abs(pos.x - p.x) <= 18 && Math.abs(pos.y - p.y) <= 14,
        );
        if (sel) this.netSelect("step", sel.k);
        return;
      }
      this.netSelect("state", i);
      drag = { i, id: e.pointerId, dx: pos.x - scene.points[i].x, dy: pos.y - scene.points[i].y };
      e.currentTarget.setPointerCapture?.(e.pointerId);
    },
    netMove(e) {
      if (!drag || drag.id !== e.pointerId || !scene) return;
      const p = this.netCoords(e);
      this.net.layout[drag.i] = {
        x: clamp(p.x - drag.dx, 68, scene.width - 68),
        y: clamp(p.y - drag.dy, 34, scene.height - 34),
      };
      this.netPaint();
    },
    netUp() {
      drag = null;
    },
    netArrange() {
      drag = null;
      this.net.layout = {};
      this.netPaint();
    },
    networkDraft() {
      return copy(this.net.spec);
    },
    networkRestore(data) {
      if (
        !data ||
        !Array.isArray(data.states) ||
        !data.states.length ||
        data.states.length > 36 ||
        !Array.isArray(data.links) ||
        data.links.length > 60
      )
        return false;
      if (
        !data.states.every((s) => s && typeof s.label === "string" && s.label.length <= 30) ||
        !data.links.every(
          (e) =>
            e &&
            typeof e.label === "string" &&
            e.label.length <= 30 &&
            Number.isInteger(e.source) &&
            Number.isInteger(e.target) &&
            data.states[e.source] &&
            data.states[e.target],
        )
      )
        return false;
      if (!Number.isInteger(data.start) || !data.states[data.start]) return false;
      revision++;
      request++;
      clearTimeout(scheduled);
      drag = null;
      scene = null;
      const spec = copy(data);
      // Workspace restoration has no authority to approve an archived TS assignment.
      spec.reviewed = false;
      Object.assign(this.net, {
        spec,
        selection: "state",
        index: spec.start,
        approval: "",
        error: "",
        message: "",
        view: null,
        layout: {},
        tab: "map",
        point: 0,
        busy: false,
      });
      this.netPaint();
      return true;
    },
    netLoad(kind) {
      if (this.netBusy() || !window.confirm("Replace the current network draft? Save edits first."))
        return;
      const model = kind === "new" ? blank() : sample();
      if (kind === "ensemble")
        Object.assign(model, {
          title: "Conformer populations",
          kind: "gibbs",
          example: true,
          states: [
            state("Conformer A", 0),
            { ...state("Conformer B", 0.7), degeneracy: 2 },
            state("Conformer C", 1.2),
          ],
          links: [],
          reset_seconds: null,
        });
      this.networkRestore(model);
      if (kind !== "new") this.netAnalyze();
    },
    networkOpen() {
      this.netPaint();
      if (!this.net.view && !this.netBusy()) return this.netAnalyze();
    },
    netTouch(shape = false) {
      clearTimeout(scheduled);
      revision++;
      const d = this.net;
      d.view = null;
      d.error = d.message = d.approval = "";
      d.point = 0;
      if (shape) this.netArrange();
      else this.netPaint();
      scheduled = setTimeout(() => {
        if (this.page === "network" && !this.net.saving) this.netAnalyze();
      }, 350);
    },
    netAdd(kind) {
      const d = this.net,
        s = d.spec;
      if (s.profile || d.saving) return;
      if (kind === "state") {
        if (s.states.length >= 36) return;
        this.netSelect("state", s.states.push(state("State " + (s.states.length + 1), 0)) - 1);
      } else {
        if (s.states.length < 2 || s.links.length >= 60) return;
        const source = d.selection === "state" && !s.states[d.index].product ? d.index : s.start;
        const target = s.states.findIndex((_, i) => i !== source);
        this.netSelect(
          "step",
          s.links.push(link("Step " + (s.links.length + 1), source, target, null)) - 1,
        );
      }
      d.spec.example = false;
      this.netTouch(true);
    },
    netDelete() {
      const d = this.net,
        s = d.spec,
        i = d.index;
      if (s.profile || d.saving) return;
      if (d.selection === "state") {
        if (
          s.states.length === 1 ||
          !window.confirm("Remove this state and all its connected steps?")
        )
          return;
        s.states.splice(i, 1);
        const adjust = (a) => (a > i ? a - 1 : a);
        s.links = s.links
          .filter((e) => e.source !== i && e.target !== i)
          .map((e) => ({ ...e, source: adjust(e.source), target: adjust(e.target) }));
        if (s.start === i) {
          s.start = Math.max(
            0,
            s.states.findIndex((v) => !v.product),
          );
          s.states[s.start].product = false;
        } else s.start = adjust(s.start);
      } else s.links.splice(i, 1);
      s.example = false;
      this.netSelect("state", s.start);
      this.netTouch(true);
    },
    netTransport() {
      const d = this.net,
        e = d.spec.links[d.index];
      if (d.spec.states[e.target]?.product) e.reverse = false;
      this.netTouch(true);
    },
    netProduct() {
      const d = this.net,
        i = d.index;
      for (const e of d.spec.links)
        if (e.target === i && d.spec.states[i].product) e.reverse = false;
      this.netTouch(true);
    },
    netUnits(to) {
      const r = this.net.spec;
      if (r.profile || r.unit === to) return;
      const factor = { kcal: 4.184, kj: 1, ha: 2625.499639479163 };
      for (const q of [...r.states, ...r.links]) {
        if (Number.isFinite(q.energy)) q.energy = (q.energy * factor[r.unit]) / factor[to];
      }
      r.unit = to;
      this.netTouch();
    },
    netCorrection() {
      const s = this.net.spec;
      if (s.correction === "none") for (const a of [...s.states, ...s.links]) a.molecules = 1;
      this.netTouch();
    },
    netType(value) {
      const s = this.net.spec;
      if (s.profile || s.kind === value) return;
      if (
        !window.confirm(
          "Reinterpret these numbers as " +
            types[value] +
            "? Entropies and thermal settings will reset. Use compatible energies only.",
        )
      ) {
        this.$refs.netType.value = s.kind;
        return;
      }
      s.kind = value;
      s.correction = "none";
      s.reset_seconds = null;
      s.sweep_end = null;
      for (const x of [...s.states, ...s.links])
        Object.assign(x, { entropy: 0, molecules: 1, degeneracy: 1 });
      this.netTouch();
    },
    netValid() {
      const n = this.net.spec;
      const numeric = (x) => typeof x === "number" && Number.isFinite(x);
      return (
        [n.temperature, n.pressure_bar, n.molarity].every(numeric) &&
        [n.reset_seconds, n.sweep_end].every((x) => x === null || numeric(x)) &&
        [...n.states, ...n.links].every(
          (x) => numeric(x.entropy) && numeric(x.molecules) && numeric(x.degeneracy),
        ) &&
        n.states.every((x) => numeric(x.energy)) &&
        n.links.every((x) => (x.energy === null || numeric(x.energy)) && numeric(x.transmission))
      );
    },
    async netRead(verb, payload) {
      const d = this.net;
      if (this.staticMode || !this.desktopMode || d.saving) return null;
      const ticket = ++request,
        version = revision;
      d.busy = true;
      d.error = d.message = "";
      try {
        const value = await this.api("POST", "/api/network/" + verb, payload, {
          quiet: true,
          onFailure: (error) => {
            if (ticket === request && version === revision)
              d.error = error.error || "Review the network input.";
          },
        });
        return ticket === request && version === revision ? value : null;
      } catch {
        if (ticket === request && version === revision)
          d.error = "Cannot reach the local network service.";
        return null;
      } finally {
        if (ticket === request) d.busy = false;
      }
    },
    async netAnalyze() {
      clearTimeout(scheduled);
      const d = this.net;
      if (!this.netValid()) {
        d.error = "Complete all required numeric fields.";
        return;
      }
      const result = await this.netRead("analyze", { spec: this.networkDraft() });
      if (result) {
        d.view = result.view;
        d.approval = result.approval;
        this.netPaint();
      }
    },
    async networkImport() {
      const current = this.figure?.preview?.spec;
      const d = this.net;
      if (!current || current.kind !== "reaction" || this.netBusy()) return;
      if (
        !window.confirm(
          "Replace the network draft with these archived paths? The saved observations stay unchanged.",
        )
      )
        return;
      const input = copy(current),
        page = this.page;
      const result = await this.netRead("import", input);
      if (
        this.page !== page ||
        JSON.stringify(input) !== JSON.stringify(this.figure?.preview?.spec)
      )
        return;
      if (!result) {
        if (d.error) this.flash = d.error;
        return;
      }
      if (this.page !== "network") await this.showPage("network");
      if (this.page !== "network") return;
      this.networkRestore(result.model);
      await this.netAnalyze();
    },
    networkDetach() {
      const d = this.net;
      if (
        !d.spec.profile ||
        this.netBusy() ||
        !window.confirm(
          "Make an editable model? All archive links, checks and review state will be removed.",
        )
      )
        return;
      d.spec.profile = null;
      d.spec.reviewed = false;
      d.spec.example = false;
      this.netTouch();
    },
    async netExport() {
      const d = this.net;
      if (
        !d.view ||
        !d.approval ||
        this.netBusy() ||
        !window.confirm("Write the reviewed calculation and figures into a new folder?")
      )
        return;
      const response = this.netRead("export", {
        spec: this.networkDraft(),
        folder: d.folder.trim() || "~",
        confirm: true,
        approval: d.approval,
      });
      d.saving = true;
      try {
        const result = await response;
        if (result) d.message = "Saved " + result.files.length + " files in " + result.path;
      } finally {
        d.saving = false;
      }
    },
    netReport() {
      const d = this.net;
      if (!d.view || this.netBusy() || !this.pubCanvas) return;
      const canvas = document.createElement("canvas");
      draw(d, canvas, false, true);
      const model = d.spec;
      const rate = d.view.kinetics
        ? " · " + this.netMetric() + " " + format(d.view.kinetics.frequency) + " s⁻¹"
        : "";
      const caption =
        (model.example ? "Illustrative" : model.profile ? "Archive" : "User model") +
        " · " +
        d.view.unit +
        (this.netThermal() ? " · " + model.temperature + " K" : "") +
        rate;
      this.pubCanvas(canvas, model.title, caption);
    },
    netCurve() {
      const rows = this.net.view?.sweep;
      if (!rows?.length || rows.some((r) => !(r.frequency > 0))) return "";
      const values = rows.map((r) => Math.log10(r.frequency)),
        min = Math.min(...values);
      return values
        .map(
          (v, i) =>
            (i * 300) / (values.length - 1) +
            " " +
            (68 - ((v - min) * 62) / (Math.max(...values) - min || 1)),
        )
        .join(" ");
    },
    netPickPoint(event) {
      const box = event.currentTarget.getBoundingClientRect();
      this.net.point = clamp(Math.round(((event.clientX - box.left) * 20) / box.width), 0, 20);
    },
  };
}
