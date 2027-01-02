// biome-ignore lint/correctness/noUnusedVariables: composed by the desktop builder
function landscapeStudio() {
  const settings = () => ({
    x: { ids: "1 2 3 4", start: -170, end: 170, n: 13 },
    y: { ids: "2 3 4 5", start: -170, end: 170, n: 13 },
    adaptive: true,
    relaxed: true,
    budget: 33,
  });
  const copy = (x) => JSON.parse(JSON.stringify(x));
  let revision = 0,
    locations = [],
    timer,
    drag = null,
    review;
  const viridis = [
    [68, 1, 84],
    [68, 53, 128],
    [49, 104, 142],
    [34, 145, 140],
    [53, 183, 121],
    [144, 215, 67],
    [253, 231, 37],
  ];
  function color(t) {
    const u = Math.min(5.999, Math.max(0, t * 6)),
      i = Math.floor(u);
    return (
      "rgb(" +
      viridis[i].map((v, k) => Math.round(v + (viridis[i + 1][k] - v) * (u - i))).join(",") +
      ")"
    );
  }
  return {
    pes: {
      settings: settings(),
      graph: null,
      name: "",
      review: null,
      result: null,
      dimension: "3d",
      field: "relative",
      yaw: -0.82,
      tilt: 0.74,
      scale: 1,
      busy: false,
      folder: "~",
      index: 0,
      labels: false,
      pathStep: 0,
      play: false,
      text: "",
      start: null,
      end: null,
      notice: "",
      error: "",
    },
    landscapeDraft() {
      const p = this.pes;
      return {
        settings: copy(p.settings),
        name: p.name,
        graph: p.graph ? { ...copy(p.graph), hints: null } : null,
        dimension: p.dimension,
      };
    },
    landscapeRestore(d) {
      this.pesEdit();
      const cfg = settings();
      if (d?.settings)
        for (const side of ["x", "y"])
          for (const key of Object.keys(cfg[side])) {
            const x = d.settings[side]?.[key];
            if (typeof x === typeof cfg[side][key]) cfg[side][key] = x;
          }
      if (typeof d?.settings?.budget === "number") cfg.budget = d.settings.budget;
      for (const k of ["adaptive", "relaxed"])
        if (typeof d?.settings?.[k] === "boolean") cfg[k] = d.settings[k];
      Object.assign(this.pes, {
        settings: cfg,
        name: d?.name || "",
        graph: d?.graph || null,
        dimension: d?.dimension === "2d" ? "2d" : "3d",
      });
    },
    landscapeRecords() {
      const r = this.pes.result;
      if (!r) return [];
      const { approval, ...data } = copy(r);
      return [{ label: (this.pes.name || "Surface") + " · " + r.source, kind: "landscape", data }];
    },
    async landscapeOpen() {
      if (!this.pes.graph && !this.pes.result) await this.pesExample();
      this.$nextTick(() => this.pesPaint(true));
    },
    landscapeStop() {
      clearInterval(timer);
      this.pes.play = false;
      drag = null;
    },
    pesEdit() {
      revision++;
      review = null;
      this.landscapeStop();
      Object.assign(this.pes, {
        review: null,
        result: null,
        start: null,
        end: null,
        notice: "",
        error: "",
        index: 0,
        field: "relative",
      });
    },
    async pesExample() {
      const p = this.pes;
      this.pesEdit();
      const stamp = revision;
      p.busy = true;
      try {
        const { graph } = await this.studioPost("landscape/example", {});
        if (stamp !== revision) return;
        Object.assign(p, { settings: settings(), graph, name: "Pentane" });
        this.$nextTick(() => this.pesPaint(true));
      } catch (e) {
        p.error = e.message;
      } finally {
        p.busy = false;
      }
    },
    pesFromBuilder() {
      if (!this.ms.g?.symbols.length) return;
      this.pesEdit();
      const p = this.pes;
      p.graph = copy(this.ms.g);
      p.name = this.ms.name;
      const pins = this.ds.pins.slice(0, 2);
      for (const [i, k] of ["x", "y"].entries()) {
        const a = p.settings[k];
        a.ids = (pins[i] || []).map((x) => x + 1).join(" ");
        [a.start, a.end] = { 2: [0.9, 1.7], 3: [80, 140], 4: [-170, 170] }[pins[i]?.length] || [
          0, 1,
        ];
      }
      p.labels = true;
      this.$nextTick(() => this.pesPaint(true));
    },
    pesPlan() {
      const p = this.pes;
      const axis = ({ ids, start, end, n }) => ({
        atoms: ids
          .trim()
          .split(/[\s,]+/)
          .map(Number),
        start,
        end,
        n,
      });
      return { graph: p.graph, ...p.settings, x: axis(p.settings.x), y: axis(p.settings.y) };
    },
    async pesRequest(action) {
      const p = this.pes;
      if (p.busy) return;
      this.landscapeStop();
      const stamp = ++revision;
      p.busy = true;
      p.notice = p.error = "";
      try {
        let req;
        if (action === "review") {
          req = this.pesPlan();
          p.result = null;
          p.review = null;
        } else if (action === "run") {
          if (!review || JSON.stringify(this.pesPlan()) !== review.snapshot)
            throw new Error("Review the changed coordinates first.");
          req = { plan: this.pesPlan(), approval: review.approval, confirm: true };
          review = p.review = null;
        } else if (action === "import") {
          req = { text: p.text };
          review = p.review = null;
        } else {
          const r = p.result;
          req = { key: r.key, start: p.start, end: p.end };
          if (action !== "path")
            Object.assign(req, { confirm: true, approval: r.approval, folder: p.folder || "~" });
          if (
            action === "refine" &&
            !window.confirm(
              "Evaluate " +
                r.route.predicted +
                " unsampled cells along this route? The new surface may give a different path.",
            )
          )
            return;
        }
        const d = await this.studioPost("landscape/" + action, req);
        if (stamp !== revision) return;
        if (action === "review") {
          review = { approval: d.approval, snapshot: JSON.stringify(req) };
          p.review = d;
        } else if (action === "export") {
          p.notice = "Saved in " + d.path;
        } else {
          p.result = action === "path" ? { ...p.result, ...d } : d;
          p.start = d.route.start;
          p.end = d.route.end;
          p.index = p.start;
          p.pathStep = 0;
          if (action === "import") {
            p.name = "Imported grid";
            p.graph = null;
            p.field = "relative";
          }
          this.$nextTick(() => this.pesPaint(true));
        }
      } catch (e) {
        p.error = e.message;
      } finally {
        p.busy = false;
      }
    },
    pesCell() {
      return this.pes.result?.grid[this.pes.index];
    },
    pesGeometry() {
      const cell = this.pesCell();
      if (!this.pes.graph) return null;
      if (!cell) return this.pes.graph;
      if (!cell.positions) return null;
      return { ...this.pes.graph, positions: cell.positions };
    },
    async pesUse() {
      const g = this.pesGeometry();
      if (!g || this.ms.busy || this.ms.saving || this.elRunning()) return;
      const d = await this.studioPost("sketch/edit", { action: "inspect", graph: g });
      if (!window.confirm("Replace the active 3D draft with this sampled structure?")) return;
      this.studioCommit(copy(d.graph), {
        name: this.pes.name + " · " + this.pes.index,
        report: d,
        fit: true,
        topologyReplaced: true,
      });
      await this.showPage("sketch");
    },
    pesChoose(index) {
      if (!Number.isInteger(index) || !this.pes.result?.grid[index]) return;
      this.pes.index = index;
      const at = this.pes.result.route.path.indexOf(index);
      if (at >= 0) this.pes.pathStep = at;
      this.pesPaint();
    },
    pesPlay() {
      const p = this.pes,
        path = p.result?.route.path;
      if (p.play || !path?.length) {
        this.landscapeStop();
        return;
      }
      p.play = true;
      timer = setInterval(() => {
        if (!p.result || this.page !== "landscape") {
          this.landscapeStop();
          return;
        }
        this.pesChoose(path[(p.pathStep + 1) % path.length]);
      }, 410);
    },
    pesDown(e) {
      drag = { x: e.clientX, y: e.clientY, moved: false };
      e.currentTarget.setPointerCapture?.(e.pointerId);
    },
    pesPointer(e) {
      const p = this.pes;
      if (drag && e.type === "pointermove" && p.dimension === "3d") {
        const dx = e.clientX - drag.x,
          dy = e.clientY - drag.y;
        if (Math.hypot(dx, dy) < 2) return;
        drag = { x: e.clientX, y: e.clientY, moved: true };
        p.yaw += dx * 0.012;
        p.tilt = Math.max(0.08, Math.min(1.45, p.tilt + dy * 0.009));
        this.pesPaint();
        return;
      }
      if (e.type === "pointerup" && drag?.moved) {
        drag = null;
        return;
      }
      if (e.type === "pointerup") drag = null;
      if (
        !p.result ||
        p.play ||
        !locations.length ||
        (e.type === "pointermove" && p.dimension === "3d")
      )
        return;
      const box = e.currentTarget.getBoundingClientRect();
      const x = ((e.clientX - box.left) / box.width) * 940,
        y = ((e.clientY - box.top) / box.height) * 620;
      let best = Infinity,
        idx = -1;
      for (const [i, q] of locations.entries()) {
        const d = (q.x - x) ** 2 + (q.y - y) ** 2;
        if (d < best) {
          best = d;
          idx = i;
        }
      }
      if (best < 4000 && p.index !== idx) this.pesChoose(idx);
    },
    pesPaint(reset = false) {
      if (this.page !== "landscape") return;
      const p = this.pes,
        r = p.result,
        g = this.pesGeometry();
      if (g)
        this.drawMolecule(
          "pesMolecule",
          { ...g, bonds: g.bonds.map((v) => v.slice(0, 2)) },
          reset,
          [],
          p.labels,
        );
      if (!r) return;
      const canvas = this.$refs?.pesMesh;
      if (!canvas) return;
      const W = 940,
        H = 620;
      canvas.width = W * 2;
      canvas.height = H * 2;
      const ctx = canvas.getContext("2d");
      ctx.scale(2, 2);
      const dark = this.theme === "dark",
        ink = dark ? "#dbeeff" : "#143c59";
      ctx.fillStyle = dark ? "#152231" : "#fff";
      ctx.fillRect(0, 0, W, H);
      const space = p.dimension === "3d",
        A = r.nx,
        B = r.ny;
      const shown = r.grid.map((v) => v[p.field]),
        v = shown.filter(Number.isFinite);
      const min = Math.min(...v),
        max = Math.max(...v),
        range = max - min || 1;
      const co = Math.cos(p.yaw),
        si = Math.sin(p.yaw),
        st = Math.sin(p.tilt),
        ct = Math.cos(p.tilt);
      const project = (a, b, h = 0) => {
        const u = a / (A - 1) - 0.5,
          w = b / (B - 1) - 0.5;
        const x = u * co - w * si,
          y = w * co + u * si;
        return space
          ? {
              x: 439 + x * 517,
              y: 365 + y * 290 * st - (h - 0.15) * 184 * ct,
              depth: y * ct + h * st,
            }
          : { x: 138 + u * 686 + 343, y: 286 - w * 408, depth: 0 };
      };
      const line = (coords, c, width) => {
        ctx.lineWidth = width;
        ctx.strokeStyle = c;
        ctx.beginPath();
        for (const point of coords) ctx.lineTo(point.x, point.y);
        ctx.stroke();
      };
      const dot = (pt, rad, c) => {
        ctx.fillStyle = c;
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, rad, 0, 2 * Math.PI);
        ctx.fill();
      };
      const text = (txt, pt, size = 16, align = "center") => {
        ctx.font = "600 " + size + "px system-ui";
        ctx.fillStyle = ink;
        ctx.textAlign = align;
        ctx.fillText(txt, pt.x, pt.y, 260);
      };
      locations = shown.map((z, i) =>
        project(i % A, Math.floor(i / A), z == null ? 0 : (z - min) / range),
      );
      if (space)
        for (let i = 0; i <= 6; i++) {
          const a = (i * (A - 1)) / 6,
            b = (i * (B - 1)) / 6;
          line([project(a, 0), project(a, B - 1)], dark ? "#45566d" : "#dbe6ef", 1);
          line([project(0, b), project(A - 1, b)], dark ? "#45566d" : "#dbe6ef", 1);
        }
      const polygons = [];
      for (let y = 0; y < B - 1; y++)
        for (let x = 0; x < A - 1; x++) {
          const a = y * A + x,
            order = [a, a + 1, a + A + 1, a + A];
          if (order.some((i) => shown[i] == null)) continue;
          const pts = order.map((i) => locations[i]);
          const z = order.map((i) => shown[i]);
          polygons.push({ pts, z, depth: pts.reduce((s, q) => s + q.depth, 0) });
        }
      for (const { pts, z } of polygons.sort((a, b) => a.depth - b.depth)) {
        ctx.beginPath();
        for (const pt of pts) ctx.lineTo(pt.x, pt.y);
        ctx.closePath();
        ctx.fillStyle = color((z.reduce((s, a) => s + a, 0) / 4 - min) / range);
        ctx.fill();
        ctx.lineWidth = space ? 1.3 : 0.7;
        ctx.strokeStyle = space ? "#10162e66" : ctx.fillStyle;
        ctx.stroke();
        if (!space)
          for (let level = 1; level < 14; level++) {
            const h = min + (range * level) / 14,
              edges = [];
            for (let j = 0; j < 4; j++) {
              const k = (j + 1) % 4;
              if (z[j] > h !== z[k] > h) {
                const t = (h - z[j]) / (z[k] - z[j]);
                edges.push({
                  x: pts[j].x + (pts[k].x - pts[j].x) * t,
                  y: pts[j].y + (pts[k].y - pts[j].y) * t,
                });
              }
            }
            if (edges.length >= 2) line(edges.slice(0, 2), "#ffffffad", 1.5);
            if (edges.length === 4) line(edges.slice(2), "#ffffffad", 1.5);
          }
      }
      for (const cell of r.grid) {
        const q = locations[cell.i];
        if (cell.status === "evaluated") {
          dot(q, 3.6, "#172039");
          dot(q, 2.5, "#fff");
        }
        if (cell.status === "failed") dot(q, 5, "#bf553f");
      }
      const path = r.route.path.map((i) => locations[i]);
      if (path.length) {
        line(path, "#482516", 7);
        line(path, "#ff9854", 4);
      }
      for (const i of [r.route.start, r.route.end]) {
        dot(locations[i], 9, "#122e4b");
        dot(locations[i], 6, "#ffad6b");
      }
      dot(locations[p.index], 10, "#172339");
      dot(locations[p.index], 7.4, "#fff");
      dot(locations[p.index], 4.5, "#0b9282");
      text("X  ·  " + r.x, { x: 43, y: 32 }, 17, "left");
      text("Y  ·  " + r.y, { x: 810, y: 32 }, 17, "right");
      if (!space) {
        for (let i = 0; i <= 4; i++) {
          const px = project(((A - 1) * i) / 4, 0),
            py = project(0, ((B - 1) * i) / 4);
          text(Number((r.grid[0].x + ((r.grid[A - 1].x - r.grid[0].x) * i) / 4).toPrecision(4)), {
            x: px.x,
            y: px.y + 26,
          });
          text(
            Number((r.grid[0].y + ((r.grid.at(-1).y - r.grid[0].y) * i) / 4).toPrecision(4)),
            { x: py.x - 16, y: py.y + 6 },
            16,
            "right",
          );
        }
      } else {
        for (const [a, b, label] of [
          [0, 0, "0"],
          [A - 1, 0, "X"],
          [0, B - 1, "Y"],
        ]) {
          const z = project(a, b);
          text(label, { x: z.x, y: z.y + 18 });
        }
      }
      for (let i = 0; i < 240; i++) {
        ctx.fillStyle = color(i / 239);
        ctx.fillRect(856, 465 - i * 1.48, 19, 2);
      }
      text(max.toFixed(1), { x: 883, y: 117 }, 15, "left");
      text(min.toFixed(1), { x: 883, y: 473 }, 15, "left");
      text(
        (p.field === "relative" ? "Relative energy" : "Model SD") + "  /  kJ mol⁻¹",
        { x: 55, y: 584 },
        17,
        "left",
      );
      text(
        r.modelled ? "White dots · evaluated" : "Evaluated sites · " + r.evaluations,
        { x: 570, y: 584 },
        16,
        "right",
      );
      text("Orange · path", { x: 835, y: 584 }, 16, "right");
    },
  };
}
