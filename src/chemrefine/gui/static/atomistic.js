"use strict";
// biome-ignore lint/correctness/noUnusedVariables: desktop component composed by the app
function atomisticStudio() {
  const copy = (v) => JSON.parse(JSON.stringify(v));
  const defaults = (argon = false) => ({
    plan: {
      xyz: argon
        ? "4\nArgon tetrahedron\nAr 0 0 0\nAr 3.82 0 0\nAr 1.91 3.308 0\nAr 1.91 1.103 3.119"
        : "3\nWater\nO 0 0 0\nH 0.957 0 0\nH -0.239 0.927 0",
      method: argon ? "lj" : "mmff",
      charge: 0,
      multiplicity: 1,
      basis: "STO-3G",
      epsilon: 0.0103,
      sigma: 3.4,
      steps: argon ? 1200 : 400,
      stride: argon ? 6 : 2,
      dt: argon ? 2 : 0.25,
      temperature: argon ? 15 : 298.15,
      friction: 10,
      seed: 812,
      mode: "plain",
      first: 1,
      second: 2,
      discard: argon ? 300 : 80,
      spring: argon ? 0.1 : 5,
      width: argon ? 0.15 : 0.04,
      height: argon ? 0.0002 : 0.003,
      pace: 20,
      bins: 24,
      cutoff: argon ? 0.1 : 0.025,
    },
    centers: argon ? "3.7 3.8 3.9" : "0.92 0.97 1.02",
  });
  let timer,
    animation,
    revision = 0,
    poll = 0;
  const format = (v) => (Number.isFinite(v) ? Number(v.toPrecision(5)).toString() : "—");
  const xyz = (symbols, positions, comment) =>
    [symbols.length, comment, ...symbols.map((s, i) => [s, ...positions[i]].join(" "))].join("\n");
  const preview = (text) => {
    const lines = text.trimStart().split(/\r?\n/);
    const n = Number(lines[0]);
    if (!Number.isInteger(n) || n < 2 || n > 96 || lines.length < n + 2) return null;
    const atoms = lines.slice(2, n + 2).map((line) => line.trim().split(/\s+/));
    if (
      atoms.some(
        (a) =>
          a.length !== 4 ||
          !/^[A-Z][a-z]?$/.test(a[0]) ||
          !a.slice(1).map(Number).every(Number.isFinite),
      )
    )
      return null;
    return { symbols: atoms.map((a) => a[0]), positions: atoms.map((a) => a.slice(1).map(Number)) };
  };
  const chart = (canvas, dark, values, xvalues, label, title, cursor, bars = null) => {
    if (!canvas?.clientWidth || !values.length) return;
    const width = canvas.clientWidth,
      height = 206;
    canvas.width = width * 2;
    canvas.height = height * 2;
    const c = canvas.getContext("2d");
    c.scale(2, 2);
    const ink = dark ? "#dce9f4" : "#254260",
      edge = dark ? "#34516a" : "#dce7ee";
    c.fillStyle = dark ? "#162535" : "#ffffff";
    c.fillRect(0, 0, width, height);
    c.font = "600 12px system-ui";
    c.fillStyle = ink;
    c.fillText(label, 8, 17, width - 115);
    c.textAlign = "right";
    c.fillText(title, width - 8, 17);
    const real = values.filter(Number.isFinite),
      lo = Math.min(...real),
      hi = Math.max(...real);
    const x = (i) => 68 + ((width - 92) * i) / (values.length - 1),
      y = (v) => (hi === lo ? 100 : 164 - ((v - lo) * 126) / (hi - lo));
    for (let i = 0; i < 4; i++) {
      const v = lo + ((hi - lo) * i) / 3;
      c.fillStyle = edge;
      c.fillRect(62, y(v), width - 78, 1);
      c.fillStyle = ink;
      c.fillText(format(v), 55, y(v) + 4, 50);
      if (hi === lo) break;
    }
    c.fillText(format(xvalues.at(-1)), width - 12, 192);
    c.textAlign = "left";
    c.fillText(format(xvalues[0]), 57, 192);
    if (bars) {
      const high = Math.max(...bars),
        w = Math.min(12, ((width - 92) / bars.length) * 0.78);
      c.fillStyle = dark ? "#467f90" : "#aed7df";
      bars.forEach((count, i) => {
        c.fillRect(x(i) - w / 2, 165, w, (-122 * count) / high);
      });
    }
    c.strokeStyle = bars ? "#d96b32" : dark ? "#57ddcb" : "#087672";
    c.fillStyle = c.strokeStyle;
    c.lineWidth = 2;
    c.beginPath();
    let next = true;
    values.forEach((value, i) => {
      if (value === null) {
        next = true;
        return;
      }
      if (next) c.moveTo(x(i), y(value));
      else c.lineTo(x(i), y(value));
      if (bars) c.fillRect(x(i) - 2, y(value) - 2, 4, 4);
      next = false;
    });
    c.stroke();
    if (cursor != null) {
      c.fillStyle = "#cc6334";
      c.fillRect(x(cursor) - 1, 30, 2, 139);
      c.beginPath();
      c.arc(x(cursor), y(values[cursor]), 4, 0, Math.PI * 2);
      c.fill();
    }
  };
  return {
    atm: {
      ...defaults(),
      review: null,
      job: null,
      recent: [],
      result: null,
      playing: false,
      frame: 0,
      window: 0,
      fps: 12,
      labels: true,
      metric: "distance",
      busy: "",
      error: "",
      folder: "~",
      saved: "",
    },
    atomisticDraft() {
      return { plan: copy(this.atm.plan), centers: this.atm.centers };
    },
    atomisticRestore(data) {
      if (this.atomisticBusy())
        throw new Error("Wait for the molecular dynamics operation to finish.");
      const d = defaults();
      for (const [k, v] of Object.entries(d.plan)) {
        if (typeof data?.plan?.[k] === typeof v) d.plan[k] = data.plan[k];
      }
      if (typeof data?.centers === "string") d.centers = data.centers;
      Object.assign(this.atm, d);
      this.atomisticEdit();
    },
    atomisticRecords() {
      const r = this.atm.result;
      return r
        ? [
            {
              label: `${r.data.engine} · ${r.data.rows.length} frames`,
              kind: "atomistic",
              data: copy(r),
            },
          ]
        : [];
    },
    atomisticBusy() {
      return !!this.atm.busy || this.atm.job?.phase === "running";
    },
    atomisticStop() {
      clearTimeout(timer);
      clearTimeout(animation);
      this.atm.playing = false;
    },
    async atomisticOpen() {
      const a = this.atm;
      if (a.busy) return;
      this.atomisticSchedule();
      try {
        a.recent = (await this.studioPost("atomistic/recent", {})).jobs;
        const active = a.recent.find((item) => item.phase === "running");
        if (active || a.job?.phase === "running") {
          a.job = active || a.job;
          await this.atomisticPoll();
        }
      } catch (e) {
        a.error = e.message;
      }
    },
    atomisticEdit() {
      this.atomisticStop();
      revision++;
      Object.assign(this.atm, {
        review: null,
        result: null,
        frame: 0,
        window: 0,
        metric: "distance",
        error: "",
        saved: "",
      });
      this.atomisticSchedule(true);
    },
    atomisticMethod(method) {
      const p = this.atm.plan;
      if (method === "trajectory") {
        p.mode = "plain";
        p.discard = 0;
      }
      if (method === "ab_initio" && p.steps > 200) {
        p.steps = 10;
        p.dt = 0.25;
        p.stride = 1;
        p.discard = 0;
      }
    },
    atomisticExample(argon) {
      Object.assign(this.atm, defaults(argon));
      this.atomisticEdit();
    },
    async atomisticFile(event) {
      const file = event.target.files[0];
      event.target.value = "";
      if (!file) return;
      if (file.size > 2_000_000) {
        this.atm.error = "Use a plain XYZ file up to 2 MB.";
        return;
      }
      const stamp = revision;
      try {
        const raw = await file.text();
        if (stamp !== revision || this.atomisticBusy()) return;
        this.atm.plan.xyz = raw;
        this.atomisticEdit();
      } catch {
        this.atm.error = "Could not read the selected file.";
      }
    },
    atomisticFrom(model) {
      const g = model ? this.md?.graph : this.ms?.g;
      if (
        !g?.symbols?.length ||
        g.isotopes?.some(Boolean) ||
        (model && this.md?.cell) ||
        (!model && this.ms?.report?.implicit_h)
      ) {
        this.atm.error =
          "Choose an isolated structure with explicit hydrogen atoms and natural masses.";
        return;
      }
      const p = this.atm.plan;
      p.charge = (g.charges || []).reduce((a, b) => a + b, 0);
      p.multiplicity = g.multiplicity || 1;
      p.xyz = xyz(g.symbols, g.positions, "Builder coordinates");
      if (p.method === "trajectory") p.method = "mmff";
      this.atomisticEdit();
    },
    atomisticFrameInput() {
      const p = this.atm.plan,
        r = this.atm.result;
      p.xyz = xyz(
        r.source.spec.symbols,
        this.atomisticCurrent().positions,
        "Selected trajectory frame",
      );
      if (p.method === "trajectory") p.method = "mmff";
      this.atomisticEdit();
    },
    atomisticPlan() {
      const a = this.atm,
        p = copy(a.plan);
      if (p.method === "trajectory") p.mode = "plain";
      p.centers =
        p.mode === "umbrella"
          ? a.centers
              .trim()
              .split(/[\s,]+/)
              .map(Number)
          : [];
      return p;
    },
    async atomisticReview(start) {
      if (this.atomisticBusy()) return;
      const a = this.atm,
        approval = a.review?.approval,
        stamp = revision;
      a.busy = start ? "Starting…" : "Checking inputs…";
      a.error = a.saved = "";
      a.review = null;
      this.atomisticStop();
      try {
        const plan = this.atomisticPlan();
        if (start) {
          a.job = await this.studioPost("atomistic/start", { plan, approval, confirm: true });
          a.result = null;
          a.frame = a.window = 0;
          await this.atomisticPoll();
        } else {
          const review = await this.studioPost("atomistic/review", plan);
          if (stamp === revision) {
            a.review = review;
            this.atomisticSchedule(true);
          }
        }
      } catch (e) {
        a.error = e.message;
      } finally {
        a.busy = "";
      }
    },
    atomisticProgress() {
      const j = this.atm.job;
      return j?.cancelling
        ? "Cancelling…"
        : j?.progress?.phase
          ? "Window " +
            (j.progress.index + 1) +
            " · step " +
            j.progress.step +
            " · " +
            j.elapsed_s +
            " s"
          : "Starting local worker…";
    },
    async atomisticPoll(cancel = false) {
      const a = this.atm,
        id = a.job?.id,
        stamp = ++poll;
      clearTimeout(timer);
      if (!id) return;
      try {
        const j = await this.studioPost(cancel ? "atomistic/cancel" : "atomistic/status", { id });
        if (stamp !== poll || a.job?.id !== id) return;
        a.job = j;
        a.error = "";
        if (j.phase === "running") {
          if (this.page === "atomistic") timer = setTimeout(() => this.atomisticPoll(), 650);
          return;
        }
        if (j.phase === "complete") await this.atomisticLoad(id);
        else a.error = j.error || "Run cancelled.";
        a.recent = (await this.studioPost("atomistic/recent", {})).jobs;
      } catch (e) {
        a.error = e.message;
      }
    },
    async atomisticLoad(id) {
      const a = this.atm;
      if (a.job?.phase === "running") return;
      a.busy = "Loading trajectory…";
      try {
        const r = await this.studioPost("atomistic/result", { id });
        const { centers, ...plan } = r.source.plan;
        this.atomisticEdit();
        a.plan = copy(plan);
        if (centers.length) a.centers = centers.join(" ");
        a.result = r;
        this.atomisticSchedule(true);
      } catch (e) {
        a.error = e.message;
      } finally {
        a.busy = "";
      }
    },
    atomisticCurrent() {
      const a = this.atm,
        r = a.result;
      return r?.data.rows[a.window * r.per_window + a.frame];
    },
    atomisticMetrics() {
      const fields = {
        distance: "Distance · Å",
        rmsd: "RMSD to start · Å",
        radius: "Radius of gyration · Å",
      };
      return this.atm.plan.method === "trajectory"
        ? fields
        : {
            ...fields,
            potential: "Potential · eV",
            kinetic: "Kinetic · eV",
            bias: "Bias · eV",
            total: "Total incl. bias · eV",
            temperature: "Temperature · K",
          };
    },
    atomisticValue() {
      const k = this.atm.metric;
      return `${this.atomisticMetrics()[k]}   ${format(this.atomisticCurrent()?.[k])}`;
    },
    atomisticPosition() {
      const a = this.atm;
      return a.result
        ? a.frame +
            1 +
            " / " +
            a.result.per_window +
            " · " +
            format(this.atomisticCurrent()?.time_fs) +
            " fs"
        : "";
    },
    atomisticSeek(frame, win = this.atm.window) {
      const a = this.atm;
      clearTimeout(animation);
      a.playing = false;
      if (!a.result) return;
      a.window = Number(win);
      a.frame = Number(frame);
      this.atomisticPaint();
    },
    atomisticLeader(i) {
      const n = this.atm.result.per_window;
      this.atomisticSeek(i % n, Math.floor(i / n));
    },
    atomisticPlay() {
      const a = this.atm;
      if (a.playing) {
        this.atomisticSeek(a.frame);
        return;
      }
      a.playing = true;
      const tick = () => {
        if (!a.playing || this.page !== "atomistic" || !a.result) return;
        a.frame = (a.frame + 1) % a.result.per_window;
        this.atomisticPaint();
        animation = setTimeout(tick, 1000 / Math.min(30, Math.max(1, a.fps || 1)));
      };
      tick();
    },
    atomisticPick(event) {
      const box = event.currentTarget.getBoundingClientRect();
      this.atomisticSeek(
        Math.round(
          Math.max(0, Math.min(1, (event.clientX - box.left - 68) / (box.width - 92))) *
            (this.atm.result.per_window - 1),
        ),
      );
    },
    atomisticGrid(g, dark) {
      const canvas = this.$refs.atomisticGrid;
      if (!g || !canvas?.clientWidth) return;
      const width = canvas.clientWidth;
      canvas.width = width * 2;
      canvas.height = 412;
      const c = canvas.getContext("2d");
      c.scale(2, 2);
      c.fillStyle = dark ? "#162535" : "#ffffff";
      c.fillRect(0, 0, width, 206);
      const max = Math.max(...g.kj.flat().filter(Number.isFinite));
      const fill = (v) => `hsl(${183 - 145 * v} 67% ${30 + 35 * v}%)`;
      const n = g.kj.length,
        dx = (width - 92) / n,
        dy = 123 / n;
      g.kj.forEach((row, i) => {
        row.forEach((v, j) => {
          if (v === null) return;
          c.fillStyle = fill(v / (max || 1));
          c.fillRect(65 + i * dx, 159 - (j + 1) * dy, dx, dy);
        });
      });
      for (let i = 0; i < 60; i++) {
        c.fillStyle = fill(i / 60);
        c.fillRect(width - 145 + i, 12, 1.2, 8);
      }
      c.fillStyle = dark ? "#dce9f4" : "#254260";
      c.font = "600 11px system-ui";
      c.fillText("Rg / Å", 8, 20);
      c.fillText("0", width - 157, 20);
      c.fillText(`${format(max)} kJ/mol`, width - 80, 20, 77);
      c.fillText(format(g.rg_edges[0]), 7, 159, 53);
      c.fillText(format(g.rg_edges.at(-1)), 7, 44, 53);
      c.fillText(format(g.distance_edges[0]), 61, 176);
      c.textAlign = "right";
      c.fillText(format(g.distance_edges.at(-1)), width - 14, 176);
      c.textAlign = "center";
      c.fillText("Distance / Å", width / 2, 194);
    },
    atomisticSchedule(reset = false) {
      this.$nextTick?.(() =>
        requestAnimationFrame(() => requestAnimationFrame(() => this.atomisticPaint(reset))),
      );
    },
    atomisticPaint(reset = false) {
      const a = this.atm,
        r = a.result;
      if (this.page !== "atomistic") return;
      const spec = r?.source.spec || a.review?.source.spec || preview(a.plan.xyz);
      const positions = this.atomisticCurrent()?.positions || spec?.positions || [];
      const symbols = spec?.symbols || [];
      const guides = this.seedGuides(
        symbols.map((el, i) => ({
          el,
          radius: this.chemistry.elements[el]?.[1],
          x: positions[i][0],
          y: positions[i][1],
          z: positions[i][2],
        })),
      );
      const selected = [a.plan.first - 1, a.plan.second - 1].filter(
        (i) => i >= 0 && i < symbols.length,
      );
      this.drawMolecule(
        "atomisticScene",
        { symbols, positions, guides },
        reset,
        selected,
        a.labels,
      );
      if (!r) return;
      const start = a.window * r.per_window;
      const rows = r.data.rows.slice(start, start + r.per_window);
      const dark = this.theme === "dark",
        p = r.profile;
      chart(
        this.$refs.atomisticTrace,
        dark,
        rows.map((b) => b[a.metric]),
        rows.map((b) => b.time_fs),
        this.atomisticMetrics()[a.metric],
        "Time / fs",
        a.frame,
      );
      if (!a.playing) this.atomisticGrid(r.landscape, dark);
      if (!a.playing)
        chart(
          this.$refs.atomisticProfile,
          dark,
          p.kj.length ? p.kj : p.total,
          p.distance,
          p.kj.length ? "Relative F / kJ mol⁻¹" : "Counts",
          "Distance / Å",
          null,
          p.total,
        );
    },
    async atomisticSave() {
      const a = this.atm;
      if (!a.result || this.atomisticBusy()) return;
      this.atomisticStop();
      a.busy = "Rendering movie…";
      a.saved = a.error = "";
      try {
        const saved = await this.studioPost("atomistic/movie", {
          folder: a.folder,
          id: a.result.id,
          digest: a.result.digest,
          window: a.window,
          fps: a.fps,
          confirm: true,
        });
        a.saved = `Saved movie and data in ${saved.path}`;
      } catch (e) {
        a.error = e.message;
      } finally {
        a.busy = "";
      }
    },
  };
}
