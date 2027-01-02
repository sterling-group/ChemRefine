// biome-ignore lint/correctness/noUnusedVariables: classic script composed by builder
function mechanismStudio() {
  const copy = (x) => JSON.parse(JSON.stringify(x));
  const ammonia = (z) =>
    `4\nAmmonia inversion\nN 0 0 ${z}\nH 0.94 0 0\nH -0.47 0.814064 0\nH -0.47 -0.814064 0`;
  const initial = () => ({
    reactant: ammonia(0.38),
    product: ammonia(-0.38),
    waypoint: "",
    charge: 0,
    multiplicity: 1,
    other: 0,
    mode: "neb",
    basis: "STO-3G",
    images: 5,
  });
  const plain = (symbols, positions, header = "") =>
    [symbols.length, header, ...symbols.map((s, i) => [s, ...positions[i]].join(" "))].join("\n");
  let animation,
    timer,
    revision = 0;
  const modes = {
    neb: "Climbing-image NEB",
    string: "Growing string",
    saddle: "Direct TS search",
    minimum: "Intermediate minimum",
  };
  return {
    mech: {
      plan: initial(),
      order: "",
      preview: null,
      review: null,
      busy: false,
      error: "",
      result: null,
      job: null,
      recent: [],
      frame: 0,
      playing: false,
      track: "path",
      modeLabels: modes,
      destination: "~",
      saved: "",
    },
    mechanismDraft() {
      return { plan: copy(this.mech.plan), order: this.mech.order };
    },
    mechanismRecords() {
      const result = this.mech.result;
      return result
        ? [
            {
              label: `${modes[result.source.spec.mode]} · ${result.source.spec.basis}`,
              kind: "mechanism",
              data: copy(result),
            },
          ]
        : [];
    },
    mechanismRestore(data) {
      const m = this.mech;
      if (m.busy || m.job?.phase === "running")
        throw new Error("Wait for the local path search to finish.");
      this.mechanismEdit();
      m.plan = initial();
      m.order = "";
      for (const [key, value] of Object.entries(m.plan)) {
        const next = data?.plan?.[key];
        if (typeof next === typeof value) m.plan[key] = next;
      }
      if (typeof data?.order === "string") m.order = data.order;
    },
    async mechanismOpen() {
      const m = this.mech;
      if (m.busy) return;
      try {
        const recent = await this.studioPost("mechanism/recent", {});
        m.recent = recent.jobs;
        const running = m.recent.find((item) => item.phase === "running");
        if (running || m.job?.phase === "running") {
          m.job = running || m.job;
          await this.mechanismPoll();
        } else if (!m.preview && !m.error) await this.mechanismMap();
        else this.$nextTick(() => this.mechanismPaint());
      } catch (e) {
        m.error = e.message;
      }
    },
    mechanismStop() {
      clearTimeout(timer);
      clearTimeout(animation);
      this.mech.playing = false;
    },
    async mechanismSave() {
      const m = this.mech;
      if (m.busy || !m.result?.data.validated) return;
      m.busy = true;
      m.error = m.saved = "";
      this.mechanismStop();
      try {
        const response = await this.studioPost("mechanism/animation", {
          folder: m.destination,
          id: m.result.id,
          digest: m.result.digest,
          confirm: true,
        });
        m.saved = "Saved animation, coordinates and energies in " + response.path;
      } catch (e) {
        m.error = e.message;
      } finally {
        m.busy = false;
      }
    },
    mechanismEdit(clearMap = false) {
      const m = this.mech;
      revision++;
      this.mechanismStop();
      if (clearMap) m.order = "";
      Object.assign(m, {
        review: null,
        result: null,
        preview: null,
        frame: 0,
        error: "",
        track: "path",
      });
    },
    mechanismFrom(key, builder) {
      const graph = builder === "modeling" ? this.md?.graph : this.ms?.g;
      const m = this.mech;
      if (
        !graph?.symbols?.length ||
        graph.isotopes?.some(Boolean) ||
        (builder === "modeling" && this.md?.cell)
      ) {
        m.error =
          "Choose an isolated builder structure with explicit hydrogens and natural masses.";
        return;
      }
      this.mechanismEdit(key !== "waypoint");
      const charge = (graph.charges || []).reduce((a, b) => a + b, 0);
      const spin = graph.multiplicity;
      if (key === "reactant") {
        m.plan.charge = charge;
        if (spin) m.plan.multiplicity = spin;
      }
      m.plan[key] = plain(
        graph.symbols,
        graph.positions,
        `charge=${charge}${spin ? ` multiplicity=${spin}` : ""}`,
      );
    },
    async mechanismMap(auto = false) {
      const m = this.mech;
      if (m.busy || m.job?.phase === "running") return;
      this.mechanismEdit(auto);
      const stamp = revision;
      m.busy = true;
      try {
        const mapping = m.order.trim()
          ? m.order
              .trim()
              .split(/[,\s]+/)
              .map(Number)
          : [];
        const result = await this.studioPost("mechanism/map", { ...m.plan, mapping });
        if (stamp !== revision) return;
        m.preview = result;
        m.order = result.mapping.join(" ");
        m.frame = Math.floor(result.images.length / 2);
      } catch (e) {
        m.error = e.message;
      } finally {
        m.busy = false;
      }
    },
    async mechanismSeed(candidate) {
      const m = this.mech;
      const text = candidate
        ? plain(m.preview.spec.symbols, candidate.positions, "Geometric hypothesis")
        : "";
      m.plan.waypoint = text;
      await this.mechanismMap();
    },
    async mechanismReview(start = false) {
      const m = this.mech;
      if (!m.preview || m.busy || m.job?.phase === "running") return;
      const stamp = revision;
      const ticket = m.review;
      m.error = "";
      m.review = null;
      m.busy = true;
      try {
        const plan = m.preview.plan;
        if (start) {
          const job = await this.studioPost("mechanism/start", {
            plan,
            approval: ticket.approval,
            confirm: true,
          });
          m.job = job;
          m.result = null;
          await this.mechanismPoll();
        } else {
          const review = await this.studioPost("mechanism/review", plan);
          if (revision === stamp) m.review = review;
        }
      } catch (e) {
        m.error = e.message;
      } finally {
        m.busy = false;
      }
    },
    async mechanismPoll(cancel = false) {
      const m = this.mech;
      clearTimeout(timer);
      if (!m.job) return;
      const id = m.job.id;
      try {
        const job = await this.studioPost(cancel ? "mechanism/cancel" : "mechanism/status", { id });
        if (m.job?.id !== id) return;
        m.job = job;
        if (job.phase === "running") {
          if (this.page === "mechanisms") timer = setTimeout(() => this.mechanismPoll(), 850);
          return;
        }
        m.recent = (await this.studioPost("mechanism/recent", {})).jobs;
        if (job.phase === "complete") await this.mechanismLoad(id);
        else m.error = job.error || "Search cancelled.";
      } catch (e) {
        m.error = e.message;
      }
    },
    async mechanismLoad(id) {
      const m = this.mech;
      if (m.job?.phase === "running") return;
      m.busy = true;
      try {
        const result = await this.studioPost("mechanism/result", { id });
        this.mechanismEdit();
        const { mapping, ...plan } = result.source.plan;
        m.plan = copy(plan);
        m.order = mapping.join(" ");
        m.preview = result.source;
        m.result = result;
        m.frame = result.data.peak ?? 0;
      } catch (e) {
        m.error = e.message;
      } finally {
        m.busy = false;
      }
    },
    mechanismFrames() {
      const m = this.mech,
        d = m.result?.data;
      if (!d) return m.preview?.images || [];
      if (m.track === "band") return d.band.map((p) => p.positions);
      if (m.track === "mode" && d.mode_vector) {
        const scale = 0.22 / Math.max(...d.mode_vector.map((v) => Math.hypot(...v)));
        return Array.from({ length: 25 }, (_, i) =>
          d.ts.positions.map((p, k) =>
            p.map((v, j) => v + scale * Math.sin((2 * Math.PI * i) / 24) * d.mode_vector[k][j]),
          ),
        );
      }
      return d.rows.map((row) => row.positions);
    },
    mechanismTrack(track) {
      this.mech.track = track;
      this.mechanismSet(track === "path" ? (this.mech.result?.data.peak ?? 0) : 0);
    },
    mechanismSet(index) {
      clearTimeout(animation);
      this.mech.playing = false;
      this.mech.frame = Number(index);
      this.mechanismPaint();
    },
    mechanismPlay() {
      const m = this.mech;
      if (m.playing) {
        this.mechanismSet(m.frame);
        return;
      }
      let direction = 1;
      m.playing = true;
      const tick = () => {
        if (this.page !== "mechanisms" || !m.playing) return;
        const n = this.mechanismFrames().length;
        if (n < 2) return;
        if (m.frame >= n - 1) direction = -1;
        if (m.frame <= 0) direction = 1;
        m.frame += direction;
        this.mechanismPaint();
        animation = setTimeout(tick, Math.max(42, Math.round(1800 / n)));
      };
      tick();
    },
    mechanismSchedule() {
      const stamp = revision;
      this.$nextTick(() =>
        requestAnimationFrame(() =>
          requestAnimationFrame(() => {
            if (stamp === revision) this.mechanismPaint(true);
          }),
        ),
      );
    },
    mechanismPaint(reset = false) {
      const m = this.mech,
        preview = m.preview;
      if (this.page !== "mechanisms" || !preview) return;
      const positions = this.mechanismFrames()[m.frame];
      if (!positions) return;
      const symbols = preview.spec.symbols;
      const guides = this.seedGuides(
        symbols.map((el, i) => ({
          el,
          radius: this.chemistry.elements[el]?.[1],
          x: positions[i][0],
          y: positions[i][1],
          z: positions[i][2],
        })),
      );
      this.drawMolecule(
        "mechanismScene",
        { symbols, positions, guides, changes: preview.changes },
        reset,
        [],
        true,
      );
      if (m.result?.data.validated) this.mechanismPlot();
    },
    mechanismPlot() {
      const m = this.mech,
        r = m.result,
        canvas = this.$refs.mechanismPlot;
      if (!canvas?.clientWidth || !r?.data.validated) return;
      const width = Math.max(255, canvas.clientWidth),
        height = 206;
      canvas.width = width * 3;
      canvas.height = height * 3;
      const c = canvas.getContext("2d"),
        dark = this.theme === "dark";
      c.scale(3, 3);
      c.fillStyle = dark ? "#152231" : "#ffffff";
      c.fillRect(0, 0, width, height);
      const series = r.relative,
        high = Math.max(...series),
        low = Math.min(...series);
      const x = (i) => 56 + ((width - 98) * i) / (series.length - 1),
        y = (v) => 167 - ((v - low) * 125) / (high - low);
      const text = dark ? "#d6ecfa" : "#294656",
        line = dark ? "#53dfd0" : "#067871";
      c.fillStyle = text;
      c.font = "600 12px system-ui";
      c.fillText("ΔE  /  kJ mol⁻¹", 10, 16);
      c.textAlign = "right";
      c.fillText("IRC frame", width - 8, 16);
      for (let i = 0; i < 4; i++) {
        const value = low + ((high - low) * i) / 3;
        c.font = "11px system-ui";
        c.fillText(value.toFixed(1), 46, y(value) + 4);
        c.fillStyle = dark ? "#32475e" : "#dce7ec";
        c.fillRect(51, y(value), width - 67, 1);
        c.fillStyle = text;
      }
      c.strokeStyle = line;
      c.lineWidth = 2.6;
      c.beginPath();
      series.forEach((v, i) => {
        c.lineTo(x(i), y(v));
      });
      c.stroke();
      c.textAlign = "center";
      c.font = "600 12px system-ui";
      for (const [i, name] of [
        [0, "R"],
        [r.data.peak, "TS"],
        [series.length - 1, "P"],
      ]) {
        c.fillText(name, x(i), 192);
        c.fillRect(x(i) - 4, y(series[i]) - 4, 8, 8);
      }
      if (m.track === "path") {
        c.fillStyle = dark ? "#ffc580" : "#b44c17";
        c.beginPath();
        c.arc(x(m.frame), y(series[m.frame]), 5, 0, 2 * Math.PI);
        c.fill();
      }
    },
    mechanismSelect(e) {
      const b = e.currentTarget.getBoundingClientRect(),
        m = this.mech;
      const fraction = (e.clientX - b.left - 56) / (b.width - 98);
      m.track = "path";
      this.mechanismSet(
        Math.round(Math.min(1, Math.max(0, fraction)) * (m.result.relative.length - 1)),
      );
    },
    mechanismEndpoint(key) {
      const m = this.mech;
      if (!m.result?.data.distinct) return;
      const spec = m.preview.spec;
      m.plan[key] = plain(spec.symbols, m.result.data.rows[0].positions, "Candidate minimum");
      if (key === "reactant") m.plan.product = plain(spec.symbols, spec.end, "Mapped product");
      m.order = spec.symbols.map((_, i) => i + 1).join(" ");
      m.plan.mode = "neb";
      m.plan.waypoint = "";
      this.mechanismMap();
    },
    mechanismCaption() {
      const m = this.mech,
        r = m.result;
      if (!r) return "Geometric interpolation only. Energy has not been evaluated.";
      const s = r.source.spec;
      return [
        modes[s.mode],
        `${s.method} / ${s.basis}`,
        `M = ${s.multiplicity}`,
        r.data.validated ? "IRC and harmonic checks passed" : "Unverified path",
        `Input SHA-256 ${r.digest}`,
      ].join(" · ");
    },
    mechanismPanel(kind) {
      const m = this.mech,
        r = m.result;
      this.mechanismSet(m.frame);
      const title = this.mechanismCaption();
      if (kind === "path")
        this.pubCanvas(
          this.$refs.mechanismScene,
          `${!r ? "Geometry" : m.track} · frame ${m.frame + 1}`,
          title,
        );
      else if (kind === "chart" && r?.data.validated)
        this.pubCanvas(this.$refs.mechanismPlot, "Electronic energy relative to reactant", title);
      else if (r)
        this.pubNote(
          "Stationary point checks",
          [
            title,
            `${r.data.engine} ${r.data.engine_version}`,
            `Atom mapping ${r.source.mapping.join(" ")}`,
            `Frequencies in cm⁻¹ ${r.data.frequency.map((f) => f.toFixed(2)).join(", ")}`,
            ...(r.data.validated
              ? [
                  `Forward barrier ${r.barrier.toFixed(4)} kJ/mol`,
                  `Reverse barrier ${r.reverse.toFixed(4)} kJ/mol`,
                ]
              : r.data.checks),
            "Harmonic HF model. No thermal, solvent or tunneling corrections.",
          ].join("\n"),
        );
    },
  };
}
