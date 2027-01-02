// biome-ignore lint/correctness/noUnusedVariables: classic script composed by builder
function pathStudio() {
  let frame,
    timer,
    seq = 0,
    phase = 0;
  const captions = ["Separated", "Approach", "Exchange", "Departure", "Separated"];
  return {
    way: {
      tab: "transfer",
      busy: false,
      playing: false,
      labels: true,
      step: 2,
      amplitude: 0,
      source: "doublet",
      run: "example",
      data: null,
      review: null,
      status: { state: "idle" },
      text: "",
      targets: "",
      drafts: {},
      error: "",
      changed: false,
      focus: -1,
    },
    async pathOpen() {
      const w = this.way;
      if (!w.data && !w.busy && !w.changed && !w.error) await this.pathTab(w.tab);
      else this.$nextTick(() => this.pathPaint());
      await this.pathStatus();
    },
    pathStop() {
      if (frame) cancelAnimationFrame(frame);
      frame = 0;
      this.way.playing = false;
      clearTimeout(timer);
    },
    async pathStatus(action = "status") {
      const w = this.way;
      clearTimeout(timer);
      try {
        const prior = w.status.state;
        const status = await this.studioPost(
          "research/" + action,
          action === "run"
            ? { approval: w.review.approval, confirm: true }
            : action === "cancel"
              ? { confirm: true, id: w.status.id }
              : {},
        );
        if (action === "review") {
          w.review = status;
          return;
        }
        if (action === "run") w.review = null;
        w.status = status;
        if (status.state === "complete" && prior === "running" && w.tab === "transfer")
          await this.pathLoad(status.id);
        if (status.state === "running" && this.page === "pathways")
          timer = setTimeout(() => this.pathStatus(), 900);
      } catch (e) {
        w.error = e.message;
        w.review = null;
      }
    },
    pathInputs() {
      const w = this.way;
      return {
        text: w.text,
        targets: w.targets,
        changed: w.changed,
        example: w.data?.example || "",
        step: w.step,
      };
    },
    pathReset() {
      this.pathStop();
      seq++;
      Object.assign(this.way, {
        data: null,
        review: null,
        changed: false,
        busy: false,
        error: "",
        text: "",
        targets: "",
        drafts: {},
      });
    },
    async pathTab(tab) {
      const w = this.way;
      if (tab === w.tab && (w.changed || w.data || w.busy)) return;
      if (w.tab !== "transfer" && (w.text || w.changed)) w.drafts[w.tab] = this.pathInputs();
      const cached = w.drafts[tab];
      this.pathPause();
      seq++;
      Object.assign(w, {
        tab,
        review: null,
        data: null,
        error: "",
        targets: "",
        text: "",
        changed: false,
        busy: false,
      });
      if (cached) {
        Object.assign(w, cached);
        if (cached.changed) return;
        await this.pathLoad(cached.example);
        if (w.tab === tab && w.data?.frames?.[cached.step]) this.pathSet(cached.step);
        return;
      }
      return this.pathLoad(tab === "transfer" ? w.run : tab === "irc" ? "path" : "good");
    },
    async pathLoad(key = "") {
      const w = this.way,
        stamp = ++seq,
        transfer = w.tab === "transfer";
      this.pathPause();
      w.busy = true;
      w.error = "";
      w.data = null;
      try {
        const d = await this.studioPost(
          transfer ? "research/transfer" : "research/path",
          transfer
            ? { id: key }
            : { kind: w.tab, example: key, text: key ? "" : w.text, targets: key ? "" : w.targets },
        );
        if (stamp !== seq) return;
        if (transfer) w.run = key;
        else if (key) {
          w.text = d.text;
          w.targets = "";
        }
        Object.assign(w, {
          data: d,
          changed: false,
          step: transfer ? 2 : 0,
          amplitude: 0,
          focus: -1,
        });
        this.$nextTick(() => this.pathPaint(true));
      } catch (e) {
        if (stamp === seq) w.error = e.message;
      } finally {
        if (stamp === seq) w.busy = false;
      }
    },
    pathPause() {
      if (frame) cancelAnimationFrame(frame);
      this.way.playing = false;
      frame = 0;
    },
    pathDirty() {
      this.pathPause();
      this.way.changed = true;
      this.way.data = null;
      this.way.busy = false;
      seq++;
    },
    async pathFile(e) {
      const file = e.target.files[0];
      e.target.value = "";
      if (!file) return;
      if (file.size > 4194304) {
        this.way.error = "Choose an XYZ under 4 MiB.";
        return;
      }
      const tag = seq;
      try {
        const text = await file.text();
        if (seq === tag) {
          this.way.text = text;
          this.pathDirty();
        }
      } catch (err) {
        this.way.error = err.message;
      }
    },
    pathInfo() {
      const w = this.way,
        d = w.data;
      if (!d) return "";
      if (w.tab === "mode") return d.frequency + " cm⁻¹ · " + d.verdict;
      if (w.tab === "irc")
        return "Frame " + (w.step + 1) + " of " + d.frames.length + " · " + d.verdict;
      return (
        captions[w.step] +
        " · " +
        d.frames[w.step].distances.map((x) => x.toFixed(4)).join(" / ") +
        " Å"
      );
    },
    pathSet(v) {
      this.pathPause();
      if (this.way.tab === "mode") this.way.amplitude = Number(v);
      else this.way.step = Number(v);
      this.pathPaint();
    },
    pathPlay() {
      const w = this.way;
      if (!w.data || w.playing) {
        this.pathPause();
        return;
      }
      let t = 0,
        dir = w.step >= (w.data.frames?.length || 1) - 1 ? -1 : 1;
      phase = Math.asin(w.amplitude);
      w.playing = true;
      const next = (now) => {
        if (!w.playing || this.page !== "pathways" || !w.data) return;
        const mode = w.tab === "mode";
        if (!t) t = now;
        const elapsed = now - t;
        if (elapsed >= (mode ? 33 : Math.min(870, Math.max(65, 4500 / w.data.frames.length)))) {
          if (mode) {
            phase += Math.min(elapsed, 100) / 440;
            w.amplitude = Math.sin(phase);
          } else {
            if (w.step === w.data.frames.length - 1) dir = -1;
            if (!w.step) dir = 1;
            w.step += dir;
          }
          this.pathPaint();
          t = now;
        }
        frame = requestAnimationFrame(next);
      };
      frame = requestAnimationFrame(next);
    },
    pathPaint(reset = false) {
      const w = this.way,
        d = w.data;
      if (!d || this.page !== "pathways") return;
      const f = d.frames?.[w.step] || d;
      let positions = f.positions;
      if (w.tab === "mode")
        positions = f.positions.map((p, i) => p.map((v, j) => v + d.vectors[i][j] * w.amplitude));
      const symbols = f.symbols || d.symbols;
      // Keep both H-H distances readable at the asymptote without changing any measurement.
      if (w.tab === "transfer")
        positions = positions.map(([, , z]) => [Math.max(-3, Math.min(3, z)), 0, 0]);
      const changes =
        w.tab === "transfer"
          ? w.step === 2
            ? [
                { rows: [1, 2], gained: false },
                { rows: [2, 3], gained: true },
              ]
            : []
          : w.focus < 0
            ? d.changes.slice(0, w.tab === "mode" ? 2 : 12)
            : [d.changes[w.focus]];
      const guides = this.seedGuides(
        symbols.map((el, i) => ({
          el,
          radius: this.chemistry.elements[el]?.[1],
          x: positions[i][0],
          y: positions[i][1],
          z: positions[i][2],
        })),
      );
      this.drawMolecule("wayScene", { symbols, positions, guides, changes }, reset, [], w.labels);
      if (w.tab !== "mode") this.pathPlot();
    },
    pathLine() {
      const w = this.way;
      if (!w.data?.frames) return [];
      if (w.tab === "transfer") return w.data.frames.map((f) => f[w.source].delta);
      if (!w.data.frames.every((f) => Number.isFinite(f.energy))) return [];
      return w.data.frames.map((f) => (f.energy - w.data.frames[0].energy) * this.chemistry.kj);
    },
    pathPlot() {
      const canvas = this.$refs.wayPlot,
        ys = this.pathLine();
      if (!ys.length || !canvas?.clientWidth) return;
      const width = Math.max(canvas.clientWidth, 230),
        height = 206,
        dark = this.theme === "dark";
      canvas.width = width * 3;
      canvas.height = height * 3;
      const c = canvas.getContext("2d");
      c.scale(3, 3);
      c.fillStyle = dark ? "#152231" : "#fff";
      c.fillRect(0, 0, width, height);
      const low = Math.min(...ys),
        high = Math.max(...ys),
        delta = high - low || 1;
      const x = (i) => 72 + ((width - 105) * i) / (ys.length - 1),
        y = (i) => (high === low ? 104 : 159 - ((ys[i] - low) * 118) / delta);
      const fg = dark ? "#d2e5fa" : "#2c485d",
        teal = dark ? "#63e2cd" : "#007875";
      c.font = "600 12px system-ui";
      c.fillStyle = fg;
      c.fillText("ΔE  /  kJ mol⁻¹", 12, 17);
      c.textAlign = "right";
      c.fillText("Frame", width - 22, 17);
      c.font = "11px system-ui";
      for (let i = 0; i <= 4; i++) {
        const v = 159 - (118 * i) / 4;
        c.beginPath();
        c.moveTo(68, v);
        c.lineTo(width - 20, v);
        c.strokeStyle = dark ? "#384b65" : "#dbe5eb";
        c.stroke();
        c.fillStyle = fg;
        c.fillText(
          (high === low ? low + (delta * (i - 2)) / 4 : low + (delta * i) / 4).toFixed(2),
          61,
          v + 4,
        );
      }
      c.beginPath();
      ys.forEach((_, i) => {
        c.lineTo(x(i), y(i));
      });
      c.strokeStyle = teal;
      c.lineWidth = 2.5;
      c.stroke();
      c.textAlign = "center";
      ys.forEach((_, i) => {
        if (i !== this.way.step && i % Math.ceil(ys.length / Math.max(1, (width - 100) / 50)))
          return;
        c.fillStyle = i === this.way.step ? (dark ? "#fdb569" : "#b54a12") : teal;
        c.beginPath();
        c.arc(x(i), y(i), i === this.way.step ? 6 : 3, 0, 2 * Math.PI);
        c.fill();
        c.fillText(String(i + 1), x(i), 186);
      });
    },
    pathPoint(event) {
      const b = event.currentTarget.getBoundingClientRect(),
        n = this.way.data.frames.length - 1;
      this.pathSet(
        Math.max(0, Math.min(n, Math.round(((event.clientX - b.left - 72) * n) / (b.width - 105)))),
      );
    },
    pathPanel() {
      const w = this.way;
      this.pathPause();
      this.pubCanvas(
        this.$refs.wayScene,
        this.pathInfo(),
        w.tab === "transfer"
          ? "H₃ · illustrative geometry. Separations above 3 Å compressed."
          : w.data.note + " SHA-256 " + w.data.digest,
      );
    },
    pathNote() {
      const w = this.way,
        d = w.data;
      this.pubNote(
        this.pathInfo(),
        [
          d.note,
          ...(d.reference_digest
            ? [
                "Reference SHA-256 " + d.reference_digest,
                "Contact mismatches (direct then reversed) " + d.comparisons.join(", "),
              ]
            : []),
          ...d.changes.map(
            (p) => p.name + " · " + p.start.toFixed(3) + " → " + p.end.toFixed(3) + " Å",
          ),
          "Input SHA-256 " + d.digest,
        ].join("\n"),
      );
    },
  };
}
