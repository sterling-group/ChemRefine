// biome-ignore lint/correctness/noUnusedVariables: mixed into the shared desktop builder.
function protocolStudio() {
  const copy = (value) => JSON.parse(JSON.stringify(value));
  const fresh = () => ({
    target: "native",
    mode: "composite",
    xyz: "",
    charge: 0,
    multiplicity: 1,
    method: "PBE",
    basis: "auto",
    refinement: "PBE0",
    high_basis: "auto",
    solvent: "none",
    waters: 0,
    cores: 4,
    maxcore: 1500,
  });
  const state = () => ({
    spec: fresh(),
    folder: "~",
    targets: null,
    example: "",
    tab: "plan",
    busy: false,
    message: "",
    error: "",
    review: null,
    saved: null,
    file: "input.yaml",
    raw: "",
    report: null,
    failure: null,
    recover: false,
    series: "energy",
  });
  return {
    protocol: state(),
    protocolModes: {
      composite: "Optimize → frequencies → single point",
      "opt-freq": "Optimize → frequencies",
      opt: "Optimize geometry",
      freq: "Frequencies at input geometry",
      sp: "Single point",
    },
    protocolCurves: {
      energy: "Electronic energy",
      scf: "Last SCF trace",
      gradient: "RMS gradient",
      displacement: "RMS displacement",
    },
    protocolTarget() {
      const p = this.protocol;
      return p.targets?.[p.spec.target] || null;
    },
    protocolDraft() {
      const p = this.protocol;
      return p.spec.xyz ? copy({ spec: p.spec, folder: p.folder }) : null;
    },
    protocolRestore(data) {
      const p = state();
      if (data?.spec) {
        for (const k of Object.keys(p.spec)) {
          if (typeof data.spec[k] === typeof p.spec[k]) p.spec[k] = data.spec[k];
        }
        if (typeof data.folder === "string") p.folder = data.folder;
      }
      this.protocol = p;
    },
    protocolRecords() {
      const p = this.protocol,
        records = [];
      if (p.review && this.protocolSame())
        records.push({
          kind: "protocol",
          label: `${p.review.summary.title} · ${this.protocolModes[p.spec.mode]}`,
          data: copy(p.review.summary),
        });
      if (p.report)
        records.push({
          kind: "protocol-output",
          label: `Output review · ${p.report.sha256.slice(0, 12)}`,
          data: copy(p.report),
        });
      return records;
    },
    async protocolPost(route, body) {
      const p = this.protocol;
      if (p.busy || this.page !== "protocols" || !this.desktopMode || this.staticMode) return null;
      p.message = p.error = "";
      p.busy = true;
      try {
        const result = await this.api("POST", `/api/protocols/${route}`, body, {
          quiet: true,
          onFailure: (e) => {
            p.error = e.error || "Check the protocol and try again.";
          },
        });
        if (!result && !p.error)
          p.error = "The local service is unavailable. Check saved files before trying again.";
        return this.protocol === p ? result : null;
      } catch {
        p.error = "Unable to check this request. Inspect your destination before retrying a save.";
        return null;
      } finally {
        p.busy = false;
      }
    },
    async protocolOpen() {
      const p = this.protocol;
      if (p.targets || p.busy) return;
      const reply = await this.protocolPost("options", {});
      if (!reply) return;
      p.targets = reply.targets;
      p.example = reply.xyz;
      if (!p.spec.xyz) {
        p.spec.xyz = p.example;
        await this.protocolReview();
      }
    },
    protocolEdit() {
      const p = this.protocol;
      p.saved = p.review = null;
      p.error = p.message = "";
    },
    protocolChangeTarget(value) {
      const p = this.protocol;
      this.protocolEdit();
      p.spec.target = value;
      p.recover = false;
      if (value === "gpu") {
        Object.assign(p.spec, { mode: "sp", solvent: "none", waters: 0 });
        const target = this.protocolTarget();
        if (!target.methods[p.spec.refinement]) p.spec.refinement = "PBE0";
        if (!target.bases.includes(p.spec.high_basis)) p.spec.high_basis = "auto";
      }
    },
    protocolSeed(source) {
      const p = this.protocol;
      if (source === "example") {
        this.protocolEdit();
        Object.assign(p.spec, { xyz: p.example, charge: 0, multiplicity: 1 });
        return;
      }
      const f = source === "builder" ? this.ms?.g : this.currentFrame();
      if (
        !f?.symbols?.length ||
        f.isotopes?.some(Boolean) ||
        (source === "builder" &&
          (!this.ms.report?.approval || this.ms.report.implicit_h || this.designPreview()))
      ) {
        p.error = "Use a committed molecule with explicit hydrogens and natural masses.";
        return;
      }
      this.protocolEdit();
      p.spec.xyz = `${[
        f.symbols.length,
        "Cartesian geometry",
        ...f.symbols.map((s, i) => [s, ...f.positions[i]].join(" ")),
      ].join("\n")}\n`;
      p.spec.charge = Number(source === "builder" ? this.ms.report.charge : this.molecule.charge);
      p.spec.multiplicity = Number(
        source === "builder" ? (f.multiplicity ?? 1) : this.molecule.multiplicity,
      );
      p.message = "Copied coordinates. Check the total charge and spin multiplicity.";
    },
    async protocolRead(event, log) {
      const file = event.target.files?.[0],
        p = this.protocol;
      event.target.value = "";
      if (!file || p.busy) return;
      if (log) this.protocolClearOutput();
      else this.protocolEdit();
      if (file.size > (log ? 24 : 1) * 1048576) {
        p.error = log ? "Choose one output up to 24 MiB." : "Choose one XYZ up to 1 MiB.";
        return;
      }
      p.busy = true;
      try {
        const text = await file.text();
        if (log) p.raw = text;
        else p.spec.xyz = text;
      } catch {
        p.error = "Could not read that file.";
      } finally {
        p.busy = false;
      }
      if (this.protocol === p && log && !p.error) await this.protocolAnalyze();
    },
    protocolBody() {
      const p = this.protocol,
        spec = copy(p.spec);
      for (const key of ["cores", "maxcore", "charge", "multiplicity", "waters"])
        if (typeof spec[key] !== "number") spec[key] = null;
      if (p.recover) spec.recovery = p.failure;
      return { spec, folder: p.folder.trim() };
    },
    protocolSame() {
      return this.protocol.review?.raw === JSON.stringify(this.protocolBody());
    },
    async protocolReview(save = false) {
      const p = this.protocol;
      if (p.busy) return;
      const body = this.protocolBody(),
        raw = JSON.stringify(body);
      if (save) {
        if (!p.review?.approval || !this.protocolSame()) {
          this.protocolEdit();
          p.error = "Review the changed inputs first.";
          return;
        }
        if (
          !window.confirm(
            "Write this reviewed protocol into a new private folder under " +
              p.review.folder +
              "? No job will start.",
          )
        )
          return;
        Object.assign(body, { approval: p.review.approval, confirm: true });
        p.review.approval = "";
      } else this.protocolEdit();
      const reply = await this.protocolPost(save ? "create" : "preview", body);
      if (!reply || JSON.stringify(this.protocolBody()) !== raw) return;
      if (save) {
        p.saved = reply;
        p.message = `Saved ${reply.path}`;
      } else {
        p.review = { ...reply, raw };
        p.file = reply.summary.steps[0].file;
      }
    },
    async protocolBuilder(visual = false) {
      const saved = this.protocol.saved;
      if (!saved || !this.protocolSame() || this.staticMode) return;
      if (!(await this.loadConfigFrom(saved.path, { reason: "open" }))) return;
      await this.showPage("builder");
      if (this.page !== "builder") return;
      this.showTab("left", "builder");
      this.showTab("right", "plan");
      if (visual && this.pendingReload?.path === saved.path) this.pendingReload.canvas = true;
      else if (visual && !this.pendingReload && this.savedPath === saved.path)
        await this.flowImportBuilder();
    },
    protocolClearOutput() {
      const p = this.protocol;
      if (p.recover) this.protocolEdit();
      p.recover = false;
      p.report = p.failure = null;
      p.error = p.message = "";
    },
    async protocolAnalyze() {
      const p = this.protocol;
      this.protocolClearOutput();
      const reply = await this.protocolPost("analyze", { text: p.raw });
      if (!reply) return;
      p.report = reply.report;
      p.failure = reply.recovery;
      p.series = Object.keys(this.protocolCurves).find((k) => p.report.series[k].length) || "";
      this.$nextTick(() => this.protocolPlot());
    },
    protocolRecover() {
      const p = this.protocol;
      if (!p.failure || p.spec.target !== "native") return;
      this.protocolEdit();
      p.recover = true;
      p.tab = "plan";
      p.message =
        "Review SlowConv and 500 SCF cycles against the current plan. Check that this failure belongs to your molecule and charge state.";
    },
    protocolNote() {
      const r = this.protocol.report;
      if (!r) return;
      this.pubNote(
        `Output review · ${r.complete ? "parsed" : "provisional"}`,
        [
          r.keywords,
          `Electronic energy ${r.energy_hartree ?? "unavailable"} Ha`,
          `Imaginary modes ${r.imaginary_modes?.length ?? "unknown"}`,
          ...r.notes,
          `SHA-256 ${r.sha256}`,
        ].join("\n"),
      );
    },
    protocolPlot() {
      const p = this.protocol,
        canvas = this.$refs.protocolPlot,
        values = p.report?.series[p.series];
      if (!canvas || !values?.length) return;
      const ctx = canvas.getContext("2d"),
        min = Math.min(...values),
        max = Math.max(...values);
      const top = 60,
        bottom = 305,
        left = 200,
        right = 950;
      const y = (v) =>
        min === max ? (bottom + top) / 2 : bottom - ((v - min) / (max - min)) * (bottom - top);
      const x = (i) =>
        values.length === 1
          ? (left + right) / 2
          : left + (i * (right - left)) / (values.length - 1);
      ctx.fillStyle = "#f9fcfd";
      ctx.fillRect(0, 0, 1000, 380);
      ctx.fillStyle = "#123454";
      ctx.font = "600 22px system-ui";
      ctx.fillText(`${this.protocolCurves[p.series]} · ${p.report.units[p.series]}`, 24, 33);
      ctx.font = "18px monospace";
      ctx.lineWidth = 1;
      for (const v of min === max ? [min] : [min, (min + max) / 2, max]) {
        ctx.fillText(v.toPrecision(10), 20, y(v) + 6, 165);
        ctx.strokeStyle = "#ccdce7";
        ctx.beginPath();
        ctx.moveTo(left, y(v));
        ctx.lineTo(right, y(v));
        ctx.stroke();
      }
      ctx.fillText("1", x(0) - 5, 338);
      if (values.length > 1) ctx.fillText(String(values.length), right - 20, 338);
      ctx.fillText("Displayed sample", left + 270, 365);
      ctx.strokeStyle = "#007a82";
      ctx.lineWidth = 3;
      ctx.beginPath();
      for (const [i, v] of values.entries()) ctx.lineTo(x(i), y(v));
      ctx.stroke();
      ctx.fillStyle = "#b54c14";
      ctx.beginPath();
      ctx.arc(x(values.length - 1), y(values.at(-1)), 6, 0, Math.PI * 2);
      ctx.fill();
    },
  };
}
