"use strict";
// biome-ignore lint/correctness/noUnusedVariables: classic script composed with the desktop app
function spectroscopyStudio() {
  const tabs = {
    ir: "Infrared",
    raman: "Raman",
    nmr: "NMR",
    uv: "UV–Vis",
    epr: "EPR",
    xas: "X-ray absorption",
    ms: "Mass spectrometry",
  };
  const copy = (v) => JSON.parse(JSON.stringify(v));
  const kinds = ["ir", "raman", "nmr", "uv", "ms"];
  const fmt = (v) => (Number.isFinite(v) ? Number(v.toPrecision(7)).toString() : "—");
  const hints = {
    ir: "Wavenumber in cm⁻¹ and IR strength. Import a Molden vibration file with intensities to animate a mode.",
    raman:
      "Raman shift in cm⁻¹ and strength. For modes use a Molden file with Raman intensities in column two of INT.",
    nmr: "One site per line. Enter ppm, integral, then optional J:count groups in Hz. For example, 1.2 3 7:2 | methyl.",
    uv: "One excited state per row. Enter energy or wavelength and oscillator strength. Add | followed by its assignment.",
  };
  const example = {
    ir: "[Molden Format]\n[FREQ]\n2000\n[FR-COORD]\nC 0 0 0\nO 2.1 0 0\n[FR-NORM-COORD]\nvibration 1\n-0.4 0 0\n0.3 0 0\n[INT]\n1 1",
    raman: "620 0.4 | Bend\n1080 1 | Stretch",
    uv: "2.8 0.16 | State 1\n3.15 0.23 | State 2\n4.1 0.04 | State 3",
    nmr: "1.25 3 7:2 | Methyl\n3.6 2 7:3 | Methylene",
    ms: "",
  };
  const init = (kind) => ({
    source:
      kind === "ms"
        ? "Example formula and fragment hypotheses"
        : "Illustrative inputs · no measured data",
    plan: {
      kind,
      text: example[kind],
      experiment: "",
      width: kind === "nmr" ? 1 : kind === "uv" ? 20 : 12,
      scale: 1,
      shift: 0,
      tolerance: kind === "nmr" ? 0.015 : kind === "ms" ? 10 : 5,
      unit: "eV",
      nmr: "shift",
      reference: 0,
      mhz: 400,
      formula: kind === "ms" ? "C2H6O" : "",
      charge: 1,
      fragments: kind === "ms" ? "C2H4" : "",
      smiles: kind === "ms" ? "CCO" : "",
    },
    result: null,
    approval: "",
    index: 0,
    edited: false,
  });
  const fresh = () => Object.fromEntries(kinds.map((k) => [k, init(k)]));
  let revision = 0,
    animation,
    axis;
  return {
    ...resonanceStudio(),
    spectra: {
      tabs,
      tab: "ir",
      forms: fresh(),
      busy: false,
      error: "",
      saved: "",
      offset: 0,
      folder: "~",
      amplitude: 0.15,
      phase: 0,
      playing: false,
      scores: {
        count: "Matched points",
        excluded: "Outside range",
        scale: "Amplitude",
        rmse: "RMSE",
        correlation: "Correlation",
      },
    },
    spectroscopyNumber: fmt,
    spectroscopyCurrent() {
      return this.spectra.forms[this.spectra.tab] || this.spectra.forms.ir;
    },
    spectroscopyUnit() {
      return { ir: "cm⁻¹", raman: "cm⁻¹", nmr: "ppm", ms: "m/z", uv: "nm" }[this.spectra.tab] || "";
    },
    spectroscopyHint() {
      const tab = this.spectra.tab;
      return (
        (hints[tab] || "") +
        (["ir", "raman"].includes(tab) ? " In a table, add | and a label after the strength." : "")
      );
    },
    spectroscopyDraft() {
      const s = this.spectra;
      const forms = Object.fromEntries(kinds.map((k) => [k, copy(s.forms[k].plan)]));
      return { tab: s.tab, forms, resonance: this.resonanceDraft() };
    },
    spectroscopyRestore(data) {
      this.spectroscopyStop();
      const s = this.spectra;
      s.forms = fresh();
      s.tab = Object.hasOwn(tabs, data?.tab) ? data.tab : "ir";
      s.saved = s.error = "";
      s.offset = 0;
      for (const k of kinds) {
        const item = s.forms[k],
          plan = data?.forms?.[k];
        if (!plan) continue;
        for (const [field, v] of Object.entries(item.plan)) {
          if (field !== "kind" && typeof plan[field] === typeof v) item.plan[field] = plan[field];
        }
        item.edited = true;
        item.source = "Restored inputs";
      }
      this.resonanceRestore(data?.resonance);
    },
    spectroscopyRecords() {
      const records = this.resonanceRecords();
      for (const kind of kinds) {
        const p = this.spectra.forms[kind];
        if (p.result)
          records.push({
            kind: "spectroscopy",
            label: `${tabs[kind]} · ${p.source}`,
            data: copy({ plan: p.plan, result: p.result, source: p.source }),
          });
      }
      return records;
    },
    spectroscopyStop() {
      revision++;
      this.spectra.busy = false;
      this.spectroscopyPause();
      this.resonanceStop();
    },
    spectroscopyPause() {
      clearTimeout(animation);
      this.spectra.playing = false;
    },
    async spectroscopyOpen() {
      if (!kinds.includes(this.spectra.tab)) {
        await this.resonanceOpen();
        return;
      }
      const p = this.spectroscopyCurrent();
      if (!p.result && !p.edited && !this.spectra.error) await this.spectroscopyAnalyze();
      else this.spectroscopySchedule();
    },
    async spectroscopyTab(kind) {
      if (!Object.hasOwn(tabs, kind) || this.spectra.tab === kind) return;
      this.spectroscopyStop();
      const s = this.spectra;
      s.tab = kind;
      s.offset = 0;
      s.saved = s.error = "";
      s.phase = 0;
      s.offset = 36 * Math.floor(this.spectroscopyCurrent().index / 36);
      await this.spectroscopyOpen();
    },
    spectroscopyReset() {
      const s = this.spectra;
      if (!kinds.includes(s.tab)) return;
      s.forms[s.tab] = init(s.tab);
      this.spectroscopyPause();
      s.offset = 0;
      return this.spectroscopyAnalyze();
    },
    spectroscopyEdit() {
      this.spectroscopyPause();
      const p = this.spectroscopyCurrent();
      p.result = null;
      p.index = 0;
      p.approval = "";
      p.edited = true;
      p.source = "Edited inputs";
      this.spectra.saved = this.spectra.error = "";
      this.spectra.offset = 0;
    },
    async spectroscopyFile(event, field) {
      const file = event.target.files[0],
        s = this.spectra;
      event.target.value = "";
      if (!file || s.busy) return;
      const stamp = revision,
        p = this.spectroscopyCurrent();
      s.busy = true;
      try {
        if (file.size > (field === "text" ? 2 : 1) * 1048576)
          throw Error("Choose a smaller text file.");
        const raw = await file.text();
        if (stamp !== revision) return;
        this.spectroscopyEdit();
        p.plan[field] = raw;
        p.source =
          field === "text" ? "Imported transition table" : "Edited inputs with experimental data";
      } catch (e) {
        if (stamp === revision) s.error = e.message;
      } finally {
        if (stamp === revision) s.busy = false;
      }
    },
    async spectroscopyAnalyze() {
      const s = this.spectra;
      if (
        !kinds.includes(s.tab) ||
        s.busy ||
        this.page !== "spectroscopy" ||
        !this.desktopMode ||
        this.staticMode
      )
        return;
      const p = this.spectroscopyCurrent(),
        stamp = ++revision,
        body = copy(p.plan);
      this.spectroscopyPause();
      p.result = null;
      p.approval = "";
      s.error = s.saved = "";
      s.busy = true;
      s.phase = s.offset = p.index = 0;
      try {
        const response = await this.studioPost("spectroscopy/analyze", body);
        if (stamp !== revision || JSON.stringify(p.plan) !== JSON.stringify(body)) return;
        p.result = response.result;
        p.approval = response.approval;
        this.spectroscopySchedule();
      } catch (e) {
        if (stamp === revision) s.error = e.message;
      } finally {
        if (stamp === revision) s.busy = false;
      }
    },
    async spectroscopySave() {
      const s = this.spectra,
        p = this.spectroscopyCurrent(),
        stamp = revision;
      if (!p.result || !p.approval || s.busy) return;
      s.busy = true;
      s.saved = s.error = "";
      try {
        const reply = await this.studioPost("spectroscopy/export", {
          plan: p.plan,
          approval: p.approval,
          confirm: true,
          folder: s.folder,
        });
        if (stamp === revision) s.saved = `Saved in ${reply.path}`;
      } catch (e) {
        if (stamp === revision) s.error = e.message;
      } finally {
        if (stamp === revision) s.busy = false;
      }
    },
    spectroscopyLines() {
      const start = this.spectra.offset;
      return this.spectroscopyCurrent().result?.entries.slice(start, start + 36) || [];
    },
    spectroscopySelected() {
      const p = this.spectroscopyCurrent();
      return p.result?.entries[p.index];
    },
    spectroscopyChoose(i) {
      const s = this.spectra;
      this.spectroscopyCurrent().index = i;
      s.offset = Math.floor(i / 36) * 36;
      s.phase = 0;
      this.spectroscopyPaint();
    },
    spectroscopyMode(reset = false) {
      if (this.page !== "spectroscopy" || !["ir", "raman"].includes(this.spectra.tab)) return;
      const geometry = this.spectroscopyCurrent().result?.geometry;
      if (!geometry) return;
      const selected = this.spectroscopySelected();
      const size = this.spectra.amplitude * Math.sin(this.spectra.phase);
      const positions = geometry.positions.map((p, i) =>
        p.map((value, j) => value + size * selected.vectors[i][j]),
      );
      this.drawMolecule(
        "spectroscopyMode",
        { positions, symbols: geometry.symbols, guides: geometry.guides },
        reset,
        [],
        true,
      );
    },
    spectroscopyAnimate() {
      const s = this.spectra;
      if (s.playing) {
        this.spectroscopyPause();
        return;
      }
      s.playing = true;
      const tick = () => {
        if (this.page !== "spectroscopy" || !s.playing) return;
        s.phase += Math.PI / 15;
        this.spectroscopyMode();
        animation = setTimeout(tick, 45);
      };
      tick();
    },
    spectroscopySchedule() {
      this.$nextTick?.(() =>
        requestAnimationFrame(() => requestAnimationFrame(() => this.spectroscopyPaint(true))),
      );
    },
    spectroscopyPick(e) {
      if (!axis) return;
      const r = this.spectroscopyCurrent().result,
        box = e.currentTarget.getBoundingClientRect();
      const x = axis(((e.clientX - box.left) * 1200) / box.width);
      let best = 0;
      for (let i = 1; i < r.entries.length; i++) {
        if (Math.abs(r.entries[i].aligned - x) < Math.abs(r.entries[best].aligned - x)) best = i;
      }
      this.spectroscopyChoose(best);
    },
    spectroscopyPanel() {
      const p = this.spectroscopyCurrent(),
        r = p.result;
      if (!r) return;
      this.pubCanvas(
        this.$refs.spectroscopyPlot,
        tabs[r.kind],
        [
          p.source,
          r.line_shape,
          `Units ${r.unit}`,
          `Axis shift ${r.shift}`,
          r.kind === "ms"
            ? `Ion ${r.formula} charge ${r.charge}`
            : `FWHM ${p.plan.width} ${r.kind === "nmr" ? "Hz" : r.unit}`,
          `Input SHA-256 ${r.sha256}`,
        ].join(" · "),
      );
    },
    spectroscopyPaint(reset = false) {
      const s = this.spectra;
      if (this.page !== "spectroscopy" || !kinds.includes(s.tab)) return;
      const canvas = this.$refs?.spectroscopyPlot,
        p = this.spectroscopyCurrent(),
        r = p.result;
      if (!canvas || !r) return;
      const c = canvas.getContext("2d");
      const mass = r.kind === "ms",
        fit = r.fit;
      const observed = mass ? r.y : fit?.observed || [];
      const measuredX = mass ? r.x : fit?.x || [];
      const calcX = mass ? r.entries.map((t) => t.x) : r.x.map((v) => v + r.shift);
      const calcY = mass ? r.entries.map((t) => t.strength) : r.y.map((v) => v * (fit?.scale ?? 1));
      const low = calcX.reduce((a, b) => Math.min(a, b), Math.min(...measuredX)),
        high = calcX.reduce((a, b) => Math.max(a, b), Math.max(...measuredX));
      const pad = mass ? Math.max(0.35, (high - low) * 0.04) : 0;
      const from = r.reverse ? high + pad : low - pad,
        to = r.reverse ? low - pad : high + pad;
      const bottom = Math.min(0, ...observed),
        top = calcY.reduce((a, b) => Math.max(a, b), Math.max(0, ...observed));
      const X = (v) => 136 + (1002 * (v - from)) / (to - from),
        Y = (v) => 461 - (360 * (v - bottom)) / (top - bottom || 1);
      axis = (px) => from + ((px - 136) * (to - from)) / 1002;
      const ink = "#183451",
        blue = "#087870",
        orange = "#be561f";
      c.fillStyle = "#fbfdff";
      c.fillRect(0, 0, 1200, 568);
      c.fillStyle = ink;
      c.font = "bold 26px system-ui";
      c.fillText(tabs[r.kind], 34, 46, 490);
      c.font = "600 19px system-ui";
      c.fillStyle = blue;
      c.fillText(mass ? "Isotope pattern" : fit ? "Scaled prediction" : "Prediction", 716, 45);
      if (observed.length) {
        c.fillStyle = orange;
        c.fillText("Measured", 983, 45);
      }
      c.font = "18px ui-monospace, monospace";
      c.fillStyle = ink;
      c.fillText(mass ? "Relative intensity / %" : "Signal / a.u.", 34, 82);
      c.textAlign = "center";
      for (let i = 0; i <= 5; i++) {
        const x = from + ((to - from) * i) / 5,
          y = bottom + ((top - bottom) * i) / 5;
        c.fillStyle = "#deE8EF";
        c.fillRect(130, Y(y), 1016, 1);
        c.fillStyle = ink;
        c.fillText(fmt(x), X(x), 498, 118);
        c.fillText(fmt(y), 65, Y(y) + 6, 110);
      }
      const line = (xs, ys, color, offset) => {
        c.strokeStyle = color;
        c.lineWidth = 3;
        c.beginPath();
        for (let i = 0; i < xs.length; i++) {
          const x = X(xs[i]) + offset;
          if (mass) c.moveTo(x, Y(0));
          c.lineTo(x, Y(ys[i]));
        }
        c.stroke();
      };
      line(calcX, calcY, blue, mass && observed.length ? -2 : 0);
      line(measuredX, observed, orange, mass ? 2 : 0);
      const active = this.spectroscopySelected();
      c.fillStyle = ink;
      c.font = "bold 20px system-ui";
      c.fillText(
        `${{ ir: "Wavenumber", raman: "Raman shift", uv: "Wavelength", nmr: "Chemical shift", ms: "Mass / charge" }[r.kind]}  (${r.unit})`,
        624,
        543,
      );
      c.strokeStyle = "#647793";
      c.lineWidth = 2;
      c.setLineDash([5, 6]);
      c.beginPath();
      c.moveTo(X(active.aligned), 101);
      c.lineTo(X(active.aligned), 461);
      c.stroke();
      c.setLineDash([]);
      c.textAlign = "right";
      c.font = "18px system-ui";
      c.fillText(`${active.label} · ${fmt(active.aligned)} ${r.unit}`, 1139, 81, 780);
      c.textAlign = "left";
      this.spectroscopyMode(reset);
    },
  };
}
