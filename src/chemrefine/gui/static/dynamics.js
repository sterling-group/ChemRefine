// biome-ignore lint/correctness/noUnusedVariables: classic script composed by builder
function dynamicsStudio() {
  let revision = 0;
  const copy = (x) => JSON.parse(JSON.stringify(x));
  const tabs = {
    batch: "Concentrations",
    span: "Energetic span",
    ensemble: "Ensembles",
    isotope: "Isotope effect",
  };
  const actions = {
    batch: "Solve trajectories",
    span: "Analyze cycle",
    ensemble: "Calculate ensemble",
    isotope: "Estimate isotope effect",
  };
  const fields = {
    fractions: "Light",
    heavy: "Heavy",
    lower: "Barrier − σ",
    higher: "Barrier + σ",
  };
  const defaults = () => ({
    batch: {
      network: null,
      species:
        "A | 0.50 | 1 | -\nB | 0.50 | 1 | -\nI | 0 | 2 | -\nP | 0 | 2 | product\nQ | 0 | 2 | product",
      steps: "A + B -> I | 65 | 75\nI -> P | 70 | -\nI -> Q | 72 | -",
      start_molar: 1,
      temperature: 300,
      temperature_end: 365,
      pressure: 1,
      pressure_end: 6,
      seconds: 1,
      selected: 2,
      order: 1,
      kie: 2.5,
      sigma: 1.5,
    },
    span: {
      temperature: 298.15,
      delta: -28,
      text: "Resting complex | 0 | 54\nAdduct | -15 | 38\nBound product | -22 | 26",
    },
    ensemble: {
      temperature: 298.15,
      cutoff: 100,
      text: "Anti | 0 | 1 | 32 78 380 894 1140 2950\nGauche | 2.3 | 2 | 18 65 392 903 1138 2947",
    },
    isotope: {
      temperature: 298.15,
      cutoff: 100,
      correction: 0,
      light: "460 1210 3090 | -1020 420 1160",
      heavy: "445 1160 2220 | -750 416 1105",
    },
  });
  const fmt = (n, d = 4) =>
    Number.isFinite(n)
      ? Math.abs(n) >= 1e5 || (n !== 0 && Math.abs(n) < 1e-3)
        ? n.toExponential(2)
        : Number(n.toFixed(d)).toString()
      : "—";
  const palette = ["#257caa", "#cb6837", "#8266bf", "#058575", "#ac4261", "#8b7621", "#468b4d"];
  const color = (i, dark) =>
    i < palette.length && !dark
      ? palette[i]
      : `hsl(${(i * 137 + 174) % 360} 57% ${dark ? 68 : 40}%)`;
  const sheet = (canvas, dark, height) => {
    if (!canvas?.clientWidth) return null;
    const width = Math.max(245, canvas.clientWidth);
    canvas.width = width * 3;
    canvas.height = height * 3;
    const c = canvas.getContext("2d");
    c.scale(3, 3);
    const ink = dark ? "#dfedfa" : "#1b3950",
      edge = dark ? "#30465c" : "#d9e4ea";
    c.fillStyle = dark ? "#152231" : "#ffffff";
    c.fillRect(0, 0, width, height);
    c.lineCap = "round";
    c.lineJoin = "round";
    c.font = "600 12px system-ui";
    return { c, width, ink, edge };
  };
  return {
    dyn: {
      tabs,
      actions,
      fields,
      forms: defaults(),
      tab: "batch",
      result: null,
      error: "",
      busy: false,
      frame: 80,
      product: 0,
      field: "fractions",
      point: 0,
      heavy: false,
      highlight: -1,
      source: "",
      draft: false,
    },
    dynFmt: fmt,
    dynColor(i) {
      return color(i, this.theme === "dark");
    },
    dynamicsOpen() {
      this.$nextTick(() => this.dynPaint());
    },
    dynamicsDraft() {
      return { tab: this.dyn.tab, forms: copy(this.dyn.forms) };
    },
    dynamicsRestore(data) {
      this.dynClear();
      const d = this.dyn;
      d.forms = defaults();
      d.tab = Object.hasOwn(tabs, data?.tab) ? data.tab : "batch";
      for (const [tab, form] of Object.entries(d.forms)) {
        const old = data?.forms?.[tab];
        if (!old) continue;
        for (const key of Object.keys(form)) {
          if (key !== "network" && typeof old[key] === typeof form[key]) form[key] = old[key];
        }
        if (
          tab === "batch" &&
          old.network &&
          Array.isArray(old.network.states) &&
          Array.isArray(old.network.links)
        ) {
          form.network = copy(old.network);
          form.species = form.steps = "";
        }
      }
    },
    dynamicsRecords() {
      const d = this.dyn;
      return d.result
        ? [
            {
              label: tabs[d.tab],
              kind: "dynamics",
              data: { action: d.tab, plan: copy(d.forms[d.tab]), result: copy(d.result) },
            },
          ]
        : [];
    },
    dynClear() {
      revision++;
      Object.assign(this.dyn, {
        result: null,
        error: "",
        frame: 80,
        field: "fractions",
        product: 0,
        point: 0,
        heavy: false,
        highlight: -1,
      });
    },
    dynTab(tab) {
      if (this.dyn.tab === tab) return;
      this.dynClear();
      this.dyn.tab = tab;
    },
    dynExample() {
      const d = this.dyn;
      this.dynClear();
      d.forms[d.tab] = defaults()[d.tab];
    },
    dynSteps() {
      return (
        this.dyn.forms.batch.network?.links
          .map((step, i) => `${i + 1} · ${step.label}`)
          .join(" / ") || ""
      );
    },
    dynUseNetwork() {
      const d = this.dyn,
        model = this.networkDraft();
      this.dynClear();
      if (!model?.links?.length) {
        d.error = "Prepare a reaction network with kinetic steps first.";
        return;
      }
      const t = model.temperature;
      Object.assign(d.forms.batch, {
        network: model,
        species: "",
        steps: "",
        temperature: t,
        temperature_end: model.sweep_end || t + 50,
        pressure: model.pressure_bar,
        pressure_end: model.pressure_bar * 2,
        selected: 1,
        order: 0,
        kie: 1,
        sigma: 0,
      });
    },
    dynUseKie() {
      const d = this.dyn;
      const ratio = d.result?.kie;
      if (!(ratio >= 0.001 && ratio <= 1000)) return;
      d.forms.batch.kie = ratio;
      d.forms.batch.temperature = d.forms.isotope.temperature;
      this.dynTab("batch");
    },
    async dynSolve() {
      const d = this.dyn;
      if (d.busy) return;
      this.dynClear();
      const stamp = revision;
      d.busy = true;
      try {
        const result = await this.studioPost(`dynamics/${d.tab}`, copy(d.forms[d.tab]));
        if (stamp === revision) d.result = result;
      } catch (e) {
        if (stamp === revision) d.error = e.message;
      } finally {
        d.busy = false;
      }
    },
    dynSchedule() {
      this.$nextTick(() =>
        requestAnimationFrame(() => requestAnimationFrame(() => this.dynPaint())),
      );
    },
    dynPaint() {
      const d = this.dyn;
      if (this.page !== "dynamics" || !d.result || d.tab !== "batch") return;
      this.dynLines();
      this.dynHeat();
    },
    dynSet(index) {
      this.dyn.frame = Number(index);
      this.dynPaint();
    },
    dynHit(event) {
      const box = event.currentTarget.getBoundingClientRect();
      this.dynSet(
        Math.max(
          0,
          Math.min(80, Math.round((80 * (event.clientX - box.left - 52)) / (box.width - 77))),
        ),
      );
    },
    dynLines() {
      const d = this.dyn,
        r = d.result,
        dark = this.theme === "dark",
        plot = sheet(this.$refs.dynTime, dark, 268);
      if (!plot || !r) return;
      const { c, width, ink, edge } = plot;
      const data = d.heavy ? r.heavy : r.light;
      const max = Math.max(1e-12, ...r.light.flat(), ...r.heavy.flat()) * 1.04;
      const x = (i) => 52 + ((width - 77) * i) / 80,
        y = (v) => 226 - (v / max) * 190;
      c.fillStyle = ink;
      c.fillText(`${d.heavy ? "Heavy" : "Light"} · mol L⁻¹`, 10, 19);
      c.textAlign = "right";
      c.fillText("Time / s", width - 10, 19);
      c.font = "11px system-ui";
      for (let i = 0; i <= 4; i++) {
        const v = (max * i) / 4;
        c.fillStyle = edge;
        c.fillRect(52, y(v), width - 77, 1);
        c.fillStyle = ink;
        c.textAlign = "right";
        c.fillText(fmt(v, 3), 46, y(v) + 3, 44);
        c.textAlign = "center";
        c.fillText(fmt(r.times[i * 20], 3), x(i * 20), 249, Math.max(34, (width - 62) / 5));
      }
      const selected = d.highlight;
      r.names.forEach((_, k) => {
        c.strokeStyle = color(k, dark);
        c.globalAlpha = selected < 0 || selected === k ? 1 : 0.18;
        c.lineWidth = selected === k ? 3.4 : 2.2;
        c.beginPath();
        for (const [i, row] of data.entries()) c.lineTo(x(i), y(row[k]));
        c.stroke();
      });
      c.globalAlpha = 1;
      c.fillStyle = ink;
      c.fillRect(x(d.frame), 35, 1, 193);
      for (const [i, v] of data[d.frame].entries()) {
        if (selected >= 0 && selected !== i) continue;
        c.fillStyle = color(i, dark);
        c.beginPath();
        c.arc(x(d.frame), y(v), 3.8, 0, Math.PI * 2);
        c.fill();
      }
    },
    dynHeat() {
      const d = this.dyn,
        r = d.result,
        dark = this.theme === "dark",
        plot = sheet(this.$refs.dynHeat, dark, 280);
      if (!plot || !r) return;
      const { c, width, ink, edge } = plot;
      const cell = (width - 76) / 5;
      c.fillStyle = ink;
      c.fillText("P / bar", 7, 19);
      c.textAlign = "right";
      c.fillText("Temperature / K", width - 10, 19);
      c.font = "11px system-ui";
      for (let i = 0; i < 5; i++) {
        c.textAlign = "center";
        c.fillText(fmt(r.temperatures[i], 1), 63 + (i + 0.5) * cell, 263, cell - 3);
        c.textAlign = "right";
        c.fillText(fmt(r.pressures[4 - i], 2), 55, 55 + 42 * i, 50);
      }
      for (const [idx, point] of r.grid.entries()) {
        const x = 63 + (idx % 5) * cell,
          y = 30 + (4 - Math.floor(idx / 5)) * 42;
        const v = point[d.field]?.[d.product];
        c.fillStyle = v == null ? edge : `hsl(177 60% ${93 - 68 * v}%)`;
        c.fillRect(x, y, cell - 2, 40);
        if (idx === d.point) {
          c.strokeStyle = dark ? "#ffbb74" : "#a74911";
          c.lineWidth = 2.5;
          c.strokeRect(x + 1.5, y + 1.5, cell - 5, 37);
        }
        c.textAlign = "center";
        c.fillStyle = v == null ? ink : v > 0.65 ? "#fff" : "#122e39";
        c.fillText(
          v == null ? "—" : `${(100 * v).toFixed(1)}%`,
          x + cell / 2 - 1,
          y + 24,
          cell - 7,
        );
      }
    },
    dynPoint(e) {
      const box = e.currentTarget.getBoundingClientRect();
      const x = Math.floor((5 * (e.clientX - box.left - 63)) / (box.width - 76)),
        y = Math.floor((e.clientY - box.top - 30) / 42);
      if (x < 0 || x > 4 || y < 0 || y > 4) return;
      this.dyn.point = (4 - y) * 5 + x;
      this.dynPaint();
    },
    dynCaption() {
      const d = this.dyn,
        r = d.result;
      if (!r) return "";
      const f = d.forms[d.tab];
      if (d.tab === "batch")
        return [
          f.network?.title || "User batch model",
          `${f.temperature} K`,
          `${f.pressure} bar`,
          `${f.seconds} s`,
          `Step ${f.selected} pressure order ${f.order}, k(light)/k(heavy) ${fmt(f.kie)}`,
          r.solver,
          `Input SHA-256 ${r.digest}`,
        ].join(" · ");
      return [tabs[d.tab], `${f.temperature} K`, `Input SHA-256 ${r.digest}`].join(" · ");
    },
    dynPanel(kind) {
      const d = this.dyn,
        r = d.result;
      if (!r) return;
      const caption = this.dynCaption();
      if (kind === "time")
        this.pubCanvas(
          this.$refs.dynTime,
          `${d.heavy ? "Heavy" : "Light"} batch concentrations`,
          `${caption}\nSpecies in input order · ${r.names.join(", ")}`,
        );
      else if (kind === "heat")
        this.pubCanvas(
          this.$refs.dynHeat,
          `${r.names[r.products[d.product]]} selectivity · ${fields[d.field]}`,
          `${caption}\nProduct molar fraction at observation time.`,
        );
      else {
        let notes = [];
        if (d.tab === "span")
          notes = [
            `Energetic span ${fmt(r.span)} kJ/mol`,
            `TOF ${fmt(r.tof)} s⁻¹`,
            `Dominant pair ${r.states[r.tdi].name} and TS ${r.tdts + 1}`,
          ];
        else if (d.tab === "ensemble")
          notes = [
            `Ensemble G ${fmt(r.g)} kJ/mol`,
            ...r.rows.map((row) => `${row.name} · ${fmt(100 * row.weight, 2)}%`),
          ];
        else if (d.tab === "isotope")
          notes = [
            `Light / heavy factor ${fmt(r.kie)}`,
            `Barrier difference ${fmt(r.difference)} kJ/mol`,
            "Vibrational TST with supplied nonvibrational correction.",
          ];
        else
          notes = [
            ...r.names.map((name, i) => `${name} · ${fmt(r.light.at(-1)[i])} M`),
            ...r.warnings,
          ];
        this.pubNote(tabs[d.tab], [caption, ...notes].join("\n"));
      }
    },
  };
}
