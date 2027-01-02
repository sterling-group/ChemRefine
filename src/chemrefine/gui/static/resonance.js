// biome-ignore lint/correctness/noUnusedVariables: included by spectroscopyStudio().
function resonanceStudio() {
  const copy = (value) => JSON.parse(JSON.stringify(value));
  const initial = (kind) => ({
    spec:
      kind === "epr"
        ? {
            g: "2.002 2.005 2.009",
            hyperfine: "N1 1 40",
            populations: "N1 0.72\nO2 0.32\nC3 -0.04",
            ghz: 9.5,
            width: 0.35,
            derivative: true,
            powder: true,
            experiment: "",
            shift: 0,
          }
        : {
            table: "7109.2 0.08\n7111.4 0.18\n7117.0 0.32\n7119.5 0.55\n7125.6 0.12",
            source: "sticks",
            width: 1.8,
            experiment: "",
            shift: 0,
          },
    source: "Illustrative data",
    error: "",
    busy: false,
    result: null,
  });
  const fresh = () => ({ epr: initial("epr"), xas: initial("xas") });
  const tabs = ["epr", "xas"];
  const number = (v) => (Number.isFinite(v) ? Number(v.toPrecision(6)).toString() : "—");
  let generation = 0;
  return {
    rx: fresh(),
    resonanceCurrent() {
      return this.spectra.tab === "xas" ? this.rx.xas : this.rx.epr;
    },
    resonanceNumber: number,
    resonanceDraft() {
      return copy(
        Object.fromEntries(
          tabs.map((k) => [k, { spec: this.rx[k].spec, source: this.rx[k].source }]),
        ),
      );
    },
    resonanceRestore(data) {
      this.resonanceStop();
      this.rx = fresh();
      for (const k of tabs) {
        const next = this.rx[k],
          s = data?.[k]?.spec;
        if (!s) continue;
        for (const field of Object.keys(next.spec)) {
          if (typeof s[field] === typeof next.spec[field]) next.spec[field] = s[field];
        }
        next.source =
          typeof data[k].source === "string" ? data[k].source.slice(0, 180) : "Restored inputs";
      }
    },
    resonanceStop() {
      generation++;
      for (const k of tabs) this.rx[k].busy = false;
    },
    resonanceRecords() {
      const records = [];
      for (const k of tabs) {
        const p = this.rx[k];
        if (p.result)
          records.push({
            kind: k,
            label: `${k.toUpperCase()} · ${p.source.slice(0, 45)}`,
            data: copy({ source: p.source, spec: p.spec, result: p.result }),
          });
      }
      return records;
    },
    async resonanceOpen() {
      const k = this.spectra.tab;
      if (!tabs.includes(k)) return;
      if (!this.rx[k].result && !this.rx[k].error) await this.resonanceAnalyze();
      else this.$nextTick(() => this.resonancePlot());
    },
    resonanceReset() {
      const k = this.spectra.tab;
      if (!tabs.includes(k)) return;
      this.rx[k] = initial(k);
      return this.resonanceAnalyze();
    },
    resonanceEdit(source = false) {
      const p = this.resonanceCurrent();
      p.result = null;
      p.error = "";
      if (source) p.source = "User tables";
    },
    async resonanceCube(event) {
      const input = event.target,
        v = this.visuals;
      if (!input.files?.length || v.busy || v.saving) return;
      if (v.cubeName && !window.confirm("Replace the current volume in Visuals?")) {
        input.value = "";
        return;
      }
      await this.showPage("visuals");
      if (this.page !== "visuals" || v.busy || v.saving) return;
      Object.assign(v, { kind: "spin", tab: "field", view: "surface" });
      this.visualFile(input, "cube");
    },
    async resonancePost(route, body, p) {
      const result = await this.api("POST", `/api/resonance/${route}`, body, {
        quiet: true,
        onFailure: (e) => {
          p.error = e.error || "Check the spectral data.";
        },
      });
      if (!result && !p.error) p.error = "The desktop service is unavailable.";
      return result;
    },
    async resonanceRead(event, field) {
      const file = event.target.files?.[0],
        k = this.spectra.tab,
        p = this.resonanceCurrent();
      event.target.value = "";
      if (!file || p.busy || !tabs.includes(k)) return;
      const ticket = generation;
      p.busy = true;
      p.error = "";
      try {
        if (file.size > (field === "native" ? 24 : 1) * 1048576)
          throw Error("Select a smaller text file.");
        const text = await file.text();
        if (ticket !== generation) return;
        if (field === "native") {
          const parsed = await this.resonancePost("import", { kind: k, text }, p);
          if (!parsed || ticket !== generation) return;
          Object.assign(p.spec, parsed.tables);
          p.source = `${parsed.title} · ${parsed.sha256}`;
        } else {
          p.spec[field] = text;
          if (field !== "experiment") p.source = "User tables";
        }
        p.result = null;
      } catch (e) {
        p.error = e.message;
      } finally {
        if (ticket === generation) p.busy = false;
      }
    },
    async resonanceAnalyze() {
      const k = this.spectra.tab,
        p = this.resonanceCurrent();
      if (
        !tabs.includes(k) ||
        p.busy ||
        this.staticMode ||
        !this.desktopMode ||
        this.page !== "spectroscopy"
      )
        return;
      const ticket = generation,
        spec = copy(p.spec);
      p.busy = true;
      p.error = "";
      p.result = null;
      try {
        const result = await this.resonancePost(k, spec, p);
        if (!result || ticket !== generation || JSON.stringify(spec) !== JSON.stringify(p.spec))
          return;
        p.result = result;
        if (k === this.spectra.tab) this.$nextTick(() => this.resonancePlot());
      } catch {
        p.error = "Could not read this spectrum.";
      } finally {
        if (ticket === generation) p.busy = false;
      }
    },
    resonanceTitle() {
      const p = this.resonanceCurrent();
      if (this.spectra.tab === "xas")
        return p.spec.source === "sticks"
          ? "XAS · broadened transitions"
          : "XAS · imported absorption";
      return `EPR · ${p.spec.powder ? "powder" : "isotropic"} · ${p.spec.ghz} GHz · ${p.spec.derivative ? "derivative" : "absorption"}`;
    },
    resonanceCaption() {
      const p = this.resonanceCurrent(),
        r = p.result;
      if (!r) return "";
      const f = r.comparison;
      return [
        p.source,
        this.resonanceTitle(),
        r.kind === "epr"
          ? `Principal g ${r.g.map(number).join(", ")}. Isotropic hyperfine model.`
          : `Peak at ${number(r.peak_ev)} eV before alignment.`,
        `Axis shift ${r.shift} ${r.unit}`,
        f
          ? `RMSE ${number(f.rmse)} · correlation ${number(f.correlation)} across ${f.count} measured points.`
          : "",
        `Input SHA-256 ${r.sha256}`,
      ]
        .filter(Boolean)
        .join("\n");
    },
    resonancePlot() {
      const canvas = this.$refs.resonancePlot,
        r = this.resonanceCurrent().result;
      if (!canvas || !r) return;
      const ctx = canvas.getContext("2d"),
        f = r.comparison;
      const x = r.x.map((n) => n + r.shift),
        y = r.y.map((n) => n * (f?.scale ?? 1));
      const lo = Math.min(...y, ...(f?.observed || [])),
        hi = Math.max(...y, ...(f?.observed || []));
      const X = (v) => 160 + (960 * (v - x[0])) / (x.at(-1) - x[0]),
        Y = (v) => 450 - (360 * (v - lo)) / (hi - lo || 1);
      ctx.fillStyle = "#fbfdff";
      ctx.fillRect(0, 0, 1200, 565);
      ctx.fillStyle = "#123751";
      ctx.font = "600 24px system-ui";
      ctx.fillText(this.resonanceTitle(), 30, 42);
      ctx.font = "19px monospace";
      ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) {
        const yv = lo + ((hi - lo) * i) / 4,
          xv = x[0] + ((x.at(-1) - x[0]) * i) / 4;
        ctx.fillText(number(yv), 18, Y(yv) + 5, 125);
        ctx.fillText(number(xv), X(xv) - 40, 488, 137);
        ctx.strokeStyle = "#d4e2ec";
        ctx.beginPath();
        ctx.moveTo(160, Y(yv));
        ctx.lineTo(1120, Y(yv));
        ctx.stroke();
      }
      ctx.fillText(
        `${r.kind === "epr" ? "Magnetic field" : "Photon energy"} (${r.unit})`,
        480,
        534,
      );
      const draw = (xs, ys, color) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = 3;
        ctx.beginPath();
        for (const [i, v] of ys.entries()) ctx.lineTo(X(xs[i]), Y(v));
        ctx.stroke();
      };
      draw(x, y, "#00747d");
      if (f) draw(f.x, f.observed, "#bc5519");
      ctx.font = "600 20px system-ui";
      ctx.fillStyle = "#00747d";
      ctx.fillText(f ? "Scaled prediction" : "Intensity · a.u.", 745, 42);
      if (f) {
        ctx.fillStyle = "#bc5519";
        ctx.fillText("Measured", 992, 42);
      }
    },
  };
}
