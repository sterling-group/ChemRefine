// Geometry snapshots have their own editing history. Archive and monitor data stay immutable.
"use strict";
// biome-ignore lint/correctness/noUnusedVariables: app.js includes this classic script
function geometryStudio() {
  let epoch = 0,
    timer;
  function fresh() {
    return {
      source: null,
      track: null,
      index: 0,
      marked: [],
      rules: [],
      target: "",
      busy: false,
      playing: false,
      error: "",
      message: "",
      proof: null,
      title: "Molecular structure",
      folder: "~",
      yaw: 0,
      pitch: 0,
      labels: true,
    };
  }
  return {
    geo: fresh(),
    geoNames: ["", "Position", "Distance", "Angle", "Dihedral"],
    geoFrame() {
      return this.geo.track?.frames[this.geo.index];
    },
    geoAtom(i) {
      const frame = this.geoFrame(),
        id = this.geo.track?.ids?.[i];
      return frame ? frame.symbols[i] + (i + 1) + (id ? " · " + id : "") : "";
    },
    geoRows() {
      return this.geo.marked.map((i) => this.geoAtom(i)).join(" / ");
    },
    geoMeasure(pos = this.geoFrame()?.positions) {
      if (!pos || this.geo.marked.length < 2) return "";
      return this.measureAtoms(this.geo.marked.map((i) => pos[i]));
    },
    geoDistanceCurve() {
      const g = this.geo;
      if (g.marked.length !== 2 || !g.track || g.track.frames.length < 2) return null;
      const [a, b] = g.marked;
      const series = g.track.frames.map((f) =>
        Math.hypot(...f.positions[a].map((v, i) => v - f.positions[b][i])),
      );
      const low = Math.min(...series),
        high = Math.max(...series);
      const points = series.map((v, i) => ({
        x: 10 + (380 * i) / (series.length - 1),
        y: high === low ? 52 : 92 - (80 * (v - low)) / (high - low),
      }));
      return {
        line: points.map((p) => p.x + "," + p.y).join(" "),
        current: points[g.index],
        min: low.toFixed(4),
        max: high.toFixed(4),
      };
    },
    geoStop() {
      clearInterval(timer);
      this.geo.playing = false;
    },
    geoPaint(reset = false) {
      this.$nextTick?.(() => {
        if (this.page !== "geometry" || !this.geoFrame()) return;
        this.drawMolecule("trackImage", this.geoFrame(), reset, this.geo.marked, this.geo.labels);
      });
    },
    geoPick(i) {
      const g = this.geo;
      const pos = g.marked.indexOf(i);
      if (pos >= 0) g.marked.splice(pos, 1);
      else if (g.marked.length < 4) g.marked.push(i);
      else g.marked = [i];
      g.target = "";
      this.geoPaint();
    },
    geoSeek(n) {
      const g = this.geo;
      this.geoStop();
      if (!g.track?.frames[n] || g.busy) return;
      if (
        g.rules.length &&
        n !== g.index &&
        !window.confirm("Changing frames clears the current geometry constraints. Continue?")
      )
        return;
      if (g.index !== n) g.rules = [];
      g.index = n;
      g.target = "";
      this.geoClear();
      this.geoPaint();
    },
    geoPlay() {
      const g = this.geo;
      if (g.playing) return this.geoStop();
      if (g.busy || g.rules.length || !g.track || g.track.frames.length < 2) return;
      g.playing = true;
      this.geoClear();
      timer = setInterval(() => {
        if (this.page !== "geometry" || this.geo !== g) return this.geoStop();
        g.index = (g.index + 1) % g.track.frames.length;
        this.geoPaint();
      }, 500);
    },
    geoClear() {
      this.geo.proof = null;
      this.geo.error = "";
      this.geo.message = "";
    },
    async geoLoad(kind) {
      if (!this.desktopMode || this.staticMode || this.geo.busy) return;
      const from = this.page;
      let source,
        initial = 0,
        marked = [];
      if (kind === "archive") {
        const row = this.resultRow();
        if (!row || this.catalog.loading) return;
        source = {
          pick: {
            revision: this.catalog.detail.summary.revision,
            step: this.resultStep().number,
            index: this.catalog.rowIndex,
          },
          reviewed_order: !row.atom_ids,
        };
      } else {
        const raw = kind === "monitor" ? this.monitor.snapshot?.frames : this.molecule.frames;
        if (!raw?.length) return;
        if (kind === "molecules") {
          this.stopMolecule();
          initial = this.molecule.index;
          marked = [...this.molecule.selected];
        } else initial = this.monitor.frame;
        source = {
          frames: raw.map((f) => ({
            symbols: [...f.symbols],
            positions: f.positions.map((p) => [...p]),
            charge: f.charge ?? null,
            multiplicity: f.multiplicity ?? null,
          })),
          reviewed_order: raw.length > 1,
        };
      }
      if (
        source.reviewed_order &&
        !window.confirm(
          "These frames have no verified persistent IDs. Continue only if you checked that each row follows the same atom throughout.",
        )
      )
        return;
      if (
        this.geo.rules.length &&
        !window.confirm(
          "Replace the current geometry draft and constraints? Original inputs are preserved.",
        )
      )
        return;
      const seq = ++epoch;
      await this.showPage("geometry");
      if (this.page !== "geometry" || epoch !== seq) return;
      this.geo = fresh();
      const g = this.geo;
      this.geo.back = from;
      this.geo.busy = true;
      const data = await this.api("POST", "/api/geometry/track", source, {
        quiet: true,
        onFailure: (e) => {
          g.error = e.error;
        },
      });
      if (seq !== epoch) return;
      this.geo.busy = false;
      if (!data) {
        this.geo.error = g.error || "Could not track this set of structures.";
        return;
      }
      Object.assign(this.geo, {
        source,
        track: data,
        index: kind === "archive" ? data.start : initial,
        marked,
      });
      this.geoPaint(true);
    },
    geoRule(set) {
      const g = this.geo;
      const rows = g.marked.map((x) => x + 1);
      if (!rows.length || g.busy) return;
      if (set && (!String(g.target ?? "").trim() || !Number.isFinite(Number(g.target)))) {
        g.error = "Enter a numeric target.";
        return;
      }
      this.geoStop();
      this.geoClear();
      g.rules.push({ rows, target: set ? Number(g.target) : null });
      g.marked = [];
      g.target = "";
      this.geoPaint();
      return this.geoRender();
    },
    geoSpec() {
      const d = this.geo;
      return {
        source: d.source,
        index: d.index,
        rules: d.rules,
        title: d.title.trim(),
        yaw: Number(d.yaw),
        pitch: Number(d.pitch),
        labels: d.labels,
      };
    },
    async geoRender(save = false) {
      const g = this.geo;
      if (!this.desktopMode || this.staticMode || this.page !== "geometry" || !g.track || g.busy)
        return;
      this.geoStop();
      const spec = this.geoSpec();
      const text = JSON.stringify(spec);
      if (save) {
        if (!g.proof || g.proof.spec !== text) {
          this.geoClear();
          g.error = "Preview the current settings first.";
          return;
        }
        if (
          !window.confirm(
            "Create a new private folder with coordinates, tracking data, print files and any constraints in " +
              (g.folder.trim() || "~") +
              "? No job will run.",
          )
        )
          return;
        Object.assign(spec, {
          confirm: true,
          approval: g.proof.approval,
          folder: g.folder.trim() || "~",
        });
      } else this.geoClear();
      g.busy = true;
      g.error = "";
      g.message = "";
      try {
        const data = await this.api(
          "POST",
          save ? "/api/geometry/save" : "/api/geometry/draft",
          spec,
          {
            quiet: true,
            onFailure: (e) => {
              g.error = e.error;
            },
          },
        );
        if (!data) {
          g.error = g.error || "No reply. Check the destination before retrying.";
          return;
        }
        if (save) g.message = "Saved " + data.files.length + " files in " + data.path;
        else if (JSON.stringify(this.geoSpec()) === text) g.proof = { ...data, spec: text };
      } finally {
        g.busy = false;
      }
    },
  };
}
