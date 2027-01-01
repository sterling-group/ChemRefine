// biome-ignore lint/correctness/noUnusedVariables: app.js composes the desktop workspace.
function studyStudio() {
  const words = (raw) =>
    raw
      .trim()
      .split(/[\s,]+/)
      .filter(Boolean);
  const ids = (raw) => words(raw).map((n) => (/^-?\d+$/.test(n) ? Number(n) : null));
  const copy = (data) => JSON.parse(JSON.stringify(data));
  return {
    studies: {
      tab: "sweep",
      busy: false,
      message: "",
      error: "",
      folder: "~",
      review: null,
      saved: null,
      xyz: "",
      methods: "PBE, PBE0",
      bases: "def2-SVP",
      media: "gas",
      charges: "0",
      spins: "1",
      cores: 4,
      query: "",
      runs: [],
      run: null,
      step: 1,
      offset: 0,
      more: false,
      field: "energy_hartree",
      cutoff: 0.5,
      temperature: 298.15,
      order: false,
      clusters: null,
      start: 0,
      end: 1,
      caseName: "",
      model: "",
      citation: "",
      target: "",
      checks: [],
      confirmed: false,
      score: null,
      cell: null,
      notes: [],
      noteTitle: "",
      noteText: "",
      noteSource: "",
    },
    studyTabs: [
      { id: "sweep", name: "Parameter sweep" },
      { id: "bench", name: "Benchmarks" },
      { id: "cluster", name: "Conformers" },
      { id: "notes", name: "Notebook & SI" },
    ],
    async studyRead(operation, body) {
      const s = this.studies;
      if (!this.desktopMode || this.staticMode || s.busy || this.page !== "studies") return null;
      s.busy = true;
      s.error = s.message = "";
      try {
        return await this.api("POST", "/api/" + operation, body, {
          quiet: true,
          onFailure: (e) => {
            s.error = e.error || "Check this study and try again.";
          },
        });
      } catch {
        s.error = "Could not reach the local study service.";
        return null;
      } finally {
        s.busy = false;
      }
    },
    async openStudies() {
      const s = this.studies;
      if (s.tab === "sweep" && !s.xyz) await this.studyExample();
      else if (s.tab !== "sweep" && !s.run) await this.studySearch();
    },
    async studyExample() {
      const value = await this.studyRead("studies/example", {});
      if (value) {
        this.studyEdit();
        this.studies.xyz = value.xyz;
      }
    },
    studyEdit() {
      const s = this.studies;
      s.review = s.saved = null;
      s.message = s.error = "";
    },
    async studyFile(event) {
      const files = Array.from(event.target.files || []);
      event.target.value = "";
      const s = this.studies;
      if (!files.length || s.busy) return;
      this.studyEdit();
      if (files.reduce((v, f) => v + f.size, 0) > 1048576) {
        s.error = "Choose up to 1 MiB of XYZ inputs.";
        return;
      }
      s.busy = true;
      try {
        const contents = await Promise.all(files.map((f) => f.text()));
        s.xyz = contents.map((t) => t.trim()).join("\n") + "\n";
      } catch {
        s.error = "Could not read the selected inputs.";
      } finally {
        s.busy = false;
      }
    },
    studyImport() {
      const s = this.studies,
        m = this.molecule;
      if (!m.frames.length) return;
      this.studyEdit();
      const frames = m.all ? m.frames : [this.currentFrame()];
      s.xyz =
        frames
          .map((f, i) =>
            [
              f.symbols.length,
              "Frame " + (i + 1),
              ...f.symbols.map((el, j) => [el, ...f.positions[j]].join(" ")),
            ].join("\n"),
          )
          .join("\n") + "\n";
      s.charges = String(m.charge);
      s.spins = String(m.multiplicity);
      s.message =
        "Copied Cartesian geometry. Verify atom order and electronic state before review.";
    },
    sweepSpec() {
      const s = this.studies;
      return {
        xyz: s.xyz,
        methods: words(s.methods),
        bases: words(s.bases),
        charges: ids(s.charges),
        spins: ids(s.spins),
        cores: Number(s.cores),
        media: s.media
          .split(/[,\n]+/)
          .map((x) => x.trim())
          .filter(Boolean)
          .map((x) => {
            if (x.toLowerCase() === "gas") return { name: "gas", dielectric: null };
            const [name, eps, ...extra] = x.split("=");
            return { name: name.trim(), dielectric: extra.length ? null : Number(eps) };
          }),
      };
    },
    async studyReview(write = false) {
      const s = this.studies,
        sweep = s.tab === "sweep";
      if (!sweep && (s.tab !== "notes" || !s.run)) return;
      const spec = sweep ? this.sweepSpec() : this.studySelection();
      const body = { spec, folder: s.folder.trim() || "~" };
      const raw = JSON.stringify(body);
      if (write) {
        if (!s.review?.approval || s.review.raw !== raw) {
          this.studyEdit();
          s.error = "Inputs changed. Review again.";
          return;
        }
        const what = sweep
          ? s.review.summary.ready + " workflows for review"
          : "supporting files including coordinates, notes and references";
        if (
          !window.confirm(
            "Save " +
              what +
              " in a new private folder inside " +
              body.folder +
              "? No calculations will start.",
          )
        )
          return;
        Object.assign(body, { approval: s.review.approval, confirm: true });
      } else this.studyEdit();
      const operation = sweep ? (write ? "create" : "preview") : write ? "export" : "support";
      const reply = await this.studyRead("studies/" + operation, body);
      if (write) {
        if (s.review) s.review.approval = "";
        if (reply?.folder) {
          s.saved = reply.folder;
          s.message = "Saved in " + s.saved;
        }
      } else if (reply) s.review = { ...reply, raw };
    },
    async studyOpenCase(name) {
      if (!this.studies.saved || !/^case-\d{4}$/.test(name)) return;
      const path = this.studies.saved + "/" + name + "/input.yaml";
      if (await this.loadConfigFrom(path, { reason: "open" })) {
        await this.showPage("builder");
        this.showTab("left", "builder");
        this.showTab("right", "plan");
      }
    },
    studyStage() {
      const s = this.studies;
      return s.run?.manifest.steps[s.step - 1];
    },
    studySelection() {
      const s = this.studies;
      return { revision: s.run.summary.revision, step: Number(s.step) };
    },
    async studyTab(tab) {
      const s = this.studies;
      if (s.busy || s.tab === tab) return;
      this.studyEdit();
      s.tab = tab;
      if (tab === "sweep") return;
      if (!s.run) await this.studySearch();
      else if (tab === "notes") await this.studyNotes();
    },
    studyCanLeave() {
      const s = this.studies;
      return (
        !(s.noteTitle || s.noteText || s.noteSource) ||
        window.confirm("Discard the unsaved notebook entry and change the archived step?")
      );
    },
    async studySearch(offset = 0) {
      const s = this.studies;
      if (s.busy || !this.studyCanLeave()) return;
      const reply = await this.studyRead("catalog/search", { query: s.query.trim(), offset });
      if (!reply) return;
      s.runs = reply.rows;
      s.offset = offset;
      s.more = reply.more;
      s.run = null;
      s.clusters = null;
      s.notes = [];
      this.studyEdit();
      s.noteTitle = s.noteText = s.noteSource = "";
      const first = s.runs.find((r) => r.revision === this.catalog.selected) || s.runs[0];
      if (first) await this.studySelect(first.revision);
    },
    async studySelect(revision) {
      const s = this.studies;
      if (!s.runs.some((r) => r.revision === revision) || !this.studyCanLeave()) return;
      const reply = await this.studyRead("catalog/detail", { revision });
      if (!reply || reply.summary?.revision !== revision) return;
      s.run = reply;
      await this.studyStep(reply.manifest.steps.length, true);
    },
    async studyStep(value, load = false) {
      const s = this.studies;
      if (!load && !this.studyCanLeave()) return;
      this.studyEdit();
      s.step = Number(value);
      s.start = 0;
      s.end = 1;
      s.order = false;
      s.clusters = null;
      s.noteTitle = s.noteText = s.noteSource = "";
      const a = this.studyStage();
      s.model = [a.engine, a.algorithm, a.xc, a.basis].filter(Boolean).join(" · ").slice(0, 80);
      if (!s.caseName) s.caseName = s.run.summary.label.slice(0, 80);
      s.notes = [];
      if (s.tab === "notes") await this.studyNotes();
    },
    async studyCluster() {
      const s = this.studies;
      s.clusters = null;
      s.clusters = await this.studyRead("studies/cluster", {
        ...this.studySelection(),
        field: s.field,
        cutoff: Number(s.cutoff),
        temperature: Number(s.temperature),
        order_confirmed: s.order,
      });
    },
    studyBenchmarkAdd() {
      const s = this.studies;
      if (
        !s.run ||
        !s.caseName.trim() ||
        !s.model.trim() ||
        !s.citation.trim() ||
        String(s.target).trim() === "" ||
        !Number.isFinite(Number(s.target)) ||
        s.end === s.start
      ) {
        s.error =
          "Provide a case, method, source and signed reference for two different observations.";
        return;
      }
      if (s.checks.some((c) => c.case === s.caseName.trim() && c.column === s.model.trim())) {
        s.error = "Remove the existing case and method pair before replacing it.";
        return;
      }
      s.checks.push({
        ...this.studySelection(),
        case: s.caseName.trim(),
        column: s.model.trim(),
        start: s.start,
        end: s.end,
        reference: Number(s.target),
        citation: s.citation.trim(),
      });
      s.error = "";
      s.confirmed = false;
      s.score = s.cell = null;
    },
    studyMetric() {
      const s = this.studies;
      s.clusters = s.score = s.cell = null;
      s.confirmed = false;
    },
    async studyBenchmark() {
      const s = this.studies;
      s.score = s.cell = null;
      const result = await this.studyRead("studies/benchmark", {
        rows: copy(s.checks),
        field: s.field,
        confirmed: s.confirmed,
      });
      if (result) {
        s.score = result;
        s.cell = result.rows[0];
      }
    },
    studyCell(caseName, column) {
      return this.studies.score?.rows.find((r) => r.case === caseName && r.column === column);
    },
    studyHeat(cell) {
      if (!cell) return {};
      const alpha =
        Math.round(9 + (25 * Math.abs(cell.error)) / (this.studies.score.max_error || 1)) / 100;
      return {
        backgroundColor:
          cell.error === 0
            ? "#eef3f5"
            : cell.error < 0
              ? "rgba(13,134,141," + alpha + ")"
              : "rgba(218,112,38," + alpha + ")",
      };
    },
    studyFmt(n) {
      return Number.isFinite(n) ? n.toFixed(3) : "—";
    },
    async studyNotes(append = false) {
      const s = this.studies;
      const body = this.studySelection();
      if (append) {
        if (!window.confirm("Save this entry privately against the selected revision and step?"))
          return;
        Object.assign(body, {
          title: s.noteTitle.trim(),
          text: s.noteText.trim(),
          citation: s.noteSource.trim(),
          confirm: true,
        });
      }
      this.studyEdit();
      const reply = await this.studyRead("studies/" + (append ? "append" : "notes"), body);
      if (reply) {
        s.notes = reply.notes;
        if (append) {
          s.noteTitle = s.noteText = s.noteSource = "";
          s.message = "Entry saved to this step.";
        }
      }
    },
  };
}
