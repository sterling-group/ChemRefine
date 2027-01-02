// biome-ignore lint/correctness/noUnusedVariables: classic script composed by builder
function workspaceStudio() {
  const fields = (obj, keys) =>
    Object.fromEntries(
      keys
        .split(" ")
        .filter((k) => obj && Object.hasOwn(obj, k))
        .map((k) => [k, obj[k]]),
    );
  const view = "style labels hydrogens";
  const molecules = "frames index labels selected source format charge multiplicity smiles";
  const studies =
    "xyz methods bases media charges spins cores field cutoff temperature caseName model citation target start end";
  const paper = "title source run revision step notes refs columns panels";
  const blocked = ["tools", "compute", "jobs", "projects", "monitor", "pools", "cloud", "sessions"];
  let timer = null,
    dirty = 0,
    remembered = "",
    started = false;
  return {
    desk: {
      enabled: false,
      ready: false,
      saving: false,
      prior: "home",
      restoring: false,
      including: false,
      name: "My study",
      id: "",
      base: "",
      state: "",
      error: "",
      drafts: [],
      history: [],
      runs: [],
    },
    async sessionsInit() {
      if (started || !this.desktopMode || typeof document.addEventListener !== "function") return;
      started = true;
      await this.sessionsOpen();
      const plan = (e) => {
        if (e?.target?.closest?.(".ws-sessions") || this.page === "sessions") return;
        this.deskChanged();
      };
      for (const name of ["input", "change", "click", "pointerup", "keyup"])
        document.addEventListener(name, plan, true);
      document.addEventListener("visibilitychange", () => {
        if (document.hidden && dirty && this.desk.enabled) this.deskSave(false, true);
      });
    },
    deskChanged() {
      const s = this.desk;
      if (!s.enabled || s.restoring || !s.ready) return;
      dirty++;
      clearTimeout(timer);
      timer = setTimeout(() => this.deskSave(false, true), 1100);
    },
    async sessionsOpen() {
      try {
        const result = await this.studioPost("research/list", {});
        Object.assign(this.desk, result, { ready: true });
      } catch (e) {
        this.desk.error = e.message;
      }
    },
    async deskAuto() {
      const s = this.desk;
      clearTimeout(timer);
      dirty = 0;
      s.error = "";
      try {
        const data = await this.studioPost("research/preference", { enabled: !s.enabled });
        Object.assign(s, data, {
          state: data.enabled ? "Saving locally after edits" : "Automatic saving is off",
        });
        if (data.enabled) this.deskChanged();
      } catch (e) {
        s.error = e.message;
      }
    },
    deskDraft() {
      const s = this.desk,
        m = this.ms;
      const w = this.way;
      return {
        name: s.name.trim(),
        page: this.page === "sessions" ? s.prior : this.page,
        tool: m.tool,
        graph: m.g.symbols.length ? m.g : null,
        label: m.name,
        pins: this.ds.pins,
        layout: m.assembly?.layout || null,
        view: fields(m, view),
        molecule: fields(this.molecule, molecules),
        measurement: fields(this.rulers.molImage, "pins labels guides ids"),
        studies: fields(this.studies, studies),
        paths: {
          tab: w.tab,
          source: w.source,
          run: w.run,
          step: w.step,
          text: w.text,
          targets: w.targets,
          example: w.data?.example,
          drafts: w.drafts,
          changed: w.changed,
          labels: w.labels,
        },
        network: this.networkDraft(),
        screening: this.screeningDraft(),
        orbitals: this.orbitalLabDraft(),
        paper: fields(this.pub.spec, paper),
        lesson: this.lessonDraft?.(),
        protocol: this.protocolDraft?.(),
        metalLab: this.metalLabDraft?.(),
        flow: this.flowDraft?.(),
        landscape: this.landscapeDraft?.(),
        spectroscopy: this.spectroscopyDraft?.(),
        atomistic: this.atomisticDraft?.(),
        navigation: this.navigationDraft?.(),

        modeling: this.modelingDraft?.(),
        bonding: this.bondingDraft?.(),
        mechanism: this.mechanismDraft?.(),
        dynamics: this.dynamicsDraft?.(),

        workflow: s.including ? this.yamlText : "",
      };
    },
    async deskSave(copy = false, auto = false) {
      const s = this.desk;
      if ((auto && !s.enabled) || s.restoring) return;
      if (s.saving || this.ms.loading || this.ms.busy) {
        if (auto) this.deskChanged();
        else s.error = "Wait for the current edit to finish.";
        return;
      }
      clearTimeout(timer);
      s.saving = true;
      const n = dirty;
      try {
        if (
          s.including &&
          (this.rawEdit ||
            Object.keys(this.methodDrafts).length ||
            (this._timer !== null && !(await this.emitYaml())))
        )
          throw new Error("Finish editing the workflow or clear Include generated workflow YAML.");
        const draft = this.deskDraft(),
          snapshot = JSON.stringify(draft);
        if (!copy && snapshot === remembered && s.id) {
          dirty = 0;
          return;
        }
        s.error = "";
        const result = await this.studioPost("research/save", {
          id: copy ? "" : s.id,
          base: copy ? "" : s.base,
          draft,
        });
        remembered = snapshot;
        if (n === dirty) dirty = 0;
        Object.assign(s, result, { state: "Saved locally · " + new Date().toLocaleTimeString() });
        if (this.page === "sessions") await this.sessionsOpen();
      } catch (e) {
        s.error = e.message;
      } finally {
        s.saving = false;
      }
    },
    async deskLoad(row, previous = false) {
      const s = this.desk;
      if (
        this.mech.job?.phase === "running" ||
        this.mech.busy ||
        this.pes.busy ||
        this.flowBusy() ||
        this.metalLabLocked() ||
        this.atomisticBusy() ||
        this.protocol.busy ||
        this.md.busy
      ) {
        s.error =
          "Finish the active calculation or editor operation before restoring this session.";
        return;
      }
      if (
        s.restoring ||
        s.saving ||
        this.ms.busy ||
        this.ms.loading ||
        this.elRunning() ||
        this.ms.saving ||
        this.pub.busy
      )
        return;
      if (
        !window.confirm(
          "Replace the current drafts and figures with this save? Existing files stay on disk. No jobs will resume.",
        )
      )
        return;
      clearTimeout(timer);
      s.restoring = true;
      dirty = 0;
      s.error = "";
      try {
        const saved = await this.studioPost("research/restore", { id: row.id, previous }),
          d = saved.draft;
        if (d.workflow) {
          if (!(await this.adopt(d.workflow)))
            throw new Error("The saved workflow cannot be parsed. No file was opened.");
          this.savedPath = "";
          this.savedText = "";
          this.savedSource = "";
          this.pendingReload = null;
          this.methodDrafts = {};
          this.rawEdit = false;
          this.forgetPreviousWorkflow();
          this.yamlText = d.workflow;
          this.syncYaml();
          if (!(await this.emitYaml()))
            throw new Error("Review the restored workflow in Builder before saving.");
        }
        this.pathReset();
        if (d.graph) {
          const assembly = d.inspection
            ? fields(d.inspection, "layout analysis coordination_approval cautions")
            : null;
          this.studioCommit(d.graph, {
            fit: true,
            topologyReplaced: true,
            pins: d.pins,
            assembly,
            report: d.inspection || null,
            name: d.label,
          });
          Object.assign(this.ms, fields(d.view, view));
        } else this.studioNew();
        this.stopMolecule();
        this.rulerReset("molImage");
        Object.assign(this.rulers.molImage, fields(d.measurement, "pins labels guides ids"));
        Object.assign(this.molecule, fields(d.molecule, molecules), {
          prior: null,
          error: "",
          message: "",
          changed: false,
        });
        this.studyEdit();
        Object.assign(this.studies, fields(d.studies, studies));
        this.networkRestore(d.network);
        this.screeningRestore(d.screening);
        this.orbitalLabRestore(d.orbitals);
        this.lessonRestore?.(d.lesson);
        this.protocolRestore?.(d.protocol);
        this.metalLabRestore?.(d.metalLab);
        this.flowRestore?.(d.flow);
        this.landscapeRestore?.(d.landscape);
        this.spectroscopyRestore?.(d.spectroscopy);
        this.atomisticRestore?.(d.atomistic);
        this.navigationRestore?.(d.navigation);

        this.modelingRestore?.(d.modeling);
        if (d.bonding) this.bondingRestore?.(d.bonding);
        if (d.mechanism) this.mechanismRestore?.(d.mechanism);
        if (d.dynamics) this.dynamicsRestore?.(d.dynamics);

        Object.assign(
          this.way,
          fields(d.paths, "tab run text targets source labels changed drafts"),
          {
            data: null,
            review: null,
            status: { state: "idle" },
          },
        );
        this.pubTouch();
        Object.assign(this.pub.spec, fields(d.paper, paper));
        Object.assign(s, {
          base: saved.base,
          id: saved.id,
          name: d.name,
          including: !!d.workflow,
          state: previous ? "Recovered previous save as a copy" : "Restored locally",
        });
        const dest =
          !blocked.includes(d.page) && Object.hasOwn(this.destinations, d.page) ? d.page : "home";
        if (!this.way.changed && this.way.tab !== "transfer" && this.way.text)
          await this.pathLoad(d.paths.example || "");
        await this.showPage(dest);
        if (
          dest === "sketch" &&
          ["measure", "catalyst", "orbit", "bond", "fragment", "torsion"].includes(d.tool)
        )
          this.studioTool(d.tool);
        if (dest === "pathways" && this.way.data?.frames?.[d.paths.step])
          this.pathSet(d.paths.step);
        if (dest === "molecules")
          this.$nextTick(() =>
            this.drawMolecule(
              "molImage",
              this.currentFrame(),
              true,
              this.molecule.selected,
              this.molecule.labels,
            ),
          );
        remembered = JSON.stringify(this.deskDraft());
      } catch (e) {
        s.error = e.message;
      } finally {
        s.restoring = false;
      }
    },
    async deskDelete(row, kind) {
      const s = this.desk;
      if (
        !window.confirm(
          "Remove this saved record and its previous version from this computer? Exports stay on disk.",
        )
      )
        return;
      try {
        const data = await this.studioPost("research/delete", {
          id: row.id,
          kind,
          base: row.revision,
          confirm: true,
        });
        Object.assign(s, data, { error: "", state: "Deleted local record" });
        if (s.id === row.id) {
          s.id = "";
          s.base = "";
          remembered = "";
        }
      } catch (e) {
        s.error = e.message;
      }
    },
    async deskRun(row) {
      await this.showPage("pathways");
      await this.pathTab("transfer");
      await this.pathLoad(row.id);
    },
    async deskElectronic(row) {
      await this.showPage("sketch");
      this.elOpen();
      await this.elResults(row.id);
    },
  };
}
