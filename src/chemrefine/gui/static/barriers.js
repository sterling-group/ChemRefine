// biome-ignore lint/correctness/noUnusedVariables: app.js mixes this into the study desk.
function barrierStudio() {
  let review = null;
  const copy = (value) => JSON.parse(JSON.stringify(value));
  const stateKey = (x) => [x.revision, x.step, x.index].join(".");
  const initial = () => ({
    profile: null,
    source: "",
    states: [],
    checked: false,
    report: null,
    busy: false,
    candidate: "",
    selected: 0,
    search: "",
    error: "",
    notice: "",
  });
  const display = (x) => (Number.isFinite(x) ? x.toFixed(2) : "—");
  const describe = (r) => [r.metal, r.ligand, r.group, `M${r.spin}`, r.id].join(" · ");
  return {
    barriers: initial(),
    barrierNumber: display,
    barrierName: describe,
    barrierProfile(source) {
      return source === "network" ? this.net?.spec?.profile : this.figure?.preview?.spec;
    },
    barrierFrom(source) {
      const b = this.barriers,
        p = this.barrierProfile(source);
      if (b.busy) return;
      if (p?.kind !== "reaction" || p.field !== "gibbs_hartree" || p.reference !== "first") {
        b.error =
          "Open a reaction profile in Results with Gibbs energies and a common first-state zero.";
        return;
      }
      const seen = new Set(),
        states = [];
      for (const path of p.paths)
        for (const x of path.points) {
          const key = stateKey(x);
          if (seen.has(key)) continue;
          seen.add(key);
          states.push({
            key,
            name: x.label,
            role: x.role,
            conditions: {
              revision: x.revision,
              step: x.step,
              index: x.index,
              temperature: null,
              solvent: "",
              standard: "",
              settings: "",
              citation: "",
              bound: null,
            },
          });
        }
      review = null;
      Object.assign(b, initial(), { source, profile: copy(p), states });
    },
    barrierReset() {
      review = null;
      Object.assign(this.barriers, {
        checked: false,
        report: null,
        error: "",
        notice: "",
        selected: 0,
      });
    },
    barrierFill() {
      const b = this.barriers;
      if (!b.states.length || b.busy) return;
      const { temperature, standard, solvent, settings } = b.states[0].conditions;
      this.barrierReset();
      for (const s of b.states.slice(1))
        Object.assign(s.conditions, { temperature, standard, solvent, settings });
    },
    barrierSpec() {
      const b = this.barriers;
      return {
        profile: b.profile,
        conditions: b.states.map((s) => s.conditions),
        checked: b.checked,
      };
    },
    barrierKey() {
      const b = this.barriers;
      if (!b.profile || JSON.stringify(b.profile) !== JSON.stringify(this.barrierProfile(b.source)))
        return "";
      return JSON.stringify([this.hub.id, this.barrierSpec()]);
    },
    barrierValid() {
      return (
        !!review &&
        !!this.barriers.report &&
        !this.barriers.report.example &&
        review.key === this.barrierKey() &&
        review.digest === this.barriers.report.digest
      );
    },
    async barrierReview(example = false) {
      const b = this.barriers;
      if (b.busy) return;
      if (example) Object.assign(b, initial());
      review = null;
      b.selected = 0;
      b.report = null;
      b.error = b.notice = "";
      const key = this.barrierKey();
      if (!example && (!key || !b.checked)) {
        b.error = "Reload the current profile and confirm its conditions and connectivity.";
        return;
      }
      b.busy = true;
      try {
        const data = await this.studioPost(
          example ? "barriers/example" : "barriers/review",
          example ? {} : copy(this.barrierSpec()),
        );
        if (!example && key !== this.barrierKey())
          throw new Error("Source changed. Load the current profile.");
        b.report = data.report;
        if (!example) review = { key, digest: data.report.digest, approval: data.approval };
      } catch (e) {
        b.error = e.message;
      } finally {
        b.busy = false;
      }
    },
    barrierCandidates() {
      if (this.hub.sample || !this.barriers.report || this.barriers.report.example) return [];
      const search = this.barriers.search.toLowerCase();
      return (this.hub.view?.rows || [])
        .filter((r) => describe(r).toLowerCase().includes(search))
        .slice(0, 100);
    },
    async barrierSave() {
      if (!this.barrierValid() || this.barriers.busy || this.hub.busy || !this.hub.project) return;
      const r = this.barriers.report;
      await this.hubTask(() =>
        this.hubChange("capture", {
          items: [{ kind: "barrier", label: `Activation barriers · ${r.title}`, data: copy(r) }],
          structure: "",
        }),
      );
    },
    async barrierAssign() {
      const b = this.barriers,
        h = this.hub;
      if (b.busy || h.busy || h.sample || !this.barrierValid()) return;
      const candidate = this.barrierCandidates().find((r) => r.id === b.candidate),
        selected = b.selected,
        channel = b.report.channels[selected];
      if (!candidate || !channel) return;
      const { id, metal, ligand, group, spin } = candidate,
        values = [
          `${display(channel.barrier)} kJ/mol`,
          channel.selectivity == null ? "no selectivity" : `${display(channel.selectivity)}%`,
        ].join(" · "),
        snapshot = JSON.stringify([h.d, h.view?.signature]);
      if (
        !window.confirm(
          `Assign ${channel.name} (${values}) to ${describe(candidate)}? Confirm the archived structure, ligand, spin, conditions and product mapping match this design. This updates the observation CSV.`,
        )
      )
        return;
      b.error = b.notice = "";
      b.busy = true;
      try {
        const result = await this.studioPost("barriers/assign", {
          spec: copy(this.barrierSpec()),
          candidate: { id, metal, ligand, group, spin },
          selected,
          approval: review.approval,
          confirm: true,
        });
        if (
          !this.barrierValid() ||
          h.sample ||
          h.busy ||
          id !== b.candidate ||
          b.selected !== selected ||
          result.id !== id ||
          snapshot !== JSON.stringify([h.d, h.view?.signature])
        )
          throw new Error("The design or source changed. Review again before assigning.");
        await this.hubObservation(id, result.barrier, result.selectivity, result.source);
        if (h.view?.rows.some((r) => r.id === id && r.source === result.source))
          b.notice = `Updated ${id} with the reviewed result.`;
      } catch (e) {
        b.error = e.message;
      } finally {
        b.busy = false;
      }
    },
  };
}
