"use strict";

// Nucleus numbers index metals in their original atom order. They are distinct
// from the atom indices used by the coordinate editor and handoff files.
// biome-ignore lint/correctness/noUnusedVariables: called by the classic catalyst script
function clusterStudio() {
  const defaults = () => ({
    operation: "add-metal",
    metal: "Ru",
    oxidation: 2,
    geometry: "octahedral",
    offset: [3.3, 0, 0],
    rotation: [0, 0, 0],
    order: 0,
    partner: 0,
    third: null,
    sites: [null, null, null],
    bridge: "chloride",
    face: "cp",
    height: 1.65,
    slip: 0,
    tilt: 0,
    twist: 0,
    flip: false,
    lengths: "",
    custom: false,
    capSite: 0,
  });
  return {
    mx: defaults(),
    nuclei(owner = this.metalOwner()) {
      return owner?.analysis.centers || (owner ? [owner.analysis] : []);
    },
    nucleusLabel(i, owner = this.metalOwner()) {
      const m = this.nuclei(owner)[i];
      return m ? "M" + (i + 1) + " · " + m.metal : "";
    },
    selectedMetal(owner = this.metalOwner()) {
      return owner?.layout.focus ?? 0;
    },
    nuclearFrame(i, a = this.metalOwner()) {
      if (!a) return null;
      const k = this.selectedMetal(a);
      return k === i ? a.layout : a.layout.peers?.[i < k ? i : i - 1];
    },
    nuclearTotal(a) {
      const centers = this.nuclei(a);
      return centers.length === 1
        ? this.metalOccupancy(a)
        : centers.length + " metals · " + (a?.analysis.bridges?.length || 0) + " bridges";
    },
    eta(n) {
      return "η" + ("⁰¹²³⁴⁵⁶⁷⁸"[n] || n);
    },
    mu(n) {
      return "μ" + ("₀₁₂₃₄₅₆₇₈"[n] || n);
    },
    ligandSites(group) {
      if (!group.bindings) return this.metalOrder(group.sites);
      if (this.nuclei(this.ms.assembly).length === 1)
        return this.metalOrder(group.bindings.map((b) => b.site));
      return group.bindings
        .map((p) => "M" + (p.nucleus + 1) + this.metalSiteName(p.site))
        .join(" · ");
    },
    bindingName(group) {
      if (group.nuclei?.length > 1)
        return (
          this.mu(group.nuclei.length) +
          " bridge" +
          (group.bindings.some((b) => b.kind === "pi")
            ? " · " + group.bindings.map((b) => this.eta(b.atoms.length)).join(":")
            : "")
        );
      const face = group.bindings?.find((b) => b.kind === "pi");
      return face ? this.eta(face.atoms.length) + " face" : "κ" + group.sites.length;
    },
    faceSite(site) {
      return this.metalOwner()?.analysis.contacts?.find((v) => v.site === site)?.face;
    },
    bindingAtom(site, i) {
      const f = this.faceSite(site);
      return f ? this.eta(f.hapticity) + " centroid" : this.metalAtom(i);
    },
    metalListText(indices) {
      return indices.map((i) => "M" + (i + 1)).join(" – ");
    },
    clusterReset(tab) {
      const a = this.ms.assembly,
        focus = this.selectedMetal(a);
      Object.assign(this.mx, defaults(), { partner: focus === 0 ? 1 : 0 });
      if (a) {
        this.mx.metal = a.analysis.metal;
        this.mx.oxidation = a.analysis.oxidation;
        this.mx.geometry = a.layout.geometry;
      }
      if (tab === "bridge" || tab === "pi") {
        this.ct.donors = [];
        this.ct.source = "library";
      }
    },
    clusterBody(action) {
      return { action, graph: this.ms.g, layout: this.ms.assembly.layout };
    },
    async focusNucleus(i) {
      const c = this.ct,
        m = this.ms;
      if (!m.assembly || c.trial || c.picking || c.busy || i === this.selectedMetal(m.assembly))
        return;
      await this.metalRequest({ ...this.clusterBody("focus"), target: i }, m.name, "Select metal");
    },
    activeFaces() {
      const a = this.ms.assembly;
      if (!a) return [];
      return a.analysis.contacts.filter(
        (r) =>
          r.face &&
          a.analysis.groups.some((g) => g.sites.includes(r.site) && g.nuclei.length === 1),
      );
    },
    shareFace(group) {
      this.metalTab("metals");
      this.setOperation("cap-face");
      this.mx.capSite = group.sites[0];
    },
    setOperation(action) {
      this.metalClear();
      const x = this.mx,
        a = this.ms.assembly;
      x.operation = action;
      x.rotation = [0, 0, 0];
      x.order = 0;
      if (action === "cap-face") {
        const f = this.activeFaces()[0];
        if (f) {
          x.capSite = f.site;
          x.height = Math.max(1, Math.min(4, Number(f.face.height.toFixed(3))));
        }
      }
      if (action === "reframe") x.geometry = a.layout.geometry;
      if (action === "position" || action === "metal-link") {
        const ref = a.analysis.center,
          other = this.nuclei(a)[x.partner].center;
        const pos = this.ms.g.positions;
        x.offset = pos[other].map((p, k) => Number((p - pos[ref][k]).toFixed(5)));
        x.order =
          a.analysis.pairs.find((p) => p.metals.includes(ref) && p.metals.includes(other))?.order ||
          0;
      }
    },
    clusterChange() {
      const c = this.ct,
        x = this.mx,
        a = this.ms.assembly;
      if (!a || c.busy) return;
      const body = { ...this.clusterBody(x.operation), target: x.partner };
      if (["position", "add-metal"].includes(x.operation)) body.offset = x.offset.slice();
      if (["reframe", "add-metal"].includes(x.operation)) {
        body.rotation = x.rotation.slice();
        body.geometry = x.geometry;
      }
      if (["metal-link", "add-metal"].includes(x.operation)) body.order = x.order;
      if (x.operation === "add-metal")
        Object.assign(body, { metal: x.metal, oxidation: x.oxidation });
      if (x.operation === "cap-face")
        Object.assign(body, {
          selected: [x.capSite],
          metal: x.metal,
          oxidation: x.oxidation,
          geometry: x.geometry,
          height: x.height,
          roll: x.twist,
        });
      const apply = {
        "cap-face": "Share face",
        "add-metal": "Add metal",
        "delete-metal": "Remove center",
        position: "Move sphere",
        "metal-link": "Apply bond",
        reframe: "Use template",
      };
      return this.metalRequest(body, "Metal assembly", apply[x.operation]);
    },
    clusterInput(kind) {
      const code = kind === "pi" ? this.mx.face : this.mx.bridge;
      const lib = this.ct.library;
      return (kind === "pi" ? lib?.faces : lib?.bridges)?.find((x) => x.id === code);
    },
    chooseGroup(kind, code) {
      const x = this.mx;
      this.metalClear();
      if (kind === "pi") {
        x.face = code;
        x.height = this.clusterInput("pi").height;
      } else {
        x.bridge = code;
        if (!this.clusterInput("bridge")?.shared) x.third = null;
      }
      Object.assign(x, { lengths: "", flip: false, twist: 0, slip: 0, tilt: 0 });
    },
    useCustomLigand(on) {
      this.mx.custom = on;
      this.metalSource(on ? "sketch" : "library");
    },
    bridgeCenters() {
      const x = this.mx;
      return [
        this.selectedMetal(this.ms.assembly),
        x.partner,
        ...(x.third == null ? [] : [x.third]),
      ];
    },
    clusterSlots() {
      if (!this.ms.assembly) return [];
      return this.ct.tab === "pi" ? [this.selectedMetal(this.ms.assembly)] : this.bridgeCenters();
    },
    availableSite(k, s) {
      const a = this.ms.assembly,
        frame = this.nuclearFrame(k, a);
      if (!frame || !Number.isInteger(s) || s < 0 || s >= frame.occupied.length) return false;
      const removed = a.analysis.groups.find((g) => g.sites.includes(this.ct.remove));
      return frame.occupied[s] == null || !!removed?.atoms.includes(frame.occupied[s]);
    },
    clusterReady() {
      const x = this.mx,
        c = this.ct;
      if (!this.ms.assembly || c.busy || c.picking) return false;
      if (x.custom) {
        if (!c.saved) return false;
        if (
          c.tab === "pi"
            ? c.donors.length < 2
            : ![1, this.bridgeCenters().length].includes(c.donors.length)
        )
          return false;
      }
      const participants = this.clusterSlots();
      if (new Set(participants).size !== participants.length) return false;
      return participants.every((k, i) =>
        x.sites[i] != null
          ? this.availableSite(k, x.sites[i])
          : !!this.nuclearFrame(k, this.ms.assembly)?.occupied.some((_, s) =>
              this.availableSite(k, s),
            ),
      );
    },
    clusterReplace(group) {
      const face = group.bindings?.find((v) => v.kind === "pi");
      const tab = face ? "pi" : group.nuclei?.length > 1 ? "bridge" : "ligand";
      if (tab === "ligand") {
        this.metalReplace(group);
        return;
      }
      this.metalTab(tab);
      this.ct.remove = group.sites[0];
      if (tab === "bridge") {
        const rest = group.nuclei.filter((k) => k !== this.selectedMetal());
        this.mx.partner = rest[0];
        this.mx.third = rest[1] ?? null;
      }
      this.clusterSlots().forEach((k, i) => {
        this.mx.sites[i] = group.bindings.find((v) => v.nucleus === k)?.site ?? null;
      });
    },
    clusterPose(rank = 0) {
      const x = this.mx,
        c = this.ct;
      if (!this.clusterReady()) return;
      const pi = c.tab === "pi";
      const body = {
        ...this.clusterBody(c.tab),
        rank,
        roll: Number(x.twist),
        remove_site: c.remove,
        ligand: x.custom ? "sketch" : pi ? x.face : x.bridge,
        sites: this.clusterSlots().map((_, i) => x.sites[i] ?? null),
      };
      if (x.custom) {
        body.source = c.saved.graph;
        body.donors = c.donors.slice();
      }
      if (pi) {
        Object.assign(body, { height: x.height, slip: x.slip, tilt: x.tilt, flip: x.flip });
      } else {
        body.partners = this.bridgeCenters().slice(1);
        if (x.lengths.trim())
          body.lengths = x.lengths
            .trim()
            .split(/[\s,]+/)
            .map(Number);
      }
      const label = x.custom ? "Custom ligand" : this.clusterInput(c.tab)?.name;
      const apply = pi
        ? c.remove == null
          ? "Attach face"
          : "Swap face"
        : c.remove == null
          ? "Attach bridge"
          : "Swap bridge";
      return this.metalRequest(body, label + " complex", apply, !!c.trial);
    },
    clusterTune(field, value) {
      const fit = this.ct.trial?.fit;
      if (!fit || this.ct.busy) return;
      this.mx.sites = fit.sites.slice();
      this.mx[field] = Number(value);
      this.clusterPose(0);
    },
    clusterCandidate(pose) {
      const fit = this.ct.trial?.fit;
      return pose.sites
        .map((s, i) => "M" + (fit.nuclei[i] + 1) + this.metalSiteName(s))
        .join(" · ");
    },
    faceRows(owner = this.metalOwner()) {
      return this.nuclei(owner).flatMap((m, k) =>
        (m.contacts || []).filter((c) => c.face).map((c) => ({ ...c, nucleus: k })),
      );
    },
    clusterProbe(ids) {
      if (!this.ct.trial) this.probeSelect(ids);
    },
    clusterOther(i) {
      return this.nuclei(this.ms.assembly)
        .map((_, k) => k)
        .filter((k) => k !== this.selectedMetal(this.ms.assembly) && k !== i);
    },
    clusterSiteValue(i, val) {
      this.metalClear();
      this.mx.sites[i] = val === "" ? null : Number(val);
      this.studioPaint();
    },
    clusterSite(i, site) {
      const k = this.clusterSlots().indexOf(i);
      if (k < 0 || !this.availableSite(i, site)) return;
      this.clusterSiteValue(k, this.mx.sites[k] === site ? "" : String(site));
    },
    clusterPreview() {
      return (this.ct.tab === "pi" || this.ct.tab === "bridge") && !this.ct.trial;
    },
  };
}
