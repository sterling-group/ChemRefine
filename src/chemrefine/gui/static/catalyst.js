"use strict";

// The committed molecular graph belongs to the 3D builder. All placement trials
// live only in this pane until one complete graph is added to the undo history.
// biome-ignore lint/correctness/noUnusedVariables: shared classic script
function catalystStudio() {
  const copy = (x) => JSON.parse(JSON.stringify(x));
  const blank = () => ({
    trial: null,
    error: "",
    notice: "",
    busy: "",
    accepted: false,
    rank: 0,
    roll: 0,
  });
  const reset = () => ({
    ...blank(),
    selected: [],
    remove: null,
    focus: null,
    distances: "",
    picking: false,
  });
  let serial = 0,
    timer,
    loading = null;
  return {
    ...clusterStudio(),
    ct: {
      ...reset(),
      tab: "center",
      metal: "Ru",
      geometry: "octahedral",
      oxidation: 2,
      spin: "",
      library: null,
      visible: true,
      shell: false,
      cage: true,
      query: "",
      family: "all",
      ligand: "bpy",
      custom: "NCCN",
      choices: [],
      donors: [],
      saved: null,
      source: "library",
      title: "",
      preview: "",
    },
    complexMetal(graph = this.ms.g) {
      return (
        graph.symbols.some((symbol) => {
          const z = this.chemistry.elements[symbol]?.[0];
          return (z >= 21 && z <= 30) || (z >= 39 && z <= 48) || z === 57 || (z >= 71 && z <= 80);
        }) ||
        !!graph.dative?.length ||
        !!graph.haptic?.length ||
        !!(graph === this.ms.g && this.ms.assembly)
      );
    },
    metalName(s) {
      return (s || "").replaceAll("-", " ").replace(/^./, (x) => x.toUpperCase());
    },
    metalCharge(x) {
      return x > 0 ? "+" + x : String(x ?? "—");
    },
    metalSiteName(i) {
      return "ABCDEFGH"[i];
    },
    metalOrder(ids) {
      return ids.map((i) => this.metalSiteName(i)).join(" · ");
    },
    metalOwner() {
      return this.ct.trial || this.ms.assembly;
    },
    metalGraph() {
      return this.ct.trial?.graph || this.ms.g;
    },
    metalAtom(i) {
      return i == null ? "Open" : (this.metalGraph().symbols[i] || "") + (i + 1);
    },
    metalCaption() {
      const m = this.metalOwner();
      return m
        ? m.analysis.metal +
            "(" +
            this.metalCharge(m.analysis.oxidation) +
            ") · " +
            this.metalName(m.layout.geometry)
        : "Catalyst";
    },
    metalFree() {
      const c = this.ct,
        a = this.ms.assembly;
      if (!a) return [];
      const replaced = a.analysis.groups.find((g) => g.sites.includes(c.remove));
      return a.layout.occupied.flatMap((v, i) =>
        v == null || replaced?.sites.includes(i) ? [i] : [],
      );
    },
    metalSketch() {
      const m = this.ms;
      return (
        m.g.symbols.length && !this.complexMetal() && m.report?.approval && !m.report.implicit_h
      );
    },
    metalReset() {
      serial++;
      clearTimeout(timer);
      Object.assign(this.ct, reset());
    },
    metalState() {
      const a = this.ms.assembly,
        c = this.ct;
      if (!a) return;
      c.metal = a.analysis.metal;
      c.oxidation = a.analysis.oxidation;
      c.geometry = a.layout.geometry;
      c.spin = this.ms.g.multiplicity ?? "";
    },
    async metalEnter() {
      const m = this.ms,
        c = this.ct;
      if (this.metalSketch()) {
        if (c.source === "sketch") c.donors = [];
        c.saved = { graph: copy(m.g), name: m.name, formula: m.report.formula };
      }
      this.metalReset();
      c.tab = m.assembly ? (this.metalFree().length ? "ligand" : "inspect") : "center";
      const id = serial;
      try {
        if (!c.library) {
          c.busy = "Reading the ligand library…";
          loading ||= this.studioPost("catalyst/library", {}).finally(() => {
            loading = null;
          });
          c.library = await loading;
        }
        if (id !== serial || m.tool !== "catalyst") return;
        c.busy = "";
        if (m.assembly) {
          this.metalState();
          this.metalFrame();
          return;
        }
        if (this.complexMetal()) {
          if (
            m.g.haptic?.length ||
            m.g.symbols.filter((s) => c.library.metals.includes(s)).length > 1
          )
            return this.metalRequest({ action: "restore", graph: m.g }, m.name, "Use templates");
          c.geometry =
            {
              2: "linear",
              3: "trigonal-planar",
              4: "square-planar",
              5: "trigonal-bipyramidal",
              6: "octahedral",
              7: "pentagonal-bipyramidal",
              8: "square-antiprismatic",
            }[m.g.dative?.length] || "octahedral";
          return this.metalAdopt();
        }
        return this.metalStart();
      } catch (e) {
        if (id === serial) {
          c.error = e.message;
          c.busy = "";
        }
      }
    },
    metalTab(tab) {
      this.metalReset();
      this.metalState();
      this.ct.tab = tab;
      this.clusterReset(tab);
      if (tab === "center") return this.metalStart();
      this.metalFrame(false);
    },
    metalClear() {
      serial++;
      clearTimeout(timer);
      Object.assign(this.ct, blank());
      this.ms.hover = null;
      this.studioPaint();
    },
    metalExit() {
      this.ct.shell = false;
      this.metalReset();
      this.studioFrame(this.ms.g);
    },
    async metalRequest(body, title, caption, holdCamera = false) {
      const c = this.ct,
        rev = this.ms.rev,
        id = ++serial;
      c.error = c.notice = "";
      c.busy = "Preparing geometry…";
      c.accepted = false;
      if (!holdCamera) c.trial = null;
      try {
        const value = await this.studioPost("catalyst/preview", body);
        if (id !== serial || rev !== this.ms.rev || this.ms.tool !== "catalyst") return;
        if (body.action === "focus") {
          const { layout, analysis, coordination_approval, cautions } = value;
          this.ms.assembly = { layout, analysis, coordination_approval, cautions };
          this.metalTab(c.tab === "state" ? "inspect" : c.tab);
          return;
        }
        c.trial = value;
        c.preview = body.action;
        if (["adopt", "restore", "example"].includes(body.action)) {
          c.metal = value.analysis.metal;
          c.geometry = value.layout.geometry;
          c.oxidation = value.analysis.oxidation;
          c.spin = value.graph.multiplicity ?? "";
        }
        c.title = title;
        c.action = caption;
        this.ms.hover = null;
        if (!holdCamera)
          this.metalFrame(
            ["example", "center", "adopt", "restore", "add-metal"].includes(body.action),
          );
        this.studioPaint();
      } catch (e) {
        if (id === serial) {
          c.error = e.message;
          c.trial = null;
          this.metalFrame(false);
        }
      } finally {
        if (id === serial) c.busy = "";
      }
    },
    metalSpin() {
      const n = this.ct.spin;
      return n === "" || n == null ? null : Number(n);
    },
    metalStart() {
      const c = this.ct;
      return this.metalRequest(
        {
          action: "center",
          metal: c.metal,
          geometry: c.geometry,
          oxidation: c.oxidation,
          multiplicity: this.metalSpin(),
        },
        c.metal + " centre",
        "Use centre",
      );
    },
    metalExample(item) {
      this.ct.geometry = item.geometry;
      this.ct.spin = "";
      return this.metalRequest({ action: "example", example: item.id }, item.name, "Use complex");
    },
    metalAdopt() {
      const c = this.ct;
      if (
        !this.ms.assembly &&
        this.ms.g.symbols.filter((s) => c.library.metals.includes(s)).length > 1
      )
        return this.metalRequest(
          { action: "restore", graph: this.ms.g },
          this.ms.name,
          "Use templates",
        );
      if (this.ms.assembly && this.nuclei(this.ms.assembly).length > 1)
        return this.metalRequest(
          { ...this.clusterBody("reframe"), geometry: c.geometry },
          this.ms.name,
          "Use template",
        );
      return this.metalRequest(
        { action: "adopt", graph: this.ms.g, geometry: c.geometry },
        this.ms.name,
        "Use template",
      );
    },
    metalUpdate() {
      return this.metalRequest(
        {
          action: "state",
          graph: this.ms.g,
          layout: this.ms.assembly.layout,
          oxidation: this.ct.oxidation,
          multiplicity: this.metalSpin(),
        },
        this.ms.name,
        "Apply state",
      );
    },
    metalCommit() {
      const c = this.ct,
        p = c.trial,
        m = this.ms;
      if (
        !p?.approval ||
        !p.coordination_approval ||
        c.busy ||
        m.busy ||
        m.loading ||
        m.saving ||
        (p.cautions.length && !c.accepted)
      )
        return;
      const pins = p.mapping
        ? this.ds.pins
            .map((ids) => ids.map((i) => p.mapping[i]))
            .filter((ids) => ids.every((i) => i != null))
        : [];
      const { layout, analysis, coordination_approval, cautions, ...report } = p;
      const name = c.title,
        wasCluster =
          ["metals", "bridge", "pi"].includes(c.tab) ||
          !!p.analysis.pairs?.length ||
          !!p.graph.haptic?.length;
      const assembly = { layout, analysis, coordination_approval, cautions };
      this.studioCommit(copy(p.graph), {
        assembly: copy(assembly),
        report: copy(report),
        name,
        pins,
        topologyReplaced: true,
        stayMetal: true,
      });
      this.metalState();
      c.tab = wasCluster ? "inspect" : this.metalFree().length ? "ligand" : "inspect";
      c.notice = "Applied to the builder. Undo restores the previous structure.";
      this.metalFrame(false);
    },
    metalList() {
      const c = this.ct;
      return (c.library?.ligands || []).filter(
        (l) =>
          (c.family === "all" || Number(c.family) === l.denticity) &&
          (l.name + " " + l.id + " " + l.formula)
            .toLowerCase()
            .includes(c.query.trim().toLowerCase()),
      );
    },
    metalPreset() {
      return this.ct.library?.ligands.find((x) => x.id === this.ct.ligand);
    },
    metalPickPreset(id) {
      const c = this.ct;
      this.metalClear();
      c.ligand = id;
      c.distances = "";
      c.selected = c.selected.slice(0, this.metalPreset().denticity);
    },
    metalSource(source) {
      const c = this.ct;
      this.metalClear();
      Object.assign(c, {
        source,
        choices: [],
        donors: [],
        distances: "",
        picking: false,
        selected: [],
      });
      this.metalFrame(false);
    },
    metalDonorLabel() {
      const c = this.ct,
        list = c.source === "sketch" ? c.saved?.graph.symbols : c.choices.map((v) => v.symbol);
      return c.donors.map((i) => list?.[i] + String(i + 1)).join(" → ");
    },
    metalCount() {
      return this.ct.source === "library"
        ? this.metalPreset()?.denticity || 0
        : this.ct.donors.length;
    },
    metalDonor(i) {
      const c = this.ct;
      this.metalClear();
      if (c.donors.includes(i)) c.donors = c.donors.filter((id) => id !== i);
      else if (c.donors.length < (c.tab === "pi" ? 8 : c.tab === "bridge" ? 3 : 6))
        c.donors.push(i);
      else c.error = "Remove a selected atom before picking another.";
      c.selected = c.selected.slice(0, c.donors.length);
      this.studioPaint();
    },
    metalShowLigand(on) {
      this.metalClear();
      this.ct.picking = on;
      if (on) this.studioFrame(this.ct.saved.graph, true);
      else this.metalFrame(true);
    },
    async metalReadLigand(file) {
      if (!file) return;
      this.metalSource("sketch");
      const c = this.ct,
        id = serial;
      c.saved = null;
      if (file.size > 4 * 1024 * 1024) {
        c.error = "Choose a single MOL or SDF up to 4 MiB.";
        return;
      }
      try {
        c.busy = "Opening ligand…";
        const text = await file.text();
        if (id !== serial) return;
        const result = await this.studioPost("sketch/import", {
          text,
          format: file.name.split(".").pop().toLowerCase(),
        });
        if (id !== serial) return;
        if (!result.approval || result.implicit_h || this.complexMetal(result.graph))
          throw new Error(
            "Provide one free ligand with explicit hydrogen positions and valid bonds.",
          );
        c.saved = { graph: result.graph, name: file.name, formula: result.formula };
        this.metalShowLigand(true);
      } catch (e) {
        if (id === serial) c.error = e.message;
      } finally {
        if (id === serial) c.busy = "";
      }
    },
    async metalChoices() {
      const c = this.ct;
      this.metalSource("custom");
      const id = serial;
      c.busy = "Reading donor candidates…";
      try {
        const v = await this.studioPost("catalyst/donors", { smiles: c.custom.trim() });
        if (id === serial) c.choices = v.atoms;
      } catch (e) {
        if (id === serial) c.error = e.message;
      } finally {
        if (id === serial) c.busy = "";
      }
    },
    metalSite(index) {
      const c = this.ct,
        a = this.ms.assembly;
      if (!a || c.picking || index == null || c.tab === "center") return;
      if (this.clusterPreview() && this.metalFree().includes(index)) {
        this.clusterSite(this.selectedMetal(), index);
        return;
      }
      if (!this.metalFree().includes(index)) {
        this.metalTab("inspect");
        c.focus = index;
        this.studioPaint();
        return;
      }
      this.metalClear();
      c.tab = "ligand";
      if (c.selected.includes(index)) c.selected = c.selected.filter((id) => id !== index);
      else if (!this.metalCount()) c.error = "Select the donor atoms first.";
      else if (c.selected.length >= this.metalCount()) c.selected = [index];
      else c.selected.push(index);
      this.studioPaint();
    },
    metalHit(hit) {
      const c = this.ct;
      if (c.picking) {
        if (hit.atom != null) this.metalDonor(hit.atom);
        return;
      }
      const a = this.metalOwner();
      if (!a || c.trial) return;
      const picked = this.nuclei(a).findIndex((n) => n.center === hit.atom);
      if (picked >= 0 && this.nuclei(a).length > 1) {
        this.focusNucleus(picked);
        return;
      }
      if (hit.nucleus != null && hit.nucleus !== this.selectedMetal()) {
        if (this.clusterPreview()) this.clusterSite(hit.nucleus, hit.site);
        else this.focusNucleus(hit.nucleus);
        return;
      }
      const index = hit.site ?? a.layout.occupied.indexOf(hit.atom ?? hit.contact?.[0]);
      if (index >= 0) this.metalSite(index);
      else if (hit.atom != null) {
        const g = a.analysis.groups.find((group) => group.atoms.includes(hit.atom));
        if (g) this.metalSite(g.sites[0]);
      }
    },
    metalRemove(site) {
      return this.metalRequest(
        { action: "remove", graph: this.ms.g, layout: this.ms.assembly.layout, remove_site: site },
        "Open complex",
        "Remove ligand",
      );
    },
    metalReplace(group) {
      this.metalTab("ligand");
      this.ct.remove = group.sites[0];
      this.ct.selected = group.sites.slice(0, this.metalCount());
      this.studioPaint();
    },
    metalPose(rank = 0, turn = 0) {
      const c = this.ct,
        m = this.ms;
      if (!m.assembly || c.picking) return;
      const lengths = c.distances.trim()
        ? c.distances
            .trim()
            .split(/[\s,]+/)
            .map(Number)
        : [];
      if (
        lengths.some((x) => !Number.isFinite(x) || x < 1 || x > 3.8) ||
        (lengths.length > 1 && lengths.length !== this.metalCount())
      ) {
        this.metalClear();
        c.error = "Enter one distance or one per donor, from 1 to 3.8 Å.";
        return;
      }
      c.rank = rank;
      c.roll = turn;
      const body = {
        action: "place",
        graph: m.g,
        layout: m.assembly.layout,
        ligand: c.source === "library" ? c.ligand : c.source,
        selected: c.selected,
        remove_site: c.remove,
        rank,
        lengths,
        roll: turn,
      };
      if (c.source === "custom") Object.assign(body, { smiles: c.custom.trim(), donors: c.donors });
      if (c.source === "sketch") Object.assign(body, { source: c.saved.graph, donors: c.donors });
      return this.metalRequest(
        body,
        c.metal + " complex",
        c.remove == null ? "Attach ligand" : "Replace ligand",
        !!c.trial,
      );
    },
    metalRoll(value) {
      const c = this.ct;
      clearTimeout(timer);
      serial++;
      c.roll = Number(value);
      c.busy = "Updating orientation…";
      c.accepted = false;
      timer = setTimeout(() => this.metalPose(c.rank, c.roll), 170);
    },
    metalRepresentation() {
      const c = this.ct,
        m = this.ms,
        active = m.tool === "catalyst" && this.page === "sketch";
      if (active && c.picking) return { selection: c.donors, labels: true };
      const a = active ? this.metalOwner() : m.assembly;
      if (!a) return {};
      const highlight = active
        ? a.analysis.groups.find((row) => row.sites.includes(c.focus))
        : null;
      const fit = active ? c.trial?.fit : null;
      const changed = fit?.kind ? [fit.sites[0]] : fit?.sites;
      const centers = this.nuclei(a);
      const donors = centers.flatMap((n) =>
        (n.contacts || []).flatMap((d) => d.atoms || [d.donor]),
      );
      const selected = this.selectedMetal(a);
      const targets = active && this.clusterPreview() ? this.clusterSlots() : [];
      const choose = (k) => (targets.includes(k) ? [this.mx.sites[targets.indexOf(k)]] : []);
      const peerGuides =
        active && c.tab === "bridge"
          ? centers.flatMap((row, k) => {
              const j = (fit?.nuclei || targets).indexOf(k);
              return j > 0
                ? [
                    {
                      layout: this.nuclearFrame(k, a),
                      center: row.center,
                      selected: fit ? [fit.sites[j]] : choose(k),
                      focus: [],
                      visible: c.visible,
                      cage: c.cage,
                      nucleus: k,
                    },
                  ]
                : [];
            })
          : [];
      return {
        centerAtom: a.analysis.center,
        shellOnly: active && c.shell,
        metalAtoms: centers.map((n) => n.center),
        donorAtoms: donors,
        bridgeAtoms: (a.analysis.bridges || []).flatMap((b) => b.bindings.flatMap((p) => p.atoms)),
        peerGuides,
        ...(active
          ? {
              selection: [],
              siteGuides: {
                layout: a.layout,
                center: a.analysis.center,
                selected: changed || (targets.length ? choose(selected) : c.selected),
                nucleus: selected,
                focus: highlight?.sites || [],
                cage: c.cage,
                visible: c.visible,
              },
              highlight: highlight?.atoms || [],
            }
          : {}),
      };
    },
    metalCanSend() {
      return (
        !this.designPreview() &&
        !this.ct.busy &&
        (!this.complexMetal() || this.ms.g.multiplicity != null)
      );
    },
    metalPreviewTitle() {
      const c = this.ct;
      return c.picking
        ? "Pick ligand donors"
        : c.busy
          ? "Updating…"
          : c.preview === "place"
            ? "Ligand preview"
            : c.preview === "center"
              ? "Centre preview"
              : "Complex preview";
    },
    metalOccupancy(a = this.metalOwner()) {
      return a ? a.analysis.contacts.length + " / " + a.layout.vectors.length : "";
    },
    metalSelect(idx) {
      this.ct.focus = this.ct.focus === idx ? null : idx;
      this.studioPaint();
    },
    metalColor(i) {
      const c = this.ct,
        owner = this.metalOwner();
      if (!owner) return "";
      if (
        (c.trial?.fit?.kind ? c.trial.fit.sites[0] === i : c.trial?.fit?.sites.includes(i)) ||
        c.selected.includes(i) ||
        (this.clusterPreview() && this.mx.sites[0] === i)
      )
        return "ct-gold";
      if (owner.analysis.groups.some((g) => g.sites.includes(i) && g.sites.includes(c.focus)))
        return "ct-gold";
      return owner.layout.occupied[i] == null ? "ct-free" : "ct-filled";
    },
    metalFocusPair(i, j) {
      if (!this.ms.assembly || this.ct.trial || this.faceSite(i) || this.faceSite(j)) return;
      const a = this.ms.assembly,
        ids = [a.layout.occupied[i], a.analysis.center];
      if (j != null) ids.push(a.layout.occupied[j]);
      this.probeSelect(ids);
    },
    metalCanPlace() {
      return (
        !!this.ms.assembly &&
        !this.ct.busy &&
        !this.ct.picking &&
        this.metalCount() > 0 &&
        this.metalFree().length >= this.metalCount()
      );
    },
    async metalSave() {
      const m = this.ms,
        a = m.assembly,
        c = this.ct;
      if (c.busy || !a || c.trial || c.picking || !a.coordination_approval) return;
      const id = ++serial;
      c.busy = "Saving coordination report…";
      c.error = c.notice = "";
      try {
        const v = await this.studioPost("catalyst/export", {
          graph: m.g,
          layout: a.layout,
          approval: a.coordination_approval,
          confirm: true,
          folder: m.folder,
        });
        if (id === serial) c.notice = "Saved " + v.files.length + " files in " + v.path;
      } catch (e) {
        if (id === serial) c.error = e.message;
      } finally {
        if (id === serial) c.busy = "";
      }
    },
  };
}

// The polyhedron is an ideal-site guide in the camera frame. Its points never
// enter the molecular graph, the measured coordinates or a calculation.
function coordinationGuides(ctx, guide, points, pivot, atoms, width, height, visibleAtoms) {
  const { layout, selected, focus } = guide,
    markers = [];
  const edges = [];
  const ring = (n, offset = 0) => {
    for (let i = 0; i < n; i++) edges.push([i + offset, ((i + 1) % n) + offset]);
  };
  const n = points.length;
  if (n > 2) {
    if (["square-antiprismatic", "trigonal-prismatic"].includes(layout.geometry)) {
      const half = n / 2;
      ring(half);
      ring(half, half);
      for (let i = 0; i < half; i++) {
        edges.push([i, i + half]);
        if (n === 8) edges.push([(i + 1) % half, i + half]);
      }
    } else {
      const belt =
        {
          tetrahedral: 3,
          "piano-stool": 3,
          "trigonal-bipyramidal": 3,
          "square-pyramidal": 4,
          octahedral: 4,
          "pentagonal-bipyramidal": 5,
        }[layout.geometry] || n;
      ring(belt);
      for (let i = belt; i < n; i++) for (let j = 0; j < belt; j++) edges.push([j, i]);
    }
  }
  ctx.save();
  const line = (a, b, color, weight, dash = []) => {
    ctx.setLineDash(dash);
    ctx.lineWidth = weight;
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  };
  if (guide.cage) {
    for (const [i, j] of edges) {
      const a = points[i],
        b = points[j];
      line(a, b, a.z + b.z < 0 ? "#7195b064" : "#4e85a3a8", 1.2);
      ctx.beginPath();
      ctx.moveTo(pivot.x, pivot.y);
      ctx.lineTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
      ctx.closePath();
      ctx.fillStyle = "#538cba0b";
      ctx.fill();
    }
  }
  for (const p of points) {
    const vacant = layout.occupied[p.site] == null,
      marked = selected.includes(p.site) || focus.includes(p.site);
    if (vacant && guide.visible)
      line(pivot, p, marked ? "#cc7720" : "#1f9389", marked ? 2.7 : 1.6, [5, 4]);
    if (!guide.visible) continue;
    const anchor = vacant ? p : atoms[layout.occupied[p.site]];
    const distance = Math.hypot(p.x - pivot.x, p.y - pivot.y);
    const dx = (p.x - pivot.x) / (distance || 1),
      dy = (p.y - pivot.y) / (distance || 1);
    const radius = vacant ? 0 : anchor.r + 15;
    let best = Infinity,
      x = anchor.x,
      y = anchor.y;
    for (const offset of [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6]) {
      const a = (offset * Math.PI) / 6;
      const r = offset ? Math.max(33, radius) : radius;
      const px = anchor.x + r * (dx * Math.cos(a) - dy * Math.sin(a)),
        py = anchor.y + r * (dx * Math.sin(a) + dy * Math.cos(a));
      let score = Math.abs(offset);
      if (px < 16 || py < 16 || px > width - 16 || py > height - 16) score += 150;
      if ((py < 55 && px < 300) || (py > height - 58 && px > width - 168)) score += 35;
      for (const pt of markers) if (Math.hypot(px - pt.x, py - pt.y) < 31) score += 80;
      for (const atom of visibleAtoms)
        if (Math.hypot(px - atom.x, py - atom.y) < atom.r + 13) score += 10;
      if (score < best) {
        x = px;
        y = py;
        best = score;
      }
    }
    markers.push({ x, y, anchor, site: p.site, marked, vacant });
  }
  ctx.restore();
  return markers;
}

function coordinationBadges(ctx, markers) {
  ctx.save();
  ctx.font = "bold 12px system-ui";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (const { x, y, anchor, marked } of markers) {
    ctx.beginPath();
    ctx.moveTo(anchor.x, anchor.y);
    ctx.lineTo(x, y);
    ctx.lineWidth = 1;
    ctx.strokeStyle = marked ? "#ce7617" : "#284a6966";
    ctx.stroke();
  }
  for (const { x, y, site, marked, vacant, prefix } of markers) {
    const color = marked ? "#b5510c" : vacant ? "#00736b" : "#25496d";
    ctx.beginPath();
    ctx.arc(x, y, 12, 0, 2 * Math.PI);
    ctx.fillStyle = vacant && !marked ? "#f5fffd" : color;
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = vacant && !marked ? color : "#fff";
    ctx.stroke();
    ctx.fillStyle = vacant && !marked ? color : "#fff";
    ctx.fillText((prefix || "") + "ABCDEFGH"[site], x, y + 0.5);
  }
  ctx.restore();
}
