// biome-ignore lint/correctness/noUnusedVariables: integrated with desktop builder
function navigationStudio() {
  const clone = (x) => JSON.parse(JSON.stringify(x));
  const shortcuts = { search: "K", dock: "J", present: "E", pin: "M", save: "S", home: "H" };
  const labels = {
    search: "Search and commands",
    dock: "Compare molecules",
    present: "Presentation mode",
    pin: "Pin molecule tab",
    save: "Save session",
    home: "Home",
  };
  const actions = {
    search: "navShow",
    dock: "navCompare",
    present: "navPresent",
    pin: "navPin",
    save: "deskSave",
    home: "navHome",
  };
  const pages = {
    sketch: "3D builder",
    modeling: "Modeling",
    flow: "Workflow canvas",
    network: "Reaction network",
    hub: "Manuscript",
    publication: "Publication",
    dynamics: "Dynamics",
    "metal-lab": "Metal lab",
    landscape: "Energy surfaces",
    atomistic: "Molecular dynamics",
    protocols: "Protocols",
    spectroscopy: "Spectroscopy",
  };
  const history = [],
    future = [];
  let enabled = false,
    changing = false,
    lastFocus = null,
    serial = 0,
    lookup = 0,
    searchTimer,
    resize,
    notifyTimer,
    priorJobs = null,
    settingsTimer,
    toast,
    refresh;
  const dismiss = (vm) => {
    vm.nav.open = false;
    vm.$refs?.navDialog?.close?.();
    lastFocus?.focus?.();
  };
  function snapshot(vm, page) {
    if (page === "sketch") return vm.navMolecule();
    if (page === "modeling") return vm.modelingDraft();
    if (page === "flow") return vm.flowDraft();
    if (page === "network") return vm.networkDraft();
    if (page === "dynamics") return vm.dynamicsDraft();
    if (page === "protocols") return vm.protocolDraft();
    if (page === "atomistic") return vm.atomisticDraft();
    if (page === "metal-lab") return vm.metalLabDraft();
    if (page === "spectroscopy") return vm.spectroscopyDraft();
    if (page === "landscape") return vm.landscapeDraft();
    if (page === "publication") return vm.pub.spec;
    if (page === "hub" && vm.hub.project)
      return { id: vm.hub.id, name: vm.hub.name, text: vm.hub.text };
    return null;
  }
  const push = (stack, item) => {
    stack.push(item);
    if (stack.length > 36) stack.shift();
  };
  const count = (vm) => {
    vm.nav.undo = history.at(-1)?.label || "";
    vm.nav.redo = future.at(-1)?.label || "";
  };
  function observe(vm, page, key) {
    let last = JSON.stringify(snapshot(vm, page));
    vm.$watch(key, () => {
      const next = JSON.stringify(snapshot(vm, page));
      const before = last;
      last = next;
      if (
        before === next ||
        !before ||
        !next ||
        changing ||
        vm.desk.restoring ||
        vm.page !== page ||
        !vm.nav.ready ||
        next.length + before.length > 1500000 ||
        before === "null" ||
        next === "null"
      )
        return;
      if (page === "hub" && JSON.parse(before).id !== vm.hub.id) return;
      if (page === "sketch" && vm.ms.loading) return;
      const time = Date.now(),
        top = history.at(-1);
      if (top && top.page === page && top.after === before && time - top.time < 550) {
        top.after = next;
        top.time = time;
      } else push(history, { before, after: next, page, label: pages[page], time });
      future.length = 0;
      count(vm);
    });
  }
  return {
    nav: {
      open: false,
      ready: false,
      view: "search",
      query: "",
      cursor: 0,
      found: [],
      recent: [],
      shortcuts: { ...shortcuts },
      labels,
      docs: [],
      active: "",
      current: "",
      working: false,
      undo: "",
      redo: "",
      info: "",
      error: "",
      alert: "",
      alertPage: "",
      present: false,
      dock: false,
      side: "right",
      width: 355,
      split: 54,
      reference: "",
      second: "",
      sync: true,
      showLabels: false,
      drag: false,
      unseen: [],
      issues: "",
      editing: "",
      names: "",
      shelf: false,
      keys: { ...shortcuts },
    },
    navigationDraft() {
      this.navCapture();
      return { active: this.nav.active, docs: clone(this.nav.docs) };
    },
    navigationRestore(d) {
      const n = this.nav;
      n.docs = clone(d?.docs || []);
      n.active = d?.active || "";
      serial = Math.max(
        0,
        ...n.docs.filter((x) => x.type === "structure").map((v) => Number(v.id.slice(3)) || 0),
      );
      n.reference = n.second = n.current = "";
      history.length = future.length = 0;
      count(this);
      if (n.dock) this.navCompare();
    },
    navigationLeave(page) {
      if (!this.desktopMode) return;
      this.navCapture();
      if (page !== "hub" && page !== "sketch") this.nav.current = "";
      if (page === "home" && this.nav.ready) this.navRecent();
      if (page === "hub" && this.hub.id) this.nav.current = this.hub.id;
      if (page === "sketch") this.nav.current = this.nav.active;
      this.$nextTick?.(() => this.navRedraw());
    },
    async navigationInit() {
      if (
        enabled ||
        !this.desktopMode ||
        this.staticMode ||
        typeof this.$watch !== "function" ||
        !document.body
      )
        return;
      enabled = true;
      const n = this.nav;
      for (const [page, key] of Object.entries({
        sketch: "ms.rev",
        modeling: "md.graph",
        flow: "flow.doc",
        network: "net.spec",
        hub: "hub.text",
        publication: "pub.spec",
        dynamics: "dyn.forms",
        protocols: "protocol.spec",
        "metal-lab": "mlab.p",
        landscape: "pes.settings",
        atomistic: "atm.plan",
        spectroscopy: "spectra.forms",
      }))
        observe(this, page, key);
      this.$watch("theme", () => {
        this.navRedraw();
        this.navThumbs();
        this.pesPaint();
        this.flowPaint();
      });
      this.$watch("ms.rev", () => {
        this.navCapture();
        this.navRedraw();
      });
      this.$watch("alertDesk.enabled", (value) => {
        clearTimeout(notifyTimer);
        priorJobs = null;
        if (value) this.navAlerts();
      });
      document.addEventListener("keydown", (e) => this.navKey(e), true);
      document.addEventListener("fullscreenchange", () => {
        if (n.present && !document.fullscreenElement) this.navPresent(false);
      });
      window.addEventListener("resize", () => {
        clearTimeout(refresh);
        refresh = setTimeout(() => this.navReflow(), 180);
      });
      try {
        const data = await this.studioPost("navigation/settings", {});
        Object.assign(n, {
          shortcuts: { ...shortcuts, ...data.shortcuts },
          side: data.side || "right",
          width: data.width || 355,
          split: data.split || 54,
        });
      } catch (e) {
        n.issues = e.message;
      }
      n.ready = true;
      this.navLayout();
      await this.navRecent();
    },
    async navAlerts() {
      clearTimeout(notifyTimer);
      if (!this.alertDesk.enabled) return;
      try {
        const result = await this.studioPost("navigation/activity", {});
        if (!this.alertDesk.enabled) return;
        const current = new Map(),
          desk = this.alertDesk;
        for (const j of result.jobs) {
          current.set(j.id, j.state);
          if (
            priorJobs &&
            priorJobs.get(j.id) !== j.state &&
            ["complete", "cancelled", "failed", "inspect", "stopped"].includes(j.state)
          ) {
            const message = j.label + " · " + j.state;
            desk.messages.unshift({ message, at: new Date().toLocaleTimeString() });
            desk.messages.length = Math.min(20, desk.messages.length);
            desk.banner = message;
            if (desk.permission === "granted" && typeof window.Notification === "function") {
              try {
                new window.Notification("ChemRefine local calculation", { body: message });
              } catch {
                desk.permission = "";
              }
            }
          }
        }
        priorJobs = current;
      } catch {
        this.nav.issues = "Local calculation notifications unavailable.";
      }
      if (this.alertDesk.enabled) notifyTimer = setTimeout(() => this.navAlerts(), 7000);
    },
    navToast(message) {
      clearTimeout(toast);
      this.nav.info = message;
      toast = setTimeout(() => {
        this.nav.info = "";
      }, 4400);
    },
    async navRecent() {
      try {
        const r = await this.studioPost("navigation/search", { query: "" });
        this.nav.recent = r.recent;
        this.$nextTick(() => this.navThumbs());
      } catch (e) {
        this.nav.issues = e.message;
      }
    },
    navThumbs() {
      if (this.page !== "home") return;
      for (const canvas of this.$refs.navRecentList?.querySelectorAll("canvas") || []) {
        const s = this.nav.recent[Number(canvas.dataset.index)],
          g = s?.thumbnail;
        if (!g) continue;
        const c = canvas.getContext("2d"),
          w = 240,
          h = 144;
        c.clearRect(0, 0, w, h);
        const a = g.positions.map(([x, y, z], i) => ({
          x: x * 0.84 - z * 0.54,
          y: y * 0.94 + z * 0.29 + x * 0.18,
          z: z * 0.8 - y * 0.35 + x * 0.5,
          el: g.symbols[i],
        }));
        const xs = a.map((x) => x.x),
          ys = a.map((x) => x.y),
          min = Math.min(...xs),
          max = Math.max(...xs),
          bottom = Math.min(...ys),
          top = Math.max(...ys);
        const scale = Math.min(
          30,
          (w - 35) / Math.max(1, max - min),
          (h - 32) / Math.max(1, top - bottom),
        );
        for (const point of a) {
          point.x = w / 2 + scale * (point.x - (min + max) / 2);
          point.y = h / 2 - scale * (point.y - (top + bottom) / 2);
        }
        for (const [i, j] of g.bonds) {
          c.beginPath();
          c.moveTo(a[i].x, a[i].y);
          c.lineTo(a[j].x, a[j].y);
          c.strokeStyle = this.theme === "dark" ? "#9fbad7" : "#557c97";
          c.lineWidth = Math.max(2, 0.15 * scale);
          c.stroke();
        }
        for (const pt of a.sort((x, y) => x.z - y.z)) {
          const r = Math.max(3, scale * (pt.el === "H" ? 0.23 : 0.34));
          const color = c.createRadialGradient(pt.x - 0.3 * r, pt.y - 0.45 * r, 0, pt.x, pt.y, r);
          color.addColorStop(0, "#fff");
          color.addColorStop(0.5, this.chemistry.elements[pt.el]?.[2] || "#568bac");
          color.addColorStop(1, "#405374");
          c.fillStyle = color;
          c.beginPath();
          c.arc(pt.x, pt.y, r, 0, Math.PI * 2);
          c.fill();
        }
      }
    },
    navMolecule() {
      const m = this.ms;
      return m.g?.symbols.length
        ? {
            type: "structure",
            name: m.name,
            graph: clone(m.g),
            layout: clone(m.assembly?.layout || null),
            pins: clone(this.ds.pins),
          }
        : null;
    },
    navCapture() {
      const n = this.nav,
        m = this.navMolecule();
      if (!n.active || changing || this.desk.restoring) return;
      if (!m) {
        if (n.current === n.active) n.current = "";
        n.active = "";
        return;
      }
      const t = n.docs.find((d) => d.id === n.active);
      if (t) Object.assign(t, m);
    },
    navPin() {
      const m = this.navMolecule(),
        n = this.nav;
      if (!m) {
        this.navToast("Open a molecule in 3D builder first.");
        return;
      }
      if (n.docs.length >= 14) {
        this.navToast("Close a tab first.");
        return;
      }
      this.navCapture();
      const id = "mol" + ++serial;
      const name = n.docs.some((x) => x.name === m.name)
        ? m.name.slice(0, 84) + " · " + serial
        : m.name;
      n.docs.push({ ...m, name, id });
      n.active = id;
      n.current = id;
      this.ms.name = name;
      if (this.page !== "sketch") this.showPage("sketch");
      this.deskChanged();
    },
    navStudy(p) {
      if (!this.nav.ready) return;
      const n = this.nav,
        d = n.docs.find((v) => v.id === p.id);
      if (d) d.name = p.name;
      else if (n.docs.length < 14) n.docs.push({ id: p.id, name: p.name, type: "study" });
      if (this.page === "hub") n.current = p.id;
      this.navRecent();
    },
    async navOpenTab(t) {
      const n = this.nav;
      if (n.working || this.desk.restoring) return;
      if (!t) return;
      if (t.type === "study") {
        await this.showPage("hub");
        if (this.page !== "hub") return;
        await this.hubProject("open", t.id);
        if (this.hub.id === t.id) {
          n.current = t.id;
          await this.hubTab("overview");
        }
        return;
      }
      if (
        this.ms.busy ||
        this.ms.loading ||
        this.ms.saving ||
        this.elRunning() ||
        this.designPreview()
      ) {
        this.navToast("Finish the current edit first.");
        return;
      }
      if (t.id === n.active) {
        await this.showPage("sketch");
        return;
      }
      if (!n.active && this.ms.g.symbols.length && n.docs.length < 14) this.navPin();
      else if (
        !n.active &&
        this.ms.g.symbols.length &&
        !window.confirm("Replace the active draft?")
      )
        return;
      this.navCapture();
      if (await this.navApply(t)) {
        n.active = t.id;
        n.current = t.id;
        this.deskChanged();
      }
    },
    async navApply(t) {
      const n = this.nav;
      const revision = this.ms.rev;
      changing = n.working = true;
      try {
        const report = await this.studioPost(t.layout ? "catalyst/preview" : "sketch/edit", {
          action: "inspect",
          graph: t.graph,
          ...(t.layout ? { layout: t.layout } : {}),
        });
        if (revision !== this.ms.rev || this.ms.busy || this.ms.saving) return false;
        await this.showPage("sketch");
        if (this.page !== "sketch" || revision !== this.ms.rev || this.ms.busy || this.ms.saving)
          return false;
        const assembly = t.layout
          ? {
              layout: report.layout,
              analysis: report.analysis,
              coordination_approval: report.coordination_approval,
              cautions: report.cautions,
            }
          : null;
        this.studioCommit(report.graph, {
          fit: true,
          name: t.name,
          pins: clone(t.pins),
          assembly,
          report,
          topologyReplaced: true,
        });
        await this.$nextTick();
        return true;
      } catch (e) {
        this.navToast(e.message);
        return false;
      } finally {
        changing = n.working = false;
      }
    },
    navClose(id) {
      const n = this.nav;
      if (n.working) return;
      const t = n.docs.find((d) => d.id === id);
      if (
        t?.type === "structure" &&
        id !== n.active &&
        !window.confirm("Close this molecule tab and discard its inactive draft?")
      )
        return;
      n.docs = n.docs.filter((d) => d.id !== id);
      if (id === n.active) n.active = "";
      if (id === n.current) n.current = "";
      if (id === n.reference) n.reference = "";
      if (id === n.second) n.second = "";
      this.deskChanged();
      this.$nextTick(() => this.navRedraw());
    },
    async navHistory(forward = false) {
      const n = this.nav,
        stack = forward ? future : history,
        target = forward ? history : future;
      if (
        n.working ||
        changing ||
        !stack.length ||
        this.flowBusy() ||
        this.protocol.busy ||
        this.pes.busy ||
        this.atomisticBusy() ||
        this.metalLabLocked() ||
        this.spectra.busy ||
        this.ms.busy ||
        this.md.busy ||
        this.elRunning() ||
        this.desk.restoring ||
        this.pub.busy ||
        this.hub.busy
      )
        return;
      const item = stack.at(-1),
        page = item.page;
      const x = JSON.parse(forward ? item.after : item.before);
      if (JSON.stringify(snapshot(this, page)) !== (forward ? item.before : item.after)) {
        stack.pop();
        count(this);
        this.navToast(
          "Skipped an edit because that draft changed or a different document is active.",
        );
        return;
      }
      changing = true;
      n.working = true;
      try {
        if (page === "sketch") {
          if (!(await this.navApply(x))) return;
          this.navCapture();
        } else {
          await this.showPage(page);
          if (this.page !== page) return;
          if (page === "modeling") {
            this.modelingRestore(x);
            await this.modelingOpen();
          }
          if (page === "flow") this.flowRestore(x);
          if (page === "network") this.networkRestore(x);
          if (page === "publication") {
            this.pubTouch();
            this.pub.spec = x;
          }
          if (page === "dynamics") this.dynamicsRestore(x);
          if (page === "atomistic") this.atomisticRestore(x);
          if (page === "protocols") {
            this.protocolRestore(x);
            await this.protocolOpen();
          }
          if (page === "landscape") {
            this.landscapeRestore(x);
            await this.landscapeOpen();
          }
          if (page === "metal-lab") this.metalLabRestore(x);
          if (page === "spectroscopy") this.spectroscopyRestore(x);
          if (page === "hub") {
            this.hub.text = x.text;
            this.hub.dirty = true;
          }
        }
        stack.pop();
        push(target, item);
        count(this);
        this.deskChanged();
        await this.$nextTick();
      } finally {
        changing = n.working = false;
      }
    },
    navKey(e) {
      if (e.isComposing || e.defaultPrevented) return;
      const n = this.nav;
      if (n.open) {
        if (e.key === "Escape") {
          e.preventDefault();
          dismiss(this);
          return;
        }
        if (n.view === "search" && ["ArrowUp", "ArrowDown", "Enter"].includes(e.key)) {
          e.preventDefault();
          if (e.key === "Enter") {
            this.navChoose(this.navResults()[n.cursor]);
            return;
          }
          n.cursor = Math.max(
            0,
            Math.min(n.cursor + (e.key === "ArrowUp" ? -1 : 1), this.navResults().length - 1),
          );
          this.$nextTick(() =>
            this.$refs.navList
              ?.querySelector("[aria-current=true]")
              ?.scrollIntoView({ block: "nearest" }),
          );
        }
        return;
      }
      if (e.key === "Escape" && n.present) {
        this.navPresent(false);
        return;
      }
      if (!(e.ctrlKey || e.metaKey) || e.altKey || document.querySelector("dialog[open]")) return;
      const key = e.key.toUpperCase();
      if (key === "Z") {
        if (e.target?.closest?.("textarea,input,select,[contenteditable=true]")) return;
        if (!(e.shiftKey ? future : history).length) return;
        e.preventDefault();
        e.stopImmediatePropagation();
        this.navHistory(e.shiftKey);
        return;
      }
      const command = Object.keys(n.shortcuts).find((k) => n.shortcuts[k] === key);
      if (!command || e.shiftKey) return;
      e.preventDefault();
      e.stopImmediatePropagation();
      this[actions[command]]();
    },
    navShow(view = "search") {
      const n = this.nav;
      n.view = view;
      n.open = true;
      n.query = "";
      n.cursor = 0;
      n.found = [];
      n.error = "";
      n.keys = clone(n.shortcuts);
      const dialog = this.$refs.navDialog;
      if (!dialog.open) {
        lastFocus = document.activeElement;
        dialog.showModal();
      }
      this.$nextTick(() => {
        if (view === "search") this.$refs.navSearch.focus();
      });
    },
    navDismiss() {
      dismiss(this);
    },
    navResults() {
      const n = this.nav,
        q = n.query.trim().toLowerCase(),
        results = [];
      const add = (title, group, id, extra = "", details = {}) => {
        if (
          !q ||
          q
            .split(/\s+/)
            .every((term) => (title + " " + group + " " + extra).toLowerCase().includes(term))
        )
          results.push({ title, group, id, detail: extra, ...details });
      };
      for (const [key, label] of Object.entries(labels))
        if (key !== "search" && key !== "home")
          add(label, "Command", key, "⌘ / Ctrl " + n.shortcuts[key]);
      add("Preferences and shortcuts", "Command", "prefs");
      for (const [id, title] of Object.entries(this.destinations)) add(title, "Workspace", id);
      if (q) {
        for (const t of n.docs) add(t.name, "Tab", t.id);
        for (const row of this.library.rows)
          add(
            row.title,
            "Workflow",
            row.id,
            [row.system, row.doi, row.formula, row.method, row.case_title]
              .filter(Boolean)
              .join(" · "),
          );
        for (const task of this.schema?.roles?.roles || [])
          add(task.name, "Role", task.id, task.id);
      }
      const hits = [...n.found, ...results];
      return hits
        .sort(
          (a, b) =>
            Number(!a.title.toLowerCase().startsWith(q)) -
            Number(!b.title.toLowerCase().startsWith(q)),
        )
        .slice(0, 100);
    },
    navQuery() {
      const n = this.nav;
      clearTimeout(searchTimer);
      const value = n.query.trim();
      n.cursor = 0;
      n.found = [];
      if (!value) return;
      searchTimer = setTimeout(async () => {
        const mark = ++lookup;
        try {
          const data = await this.studioPost("navigation/search", { query: value });
          if (n.query.trim() === value && lookup === mark) {
            n.found = data.found;
            n.error = data.unreadable ? data.unreadable + " local records unavailable." : "";
          }
        } catch (e) {
          n.error = e.message;
        }
      }, 220);
    },
    async navChoose(row) {
      if (!row) return;
      dismiss(this);
      if (row.group === "Workspace") return this.showPage(row.id);
      if (row.group === "Command") {
        if (row.id === "prefs") return this.navShow("prefs");
        return this[actions[row.id]]();
      }
      if (row.group === "Tab") return this.navOpenTab(this.nav.docs.find((x) => x.id === row.id));
      if (row.group === "Workflow") {
        Object.assign(this.library, {
          scope: "All",
          paper: "",
          caseId: "",
          query: "",
          engine: "",
          category: "",
          role: "",
          selected: row.id,
          destination: "",
          message: "",
        });
        return this.showPage("library");
      }
      if (row.group === "Role") {
        await this.showPage("builder");
        return this.inspectRole(row.id);
      }
      if (row.group === "Archive") {
        Object.assign(this.catalog, { query: row.id, engine: "", evidence: "", selected: row.id });
        return this.showPage("results");
      }
      await this.navOpenTab({ type: "study", id: row.project });
      if (this.hub.id !== row.project) return;
      if (row.group === "Molecule") {
        this.hub.link = row.id;
        this.hub.filter = "";
      }
      if (row.group === "Evidence") {
        this.hub.link = "";
        this.hub.filter = "";
        this.hub.focus = row.id;
      }
      if (row.group === "Calculation") {
        await this.hubTab("queue");
        await this.hubRefresh(row.id);
      }
    },
    navHome() {
      return this.showPage("home");
    },
    async navPresent(enabled = !this.nav.present) {
      this.nav.present = enabled;
      document.body.classList.toggle("nv-present", enabled);
      try {
        if (enabled) await document.documentElement.requestFullscreen?.();
        else if (document.fullscreenElement) await document.exitFullscreen();
      } catch {
        this.navToast("Presentation view active. Fullscreen is unavailable in this window.");
      }
      this.navReflow();
    },
    navSave(reset = false) {
      const n = this.nav;
      const keys = Object.fromEntries(
        Object.entries(reset ? shortcuts : n.keys).map(([k, v]) => [k, v.toUpperCase().trim()]),
      );
      if (
        Object.values(keys).some((v) => !/^[A-Y]$/.test(v)) ||
        new Set(Object.values(keys)).size !== Object.keys(shortcuts).length
      ) {
        n.error = "Choose unique single letters A–Y. Z is reserved for undo.";
        return;
      }
      Object.assign(n, { shortcuts: keys, keys: clone(keys), error: "" });
      this.navPreferences();
      this.navDismiss();
    },
    navPreferences() {
      const n = this.nav;
      clearTimeout(settingsTimer);
      settingsTimer = setTimeout(async () => {
        try {
          await this.studioPost("navigation/settings", {
            shortcuts: n.shortcuts,
            width: n.width,
            side: n.side,
            split: n.split,
          });
        } catch (e) {
          this.navToast(e.message);
        }
      }, 350);
    },
    navLayout() {
      const n = this.nav,
        b = document.body;
      b.classList.toggle("nv-docked", n.dock);
      b.classList.toggle("nv-left", n.side === "left");
      b.style.setProperty("--dock-width", n.width + "px");
      b.style.setProperty("--editor-split", n.split + "%");
    },
    navResize(e, kind) {
      resize = { x: e.clientX, width: this.nav.width, split: this.nav.split, kind };
      e.currentTarget.setPointerCapture(e.pointerId);
    },
    navDrag(e) {
      if (!resize) return;
      const n = this.nav,
        d = e.clientX - resize.x;
      if (resize.kind === "split")
        n.split = Math.min(
          69,
          Math.max(
            31,
            Math.round(resize.split + (d * 100) / document.querySelector("main").clientWidth),
          ),
        );
      else
        n.width = Math.min(
          580,
          Math.max(300, Math.round(resize.width + d * (n.side === "left" ? 1 : -1))),
        );
      this.navLayout();
    },
    navResizeEnd() {
      if (!resize) return;
      resize = null;
      this.navPreferences();
      this.navReflow();
    },
    navReflow() {
      this.$nextTick(() => {
        this.navRedraw();
        this.redrawScenes();
        this.studioPaint();
        this.modelingPaint?.();
        this.flowPaint();
        this.pesPaint();
      });
    },
    navCompare() {
      const n = this.nav;
      n.dock = !n.dock;
      if (n.dock && !n.second)
        n.second = n.docs.find((d) => d.type === "structure" && d.id !== n.active)?.id || "";
      this.navLayout();
      this.navReflow();
    },
    navReference(id) {
      if (id === "current") return this.currentFrame();
      if (id === "model") return this.md.graph.symbols.length ? this.md.graph : null;
      if (id === "draft") return this.ms.g.symbols.length ? this.ms.g : null;
      if (id === "result")
        return this.resultRow()
          ? { symbols: this.resultRow().symbols, positions: this.resultRow().positions_angstrom }
          : null;
      return this.nav.docs.find((t) => t.id === id)?.graph || null;
    },
    navRedraw(reset = false) {
      if (!this.nav.dock) return;
      for (const [id, key] of [
        ["nvFirst", this.nav.reference || "draft"],
        ["nvOther", this.nav.second || "model"],
      ]) {
        const f = this.navReference(key);
        if (f?.symbols?.length && f.positions?.length)
          this.drawMolecule(id, f, reset, [], this.nav.showLabels);
      }
    },
    navRoll(id) {
      if (this.nav.sync) this.linkCamera(id, id === "nvFirst" ? "nvOther" : "nvFirst");
    },
    navShift(side) {
      this.nav.side = side;
      this.navLayout();
      this.navReflow();
      this.navPreferences();
    },
  };
}
