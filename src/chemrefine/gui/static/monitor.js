// A monitor never starts a driver. Recovery uses the normal Builder review.
"use strict";
// biome-ignore lint/correctness/noUnusedVariables: builder() includes this classic script
function runMonitor() {
  let readTimer, playTimer, alertTimer;
  let generation = 0,
    request = 0,
    alertGeneration = 0;
  let previous = null;
  const watches = new Map();
  const blank = () => ({
    path: "",
    step: null,
    structure: null,
    snapshot: null,
    auto: true,
    frame: 0,
    following: true,
    playing: false,
    metric: "energy",
    cursor: null,
    error: "",
    busy: false,
    at: null,
    jobs: [],
    machines: [],
    target: "here",
    targets: [],
    message: "",
  });
  const gib = (n) => (Number.isFinite(n) ? (n / 1024).toFixed(1) : "—");
  const terminal = new Set([
    "complete",
    "completed",
    "failed",
    "cancelled",
    "refused",
    "interrupted",
    "stopped",
    "unresolved",
    "transfer_failed",
    "error",
  ]);
  return {
    monitor: blank(),
    alertDesk: { enabled: false, permission: "", messages: [], banner: null, error: "" },
    traceNames: {
      energy: "Energy",
      gradient: "Gradient",
      displacement: "Displacement",
      scf: "SCF energy",
    },
    stopMonitoring() {
      generation++;
      request++;
      clearTimeout(readTimer);
      this.monitorPause();
      for (const timer of watches.values()) clearTimeout(timer);
      watches.clear();
      this.monitor.machines = [];
      this.monitor.busy = false;
    },
    async watchWorkflow(path) {
      if (!this.desktopMode || this.staticMode || !path) return;
      this.monitor.path = path;
      this.monitor.step = null;
      this.monitor.structure = null;
      if (this.page === "monitor") return this.monitorSelect(path);
      return this.showPage("monitor");
    },
    async openMonitor() {
      if (!this.desktopMode || this.staticMode || this.page !== "monitor") return;
      const key = generation;
      const path = this.monitor.path || this.savedPath;
      this.monitor = blank();
      this.monitorWatch("here");
      if (path) this.monitorSelect(path);
      const [work, machines] = await Promise.all([
        this.api("POST", "/api/compute/jobs", { action: "list" }, { quiet: true }),
        this.api("GET", "/api/compute", undefined, { quiet: true }),
      ]);
      if (generation !== key) return;
      const m = this.monitor;
      const used = new Set();
      m.jobs = (work?.rows || []).filter((row) => {
        if (row.kind !== "local" || !row.path || used.has(row.path)) return false;
        used.add(row.path);
        return true;
      });
      m.targets = (machines?.targets || []).filter((t) =>
        ["ssh", "local", "cluster", "slurm"].includes(t.kind),
      );
      if (!work || !machines) m.message = "Some saved profiles or job receipts could not be read.";
      if (!m.path && m.jobs.length) this.monitorSelect(m.jobs[0].path);
    },
    monitorSelect(path, step = null, structure = null) {
      if (!path) return;
      const m = this.monitor;
      this.monitorPause();
      this.rulerReset("progressScene");
      Object.assign(m, {
        path,
        step,
        structure,
        snapshot: null,
        busy: false,
        frame: 0,
        at: null,
        error: "",
        following: true,
        cursor: null,
      });
      return this.monitorSample();
    },
    async monitorSample() {
      const m = this.monitor;
      if (this.page !== "monitor" || !this.desktopMode || this.staticMode || !m.path || m.busy)
        return;
      clearTimeout(readTimer);
      const seq = ++request;
      m.busy = true;
      const body = { config_path: m.path };
      if (m.step !== null) body.step = m.step;
      if (m.structure !== null) body.structure_id = m.structure;
      let message = "The monitor could not read this workflow.";
      try {
        const reply = await this.api("POST", "/api/monitor/inspect", body, {
          quiet: true,
          onFailure: (e) => {
            message = e.error || message;
          },
        });
        if (seq !== request || this.page !== "monitor") return;
        if (!reply) {
          m.error = message;
          m.snapshot = null;
          m.at = null;
          this.monitorPause();
          return;
        }
        const old = m.snapshot;
        if (
          old &&
          (old.run_id !== reply.run_id ||
            old.step !== reply.step ||
            old.structure_id !== reply.structure_id)
        ) {
          this.monitorPause();
          m.following = true;
        }
        m.snapshot = reply;
        m.at = Date.now();
        m.error = "";
        m.frame = Math.max(0, Math.min(m.following ? Infinity : m.frame, reply.frames.length - 1));
        this.monitorPaint(
          !old ||
            old.structure_id !== reply.structure_id ||
            old.step !== reply.step ||
            old.run_id !== reply.run_id,
        );
      } finally {
        if (seq === request) {
          m.busy = false;
          if (m.auto && m.snapshot)
            readTimer = setTimeout(() => this.monitorSample(), m.snapshot.running ? 5000 : 15000);
        }
      }
    },
    monitorToggle() {
      const m = this.monitor;
      m.auto = !m.auto;
      clearTimeout(readTimer);
      if (m.auto) this.monitorSample();
    },
    monitorStructures() {
      const snap = this.monitor.snapshot;
      return snap?.steps.find((s) => s.step === snap.step)?.structures || [];
    },
    monitorPaint(reset = false) {
      this.$nextTick?.(() => {
        if (this.page !== "monitor") return;
        const m = this.monitor;
        const frame = m.snapshot?.frames[m.frame];
        if (frame) this.drawMolecule("progressScene", frame, reset);
      });
    },
    monitorPause() {
      clearInterval(playTimer);
      this.monitor.playing = false;
    },
    monitorFrame(i, follow = false) {
      const m = this.monitor;
      this.monitorPause();
      m.following = follow;
      m.frame = Number(i);
      this.monitorPaint();
    },
    monitorPlay() {
      const m = this.monitor;
      if (m.playing) return this.monitorPause();
      if (!m.snapshot || m.snapshot.frames.length < 2) return;
      m.following = false;
      m.playing = true;
      playTimer = setInterval(() => {
        if (this.page !== "monitor" || !m.snapshot?.frames.length) return this.monitorPause();
        m.frame = (m.frame + 1) % m.snapshot.frames.length;
        this.monitorPaint();
      }, 450);
    },
    monitorSeries(field) {
      return this.monitor.snapshot?.series[field] || [];
    },
    monitorLast(field) {
      const samples = this.monitorSeries(field);
      return this.monitorNumber(samples.at(-1));
    },
    monitorNumber(v) {
      if (!Number.isFinite(v)) return "—";
      return Number(v.toPrecision(9)).toString();
    },
    monitorChart() {
      const samples = this.monitorSeries(this.monitor.metric);
      const values = samples.filter(Number.isFinite);
      if (!values.length) return null;
      const min = Math.min(...values),
        max = Math.max(...values);
      let path = "",
        next = "M";
      const points = [];
      samples.forEach((v, i) => {
        if (!Number.isFinite(v)) {
          next = "M";
          return;
        }
        const x = samples.length === 1 ? 250 : 10 + (480 * i) / (samples.length - 1),
          y = max === min ? 80 : 12 + ((max - v) * 136) / (max - min);
        path += next + x.toFixed(2) + " " + y.toFixed(2) + " ";
        next = "L";
        points.push({ x, y, i, value: this.monitorNumber(v) });
      });
      const chosen = points[this.monitor.cursor] || points.at(-1);
      return {
        path,
        chosen,
        count: points.length,
        min: this.monitorNumber(min),
        max: this.monitorNumber(max),
        n: samples.length,
      };
    },
    async monitorRecovery() {
      const m = this.monitor,
        snap = m.snapshot;
      if (
        !snap ||
        snap.running ||
        m.busy ||
        !["resume", "rerun-errors"].includes(snap.recovery?.action)
      )
        return;
      const path = m.path,
        action = snap.recovery.action,
        target = snap.recovery.target;
      await this.monitorSample();
      if (this.page !== "monitor" || m.path !== path || m.busy || !m.snapshot) return;
      if (
        m.snapshot.running ||
        m.snapshot.run_id !== snap.run_id ||
        m.snapshot.recovery?.action !== action ||
        m.snapshot.recovery.target !== target
      ) {
        m.message = "Run status changed. Review the latest result before recovery.";
        return;
      }
      await this.showPage("builder");
      if (this.page !== "builder") return;
      if (this.savedPath !== path || this.dirty() || this.rawEdit) await this.openConfigFrom(path);
      if (this.pendingReload?.path === path && this.pendingReload.reason === "open") {
        this.pendingReload.recovery = { action, target, run: snap.run_id, step: snap.step };
        return;
      }
      this.monitorSuggest(path, action, target);
    },
    async monitorAfterReload(offer) {
      const { action, target, run, step } = offer.recovery;
      const fresh = await this.api(
        "POST",
        "/api/monitor/inspect",
        { config_path: offer.path, step },
        { quiet: true },
      );
      if (this.page !== "builder" || this.savedPath !== offer.path) return;
      if (
        !fresh ||
        fresh.running ||
        fresh.run_id !== run ||
        fresh.recovery?.action !== action ||
        fresh.recovery.target !== target
      ) {
        this.flash =
          "Review the current recovery options in Monitor. The previous suggestion expired.";
        return;
      }
      this.monitorSuggest(offer.path, action, target);
    },
    monitorSuggest(path, action, target) {
      if (
        this.page !== "builder" ||
        this.pendingReload ||
        this.savedPath !== path ||
        this.dirty() ||
        this.rawEdit
      )
        return;
      this.runTarget = target ? String(target) : "";
      this.flash =
        "Suggested recovery: " +
        this.actionSpec(action).label +
        (target ? " at step " + target : "") +
        ". Review the saved configuration and compute target before confirming.";
      this.$nextTick(() => {
        const panel = document.getElementById("run");
        if (panel) {
          panel.open = true;
          panel.scrollIntoView({ block: "center" });
        }
      });
    },
    async monitorWatch(name) {
      const m = this.monitor;
      if (!this.desktopMode || this.staticMode || this.page !== "monitor" || watches.has(name))
        return;
      const target = m.targets.find((t) => t.name === name);
      if (name !== "here" && !target) return;
      const connect = target && ["ssh", "cluster"].includes(target.kind);
      if (
        connect &&
        !window.confirm(
          "Read resource usage from " +
            name +
            " over SSH about every 45 seconds while Monitor is open? No calculation or new allocation will be started.",
        )
      )
        return;
      const key = generation;
      watches.set(name, null);
      m.machines.push({ name, busy: true, reading: null, problem: "" });
      const card = m.machines.at(-1);
      const sample = async () => {
        if (key !== generation || !m.machines.includes(card)) return;
        card.busy = true;
        let reason = "No current measurements. Check the connection.";
        const reading = await this.api(
          "POST",
          "/api/monitor/resources",
          { name, connect: !!connect },
          {
            quiet: true,
            onFailure: (e) => {
              reason = e.error || reason;
            },
          },
        );
        if (key !== generation || !m.machines.includes(card)) return;
        card.reading = reading;
        card.busy = false;
        card.problem = reading ? "" : reason;
        if (reading)
          watches.set(
            name,
            setTimeout(sample, connect || reading.system === "Slurm" ? 45000 : 8000),
          );
      };
      await sample();
    },
    monitorUnwatch(name) {
      clearTimeout(watches.get(name));
      watches.delete(name);
      this.monitor.machines = this.monitor.machines.filter((c) => c.name !== name);
    },
    memoryText(sample) {
      return Number.isFinite(sample?.total)
        ? gib(sample.used) + " / " + gib(sample.total) + " GiB"
        : "Unavailable";
    },
    usageText(v) {
      return Number.isFinite(v) ? v.toFixed(0) + "%" : "Unavailable";
    },
    async toggleDeskAlerts() {
      const d = this.alertDesk;
      const seq = ++alertGeneration;
      clearTimeout(alertTimer);
      previous = null;
      d.enabled = !d.enabled;
      d.error = "";
      if (!d.enabled) {
        d.banner = null;
        return;
      }
      if (typeof window.Notification === "function") {
        try {
          d.permission = window.Notification.permission;
          if (d.permission === "default")
            d.permission = await window.Notification.requestPermission();
        } catch {
          d.permission = "";
        }
      }
      if (seq === alertGeneration && d.enabled) await this.checkDeskAlerts();
    },
    async checkDeskAlerts() {
      const d = this.alertDesk,
        seq = alertGeneration;
      if (!d.enabled || !this.desktopMode || this.staticMode) return;
      const reply = await this.api(
        "POST",
        "/api/compute/jobs",
        { action: "list" },
        { quiet: true },
      );
      if (seq !== alertGeneration || !d.enabled) return;
      if (reply) {
        const now = new Map();
        d.error = reply.warnings?.length
          ? "Some saved receipts could not be checked. See Jobs."
          : "";
        for (const row of reply.rows) {
          now.set(row.key, row.state);
          if (
            previous &&
            previous.get(row.key) !== row.state &&
            (row.attention || terminal.has(row.state))
          ) {
            const message =
              this.jobLabels[row.kind] + " · " + row.run_id.slice(0, 10) + " · " + row.state;
            d.messages.unshift({ message, at: new Date().toLocaleTimeString() });
            d.messages.length = Math.min(20, d.messages.length);
            d.banner = message;
            if (d.permission === "granted") {
              try {
                new window.Notification("ChemRefine job update", { body: message });
              } catch {
                d.permission = "";
              }
            }
          }
        }
        previous = now;
      } else d.error = "No job receipt update. Alerts will retry.";
      alertTimer = setTimeout(() => this.checkDeskAlerts(), 15000);
    },
  };
}
