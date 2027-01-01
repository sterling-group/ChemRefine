// Installed only by the local GUI. Provider access always starts with a user gesture.
(() => {
  const isQuantum = (step) => String(step?.engine).toLowerCase() === "qiskit";
  const display = (value) => value ?? "unknown";
  const selected = (spec) =>
    String((typeof spec === "string" ? spec : spec?.name) ?? "")
      .toLowerCase()
      .replaceAll("-", "_");
  const managed = (name) => name.startsWith("chemrefine:");
  const clean = (ui) =>
    ui.savedPath && !ui.rawEdit && !ui.optionsEditor && ui._timer === null && !ui.dirty();

  function setup() {
    // Only the password element holds the key. Never bind it to reactive or persisted state.
    let accountGeneration = 0;
    let resultGeneration = 0;
    return {
      q: {
        account: "",
        instance: "",
        name: "",
        choices: [],
        crn: "",
        inventory: null,
        backend: "",
        busy: "",
        note: "",
        error: "",
        checked: "",
      },
      qReview: null,
      qWaiting: false,
      qConfirmation: "",
      qError: "",
      qPage: null,
      qResultNote: "",
      qDisplay: display,
      qManaged: managed,
      qIsQuantum: isQuantum,
      qMetric(value) {
        if (typeof value === "boolean") return value ? "Yes" : "No";
        if (typeof value !== "number" || Number.isInteger(value)) return value;
        return Number(value.toPrecision(9));
      },
      qClearKey() {
        if (this.q.busy === "discover") {
          accountGeneration++;
          this.q.busy = "";
        }
        this.$refs.qKey.value = "";
        this.q.choices = [];
        this.q.crn = "";
      },
      qResetAccount() {
        accountGeneration++;
        Object.assign(this.q, {
          inventory: null,
          backend: "",
          note: "",
          error: "",
          busy: "",
          checked: "",
        });
      },
      async qAccount(action) {
        const q = this.q;
        if (q.busy) return;
        if (
          action === "disconnect" &&
          !window.confirm(
            `Remove ${q.account} from the OS credential manager on ${this.serverHost}?`,
          )
        )
          return;
        if (action === "devices" || action === "disconnect") this.qResetAccount();
        const generation = ++accountGeneration;
        q.busy = action;
        q.note = q.error = "";
        const body = { action };
        if (action === "devices") {
          body.account_name = q.account;
          if (q.instance) body.instance = q.instance;
        } else if (action === "disconnect") {
          body.name = q.account.slice("chemrefine:".length);
        } else {
          body.api_key = this.$refs.qKey.value;
          if (action === "connect") {
            body.name = q.name;
            body.instance = q.crn;
            this.qClearKey();
          }
        }
        let message;
        const data = await this.api("POST", "/api/qiskit/account", body, {
          quiet: true,
          onFailure: (err) => {
            message = err.error;
          },
        });
        if (generation !== accountGeneration) return;
        q.busy = "";
        if (!data) {
          this.qClearKey();
          q.error = message || "Could not reach the local GUI. Check the connection and try again.";
        } else if (action === "discover") {
          q.choices = data.instances;
          q.crn = data.instances.length === 1 ? data.instances[0].crn : "";
          if (!q.choices.length) {
            this.qClearKey();
            q.error = "No accessible IBM Quantum instances found.";
          }
        } else if (action === "connect") {
          this.qResetAccount();
          q.account = data.account_name;
          q.instance = "";
          this.$refs.qConnect.open = false;
          q.note = `Saved ${q.account}. Check devices to choose a backend.`;
        } else if (action === "disconnect") {
          q.account = q.instance = "";
          q.note = "Local connection removed. Existing workflows still refer to its name.";
        } else {
          q.inventory = data;
          q.checked = new Date().toLocaleTimeString();
        }
      },
      qBlocked() {
        const u = this.q.inventory?.usage;
        if (!u) return "Check devices to load the current balance.";
        if (u.plan !== "open") return "Only verified Open Plan instances can run here.";
        if (u.limit_reached || u.remaining_ru === 0)
          return "The instance or shared plan has reached its usage limit.";
        if (
          u.limit_reached !== false ||
          ![u.limit_ru, u.consumed_ru, u.remaining_ru].every(Number.isFinite)
        )
          return "IBM did not confirm an available balance.";
        return "";
      },
      qRoles(step) {
        if (!isQuantum(step) || this.componentName(step, "algorithm") === "spacetime_postselection")
          return [];
        const catalog = this.componentCatalog(step);
        const requires = (role) =>
          catalog[role]?.components[this.componentName(step, role)]?.requires ?? [];
        const roles = [...requires("algorithm")];
        if (roles.includes("optimizer")) roles.push(...requires("optimizer"));
        return ["sampler", "estimator"].filter(
          (role) =>
            roles.includes(role) &&
            !(
              role === "sampler" &&
              ["sqd", "extended_sqd"].includes(this.componentName(step, "algorithm")) &&
              step.options?.algorithm?.options?.counts != null
            ),
        );
      },
      qNested(step) {
        return !this.componentCatalog(step).estimator;
      },
      qSpec(step, role) {
        return (this.qNested(step) ? step.options?.algorithm?.options : step.options)?.[role];
      },
      qLabel(step, role) {
        const spec = this.qSpec(step, role);
        if (selected(spec) !== "ibm_runtime") return selected(spec) || "default";
        const opts = spec?.options || {};
        if (opts.retrieve_job_ids?.length) return `Retrieve only · ${opts.backend_name}`;
        if (opts.fake_backend) return `Local simulation · ${opts.fake_backend}`;
        return opts.backend_name ? `Real hardware · ${opts.backend_name}` : "Choose a backend";
      },
      qSet(index, role, patch) {
        const step = this.cfg.steps[index];
        const opts = { ...step.options };
        if (this.qNested(step)) {
          const method = this.componentName(step, "algorithm");
          opts.algorithm = { name: method, options: { ...opts.algorithm?.options, [role]: patch } };
        } else opts[role] = patch;
        this.setStep(index, "options", opts);
      },
      qSetNumber(index, role, field, raw) {
        const spec = this.qSpec(this.cfg.steps[index], role);
        const key = role === "measurement" ? spec : spec.options;
        const options = { ...key };
        if (raw === "") delete options[field];
        else options[field] = Number(raw);
        this.qSet(index, role, role === "measurement" ? options : { ...spec, options });
      },
      qPlacement(index, role, remote) {
        const spec = this.qSpec(this.cfg.steps[index], role);
        const q = this.q;
        if (spec?.options?.retrieve_job_ids?.length) return;
        const options = selected(spec) === "ibm_runtime" ? { ...spec.options } : {};
        for (const key of [
          "backend_name",
          "instance",
          "channel",
          "account_name",
          "fake_backend",
          "mode_id",
          "seed_simulator",
        ])
          delete options[key];
        options.free_only = true;
        options.mode = "job";
        options.resubmission_policy = "refuse_unresolved";
        if (
          role === "estimator" &&
          !options.default_shots &&
          this.componentName(this.cfg.steps[index], "algorithm") === "pauli_estimation"
        )
          options.default_shots = 4096;
        if (remote) {
          if (
            this.qBlocked() ||
            !q.inventory.backends.some(
              (b) => b.name === q.backend && b.operational && b.status === "active",
            )
          )
            return;
          options.backend_name = q.backend;
          options.account_name = q.account;
          if (q.instance) options.instance = q.instance;
          options.max_jobs ??= 4;
          options.max_nominal_shots ??= 8192;
        } else options.fake_backend = "FakeManilaV2";
        this.qSet(index, role, { name: "ibm_runtime", options });
        this.flash = `Updated the ${role}. Review the settings, validate and save before running.`;
      },
      qCurrent(snapshot) {
        return (
          clean(this) &&
          this.savedPath === snapshot.config_path &&
          this.savedSource === snapshot.source &&
          (snapshot.target ?? "") === (this.runTarget || "")
        );
      },
      async qPreview(action, target) {
        if (this.qWaiting || this.qReview) return true;
        if (!clean(this)) {
          this.flash = "Apply edits and save the workflow before reviewing a Qiskit run.";
          return true;
        }
        const snapshot = {
          config_path: this.savedPath,
          source: this.savedSource,
          action: action || "run",
          target: target || null,
        };
        this.qWaiting = true;
        const data = await this.api("POST", "/api/qiskit/review", snapshot);
        this.qWaiting = false;
        if (!data) return true;
        if (
          !clean(this) ||
          this.savedPath !== snapshot.config_path ||
          this.savedSource !== snapshot.source ||
          (action && !this.qCurrent(snapshot))
        ) {
          this.flash = "Workflow changed. Review the saved file again.";
          return true;
        }
        if (action && !data.backend) return false;
        this.qReview = { snapshot, data, launch: Boolean(action) };
        this.qConfirmation = this.qError = "";
        this.$refs.qDialog.showModal();
        return true;
      },
      async qCheck() {
        const review = this.qReview;
        if (!review?.launch || this.qWaiting || !this.qCurrent(review.snapshot)) return;
        this.qWaiting = true;
        this.qError = this.qConfirmation = "";
        review.data.ticket = review.data.usage = null;
        const data = await this.api(
          "POST",
          "/api/qiskit/review",
          { ...review.snapshot, online: true },
          {
            quiet: true,
            onFailure: (err) => {
              this.qError = err.error;
            },
          },
        );
        this.qWaiting = false;
        if (review !== this.qReview) return;
        if (data?.ticket && data.backend === review.data.backend && this.qCurrent(review.snapshot))
          review.data = data;
        else this.qError ||= "Cannot verify this workflow. Close and review it again.";
      },
      async qLaunch() {
        const review = this.qReview;
        if (
          !review?.launch ||
          this.qWaiting ||
          (this.runStatus?.driver && this.runStatus.running) ||
          !review.data.ticket ||
          this.qConfirmation !== review.data.backend ||
          !this.qCurrent(review.snapshot)
        )
          return;
        // Consuming the ticket removes the button and its Alpine scope before
        // the response arrives. Keep the dialog reference across that await.
        const dialog = this.$refs.qDialog;
        const body = { ticket: review.data.ticket, backend: this.qConfirmation };
        review.data.ticket = null;
        this.qWaiting = true;
        const started = await this.api("POST", "/api/qiskit/launch", body);
        this.qWaiting = false;
        dialog.close();
        if (started && this.qCurrent(review.snapshot)) {
          // Show the new driver immediately, including if its first status
          // request fails. Never present an earlier calculation as its result.
          resultGeneration++;
          this.qPage = this.runResults = this.runFailures = null;
          this.flash = this.statusIssue = "";
          this.runStatus = {
            driver: { pid: started.pid, phase: "starting", exit_code: null },
            running: true,
            steps: [],
            log: started.log,
          };
          this.refreshStatus();
        }
      },
      async qResults(step, offset = 0) {
        const request = ++resultGeneration;
        this.qPage = null;
        this.qResultNote = "";
        const current = this.cfg.steps.find((s) => String(s.step) === String(step));
        if (!step || !isQuantum(current) || !this.savedPath) return;
        if (!clean(this)) {
          this.qResultNote = "Save or reopen this workflow to load verified quantum results.";
          return;
        }
        if (this.runStatus?.running) {
          this.qResultNote = "Results will refresh when the driver finishes.";
          return;
        }
        this.qResultNote = "Verifying quantum results…";
        let message;
        const page = await this.api(
          "POST",
          "/api/qiskit/results",
          { config_path: this.savedPath, step: Number(step), offset, limit: 10 },
          {
            quiet: true,
            onFailure: (err) => {
              message = err.error;
            },
          },
        );
        if (request !== resultGeneration) return;
        this.qPage = page;
        this.qResultNote = page?.rows.length
          ? ""
          : page
            ? "No completed quantum results for this step."
            : message || "Could not verify quantum results.";
      },
    };
  }
  window.chemrefinePanels ??= [];
  window.chemrefinePanels.push({
    setup,
    review(ui, action, target) {
      if (ui.runStatus?.driver && ui.runStatus.running) return true;
      if (ui.staticMode || !ui.cfg.steps.some(isQuantum) || action.startsWith("rebuild-"))
        return false;
      return ui.qPreview(action, target);
    },
  });
})();
