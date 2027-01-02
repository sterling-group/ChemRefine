/* app.js — the Alpine component behind the builder.
 *
 * State model: `cfg` mirrors the raw YAML mapping (never a parallel representation —
 * what the form edits is what the file says). Every mutation triggers a debounced
 * POST /api/yaml so the right pane always shows the server-emitted YAML; "edit as
 * text" flips the direction (textarea -> /api/parse -> cfg). The launch fragment is cleared on load. Authentication
 * uses a per-tab token, obtained from the bootstrap or a manual connection link.
 */
"use strict";

// The chat settings that persist, as one vocabulary that read, write and reset share: a
// typo in a bare literal is a setting that silently stops persisting.
const CHAT_KEYS = { provider: "cr-provider", model: "cr-model", baseUrl: "cr-baseurl" };
const CHAT_DEFAULTS = { provider: "ollama", model: "", baseUrl: "" };

// How many result rows a page holds. One constant: the fetch limit and the two paging
// buttons read it, so the buttons always page by the limit fetched.
const RESULTS_PAGE = 20;

const SPHERE_SCALE = 0.25;
// The one style the model is drawn with. Beside SPHERE_SCALE rather than written out at each
// draw path, because the label push is computed from that same radius: with the literal
// copied into the draw calls, changing it would move every sphere and leave every label
// pushed by the old radius.
const MODEL_STYLE = { stick: { radius: 0.12 }, sphere: { scale: SPHERE_SCALE } };

// Three facts about the vendored bundle set the shape of everything below. All three were
// read out of the build, not out of 3Dmol's docs.
//
// 1. A label is a Sprite, and the sprite vertex shader adds the quad's corner offset AFTER
//    its own perspective divide:
//        finalPosition = projectionMatrix * modelViewMatrix * vec4(0,0,0,1);
//        finalPosition /= finalPosition.w;
//        finalPosition.xy += rotatedPosition;
//    Only the anchor is projected, so a label is a fixed size in SCREEN pixels at every
//    zoom, and no stylespec key changes that — the molecule shrinks around a number that
//    does not. `sizeAttenuation` looks like the knob and is not: SpriteMaterial writes
//    `scaleByViewPort` and SpritePlugin reads `scaleByViewport`, so that branch is dead
//    code. The one live multiplier is `sprite.scale`, re-read every frame — see
//    `_syncLabels()`, which is why the labels track the zoom at all.
//
// 2. `inFront: false` is what lets a label hide behind the atoms in front of it: the key
//    becomes the material's `depthTest`, and the depth-tested sprite pass runs immediately
//    after the opaque geometry, so the spheres are already in the depth buffer. But the
//    same shader gives all four corners ONE depth — the anchor's — while the sphere writes
//    its front SURFACE depth. A label left on the nucleus therefore loses LEQUAL to its own
//    sphere, which is nearer by a full radius (0.425 A for carbon at scale 0.25), and gets
//    a circular bite punched through it by the very atom it names. So each anchor is pushed
//    toward the camera by that atom's own radius. That direction is a function of the view,
//    which is why the sync below runs on rotation and not only on zoom.
//
//    The push must follow each atom's own ray to the eye, not one shared view axis. The
//    same perspective divide quoted above is why: shortening an off-axis atom's depth
//    without touching its eye-space x and y makes it project FURTHER from the centre of the
//    pane, so an axis push slides every label outward — nothing on the view axis, most at
//    the edge, and swinging around as the structure turns. Moving along the ray instead
//    moves the anchor along the line the eye collapses to a single pixel, so the projected
//    position does not change at all. See _syncLabels().
//
// 3. Dropping the background box costs the halo outright: the bundle never calls
//    strokeText, shadowBlur or shadowColor, and `borderThickness` strokes the background
//    box rather than the glyphs. Legibility rests on the glyphs being bold and roughly
//    atom-sized. The tightest case is nitrogen, #3050F8 against black at 3.6:1 — the
//    large-text floor, which these meet.
const LABEL_STYLE = {
  // The texture's resolution, not its size on screen — LABEL_INK_HEIGHT sets that. 32 is
  // not inherited taste, it is where the resampling is least bad. The renderer draws into a
  // backing store of `devicePixelRatio` device pixels per CSS pixel and forces that ratio to
  // at least 2 (`_upscale` — see mountViewer), so a texel covers `2 * sprite.scale` device
  // pixels. With the sizing below that works out to `perAngstrom / fontSize`, and the pane
  // runs 260–620 CSS px against structures 10–30 A across, i.e. perAngstrom ≈ 9–62. A
  // fontSize of 32 keeps the ratio inside 0.7–1.4 over almost all of that; raising it drives
  // the whole range into minification, which this bundle cannot defend against — it builds
  // no mipmaps (`generateMipmap` appears nowhere in the build) and `filterFallback` returns
  // LINEAR whatever the texture asks for.
  fontSize: 32,
  // With no background this is bare transparent margin; 2 keeps the antialiased edges off
  // the texture border without inflating the quad. Not 0: `o = e.padding ? e.padding : 4`
  // reads 0 as absent and gives you 4.
  padding: 2,
  fontColor: "black",
  bold: true,
  alignment: "center",
  showBackground: false,
  inFront: false,
};

// A bold digit's cap height as a fraction of fontSize. The bundle sizes the label canvas
// `1.25 * fontSize + 2 * padding` tall and puts the baseline at `fontSize + padding`, so
// roughly half of that texture is leading and descender air no glyph ever touches — which
// is why sizing a label by its canvas height describes something the eye cannot see.
// Measured from the three faces `sans-serif:bold` resolves to on Linux: Noto Sans Bold
// 0.725, DejaVu Sans Bold 0.742, Liberation Sans Bold 0.698. The ±3% spread moves a label
// by well under a pixel.
const LABEL_CAP_EM = 0.72;

// Angstroms of scene a digit's cap spans — the ink, not the texture. The yardstick is the
// hydrogen blob, the smallest sphere the viewer draws: 2 * vdwRadii.H * SPHERE_SCALE =
// 2 * 1.2 * 0.25 = 0.600 A. At 0.30 a digit's cap is exactly half of that, so the number
// reads as smaller than the smallest atom it can name instead of sitting on it like a lid.
const LABEL_INK_HEIGHT = 0.3;

// Angstroms of scene the ink may span horizontally before the label is scaled down to fit.
// Height alone cannot bound a label: the quad's width is the text's, so at a fixed height
// "H10" drew 1.85 hydrogen blobs across while "1" drew half of one.
//
// The pair is really one number — the text aspect ratio past which width takes over, here
// 0.71 / 0.3 = 2.36 — so this moves with the height rather than staying put. Held at 0.85
// while the height fell, the budget would go inert on every label short enough to matter and
// only the long ones would keep their size.
const LABEL_INK_WIDTH = 0.71;

// Angstroms the anchor sits in front of its own sphere's surface, along the ray to the
// camera. This is also the depth by which a neighbour must beat this atom to occlude the
// label, so: as small as will do.
const LABEL_CLEARANCE = 0.15;

// Legibility bounds on the drawn ink, in CSS pixels — a bound on what is seen, not on the
// scale factor. A bound in multiples of the texture's height would mean a different
// on-screen size the moment fontSize moves; at this texture the two limits are
// 0.35 * 0.72 * 32 = 8.1 px and 4 * 0.72 * 32 = 92 px.
// Six, not eight, and it falls with the ink for the same reason the width budget does: it
// is a fixed pixel size, so it is what a label stops shrinking at — and left at 8 while the
// ink dropped, every structure past about 10 A on a small pane would have been pinned there
// and seen no change at all. It also re-opens the front-to-back size difference that sizing
// on each atom's own depth closed, since a near label clears the floor while its twin at the
// back does not.
const LABEL_INK_MIN_PX = 6;
const LABEL_INK_MAX_PX = 96;

// A label is the one thing in this scene that has a resolution of its own. A sphere is
// solved per pixel by its fragment shader — `lensqr = dot(mapping,mapping); if (lensqr >
// rsqr) discard; z = sqrt(rsqr - lensqr)` — so it is exactly as sharp as the framebuffer at
// any zoom, forever. A label is a <canvas> rasterised once into a Texture and then sampled
// with a filter this build forces to LINEAR, with no mipmaps anywhere in it. Draw it larger
// than the texels it was drawn with and you are interpolating: that is the blur, and it is
// the whole of the difference between crisp atoms and soft numbers.
//
// So the texture is re-rasterised whenever it drifts out of this band of device pixels per
// texel. Not a fixed fontSize: the size that would be right spans about 16x across the
// pane sizes, display densities and structure sizes this has to serve, so no constant can
// be right for more than one of them. The band is wide enough that an ordinary zoom crosses
// it once or twice rather than continuously, and biased high because magnification is what
// is actually visible — below 1 a label is mildly soft, above it the glyphs go blocky.
const LABEL_TEXELS_LO = 0.55;
const LABEL_TEXELS_HI = 1.3;
// Rasterisation bounds. The floor keeps a legible glyph when a label is tiny on screen; the
// ceiling bounds the texture memory of a large structure zoomed right in.
const LABEL_FONT_MIN = 16;
const LABEL_FONT_MAX = 192;

// Some private WebViews omit Web Storage entirely. Keep the active session
// in the component and skip persistence if access is denied or the store is full.
function storage(area, method, ...args) {
  try {
    return globalThis[area]?.[method](...args);
  } catch {
    return null;
  }
}

// Fragments never reach server logs. Keep legacy token links working, too.
function sessionToken() {
  const params = new URLSearchParams(window.location.search);
  const fragment = new URLSearchParams((window.location.hash || "").slice(1));
  const fromUrl = fragment.get("token") || params.get("token");
  if (!fromUrl) return storage("sessionStorage", "getItem", "cr-token") || "";
  storage("sessionStorage", "setItem", "cr-token", fromUrl);
  params.delete("token");
  const query = params.toString();
  history.replaceState(null, "", window.location.pathname + (query ? `?${query}` : ""));
  return fromUrl;
}

// Presentation only. Available tasks and compatible implementations are always
// read from this installation's engine descriptors, including new plug-ins.
const TASK_DESCRIPTIONS = {
  sp: ["Single-point energy", "Molecular geometry", "Energy at fixed coordinates"],
  opt_sp: ["Geometry optimization", "Starting geometry", "Optimized geometry and energy"],
  freq: [
    "Vibrational frequencies",
    "Reference geometry",
    "Vibrational frequencies and normal modes",
  ],
  goat: ["Conformer search", "Starting geometry", "Candidate conformers and energies"],
  pes: ["Potential energy scan", "Geometry and scan coordinates", "Energy profile along the scan"],
  docker: ["Molecular docking", "Host and guest structures", "Candidate binding poses"],
  solvator: ["Explicit solvation", "Solute and solvent specification", "Solvated structures"],
  train: [
    "Train a potential",
    "Labeled training structures",
    "Model checkpoint and original structures",
  ],
  properties: [
    "Electronic properties",
    "Electronic model or earlier state",
    "Selected observables",
  ],
  dynamics: ["Quantum dynamics", "Initial state and model", "Time-dependent observables"],
  circuit_analysis: [
    "Circuit analysis",
    "Circuit or earlier calculation",
    "Circuit analysis report",
  ],
  resources: [
    "Quantum resource estimate",
    "Problem or circuit specification",
    "Resource estimates",
  ],
  "@template": [
    "Use template or default",
    "Configured inputs",
    "Defined by the template or method",
  ],
};

function operationKey(value) {
  return String(value ?? "")
    .toLowerCase()
    .replaceAll("+", "_");
}

function taskDescription(key) {
  if (!key) return { title: "Choose a task", input: "", result: "" };
  const [title, input, result] = Object.hasOwn(TASK_DESCRIPTIONS, key)
    ? TASK_DESCRIPTIONS[key]
    : [key, "Configured inputs", "See software settings"];
  return { title, input, result };
}

// The role graph records scientific intent. Its step references point into
// the same steps used by the execution forms, the YAML editor and the runner.
// Inference only affects the view until the user explicitly changes a role.
function rolePlanner() {
  return {
    scientific: {
      selected: "",
      inferred: null,
      report: null,
      message: "",
      revision: 0,
      timer: null,
      busy: false,
      picking: false,
      replacing: "",
      query: "",
      kind: "",
      follows: "",
      previous: null,
      reference: "",
      record: "",
    },
    rolesEnabled() {
      return !this.staticMode && !!this.schema.roles?.roles?.length;
    },
    roleInfo(code) {
      return this.schema.roles?.roles?.find((item) => item.id === code);
    },
    recordInfo(code) {
      return this.schema.roles?.records?.find((item) => item.id === code);
    },
    roleName(code) {
      return this.roleInfo(code)?.name || (code ? "Unrecognized task" : "Unassigned role");
    },
    // Resolve task references in human-readable catalog and validation messages only.
    // Keep IDs in saved plans, role lookups, raw records and explicit search queries.
    roleText(text) {
      return (text || "").replace(/\bT\d{2}\b/g, (code) => "“" + this.roleName(code) + "”");
    },
    recordName(code) {
      return this.recordInfo(code)?.name || code;
    },
    roleNames(codes) {
      return (Array.isArray(codes) ? codes : []).map((code) => this.roleName(code)).join(" → ");
    },
    roleMode(code) {
      return (
        {
          calculation: "Calculation",
          input: "Input",
          attached: "Step option",
          report: "Report",
          review: "Local review",
          external: "External work",
        }[this.roleInfo(code)?.mode] || "Review required"
      );
    },
    activeRolePlan() {
      const plan = this.cfg.role_plan ?? this.scientific.inferred;
      if (!Array.isArray(plan?.nodes) || (plan.links !== undefined && !Array.isArray(plan.links)))
        return null;
      const ids = new Set();
      for (const node of plan.nodes) {
        if (!node?.id || typeof node.id !== "string" || ids.has(node.id)) return null;
        ids.add(node.id);
      }
      if (plan.links?.some((link) => !link || typeof link !== "object")) return null;
      return plan.links ? plan : { ...plan, links: [] };
    },
    roleCounts() {
      const count = (n, word) => n + " " + word + (n === 1 ? "" : "s");
      return {
        nodes: count(this.roleNodes().length, "role"),
        steps: count(this.cfg.steps.length, "execution step"),
        links: count(this.activeRolePlan()?.links.length || 0, "connection"),
      };
    },
    roleNodes() {
      return this.activeRolePlan()?.nodes ?? [];
    },
    selectedRole() {
      const nodes = this.roleNodes();
      return nodes.find((node) => node.id === this.scientific.selected) || nodes[0];
    },
    selectedRoleStep() {
      if (this.scientific.picking) return null;
      return this.selectedRole()?.step;
    },
    roleStep(node) {
      return this.cfg.steps.find((step) => step.step === node?.step);
    },
    rolesAtStep(number) {
      return this.roleNodes()
        .filter((node) => node.step === number)
        .map((node) => node.role);
    },
    scientificStepLabel(step) {
      return (
        this.roleNames(this.rolesAtStep(step.step)) ||
        step.name ||
        taskDescription(operationKey(step.operation)).title
      );
    },
    roleNodeTitle(id) {
      const index = this.roleNodes().findIndex((node) => node.id === id);
      return index < 0
        ? "Missing source"
        : index + 1 + " · " + this.roleName(this.roleNodes()[index].role);
    },
    roleStatus(id) {
      return this.scientific.report?.nodes?.find((item) => item.id === id);
    },
    linkStatus(link) {
      return this.scientific.report?.links?.find(
        (row) =>
          row.source === link.source && row.target === link.target && row.record === link.record,
      );
    },
    roleStatusText(status) {
      return { ready: "Ready", review: "Review", blocked: "Blocked" }[status] || "Draft";
    },
    roleActivity(node) {
      const step = this.roleStep(node);
      const where = step
        ? "Step " + step.step + " · " + this.softwareTitle(step.engine)
        : this.roleMode(node.role);
      return node.evidence?.revision ? where + " · Evidence recorded" : where;
    },
    selectRole(id) {
      Object.assign(this.scientific, { selected: id, picking: false, replacing: "", record: "" });
      this.showTab("left", "builder");
      this.$nextTick?.(() => {
        const section = this.$refs?.roleEditor;
        if (
          section &&
          (section.getBoundingClientRect().top < 75 ||
            section.getBoundingClientRect().top > window.innerHeight - 140)
        )
          section.scrollIntoView({ block: "start" });
      });
    },
    async openRolesFromLibrary() {
      await this.showPage("builder");
      if (this.page === "builder") this.browseRoles();
    },
    browseRoles(replace = "", follows = "") {
      Object.assign(this.scientific, {
        picking: true,
        replacing: replace,
        query: "",
        kind: "",
        follows,
      });
      this.showTab("left", "builder");
      this.showTab("right", "plan");
      this.$nextTick?.(() => this.$refs?.roleSearch?.focus());
    },
    matchedRoles() {
      const { kind, query, follows } = this.scientific;
      const words = query.toLowerCase().trim().split(/\s+/);
      const upstream = this.roleNodes().find((node) => node.id === follows);
      const next = new Set(
        (this.schema.roles?.handoffs || [])
          .filter((h) => h.source === upstream?.role)
          .map((h) => h.target),
      );
      return (this.schema.roles?.roles || []).filter((item) => {
        if ((kind && kind !== item.kind) || (upstream && !next.has(item.id))) return false;
        if (!query.trim()) return true;
        const ports = [...item.inputs, ...item.outputs].flatMap((p) => [
          p.record,
          this.recordName(p.record),
        ]);
        const text = [item.id, item.name, item.kind, item.unit, item.inventory, ...ports]
          .join(" ")
          .toLowerCase();
        return words.every((word) => text.includes(word));
      });
    },
    libraryRoles() {
      const offered = new Set(this.library.rows.flatMap((row) => row.roles || []));
      return (this.schema.roles?.roles || []).filter((role) => offered.has(role.id));
    },
    roleKinds() {
      return Array.from(new Set((this.schema.roles?.roles || []).map((item) => item.kind)));
    },
    roleHandoffs(source, target) {
      return (this.schema.roles?.handoffs || []).filter(
        (item) => item.source === source && (!target || item.target === target),
      );
    },
    roleCases(code) {
      return (this.schema.roles?.cases || []).filter((item) => item.tasks?.includes(code));
    },
    rolePorts(code, direction) {
      const ports = this.roleInfo(code)?.[direction] || [];
      return Array.from(new Set(ports.map((p) => p.record)));
    },
    roleHighlights(code, direction) {
      const ports = this.roleInfo(code)?.[direction] || [];
      const primary = ports.filter((port) => ["Requires", "Produces"].includes(port.role));
      return (
        (primary.length ? primary : ports)
          .slice(0, 3)
          .map((port) => this.recordName(port.record))
          .join(" · ") || "See contract"
      );
    },
    inspectRole(code) {
      this.scientific.record = "";
      this.scientific.reference = code;
      this.$nextTick?.(() => {
        const panel = this.$refs?.roleReference;
        if (panel) {
          panel.scrollTop = 0;
          if (!panel.open) panel.showModal();
        }
      });
    },
    roleLinks(id) {
      return (this.activeRolePlan()?.links || []).filter((edge) => edge.target === id);
    },
    roleSourceOptions(node, record) {
      const nodes = this.roleNodes();
      return nodes
        .slice(
          0,
          nodes.findIndex((item) => item.id === node.id),
        )
        .filter((item) => this.rolePorts(item.role, "outputs").includes(record));
    },
    roleLinkInputs(node) {
      return this.rolePorts(node.role, "inputs").filter(
        (code) => this.roleSourceOptions(node, code).length,
      );
    },
    roleConnected(node, record) {
      return this.roleLinks(node.id).find((edge) => edge.record === record)?.source || "";
    },
    linkConditions(edge) {
      const source = this.roleNodes().find((node) => node.id === edge.source);
      const target = this.roleNodes().find((node) => node.id === edge.target);
      if (!source?.role || !target?.role) return "";
      return this.roleHandoffs(source.role, target.role)
        .map((rule) => rule.requirement)
        .join(" ");
    },
    roleChoices(node) {
      return this.roleInfo(node?.role)?.bindings || [];
    },
    roleBindingTitle(option) {
      return [this.softwareTitle(option.engine), option.operation, option.algorithm]
        .filter(Boolean)
        .join(" · ");
    },
    roleBindingIndex(node) {
      const step = this.roleStep(node);
      if (!step?.engine) return -1;
      return this.roleChoices(node).findIndex(
        (item) =>
          foldEngineName(item.engine) === foldEngineName(step.engine)?.replaceAll?.("_", "-") &&
          (!item.operation ||
            !step.operation ||
            operationKey(item.operation) === operationKey(step.operation)) &&
          (!item.algorithm || item.algorithm === this.methodName(step)),
      );
    },
    // Imported roles inherit the actual settings from their bound execution
    // step. For instance a selection of five structures must never display one.
    settingSource(code, step) {
      if (code === "T06") return step;
      if (["T28", "T29", "T30"].includes(code)) return step?.sample;
      if (code === "T37") return step?.options?.circuit_export;
      return step?.options;
    },
    roleSettings(node) {
      const source = this.settingSource(node.role, this.roleStep(node));
      const fallbackFromStep = node.role === "T06" ? this.cfg : {};
      return Object.entries(this.roleInfo(node.role)?.defaults || {}).map(([key, fallback]) => ({
        key,
        fallback,
        value: node.settings?.[key] ?? source?.[key] ?? fallbackFromStep[key] ?? fallback,
        title: key.replaceAll("_", " "),
      }));
    },
    // Lock out execution while editing a role plan, even if the last check
    // returned ready. A manually loaded step-only document retains its old run path.
    roleRunBlocked() {
      return (
        !!this.cfg.role_plan &&
        (this.dirty() ||
          this.rawEdit ||
          this._timer !== null ||
          !this.scientific.report?.ready ||
          this.scientific.busy)
      );
    },
    queueRoleReview() {
      if (!this.rolesEnabled()) return;
      const ui = this.scientific;
      clearTimeout(ui.timer);
      ui.revision++;
      ui.report = null;
      ui.message = "";
      ui.busy = false;
      if (!this.cfg.role_plan && !this.cfg.steps.length) {
        ui.inferred = null;
        return;
      }
      ui.busy = true;
      ui.timer = setTimeout(() => this.reviewRoles(), 180);
    },
    async reviewRoles(compile = false) {
      if (!this.rolesEnabled()) return;
      const ui = this.scientific;
      clearTimeout(ui.timer);
      ui.timer = null;
      if (this.rawEdit || !this.methodOptionsReady()) {
        ui.busy = false;
        return;
      }
      ui.busy = true;
      ui.message = "";
      const revision = ++ui.revision;
      const sent = JSON.stringify(this.cfg);
      let message = "Could not check the role plan. Reconnect and try again.";
      try {
        const report = await this.api(
          "POST",
          compile ? "/api/roles/compile" : "/api/roles/preview",
          { config: JSON.parse(sent) },
          {
            quiet: true,
            onFailure: (reply) => {
              message = reply.error || message;
            },
          },
        );
        if (revision !== ui.revision || this.rawEdit || sent !== JSON.stringify(this.cfg)) return;
        if (!report) {
          ui.message = message;
          return;
        }
        ui.report = report;
        ui.inferred = report.plan;
        if (compile && report.ready && report.config) {
          const config = this.withSteps(report.config);
          if (this.cfg.role_plan && !config.role_plan) config.role_plan = this.cfg.role_plan;
          this.commitPlan(
            config,
            this.selectedRole()?.id,
            "Applied the plan to execution settings. Review and save before running.",
          );
        }
      } finally {
        if (revision === ui.revision) ui.busy = false;
      }
    },
    resetRoleView() {
      const ui = this.scientific;
      clearTimeout(ui.timer);
      Object.assign(ui, {
        selected: "",
        inferred: null,
        report: null,
        picking: false,
        replacing: "",
        follows: "",
        kind: "",
        query: "",
        message: "",
        busy: false,
        previous: null,
        record: "",
        revision: ui.revision + 1,
      });
    },
    planCopy() {
      if (this.rawEdit || !this.methodOptionsReady()) return null;
      const plan = this.activeRolePlan();
      if (
        (!plan && (this.cfg.steps.length || this.cfg.role_plan)) ||
        (!this.cfg.role_plan && this.scientific.busy)
      ) {
        this.flash = "Check the existing plan before editing its roles.";
        return null;
      }
      return JSON.parse(
        JSON.stringify({ ...this.cfg, role_plan: plan || { version: 1, nodes: [], links: [] } }),
      );
    },
    commitPlan(config, selected, notice = "") {
      const previous = {
        before: JSON.stringify(this.cfg),
        after: JSON.stringify(config),
        selected: this.selectedRole()?.id,
      };
      this.cfg = config;
      this.rekeySteps();
      Object.assign(this.scientific, {
        previous,
        picking: false,
        replacing: "",
        selected,
        record: "",
      });
      this.flash = notice;
      this.syncYaml();
    },
    canUndoPlan() {
      const prior = this.scientific.previous;
      return (
        !!prior &&
        !this.rawEdit &&
        !Object.keys(this.methodDrafts).length &&
        prior.after === JSON.stringify(this.cfg)
      );
    },
    undoPlan() {
      if (!this.canUndoPlan()) return;
      const prior = this.scientific.previous;
      this.cfg = JSON.parse(prior.before);
      this.rekeySteps();
      this.resetRoleView();
      this.scientific.selected = prior.selected;
      this.syncYaml();
    },
    invalidateEvidence(plan, id) {
      const changed = new Set([id]);
      const queue = [id];
      while (queue.length) {
        const source = queue.pop();
        for (const link of plan.links) {
          if (link.source === source && !changed.has(link.target)) {
            changed.add(link.target);
            queue.push(link.target);
          }
        }
      }
      for (const node of plan.nodes) {
        if (changed.has(node.id)) delete node.evidence;
      }
    },
    roleInputs(node) {
      const merged = { ...node.inputs };
      for (const edge of this.roleLinks(node.id)) {
        const producer = this.roleNodes().find((item) => item.id === edge.source);
        const outputs = producer?.evidence?.outputs;
        if (outputs && Object.hasOwn(outputs, edge.record))
          merged[edge.record] = outputs[edge.record];
      }
      return JSON.parse(JSON.stringify(merged));
    },
    writeRoleEvidence(id, evidence, inputs) {
      const config = this.planCopy();
      const node = config?.role_plan.nodes.find((item) => item.id === id);
      if (!node || evidence?.role !== node.role) return false;
      if (this.roleInfo(node.role)?.mode === "report") delete node.step;
      this.invalidateEvidence(config.role_plan, id);
      Object.assign(node, { evidence, inputs, settings: evidence.settings || {} });
      this.commitPlan(config, id, "Evidence added to this role. Save to retain it.");
      return true;
    },
    chooseRole(code) {
      const role = this.roleInfo(code);
      if (!role) return;
      const config = this.planCopy();
      if (!config) return;
      const plan = config.role_plan;
      const target = plan.nodes.find((node) => node.id === this.scientific.replacing);
      if (target) {
        if (target.role !== code) {
          if (target.step && !this.soleCalculation(target) && role.mode === "calculation") {
            delete target.step;
          } else if (target.step && this.soleCalculation(target) && role.mode !== "calculation") {
            this.flash =
              "This role owns a calculation. Replace it with another calculation or remove it first.";
            return;
          } else if (!["attached", "report", "calculation"].includes(role.mode)) delete target.step;
          if (
            !window.confirm(
              "Replace this role and remove its connections and review evidence? Existing step options are kept for review.",
            )
          )
            return;
          this.invalidateEvidence(plan, target.id);
          plan.links = plan.links.filter(
            (link) => link.source !== target.id && link.target !== target.id,
          );
          delete target.settings;
          delete target.inputs;
          target.role = code;
        }
        this.commitPlan(config, target.id);
        return;
      }
      let id;
      do {
        id = "r" + ++this._uid;
      } while (plan.nodes.some((node) => node.id === id));
      const node = { id, role: code };
      plan.nodes.push(node);
      this.commitPlan(config, id);
    },
    soleCalculation(node) {
      return !!node.step && !["attached", "report"].includes(this.roleInfo(node.role)?.mode);
    },
    orderRoleSteps(config, removed = null) {
      const plan = config.role_plan;
      const order = plan.nodes
        .filter((node) => this.soleCalculation(node))
        .map((node) => node.step);
      const steps = config.steps.filter((step) => step.step !== removed);
      const numbers = new Set(steps.map((step) => step.step));
      if (numbers.size !== steps.length || !steps.every((step) => Number.isInteger(step.step))) {
        this.flash = "Repair duplicate or invalid step numbers in the YAML first.";
        return false;
      }
      const inOrder = Array.from(new Set([...order.filter((n) => numbers.has(n)), ...numbers]));
      const number = new Map(inOrder.map((old, i) => [old, i + 1]));
      for (const node of plan.nodes) {
        if (node.step === removed) delete node.step;
        else if (number.has(node.step)) node.step = number.get(node.step);
      }
      config.steps = inOrder.map((old, i) => {
        const step = steps.find((item) => item.step === old);
        step.step = i + 1;
        const source = step.options?.source;
        if (source && typeof source === "object" && number.has(source.step))
          source.step = number.get(source.step);
        return step;
      });
      return true;
    },
    bindRole(id, value) {
      const config = this.planCopy();
      const node = config?.role_plan.nodes.find((item) => item.id === id);
      const binding = this.roleChoices(node)[Number(value)];
      if (!node || !binding || value === "") return;
      let step = config.steps.find((item) => item.step === node.step);
      if (!step) {
        step = { step: Math.max(0, ...config.steps.map((item) => item.step)) + 1 };
        config.steps.push(step);
        node.step = step.step;
      } else if (
        step.engine &&
        (step.template || step.options || this.savedPath) &&
        !window.confirm(
          "Update the implementation? Review all retained settings and template files before running.",
        )
      )
        return;
      this.invalidateEvidence(config.role_plan, id);
      step.engine = binding.engine;
      if (binding.operation) step.operation = binding.operation;
      if (binding.algorithm && binding.algorithm !== this.methodName(step))
        step.options = { ...step.options, algorithm: binding.algorithm };
      if (!this.orderRoleSteps(config)) return;
      this.commitPlan(
        config,
        id,
        binding.template ? "Check the requested calculation in the method template." : "",
      );
    },
    attachRole(id, value) {
      const config = this.planCopy();
      const node = config?.role_plan.nodes.find((item) => item.id === id);
      if (!node) return;
      this.invalidateEvidence(config.role_plan, id);
      if (value === "") delete node.step;
      else {
        node.step = Number(value);
        delete node.inputs;
        for (const field of this.roleSettings(node)) {
          const source = this.settingSource(node.role, this.roleStep(node));
          if (
            source?.[field.key] !== undefined ||
            (field.key === "count" && source?.window_kcalmol != null)
          )
            continue;
          node.settings ||= {};
          node.settings[field.key] = field.value;
        }
      }
      this.commitPlan(config, id);
    },
    editRoleSetting(id, field, raw) {
      const config = this.planCopy();
      const node = config?.role_plan.nodes.find((item) => item.id === id);
      if (!node) return;
      this.invalidateEvidence(config.role_plan, id);
      node.settings ||= {};
      const bound = config.steps.find((step) => step.step === node.step);
      const source = this.settingSource(node.role, bound);
      if (raw === "") {
        delete node.settings[field.key];
      } else {
        const value = typeof field.fallback === "number" ? Number(raw) : raw;
        node.settings[field.key] = value;
        // If compilation or a previous workflow already materialized this value,
        // track the user's edit there as well so the two views remain consistent.
        if (source && typeof source === "object" && Object.hasOwn(source, field.key))
          source[field.key] = value;
      }
      this.commitPlan(config, id);
    },
    wireRole(id, record, source) {
      const config = this.planCopy();
      if (!config) return;
      const plan = config.role_plan;
      const node = plan.nodes.find((item) => item.id === id);
      if (!node) return;
      if (source && !this.roleSourceOptions(node, record).some((from) => from.id === source))
        return;
      if (source === this.roleConnected(node, record)) return;
      this.invalidateEvidence(plan, id);
      plan.links = plan.links.filter((link) => link.target !== id || link.record !== record);
      if (source) plan.links.push({ source, target: id, record });
      this.commitPlan(config, id);
    },
    moveRole(id, delta) {
      const config = this.planCopy();
      if (!config) return;
      const plan = config.role_plan;
      const i = plan.nodes.findIndex((item) => item.id === id);
      if (i < 0 || i + delta < 0 || i + delta >= plan.nodes.length) return;
      const [node] = plan.nodes.splice(i, 1);
      plan.nodes.splice(i + delta, 0, node);
      const position = new Map(plan.nodes.map((item, index) => [item.id, index]));
      if (plan.links.some((edge) => position.get(edge.source) >= position.get(edge.target))) {
        this.flash =
          "A source must come before its consumers. Disconnect the input before moving it.";
        return;
      }
      if (!this.orderRoleSteps(config)) return;
      this.commitPlan(
        config,
        id,
        "Check template paths and previous-step references after reordering.",
      );
    },
    removeRole(id) {
      const config = this.planCopy();
      if (!config) return;
      const plan = config.role_plan;
      const i = plan.nodes.findIndex((item) => item.id === id);
      const node = plan.nodes[i];
      if (!node) return;
      const drop =
        this.soleCalculation(node) &&
        !plan.nodes.some(
          (item) => item.id !== id && this.soleCalculation(item) && item.step === node.step,
        )
          ? node.step
          : null;
      if (
        drop &&
        config.steps.some(
          (item) =>
            item.step !== drop &&
            (item.options?.source?.step === drop ||
              (this.roleStep(node)?.name &&
                item.options?.source?.step === this.roleStep(node).name)),
        )
      ) {
        this.flash =
          "Another step uses this result. Change its source before removing the calculation.";
        return;
      }
      if (
        !window.confirm(
          "Remove this role and its connections? " +
            (drop
              ? "Its execution step is removed and any attached roles will need reassignment."
              : "Other execution settings are kept."),
        )
      )
        return;
      this.invalidateEvidence(plan, id);
      plan.nodes.splice(i, 1);
      plan.links = plan.links.filter((edge) => edge.source !== id && edge.target !== id);
      if (drop && !this.orderRoleSteps(config, drop)) return;
      this.commitPlan(config, plan.nodes[Math.min(i, plan.nodes.length - 1)]?.id || "");
    },
  };
}

function desktopLink(event) {
  const link = event.target.closest?.("a[href]");
  if (!link || (link.protocol === "https:" && link.target === "_blank")) return;
  if (link.download && link.protocol === "blob:") return;
  event.preventDefault();
}

// index.html calls this from x-data. Biome reads one file at a time and cannot see
// the page; tests/test_gui_assets.py checks that wiring, in both directions.
// biome-ignore lint/correctness/noUnusedVariables: the page is the caller
function jobCenter() {
  return {
    jobs: {
      rows: [],
      warnings: [],
      sources: [],
      search: "",
      kind: "",
      filter: "all",
      key: "",
      busy: false,
      message: "",
      timer: null,
      readAt: "",
      generation: 0,
    },
    jobLabels: {
      local: "Workflow",
      ssh: "SSH",
      slurm: "Remote Slurm",
      cloud: "Cloud",
      pool: "Pool",
      quantum: "IBM Quantum",
    },
    stopJobView() {
      this.jobs.generation++;
      clearTimeout(this.jobs.timer);
      this.jobs.timer = null;
      this.jobs.busy = false;
    },
    jobRows(filter = this.jobs.filter) {
      const d = this.jobs,
        q = d.search.toLowerCase().trim();
      return d.rows.filter(
        (row) =>
          (!d.kind || row.kind === d.kind) &&
          (!q ||
            [row.title, row.run_id, row.job_id, row.partition, this.jobLabels[row.kind]]
              .join(" ")
              .toLowerCase()
              .includes(q)) &&
          (filter === "all" ||
            (filter === "attention" && row.attention) ||
            (filter === "active" && row.active) ||
            (filter === "done" && ["complete", "completed"].includes(row.state))),
      );
    },
    jobChoice() {
      const available = this.jobRows();
      return available.find((r) => r.key === this.jobs.key) || available[0];
    },
    jobTone(row) {
      if (row.attention) return "problem";
      if (["complete", "completed"].includes(row.state)) return "ok";
      return row.active ? "active" : "quiet";
    },
    jobDate(row) {
      return row.created ? new Date(row.created * 1000).toLocaleString() : "Date unavailable";
    },
    async readJobs(body = { action: "list" }, note = "") {
      const d = this.jobs;
      if (!this.desktopMode || this.staticMode || this.page !== "jobs" || d.busy) return;
      clearTimeout(d.timer);
      const generation = ++d.generation;
      d.busy = true;
      try {
        const view = await this.privateRequest("jobs", body);
        if (generation !== d.generation) return;
        if (!view) {
          d.message = this.flash || "Cannot read the saved job list. No job has been launched.";
          return;
        }
        d.rows = view.rows;
        d.sources = view.sources;
        d.warnings = view.warnings;
        d.readAt = new Date().toLocaleTimeString();
        d.message = note;
        if (body.action !== "list") {
          d.filter = "all";
          d.kind = "";
          d.search = "";
          d.key = "";
        }
        if (d.rows.some((r) => r.active) && this.page === "jobs")
          d.timer = setTimeout(() => this.readJobs(), 15000);
      } finally {
        if (generation === d.generation) d.busy = false;
      }
    },
    async linkJournal(kind) {
      const pick = (path) =>
        this.readJobs({ action: kind, path }, "Journal linked. No job was started.");
      if (kind === "workflow") return this.openBrowseWith("Select an existing workflow YAML", pick);
      if (kind === "provider")
        return this.openBrowse({
          mode: "folder",
          title: "Choose a provider_jobs folder",
          onPick: pick,
        });
    },
    forgetJournal(source) {
      if (
        window.confirm(
          "Remove this source from Jobs? The original journal and all files will be kept.",
        )
      )
        return this.readJobs({ action: "forget", id: source.source, confirm: true });
    },
    async viewSlurmReceipt(row, collect = false) {
      if (this.page !== "jobs" || row.kind !== "slurm" || this.slurm.busy || this.batch.busy)
        return;
      const reply = await this.privateRequest("jobs", { action: "slurm", id: row.run_id });
      if (!reply || this.page !== "jobs") {
        this.jobs.message = this.flash;
        return;
      }
      await this.showPage("compute");
      if (this.page === "compute") {
        this.slurmPause();
        this.batch.runs = [reply.job, ...this.batch.runs.filter((r) => r.run_id !== row.run_id)];
        if (collect) await this.slurmShow(reply.job, true);
        else
          Object.assign(this.slurm, {
            page: "jobs",
            job: reply.job,
            report: null,
            review: null,
            index: 0,
            saved: "",
            destination: "",
          });
      }
    },
    async jobAction(row, stop = false) {
      const d = this.jobs;
      if (
        !this.desktopMode ||
        this.staticMode ||
        this.page !== "jobs" ||
        d.busy ||
        !row.active ||
        row.key !== this.jobChoice()?.key
      )
        return;
      const routes = stop
        ? { pool: "pools/stop", cloud: "compute/down" }
        : { pool: "pools/recover", ssh: "remote/recover", cloud: "compute/recover" };
      const route = routes[row.kind];
      if (!route) return;
      const detail = stop
        ? row.kind === "cloud"
          ? "Delete the cloud workers? Uncollected results may be lost."
          : "Stop pending pool work? Existing jobs can continue to incur charges."
        : "Reconnect to the existing run and collect available results? No new job will be launched.";
      if (!window.confirm(detail + "\n" + row.title + " · " + row.run_id)) return;
      const generation = d.generation;
      clearTimeout(d.timer);
      d.busy = true;
      d.message = "Checking the original run…";
      try {
        const reply = await this.api("POST", "/api/" + route, {
          run_id: row.run_id,
          ...(stop && row.kind === "cloud" ? { confirm: true } : {}),
        });
        if (d.generation === generation)
          d.message = reply
            ? "Request recorded. Review the saved state before taking another action."
            : this.flash || "Response unavailable. Check the original run before retrying.";
      } finally {
        if (d.generation === generation) {
          d.busy = false;
          await this.readJobs({ action: "list" }, d.message);
        }
      }
    },
  };
}

function desktopTools() {
  let updateCheckTimer;
  return {
    tools: {
      tab: "engines",
      busy: false,
      error: "",
      message: "",
      report: null,
      reports: [],
      inventory: null,
      engine_review: "",
      engine_batch: null,
      program_fields: [],
      program_guides: [],
      program_report: null,
      suites: [],
      releases: [],
      identity: null,
      native_window: false,
      publisher_key: false,
      queued_update: "",
      update_failure: "",
      dismissed: "",
      preferences: null,
      channel: "preview",
      mode: "manual",
      search: "",
    },
    support: { busy: false, notice: "", error: "", report: null, destination: "" },
    supportFolder() {
      return this.openBrowse({
        title: "Choose a folder for your support report",
        mode: "folder",
        onPick: (path) => {
          this.support.destination = path;
        },
      });
    },
    async supportReport(save = false) {
      const d = this.support;
      if (d.busy || !this.desktopMode || this.staticMode) return;
      let body = { action: "preview" };
      if (save) {
        if (
          !d.report ||
          !d.destination.trim() ||
          !window.confirm(
            "Write this preview to a new private JSON file? Nothing will be uploaded.",
          )
        )
          return;
        body = {
          action: "save",
          confirm: true,
          ticket: d.report.ticket,
          folder: d.destination.trim(),
        };
      } else d.report = null;
      d.busy = true;
      d.error = "";
      d.notice = "";
      try {
        const value = await this.privateRequest("diagnostics", body);
        if (!value) {
          d.error = this.flash || "Preview the report again and choose an existing folder.";
          return;
        }
        if (value.saved) {
          d.notice = "Saved on this device · " + value.saved;
          d.report = null;
        } else d.report = value;
      } finally {
        d.busy = false;
      }
    },
    engineSetup: {
      extras: [],
      targets: ["here"],
      sources: {},
      layout: "separate",
      minutes: 60,
      programTarget: "here",
      paths: {},
    },
    setupTargets() {
      const saved = this.compute.targets.filter(
        (t) => t.host && (t.kind === "cluster" || !this.schedulerHost(t.host)),
      );
      return [{ name: "here", kind: "local", host: "" }, ...saved];
    },
    setupLocked() {
      return (
        this.vendorFlow.pending ||
        this.vendorActive() ||
        this.programSetup.pending ||
        this.tools.busy ||
        this.setupWorker.busy ||
        this.compute.busy ||
        this.batch.busy ||
        this.slurm.busy ||
        !this.desktopMode ||
        this.staticMode
      );
    },
    setupTargetLabel(target) {
      if (!target || target.name === "here") return "This computer";
      return this.targetName(target);
    },
    setupSource(target) {
      return this.engineSetup.sources["host-" + target.name] || "auto";
    },
    setupSourceLabel(target) {
      const extras = this.engineSetup.extras;
      if (!target.host) {
        const pinned =
          this.tools.inventory?.packages?.filter((p) => p.pinned && extras.includes(p.extra)) || [];
        return pinned.length && (extras.length === 1 || this.engineSetup.layout === "separate")
          ? pinned.length === extras.length
            ? "Verified CPU wheels"
            : "Verified CPU wheels and PyPI"
          : "Private environments · PyPI";
      }
      const source = this.setupSource(target);
      const offline = extras.filter((e) => Object.hasOwn(this.workerCatalog, e));
      const combined = this.engineSetup.layout === "combined" && extras.length > 1;
      if (source === "offline")
        return combined || offline.length !== extras.length
          ? "No offline catalog for this selection"
          : "Download here, install offline";
      if (source === "online" || !this.schedulerHost(target.host)) return "Download on host";
      if (!extras.length) return "Automatic · offline when supported";
      if (combined || !offline.length) return "Download on host";
      return offline.length === extras.length
        ? "Download here, install offline"
        : "Offline for " + offline.join(", ") + " · other downloads on host";
    },
    setupSelection() {
      const d = this.engineSetup;
      const targets = this.setupTargets().filter(
        (t) =>
          d.targets.includes(t.name) &&
          (t.host ? this.supports("remote") : this.tools.inventory?.local),
      );
      return {
        targets: targets.map(({ name, host, kind }) => ({
          name,
          host,
          kind,
          source: this.setupSource({ name }),
        })),
        extras: [...d.extras],
        layout: d.layout,
        timeout_minutes: targets.some((t) => t.host) ? d.minutes : 60,
      };
    },
    setupReady() {
      const s = this.setupSelection();
      return (
        !this.setupLocked() &&
        s.extras.length > 0 &&
        s.targets.length > 0 &&
        s.targets.length === this.engineSetup.targets.length &&
        Number.isInteger(s.timeout_minutes) &&
        s.timeout_minutes >= 1 &&
        s.timeout_minutes <= 180
      );
    },
    setupMatches() {
      const last = this.tools.engine_batch?.selection;
      const s = this.setupSelection();
      return (
        !!last &&
        last.layout === s.layout &&
        last.timeout_minutes === s.timeout_minutes &&
        last.extras.join(",") === s.extras.join(",") &&
        last.targets.length === s.targets.length &&
        last.targets.every((t, i) =>
          ["name", "kind", "host", "source"].every((k) => t[k] === s.targets[i][k]),
        )
      );
    },
    setupChecked() {
      return !!this.tools.engine_review && this.setupMatches() && this.setupReady();
    },
    setupCount() {
      const s = this.setupSelection();
      const n =
        s.targets.length *
        (s.layout === "combined" ? Math.min(s.extras.length, 1) : s.extras.length);
      return n + (n === 1 ? " environment" : " environments");
    },
    setupPickVisible() {
      this.engineSetup.extras = [
        ...new Set([...this.engineSetup.extras, ...this.engineChoices().map((p) => p.extra)]),
      ];
    },
    async setupFromCompute(machine) {
      if (this.setupLocked() || !machine.host) return;
      this.engineSetup.targets = [machine.name];
      this.engineSetup.programTarget = machine.name;
      this.resetProgramSetup();
      this.tools.tab = "engines";
      await this.showPage("tools");
    },
    async runEngineBatch(install) {
      if (!this.setupReady() || this.page !== "tools" || (install && !this.setupChecked())) return;
      const selection = this.setupSelection();
      const sources = selection.targets.map(
        (t) =>
          this.setupTargetLabel(t) +
          (t.host ? " (" + t.host + ")" : "") +
          " · " +
          this.setupSourceLabel(t),
      );
      const message = [
        install ? "Install and verify the selected packages?" : "Check dependency compatibility?",
        selection.extras.join(", "),
        this.setupCount() + " · " + (selection.layout === "combined" ? "Combined" : "Separate"),
        ...sources,
        install
          ? "New or matching verified environments will be selected for future work. Earlier copies stay available."
          : "Checks may download packages and use temporary space on each selected computer. They do not install engines or submit calculations.",
      ];
      if (selection.targets.some((t) => t.host)) {
        message.push(
          "Remote setup limit per environment · " +
            selection.timeout_minutes +
            " minutes after upload.",
        );
        if (install && selection.layout === "separate" && selection.extras.length > 1)
          message.push(
            "The last verified environment on each remote profile becomes its default. You can switch it in Compute.",
          );
      }
      if (!window.confirm(message.join("\n\n"))) return;
      const body = {
        action: install ? "install-engines" : "check-engines",
        confirm: true,
        selection,
      };
      if (install) body.review = this.tools.engine_review;
      this.tools.engine_review = "";
      this.tools.engine_batch = null;
      await this.toolTask(body);
    },
    programSetup: {
      saved: {},
      scope: "",
      active: "",
      pending: false,
      revision: 0,
      error: "",
    },
    programDestination() {
      const t = this.programChoice();
      return t ? { name: t.name, kind: t.kind, host: t.host } : null;
    },
    programScope() {
      return JSON.stringify(this.programDestination());
    },
    programSaved(name) {
      const panel = this.programSetup;
      return panel.scope === this.programScope() ? panel.saved[name] : undefined;
    },
    programName(name) {
      return this.tools.program_guides?.find((item) => item.name === name)?.title || name;
    },
    programState(name) {
      if (this.vendorActive() && this.vendorHere(name))
        return this.vendorFlow.state.phase === "review" ? "Ready for review" : "Setting up";
      const row = this.programResult(name);
      if (this.programSaved(name)) {
        return row && !row.available && this.programSetup.active === name
          ? "Check setup"
          : "Linked";
      }
      if (row && !row.available) return "Not found";
      return row ? "Found" : "Not linked";
    },
    resetProgramSetup() {
      const panel = this.programSetup;
      panel.revision++;
      Object.assign(panel, {
        saved: {},
        scope: "",
        active: "",
        pending: false,
        error: "",
      });
      this.engineSetup.paths = {};
      this.tools.program_report = null;
    },
    async changeProgramTarget(name) {
      if (this.setupLocked()) return;
      this.engineSetup.programTarget = name;
      this.tools.message = "";
      this.tools.error = "";
      this.resetProgramSetup();
      await this.programLinks("list");
    },
    async programLinks(action, name) {
      const panel = this.programSetup;
      const target = this.programDestination();
      if (!target || panel.pending || this.page !== "tools" || !this.desktopMode || this.staticMode)
        return;
      const body = { action, target };
      if (action !== "list") {
        if (this.setupLocked()) return;
        const row = this.programResult(name);
        const remove = action === "forget";
        const paths = remove ? this.programSaved(name) : row?.available && row.paths;
        if (!paths) return;
        const machine = this.setupTargetLabel(target);
        const question = remove
          ? "Unlink " +
            this.programName(name) +
            " on " +
            machine +
            "? The installed software and existing workflows stay in place."
          : "Remember these " +
            this.programName(name) +
            " paths for " +
            machine +
            " on this desktop?\n\n" +
            Object.entries(paths)
              .map(([k, v]) => k + " = " + v)
              .join("\n");
        if (!window.confirm(question)) return;
        Object.assign(body, { program: name, paths, confirm: true });
      }
      const revision = ++panel.revision;
      panel.pending = true;
      panel.error = "";
      try {
        const result = await this.privateRequest("program-links", body);
        if (revision !== panel.revision || JSON.stringify(target) !== this.programScope()) return;
        if (!result) {
          panel.error = this.flash || "Could not read saved installations.";
          return;
        }
        panel.saved = result.links;
        panel.scope = JSON.stringify(target);
        if (action === "forget") {
          this.tools.program_report = null;
          this.engineSetup.paths = {};
        }
        if (action !== "list") {
          panel.active = "";
          this.tools.message =
            action === "link"
              ? this.programName(name) + " linked on " + this.setupTargetLabel(target) + "."
              : "Link removed. The installation is unchanged.";
        }
      } finally {
        if (revision === panel.revision) panel.pending = false;
      }
    },
    async toggleProgram(name) {
      if (this.setupLocked()) return;
      const panel = this.programSetup;
      const open = panel.active !== name;
      Object.assign(panel, { active: open ? name : "", error: "" });
      this.engineSetup.paths = open ? { ...(this.programSaved(name) || {}) } : {};
      if (
        open &&
        !this.programResult(name) &&
        !this.programSaved(name) &&
        !this.programChoice()?.host
      )
        await this.inspectPrograms();
    },
    async useSavedProgram(name) {
      const saved = this.programSaved(name);
      if (!saved || this.rawEdit || this.setupLocked()) return;
      this.programSetup.active = name;
      this.engineSetup.paths = { ...saved };
      const scope = this.programScope();
      if (
        !(await this.inspectPrograms()) ||
        this.page !== "tools" ||
        this.tools.tab !== "engines" ||
        this.programScope() !== scope
      )
        return;
      const row = this.programResult(name);
      if (row?.available) await this.useProgram(row);
    },
    async pickProgram(name, kind, path = "") {
      const target = this.programDestination();
      const panel = this.programSetup;
      if (
        kind !== "folder" ||
        this.setupLocked() ||
        target?.kind !== "local" ||
        panel.active !== name ||
        this.page !== "tools"
      )
        return;
      const revision = ++panel.revision;
      panel.pending = true;
      panel.error = "";
      let result;
      try {
        result = await this.privateRequest("program-pick", { target, program: name, kind, path });
      } finally {
        if (revision === panel.revision) panel.pending = false;
      }
      const current = () =>
        panel.revision === revision &&
        this.page === "tools" &&
        this.tools.tab === "engines" &&
        panel.active === name &&
        this.programChoice()?.kind === "local";
      if (!current()) return;
      if (!result) {
        panel.error = this.flash || "Could not open the picker.";
        return;
      }
      if (result.browse) {
        await this.openBrowse({
          mode: "folder",
          title: "Choose the installation folder",
          onPick: (chosen) => {
            if (current()) this.pickProgram(name, kind, chosen);
          },
        });
      } else if (result.folder) {
        this.engineSetup.paths = { [name]: result.folder };
        await this.inspectPrograms();
      }
    },
    vendorFlow: { state: { phase: "idle" }, pending: false, timer: null, problem: "", seen: "" },
    vendorActive() {
      return !["idle", "linked", "locate", "failed", "cancelled"].includes(
        this.vendorFlow.state.phase,
      );
    },
    vendorHere(name) {
      return this.canInstallProgram() && this.vendorFlow.state.program === name;
    },
    vendorLicense(guide) {
      const paths = this.programSaved(guide.name);
      return (
        this.canInstallProgram() &&
        !!guide.license_name &&
        !!paths?.[guide.name]?.includes("/ChemRefine-Programs/" + guide.name + "-")
      );
    },
    async placeLicense(guide) {
      if (this.setupLocked() || !this.vendorLicense(guide)) return;
      if (
        !window.confirm(
          "Choose the license file issued for this computer. ChemRefine will place a private copy in the linked installation. Existing files will be kept.",
        )
      )
        return;
      const state = this.vendorFlow;
      state.pending = true;
      this.programSetup.error = "";
      try {
        const answer = await this.privateRequest("program-install", {
          action: "license",
          confirm: true,
          target: this.programDestination(),
          program: guide.name,
          paths: this.programSaved(guide.name),
        });
        if (!answer) this.programSetup.error = this.flash || "Could not add the license file.";
        else
          this.tools.message = answer.placed
            ? "License file added. License access has not been tested."
            : "No file selected.";
      } finally {
        state.pending = false;
      }
    },
    async vendorStep(action, name = "", field = null) {
      const flow = this.vendorFlow;
      const current = flow.state;
      if (!this.desktopMode || this.staticMode || this.page !== "tools" || flow.pending) return;
      const body = { action };
      if (action === "prepare") {
        if (
          this.setupLocked() ||
          !this.canInstallProgram() ||
          this.programSetup.active !== name ||
          this.programSaved(name)
        )
          return;
        Object.assign(body, { program: name, target: this.programDestination(), confirm: true });
        this.programSetup.error = "";
        this.tools.message = "";
        this.tools.error = "";
      } else if (action !== "status") {
        if (!this.vendorActive() || !this.vendorHere(current.program)) return;
        body.id = current.id;
        if (action === "install") {
          if (current.phase !== "review" || !current.digest) return;
          Object.assign(body, { digest: current.digest, confirm: true });
        } else if (action === "stop") {
          if (!window.confirm("Stop this setup? A partially installed folder may remain.")) return;
          body.confirm = true;
        } else if (action === "answer") {
          if (current.phase !== "running" || !current.can_reply) return;
          body.revision = current.revision;
          if (!field) return;
          body.answer = field.value;
          field.value = "";
        } else return;
      }
      clearTimeout(flow.timer);
      flow.pending = true;
      flow.problem = "";
      try {
        const change = await this.privateRequest("program-install", body);
        if (!change) {
          flow.problem =
            this.flash || "Refresh setup to check the installer. No action will be repeated.";
          return;
        }
        const changed =
          change.id !== current.id ||
          change.revision !== current.revision ||
          change.phase !== current.phase;
        if (changed && current.phase === "running") {
          const input = document.querySelector(".vendor-reply input");
          if (input) input.value = "";
        }
        flow.state = change;
        if (this.page !== "tools" || this.tools.tab !== "engines") {
          flow.state.prompt = "";
          return;
        }
        if (this.vendorActive()) {
          if (this.engineSetup.programTarget !== "here") {
            this.resetProgramSetup();
            this.engineSetup.programTarget = "here";
          }
          this.programSetup.active = change.program;
          if (changed && change.phase === "running") {
            this.$nextTick(() => {
              const area = document.querySelector(".vendor-question");
              if (area) area.scrollTop = area.scrollHeight;
            });
          }
        }
        if (
          change.phase === "linked" &&
          flow.seen !== change.id &&
          this.programChoice()?.kind === "local"
        ) {
          this.engineSetup.paths = {};
          this.tools.program_report = null;
          await this.programLinks("list");
          if (this.programSaved(change.program)) {
            flow.seen = change.id;
            this.tools.message =
              this.programName(change.program) + " linked. License access has not been tested.";
          }
        }
      } finally {
        delete body.answer;
        flow.pending = false;
        if (
          this.page === "tools" &&
          this.tools.tab === "engines" &&
          this.vendorActive() &&
          !flow.problem
        ) {
          flow.timer = setTimeout(() => this.vendorStep("status"), 850);
        }
      }
    },
    leaveVendor() {
      clearTimeout(this.vendorFlow.timer);
      this.vendorFlow.state.prompt = "";
      this.vendorFlow.state.can_reply = false;
      const input = document.querySelector(".vendor-reply input");
      if (input) input.value = "";
    },
    vendorTab(tab) {
      this.leaveVendor();
      this.tools.tab = tab;
      if (tab === "engines") this.vendorStep("status");
    },
    openProgramGuides() {
      return this.tools.program_guides.filter((guide) => guide.name === this.programSetup.active);
    },
    programFieldsFor(name) {
      return this.programFields().filter((field) => field.program === name);
    },
    programPathRows(name) {
      const row = this.programResult(name);
      return Object.entries(
        row?.available ? row.paths || { [name]: row.path } : this.programSaved(name) || {},
      );
    },
    canInstallProgram() {
      return (
        this.programChoice()?.kind === "local" &&
        /^(macos|linux)-/.test(this.tools.identity?.target || "")
      );
    },
    programChoice() {
      return this.setupTargets().find((t) => t.name === this.engineSetup.programTarget);
    },
    programFields() {
      return this.tools.program_fields || [];
    },
    programLabel(field) {
      return (
        field.name +
        " · " +
        {
          executable: "folder or executable",
          root: "install folder",
          auxiliary: "auxiliary folder",
        }[field.kind]
      );
    },
    programInput() {
      return Object.fromEntries(
        this.programFields()
          .map(({ name }) => [name, (this.engineSetup.paths[name] || "").trim()])
          .filter(([, value]) => value),
      );
    },
    programRows() {
      const result = this.tools.program_report,
        t = this.programChoice();
      if (
        !result ||
        !t ||
        result.target.name !== t.name ||
        result.target.kind !== t.kind ||
        result.target.host !== t.host
      )
        return [];
      const paths = this.programInput();
      return Object.keys(paths).length === Object.keys(result.overrides).length &&
        Object.keys(paths).every((key) => paths[key] === result.overrides[key])
        ? result.rows
        : [];
    },
    programResult(name) {
      return this.programRows().find((r) => r.name === name);
    },
    async checkProgramLinks() {
      if (this.setupLocked()) return;
      if (!this.programSetup.active) {
        this.engineSetup.paths =
          this.programSetup.scope === this.programScope()
            ? Object.assign({}, ...Object.values(this.programSetup.saved))
            : {};
      }
      await this.inspectPrograms();
    },
    async inspectPrograms() {
      const t = this.programChoice();
      if (this.setupLocked() || this.page !== "tools" || !t || (t.host && !this.supports("remote")))
        return;
      const { name, host, kind } = t;
      if (
        host &&
        !window.confirm(
          "Check installed programs on " +
            name +
            " (" +
            host +
            ") over SSH? No scientific programs or calculations will run." +
            Object.values(this.programInput())
              .map((path) => "\n" + path)
              .join(""),
        )
      )
        return;
      this.tools.program_report = null;
      this.programSetup.error = "";
      await this.toolTask({
        action: "inspect-programs",
        confirm: true,
        target: { name, host, kind },
        overrides: this.programInput(),
      });
      return this.programRows().length > 0;
    },
    async useProgram(row) {
      if (
        this.setupLocked() ||
        this.rawEdit ||
        !row?.available ||
        !this.programRows().includes(row)
      )
        return;
      const fields = this.programFields().filter((f) => f.program === row.name);
      const paths = row.paths || this.programInput();
      const entries = fields
        .map((f) => [f.name, f.name === row.name ? row.path : paths[f.name]])
        .filter(([, path]) => path);
      const next = { ...(this.cfg.executables || {}) };
      const changes = entries.map(([name, path]) => name + " = " + path);
      for (const { name } of fields) {
        if (Object.hasOwn(next, name) && !entries.some(([key]) => key === name)) {
          delete next[name];
          changes.push("Clear " + name + " from the draft");
        }
      }
      if (
        !entries.length ||
        !window.confirm(
          "Apply these changes to the Builder draft for " +
            this.setupTargetLabel(this.programChoice()) +
            "? Review the execution target before saving.\n\n" +
            changes.join("\n"),
        )
      )
        return;
      this.cfg.executables = { ...next, ...Object.fromEntries(entries) };
      this.syncExecRows();
      this.syncYaml();
      await this.showPage("builder");
    },
    validationPasses() {
      return this.tools.report?.cases.filter((r) => r.passed).length || 0;
    },
    engineChoices() {
      const ref = this.waterReference?.extra;
      const items = this.tools.inventory?.packages || [];
      return items
        .filter((row) => row.extra.includes(this.tools.search.trim().toLowerCase()))
        .sort(
          (a, b) =>
            (b.extra === ref) - (a.extra === ref) ||
            (b.state === "Installed") - (a.state === "Installed") ||
            a.extra.localeCompare(b.extra),
        );
    },
    async toolTask(body = { action: "status" }) {
      const d = this.tools;
      if (!this.desktopMode || this.staticMode || d.busy) return;
      d.busy = true;
      d.error = "";
      d.message = "";
      if (body.action === "validate" || body.action === "check-local") {
        d.report = null;
        d.reports = [];
      }
      try {
        let value = await this.privateRequest("tools", body);
        while (value?.busy) {
          if (value.engine_batch) d.engine_batch = value.engine_batch;
          d.message = value.message;
          await new Promise((resolve) => setTimeout(resolve, 1000));
          value = await this.privateRequest("tools", { action: "status" });
        }
        if (!value) {
          d.message = "";
          d.error = this.flash || "Request interrupted. Refresh Tools to reconnect.";
          return;
        }
        if (!value.identity) d.tab = "diagnostics";
        Object.assign(d, value, {
          mode: value.preferences?.mode ?? "manual",
          channel: value.preferences?.channel ?? "preview",
        });
        if (d.identity && d.mode !== "manual" && !updateCheckTimer) {
          updateCheckTimer = setInterval(() => this.checkWhenDue(), 3600000);
        } else if (d.mode === "manual" && updateCheckTimer) {
          clearInterval(updateCheckTimer);
          updateCheckTimer = undefined;
        }
        if (
          this.page === "tools" &&
          value.program_guides?.length &&
          (body.action === "status" || this.programSetup.scope !== this.programScope())
        )
          await this.programLinks("list");
        if (
          this.page === "tools" &&
          this.tools.tab === "engines" &&
          value.program_guides?.length &&
          body.action === "status"
        )
          await this.vendorStep("status");
        if (!d.inventory?.local && this.engineSetup.targets.includes("here"))
          this.engineSetup.targets = this.engineSetup.targets.filter((name) => name !== "here");
        if (
          value.action === "install-engines" &&
          this.page === "tools" &&
          value.engine_batch?.selection.targets.some((t) => t.host)
        ) {
          this.batch.python = "";
          await this.refreshCompute();
        }
      } finally {
        d.busy = false;
      }
    },
    engineAction(row, action, generation = "") {
      const d = this.tools;
      if (d.busy || this.page !== "tools" || !d.inventory?.local) return;
      const detail =
        action === "install"
          ? "Create a new private environment for " +
            row.extra +
            "? " +
            (row.pinned
              ? "Download and verify the locked wheels if not cached."
              : "Download binary packages from PyPI. Some engines need several gigabytes.") +
            " Existing installations will be kept."
          : action === "restore"
            ? "Verify and switch new work to the earlier environment " +
              generation.slice(0, 8) +
              "?"
            : "Check installed packages and import " + row.extra + " on this computer?";
      if (window.confirm(detail))
        return this.toolTask({ action, extra: row.extra, generation, confirm: true });
    },
    localCheckCount() {
      return this.tools.suites.reduce((count, group) => count + group.count, 0);
    },
    localPassed(report) {
      return report.cases.filter((check) => check.passed).length;
    },
    checkedTotal() {
      return this.tools.reports.reduce((count, report) => count + this.localPassed(report), 0);
    },
    pendingLocal() {
      return this.tools.suites.filter((group) => !group.ready).map((group) => group.id);
    },
    cpuSources() {
      const packages = this.tools.inventory?.packages || [];
      return this.pendingLocal().map((name) => {
        const source = packages.find((item) => item.extra === name)?.pinned
          ? "verified wheel cache or download"
          : "binary packages from PyPI";
        return name + " · " + source;
      });
    },
    runLocalChecks() {
      const d = this.tools;
      if (this.page !== "tools" || d.busy || !d.inventory?.local || !d.suites.length) return;
      const install = this.pendingLocal(),
        suites = d.suites.map((group) => group.id);
      const prompt = install.length
        ? "Set up these missing packages in new private folders for this build?\n" +
          this.cpuSources().join("\n") +
          "\nDownloads may use several gigabytes. Existing installations are kept.\n"
        : "";
      if (
        !window.confirm(
          prompt +
            "Run " +
            this.localCheckCount() +
            " checks on this CPU? The checks use temporary studies only. No scheduler, cloud or hardware jobs.",
        )
      )
        return;
      return this.toolTask({ action: "check-local", suites, install, confirm: true });
    },
    runQualification(suite) {
      if (this.page !== "tools" || !suite.ready || this.tools.busy) return;
      if (
        suite.id !== "core" &&
        !window.confirm(
          "Run " +
            suite.title +
            " on the local CPU in a temporary folder? This checks fixed molecules only. No cluster, cloud or quantum hardware job.",
        )
      )
        return;
      return this.toolTask({ action: "validate", extra: suite.id, confirm: true });
    },
    preferenceChannels() {
      return this.tools.identity?.channel === "preview"
        ? ["preview"]
        : ["stable", "beta", "nightly"];
    },
    upgradeOffer() {
      return this.tools.releases.find((r) => r.action === "upgrade") || null;
    },
    async viewUpdate() {
      if (this.page !== "tools") await this.showPage("tools");
      if (this.page === "tools") this.vendorTab("updates");
    },
    canSwapMac(item) {
      const d = this.tools;
      return !!(
        d.native_window &&
        d.publisher_key &&
        item?.authenticated &&
        item.action === "upgrade" &&
        d.identity?.channel === "preview" &&
        d.identity.edition === "main" &&
        d.identity.target.startsWith("macos-")
      );
    },
    installerLabel(item) {
      if (!item.downloaded) return "Download and verify";
      if (this.canSwapMac(item)) return "Install on quit";
      const app = this.tools.identity;
      if (app?.portable || (app?.channel === "preview" && !item.authenticated))
        return "Show verified download";
      return "Open verified installer";
    },
    checkWhenDue() {
      const d = this.tools;
      if (
        !this.desktopMode ||
        !d.identity ||
        d.busy ||
        d.queued_update ||
        !d.preferences ||
        d.preferences.mode === "manual" ||
        d.preferences.mode !== d.mode ||
        d.preferences.channel !== d.channel ||
        Date.now() / 1000 - d.preferences.checked < 86400
      )
        return;
      return this.toolTask({ action: "due" });
    },
    setUpdateMode() {
      const d = this.tools;
      if (this.page !== "tools" || d.busy || !this.preferenceChannels().includes(d.channel)) return;
      return this.toolTask({ action: "settings", channel: d.channel, mode: d.mode, confirm: true });
    },
    updateAction(item, manual = false) {
      const d = this.tools;
      if (this.page !== "tools" || d.busy || d.queued_update) return;
      const mac = this.canSwapMac(item);
      const action = !item.downloaded ? "download" : mac && !manual ? "install-update" : "open";
      const open =
        (d.identity?.channel === "preview" && !item.authenticated) || d.identity?.portable;
      const detail =
        action === "install-update"
          ? "Install " +
            item.build +
            " when you quit ChemRefine? Save your work first. The current application will be kept for recovery. macOS may ask you to approve the new app."
          : action === "download"
            ? "Download and verify " +
              item.name +
              " from quac88/ChemRefine? Installation needs a separate confirmation."
            : open
              ? "Recheck the checksum and show the installer folder? Finish local work before replacing the app."
              : "Verify and open the installer for " +
                item.build +
                "? Save your work first. The operating system may require confirmation.";
      if (!window.confirm(detail)) return;
      return this.toolTask({ action, revision: item.revision, sha256: item.sha256, confirm: true });
    },
  };
}

function projectCare() {
  return {
    care: {
      panel: "",
      backups: null,
      pinned: null,
      diff: null,
      keep: 3,
      folder: "",
      snapshot: null,
      target: "",
      busy: false,
      note: "",
      epoch: 0,
    },
    resetCare() {
      const c = this.care;
      Object.assign(c, {
        panel: "",
        backups: null,
        pinned: null,
        diff: null,
        folder: "",
        snapshot: null,
        target: "",
        busy: false,
        note: "",
        epoch: c.epoch + 1,
      });
    },
    async projectRequest(body) {
      const t = this.team,
        c = this.care,
        epoch = c.epoch;
      if (!this.desktopMode || this.staticMode || this.page !== "projects" || c.busy || t.busy)
        return null;
      c.busy = true;
      c.note = "";
      t.error = "";
      try {
        const result = await this.privateRequest("project-tools", body);
        if (epoch !== c.epoch || this.page !== "projects") return null;
        if (!result) t.error = this.flash || "Could not complete this project action.";
        return result;
      } finally {
        if (epoch === c.epoch) c.busy = false;
      }
    },
    canManageBackups() {
      return this.desktopMode && this.teamRole() === "owner";
    },
    async toggleRestorePoints() {
      if (!this.canManageBackups() || this.care.busy || this.team.busy) return;
      const open = this.care.panel === "backups";
      this.resetCare();
      if (open) return;
      this.care.panel = "backups";
      await this.readRestorePoints();
    },
    async readRestorePoints() {
      if (!this.canManageBackups()) return;
      const project = this.team.project,
        info = await this.teamCall("management", { project });
      if (!info?.backups || this.care.panel !== "backups" || project !== this.team.project) return;
      this.care.backups = info.backups;
      this.care.keep = info.backups.keep;
    },
    async backupProject() {
      const project = this.team.project;
      if (!this.canManageBackups() || !project) return;
      await this.openBrowse({
        mode: "folder",
        title: "Choose a parent folder for a new private snapshot",
        onPick: async (folder) => {
          if (
            project !== this.team.project ||
            !this.canManageBackups() ||
            !window.confirm(
              "Back up " +
                project +
                " including its files and project history? Store this private snapshot safely.",
            )
          )
            return;
          const answer = await this.projectRequest({
            project,
            action: "backup",
            folder,
            confirm: true,
          });
          if (answer)
            this.care.note = "Verified " + answer.records + " revisions · " + answer.folder;
        },
      });
    },
    async retention() {
      const keep = this.care.keep;
      if (
        !this.canManageBackups() ||
        !Number.isInteger(keep) ||
        keep < 0 ||
        keep > 30 ||
        !window.confirm(
          keep
            ? "Keep the latest " +
                keep +
                " managed restore points? Older managed copies can be removed. Manual exports stay intact."
            : "Pause automatic backups and keep existing copies?",
        )
      )
        return;
      const reply = await this.projectRequest({
        project: this.team.project,
        action: "retention",
        keep,
        confirm: true,
      });
      if (reply) {
        this.care.note = keep ? "Automatic backup enabled." : "Automatic backup paused.";
        await this.readRestorePoints();
      }
    },
    async inspectBackup(path = "") {
      const c = this.care;
      const inspect = async (folder) => {
        c.snapshot = null;
        c.target = "";
        c.folder = folder;
        const data = await this.projectRequest({
          action: "verify",
          project: this.team.project || "local",
          folder,
        });
        if (data) {
          c.snapshot = data;
          c.panel = "restore";
        }
      };
      if (path) return inspect(path);
      return this.openBrowse({
        mode: "folder",
        title: "Choose the snapshot folder containing project.json",
        onPick: inspect,
      });
    },
    async restoreBackup() {
      const c = this.care,
        snap = c.snapshot,
        target = c.target.trim();
      if (
        !snap ||
        !target ||
        !window.confirm(
          "Restore " +
            snap.records +
            " verified revisions as private project " +
            target +
            "? Existing projects stay unchanged.",
        )
      )
        return;
      const reply = await this.projectRequest({
        action: "restore",
        folder: c.folder,
        project: snap.project,
        target,
        digest: snap.digest,
        confirm: true,
      });
      if (reply) {
        await this.openProjects(reply.restored);
        this.team.notice = "Restored into " + reply.restored + ". No jobs started.";
      }
    },
    async recreateStudy() {
      const t = this.team;
      if (!t.entry || t.busy || this.care.busy) return;
      const body = { project: t.project, remote: false, revision: t.entry.summary.revision };
      const review = await this.projectRequest({ ...body, action: "files" });
      if (!review || t.entry?.summary.revision !== body.revision) return;
      await this.openBrowse({
        mode: "folder",
        title: "Pick a folder for a new working copy",
        onPick: async (folder) => {
          if (t.entry?.summary.revision !== body.revision || t.project !== body.project) return;
          if (
            !window.confirm(
              "Copy " +
                review.title +
                " · " +
                review.workflow.slice(0, 12) +
                "?\n" +
                Object.keys(review.files).join("\n") +
                "\nPinned dependencies: " +
                review.dependencies +
                ". Inspect the templates and any external inputs before running. No calculation starts.",
            )
          )
            return;
          const copy = await this.projectRequest({
            ...body,
            action: "checkout",
            folder,
            approve: review.workflow,
            confirm: true,
          });
          if (copy) {
            t.notice = "Working copy saved · " + copy.path;
            await this.showPage("builder");
            if (this.page === "builder") {
              await this.openConfigFrom(copy.path);
              this.showTab("left", "builder");
              this.showTab("right", "plan");
            }
          }
        },
      });
    },
    async compareRecord() {
      const c = this.care,
        t = this.team,
        summary = t.entry?.summary;
      if (!summary) return;
      c.diff = null;
      if (!c.pinned || c.pinned.kind !== summary.kind || c.pinned.revision === summary.revision) {
        c.pinned = c.pinned?.revision === summary.revision ? null : summary;
        return;
      }
      const answer = await this.projectRequest({
        action: "compare",
        remote: false,
        project: t.project,
        revision: summary.revision,
        other: c.pinned.revision,
      });
      if (answer && t.entry?.summary.revision === answer.revision) c.diff = answer;
    },
  };
}

function cloudCare() {
  return {
    spending: {
      open: false,
      policy: null,
      report: null,
      name: "",
      note: "",
      error: "",
      inventory: null,
      results: null,
      deployment: "",
      busy: false,
    },
    async cloudControl(action, batch = null) {
      const d = this.spending,
        c = this.cloud,
        p = this.selectedCloud();
      if (this.page !== "cloud" || !this.desktopMode || this.staticMode || d.busy || c.busy) return;
      let body = { action },
        name = c.name;
      if (action === "limits" && p) {
        action = "profile";
        body.action = action;
      }
      if (["profile", "inventory", "reference", "alert", "budgets"].includes(action)) {
        if (!p) return;
        body.name = name;
      }
      if (action === "save") {
        if (
          !d.policy ||
          !window.confirm(
            "Apply these forecast limits to all new cloud jobs on this host? Existing jobs keep running. Zero disables the corresponding limit.",
          )
        )
          return;
        body = { action, confirm: true, policy: { ...d.policy } };
      }
      if (action === "alert") {
        if (
          !window.confirm(
            "I checked billing controls for " +
              this.cloudLabel(p) +
              " in the provider console. Record my review for 30 days? This does not create an alert or cap charges.",
          )
        )
          return;
        body.confirm = true;
      }
      if (
        action === "inventory" &&
        !window.confirm(
          "Refresh the default SkyPilot workspace? This can update local SSH configuration. No resources will be created or removed.",
        )
      )
        return;
      if (
        action === "budgets" &&
        !window.confirm(
          "Use your active AWS CLI identity to read cost budgets and notification counts? No account numbers or budget names will be displayed.",
        )
      )
        return;
      if (action === "tofu") body.name = d.deployment.trim();
      if (action === "verify") body.id = batch.run_id;
      if (["reference", "alert", "save"].includes(action)) this.clearReview();
      d.busy = true;
      d.error = "";
      d.note = "";
      d.results = null;
      try {
        const result = await this.privateRequest("cloud-controls", body);
        if (this.page !== "cloud" || name !== c.name) return;
        if (!result) {
          d.error = this.flash || "Could not check the cloud configuration.";
          return;
        }
        if (action === "inventory") {
          d.inventory = result.observed;
          d.name = name;
          d.note =
            "Default workspace refreshed. Confirm actual resources and costs in the provider console.";
        }
        if (action === "budgets")
          d.note =
            result.cost_budgets +
            " AWS cost budgets · " +
            result.notifications +
            " notifications. Check recipients and thresholds in the billing console.";
        if (action === "tofu")
          d.note =
            result.name +
            " · " +
            result.phase +
            " · " +
            (result.workers ?? "unknown") +
            " workers. Local OpenTofu state only.";
        if (action === "verify") d.results = result;
        if (action === "reference") {
          Object.assign(c, {
            directory: result.directory,
            workers: 1,
            confirmed: false,
            plan: result,
          });
          d.report = result.controls;
          d.name = name;
          d.note = "One-worker reference prepared offline. No upload or launch.";
          this.$nextTick?.(() => this.$refs?.cloudApproval?.scrollIntoView({ block: "center" }));
        }
        if (action === "alert" && d.report) d.report.billing = result;
        if (["profile", "limits", "save"].includes(action)) {
          d.report = result;
          d.policy = { ...result.policy };
          d.name = name;
          d.inventory = null;
          if (action === "save") d.note = "Limits saved. Review the billing checks before launch.";
        }
      } finally {
        d.busy = false;
      }
      if (action === "save" && p) await this.cloudControl("profile");
    },
    async spendingPanel() {
      this.spending.open = !this.spending.open;
      if (this.spending.open) await this.cloudControl("limits");
    },
    async changeCloudProfile() {
      this.clearReview();
      Object.assign(this.spending, { name: "", inventory: null, note: "", results: null });
      if (this.spending.open) await this.cloudControl("limits");
    },
    cloudBlocked() {
      return !!this.cloud.plan?.controls?.blocked?.length;
    },
    money(value) {
      return Number(value || 0).toLocaleString(undefined, { style: "currency", currency: "USD" });
    },
  };
}

function desktopStart() {
  return {
    chemistry: { elements: {}, kcal: null, kj: null },
    home: { goal: "energy", recent: null, request: 0, error: "" },
    destinations: {
      home: "Home",
      pathways: "Reaction paths",
      protocols: "Protocols",
      "metal-lab": "Metal lab",
      flow: "Workflow canvas",
      landscape: "Energy surfaces",
      spectroscopy: "Spectroscopy",
      atomistic: "Molecular dynamics",

      hub: "Study desk",
      modeling: "Modeling",
      bonding: "Bond analysis",
      mechanisms: "Mechanisms",
      dynamics: "Dynamics",

      network: "Reaction network",
      screening: "Catalyst lab",
      "orbital-lab": "Orbital lab",
      publication: "Publication",
      sessions: "Sessions",

      sketch: "3D builder",
      orbitals: "Orbitals",
      molecules: "Molecules",
      geometry: "Geometry",
      library: "Workflow library",
      builder: "Builder",
      compute: "Compute",
      cloud: "Cloud",
      pools: "Pools",
      jobs: "Jobs",
      monitor: "Monitor",
      studies: "Studies",
      visuals: "Visuals",
      results: "Results",
      projects: "Projects",
      tools: "Tools",
    },
    objectives: [
      {
        id: "energy",
        title: "Single-point energy",
        summary: "Evaluate a fixed geometry",
        steps: ["T01", "T05", "T28"],
        icon: "M3 6h6l3 12 4-15 2 8h4M3 20h18",
        description:
          "Calculate an electronic energy at fixed coordinates. Review charge, spin and basis before starting.",
        goal: "energy",
      },
      {
        id: "relax",
        title: "Geometry optimization",
        summary: "Relax a structure",
        steps: ["T01", "T08", "T28"],
        icon: "M3 4Q10 29 15 13L21 5M4 19H20M12 3v8m-3-3 3 3 3-3",
        description:
          "Find a nearby minimum with a geometry optimization. Check convergence and frequencies before interpreting a minimum.",
        goal: "relax",
        example: "first-run",
      },
      {
        id: "screen",
        title: "Conformer screening",
        summary: "Rank a molecular ensemble",
        steps: ["T01", "T08", "T30", "T28"],
        icon: "M5 7l6 7 7-9M5 7l-1 11 7-4 8 5M3 7a2 2 0 1 0 4 0a2 2 0 1 0-4 0M9 14a2 2 0 1 0 4 0a2 2 0 1 0-4 0",
        description:
          "Screen several input structures, retain populated conformers and refine low-energy candidates. Start from one or more XYZ frames.",
        goal: "screen",
        example: "first-run",
      },
      {
        id: "path",
        title: "Reaction paths",
        summary: "Study a transition state",
        steps: ["T12", "T13", "T20"],
        icon: "M2 17C8 17 6 4 12 4S16 19 22 19M12 8v2m0 3v2m0 3v2",
        description:
          "Inspect a scan and the refinement of candidate saddle points. Check the imaginary modes before assigning a transition state.",
        example: "transition-state",
      },
      {
        id: "spin",
        title: "Charge and spin",
        summary: "Compare electronic states",
        steps: ["T06", "T08", "T31"],
        icon: "M4 20h16M8 16V3m-4 4 4-4 4 4M16 3v13m-4-4 4 4 4-4",
        description:
          "Review charge and multiplicity for each state. Compare energies using consistent methods and an appropriate reference.",
        example: "spin-gap",
      },
      {
        id: "binding",
        title: "Molecular binding",
        summary: "Explore host–guest poses",
        steps: ["T03", "T08", "T04"],
        icon: "M3 8v5a9 9 0 0 0 18 0V8M8 7l4-4 4 4v5l-4 3-4-3z",
        description:
          "Inspect docking, solvent placement and pose refinement. Check fragment identities before comparing poses.",
        example: "host-guest",
      },
      {
        id: "quantum",
        title: "Quantum workflows",
        summary: "Prepare a solver or circuit",
        steps: ["T34", "T35", "T36", "T37"],
        icon: "M2 6h5m5 0h10M2 18h20M7 3h5v6H7zM17 6v15m-3-3a3 3 0 1 0 6 0a3 3 0 1 0-6 0",
        description:
          "Choose orbitals, build a Hamiltonian and inspect the solver outputs. Start with a local exact calculation before considering hardware.",
      },
      {
        id: "training",
        title: "Model training",
        summary: "Fit an interatomic potential",
        steps: ["T05", "T32", "T33"],
        icon: "M5 6l8 5-8 7m0-12 0 12M13 11l6-6m-6 6 6 7M3 6a2 2 0 1 0 4 0a2 2 0 1 0-4 0M11 11a2 2 0 1 0 4 0a2 2 0 1 0-4 0",
        description:
          "Prepare reference data, fit a potential and evaluate it on held-out structures. Review GPU and software requirements.",
        category: "Model training",
      },
    ],
    objective() {
      return this.objectives.find((x) => x.id === this.home.goal) || this.objectives[0];
    },
    recommendedStudy() {
      const x = this.objective(),
        id = x.id === "energy" ? this.waterReference?.id : x.example;
      return this.library.rows.find((row) =>
        id ? row.id === id : x.category && row.category === x.category,
      );
    },
    chooseObjective(id) {
      this.home.goal = id;
      this.showHomeMolecule();
    },
    showHomeMolecule() {
      if (this.page !== "home") return;
      this.$nextTick?.(() => {
        const row = this.recommendedStudy();
        if (this.page === "home" && this.$refs?.homeImage && row?.xyz) {
          this.plotHomeSeed(row.xyz);
        }
      });
    },
    plotHomeSeed(text) {
      const points = this.seedPoints(text);
      // The same first frame and 3D distances as the library. Rotation changes
      // only the camera, never which atoms are connected.
      this.drawMolecule(
        "homeImage",
        {
          symbols: points.map((a) => a.el),
          positions: points.map((a) => [a.x, a.y, a.z]),
          guides: this.seedGuides(points),
          preview: this.seedView(points, true),
        },
        true,
      );
    },
    async homeSnapshot() {
      const seq = ++this.home.request;
      this.home.error = "";
      this.showHomeMolecule();
      const view = await this.privateRequest("jobs", { action: "list" });
      if (this.page !== "home" || seq !== this.home.request) return;
      this.home.recent = view?.rows?.slice(0, 3) || [];
      if (!view || view.warnings?.length)
        this.home.error = "Some local receipts could not be read. Open Jobs for details.";
    },
    async startObjective() {
      const x = this.objective();
      if (x.goal) {
        this.molecule.goal = x.goal;
        await this.showPage("molecules");
      } else if (x.id === "quantum") await this.exploreTask("T34");
      else await this.focusExample();
    },
    async focusExample() {
      const row = this.recommendedStudy();
      if (!row) return;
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
      await this.showPage("library");
      this.$nextTick?.(() =>
        document
          .querySelector('.workflow-item[aria-pressed="true"]')
          ?.scrollIntoView?.({ block: "nearest" }),
      );
    },
    async exploreTask(id) {
      await this.openRolesFromLibrary();
      if (this.page === "builder") this.scientific.query = this.roleInfo(id)?.name || "";
    },
    async openRecent(row) {
      Object.assign(this.jobs, { kind: "", filter: "all", search: "", key: row.key });
      await this.showPage("jobs");
    },
    async startOpen() {
      await this.showPage("builder");
      if (this.page === "builder") this.openConfig();
    },
    async startValidation() {
      this.tools.tab = "validate";
      await this.showPage("tools");
    },
    exampleSoftware() {
      const row = this.recommendedStudy();
      if (!row) return "";
      return (
        "Example · " +
        row.engines.map((e) => this.softwareTitle(e)).join(" + ") +
        (row.gpu ? " · GPU" : " · CPU")
      );
    },
    pilotSoftware() {
      const row = this.library.rows.find(
        (r) => r.id === (this.molecule.goal === "energy" ? this.waterReference?.id : "first-run"),
      );
      return (
        row?.engines?.map((e) => this.softwareTitle(e)).join(" + ") || "Review software in Builder"
      );
    },
  };
}

// Orthographic Cartesian projection. Rotation and hit testing work without a GPU.
// Cameras and the render buffers live outside Alpine and are never serialized.
function moleculeScenes() {
  const scenes = new Map();
  const fresh = () => ({ yaw: -0.46, pitch: 0.29, zoom: 1, drag: null, radius: 0 });
  const unit = (p) => Math.hypot(...p);
  const diff = (a, b) => a.map((q, i) => q - b[i]);
  const dot = (a, b) => a.reduce((v, q, i) => v + q * b[i], 0);
  const cross = (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
  const project = (p, camera) => {
    const a = camera.yaw,
      b = camera.pitch,
      [x, y, z] = p;
    const px = x * Math.cos(a) + z * Math.sin(a),
      pz = z * Math.cos(a) - x * Math.sin(a);
    return [px, y * Math.cos(b) - pz * Math.sin(b), y * Math.sin(b) + pz * Math.cos(b)];
  };
  function render(entry, chemistry, dark) {
    const { canvas, frame, selected, cam, labels } = entry;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const w = rect.width,
      h = rect.height,
      ratio = Math.min(
        4,
        Math.sqrt(9_200_000 / (w * h)),
        Math.max(3, window.devicePixelRatio || 1),
      );
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
    const ctx = canvas.getContext("2d");
    ctx.scale(ratio, ratio);
    const positions = frame.preview?.map((a) => [a.x, a.y, a.z]) ?? frame.positions,
      extent = positions.length;
    if (!extent) {
      entry.atoms = [];
      return;
    }
    const mid = [0, 1, 2].map((axis) => {
      let lo = Infinity,
        hi = -Infinity;
      for (const point of positions) {
        lo = Math.min(lo, point[axis]);
        hi = Math.max(hi, point[axis]);
      }
      return (lo + hi) / 2;
    });
    const base = positions.map((pos) => diff(pos, mid));
    let radius = 0.55;
    for (const p of base) radius = Math.max(radius, unit(p));
    if (!cam.radius) {
      cam.radius = radius;
      const spans = [0, 1, 2].map((k) => base.reduce((m, p) => Math.max(m, Math.abs(p[k])), 0));
      cam.side = spans[0] < radius * 0.12 && spans[2] > spans[0];
      if (frame.preview) {
        cam.side = false;
        cam.yaw = 0;
        cam.pitch = 0;
      } else if (cam.side) {
        cam.yaw = -0.16;
        cam.pitch = 0.12;
      }
    }
    const projected = base.map((p) => project(cam.side ? [p[1], p[2], p[0]] : p, cam));
    let scale = (Math.min(w * 0.89, h * 0.98) * cam.zoom) / (2 * (cam.radius + 0.38));
    if (frame.preview) {
      // Fit the wide Home card to the visible silhouette, including atom rims.
      // Cap the magnification when rotating an elongated structure end-on.
      const fit = (points) =>
        Math.min(
          ...[w, h].map((size, axis) => {
            const half = Math.max(...points.map((p) => Math.abs(p[axis])));
            return (0.9 * size) / (2 * (half + 0.52));
          }),
        );
      scale = Math.min(fit(projected), fit(base)) * cam.zoom;
    }
    const atoms = projected.map(([x, y, z], i) => {
      const symbol = frame.symbols[i];
      const [, r, color] = chemistry.elements[symbol] || [0, 0.75, "#8898a8"];
      const tint =
        {
          C: dark ? "#829cb6" : "#47627a",
          O: "#e63e43",
          N: dark ? "#598aff" : "#3864cb",
          H: "#f1f6fc",
          S: "#efbe37",
        }[symbol] || color;
      return {
        i,
        symbol,
        x: w / 2 + x * scale,
        y: h / 2 - y * scale,
        z,
        tint,
        size: Math.max(
          1.25,
          (frame.preview ? frame.preview[i].size * 0.9 : 0.125 + Math.min(r, 1.6) * 0.31) * scale,
        ),
      };
    });
    // Source graphs stay immutable. A guide can only exist in this display copy.
    ctx.lineCap = "round";
    const layers = atoms.map((a) => ({ z: a.z, a }));
    for (const [i, j] of frame.bonds ?? frame.guides ?? []) {
      const a = atoms[i],
        b = atoms[j];
      // Draw the bond just behind the farther endpoint to preserve both atom rims.
      layers.push({ z: Math.min(a.z, b.z) - 0.001, bond: [a, b] });
    }
    layers.sort((a, b) => a.z - b.z);
    for (const layer of layers) {
      if (layer.bond) {
        const [a, b] = layer.bond;
        const shade = ctx.createLinearGradient(a.x, a.y, b.x, b.y);
        shade.addColorStop(0, a.tint);
        shade.addColorStop(0.45, dark ? "#d3e8fa" : "#92a7b9");
        shade.addColorStop(0.55, dark ? "#d3e8fa" : "#92a7b9");
        shade.addColorStop(1, b.tint);
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.lineWidth = Math.max(frame.preview ? 3 : 1.5, 0.17 * scale);
        ctx.strokeStyle = dark ? "#91b4d0" : "#58758e";
        ctx.stroke();
        ctx.lineWidth = Math.max(frame.preview ? 2 : 1, 0.13 * scale);
        ctx.strokeStyle = shade;
        ctx.stroke();
        continue;
      }
      const a = layer.a,
        r = a.size;
      const color = ctx.createRadialGradient(
        a.x - r * 0.33,
        a.y - r * 0.42,
        r * 0.009,
        a.x,
        a.y,
        r,
      );
      color.addColorStop(0, "#ffffff");
      color.addColorStop(0.27, a.tint);
      color.addColorStop(0.67, a.tint);
      color.addColorStop(1, a.symbol === "H" ? "#a5bcd0" : "#23384d");
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(a.x, a.y, r, 0, Math.PI * 2);
      ctx.fill();
      if (selected.includes(a.i)) {
        ctx.beginPath();
        ctx.arc(a.x, a.y, r + 3, 0, Math.PI * 2);
        ctx.lineWidth = 2.5;
        ctx.strokeStyle = "#007a78";
        ctx.stroke();
      }
      if (labels || selected.includes(a.i)) {
        ctx.font = "600 12px system-ui";
        ctx.textAlign = "center";
        ctx.lineWidth = 3;
        ctx.strokeStyle = "#ffffff";
        const t = a.symbol + (a.i + 1);
        ctx.strokeText(t, a.x, a.y + 4);
        ctx.fillStyle = "#0f304a";
        ctx.fillText(t, a.x, a.y + 4);
      }
    }
    // Contact changes refer to the original row order, before depth sorting.
    for (const change of frame.changes || []) {
      const [u, v] = change.rows.map((n) => atoms[n - 1]);
      if (!u || !v) continue;
      const dx = v.x - u.x,
        dy = v.y - u.y,
        length = Math.hypot(dx, dy);
      if (length <= u.size + v.size) continue;
      ctx.beginPath();
      ctx.setLineDash(change.gained ? [] : [7, 5]);
      ctx.strokeStyle = change.gained
        ? dark
          ? "#63e2cd"
          : "#008769"
        : dark
          ? "#ffb17a"
          : "#b54a12";
      ctx.lineWidth = 3;
      ctx.moveTo(u.x + (u.size * dx) / length, u.y + (u.size * dy) / length);
      ctx.lineTo(v.x - (v.size * dx) / length, v.y - (v.size * dy) / length);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    entry.atoms = [...atoms].sort((a, b) => b.z - a.z);
    if (entry.probes?.length) {
      measurementOverlay(
        ctx,
        atoms.map((a) => ({ ...a, r: a.size })),
        w,
        h,
        entry.probes,
      );
    } else if (selected.length > 1) {
      ctx.beginPath();
      ctx.strokeStyle = dark ? "#66dfd3" : "#087374";
      ctx.setLineDash([5, 4]);
      ctx.lineWidth = 1.8;
      for (let i = 1; i < selected.length; i++) {
        const a = atoms[selected[i - 1]],
          b = atoms[selected[i]];
        if (!a || !b) continue;
        const dx = b.x - a.x,
          dy = b.y - a.y,
          span = Math.hypot(dx, dy);
        if (span <= a.size + b.size + 8) continue;
        ctx.moveTo(a.x + ((a.size + 4) * dx) / span, a.y + ((a.size + 4) * dy) / span);
        ctx.lineTo(b.x - ((b.size + 4) * dx) / span, b.y - ((b.size + 4) * dy) / span);
      }
      ctx.stroke();
      ctx.setLineDash([]);
    }
  }
  return {
    rulers: Object.fromEntries(
      ["molImage", "progressScene", "resultImage", "baselineImage"].map((k) => [
        k,
        {
          key: "",
          ids: [],
          pins: [],
          labels: false,
          guides: k === "resultImage" || k === "baselineImage",
          optional: false,
          description: "",
          input: "",
          error: "",
          notice: "",
          rows: [],
          active: null,
        },
      ]),
    ),
    rulerReset(id) {
      const state = this.rulers[id];
      if (!state) return;
      Object.assign(state, {
        ids: [],
        pins: [],
        input: "",
        error: "",
        notice: "",
        rows: [],
        active: null,
        key: "",
        optional: false,
        description: "",
        guides: id === "resultImage" || id === "baselineImage",
      });
      scenes.delete(id);
    },
    rulerSource(id) {
      if (id === "molImage") return this.currentFrame();
      if (id === "progressScene") return this.monitor.snapshot?.frames[this.monitor.frame];
      return id === "baselineImage" ? this.analysis.baseline?.row : this.resultRow();
    },
    rulerContext(id) {
      if (id === "molImage") return this.molecule.source;
      if (id === "progressScene") {
        const s = this.monitor.snapshot;
        return [s?.run_id, s?.step, s?.structure_id];
      }
      const base = this.analysis.baseline;
      return id === "baselineImage"
        ? [base?.summary.revision, base?.step.number, base?.row.structure_id]
        : [
            this.catalog.detail?.summary?.revision,
            this.resultStep()?.number,
            this.resultRow()?.structure_id,
          ];
    },
    rulerIsCurrent(id) {
      const entry = scenes.get(id),
        f = this.rulerSource(id);
      return (
        !!entry &&
        !!f &&
        entry.raw.positions === (f.positions ?? f.positions_angstrom) &&
        this.rulers[id].key === JSON.stringify([this.rulerContext(id), f.symbols])
      );
    },
    rulerPrepare(id, entry) {
      const s = this.rulers[id],
        f = entry.raw;
      if (!s || !f?.positions || !f.symbols) return;
      const key = JSON.stringify([this.rulerContext(id), f.symbols]);
      if (s.key !== key) {
        if (s.key) this.rulerReset(id);
        s.key = key;
      }
      // The raw XYZ importer uses [] for absent connectivity. Preserve supplied
      // edge lists (including explicit empty lists) for all graph-bearing formats.
      const rawXYZ = id === "molImage" && this.molecule.format === "xyz" && !f.bonds?.length;
      const eligible = rawXYZ || f.bonds == null;
      s.optional = eligible && f.symbols.length <= 1500;
      let links = f.bonds;
      if (eligible) {
        if (s.guides && s.optional) {
          entry.autoGuides ??=
            f.guides ??
            this.seedGuides(
              f.symbols.map((el, i) => {
                const [x, y, z] = f.positions[i];
                return { el, x, y, z, radius: this.chemistry.elements[el]?.[1] };
              }),
            );
          links = entry.autoGuides;
          s.description = links.length + " distance guides · display only";
        } else {
          links = [];
          s.description = s.optional
            ? "Atoms only · no bond data"
            : "Atoms only · guide limit 1,500 atoms";
        }
      } else s.description = links.length + " supplied bonds";
      entry.frame = { ...f, bonds: links };
      const valid = (ids) =>
        Array.isArray(ids) &&
        ids.length <= 4 &&
        new Set(ids).size === ids.length &&
        ids.every((i) => Number.isInteger(i) && i >= 0 && i < f.positions.length);
      if (!Array.isArray(s.pins)) s.pins = [];
      if (s.pins.length > 8 || s.pins.some((ids) => !valid(ids) || ids.length < 2))
        s.pins = s.pins.filter((ids) => valid(ids) && ids.length >= 2).slice(0, 8);
      const picks = id === "molImage" ? this.molecule.selected : s.ids;
      entry.selected = valid(picks) ? picks : [];
      entry.labels = id === "molImage" ? this.molecule.labels : s.labels;
      const read = (ids, i) => {
        if (ids.length < 2 || ids.some((n) => !f.positions[n])) return null;
        return {
          ...probeValue(f.positions, ids),
          label: ids.map((n) => f.symbols[n] + (n + 1)).join(" – "),
          color: i >= 0 ? this.probeColor(i) : "#006d73",
        };
      };
      s.active = read(entry.selected, -1);
      s.rows = s.pins.map(read).filter(Boolean);
      entry.probes = [...s.rows];
      if (s.active && !s.pins.some((row) => row.join() === entry.selected.join()))
        entry.probes.push(s.active);
    },
    rulerRefresh(id) {
      if (!this.rulerIsCurrent(id)) return;
      const e = scenes.get(id);
      this.rulerPrepare(id, e);
      render(e, this.chemistry, this.theme === "dark");
    },
    rulerSelect(id, ids) {
      if (!this.rulerIsCurrent(id)) return;
      const state = this.rulers[id];
      state.error = state.notice = "";
      if (id === "molImage") {
        this.stopMolecule();
        this.molecule.selected = ids;
        if (ids.length) this.molecule.begin = Math.floor(ids[ids.length - 1] / 12) * 12;
      } else {
        if (id === "progressScene") {
          this.monitorPause();
          this.monitor.following = false;
        } else this.stopSeries();
        state.ids = ids;
      }
      this.rulerRefresh(id);
    },
    rulerEnter(id) {
      const s = this.rulers[id],
        f = this.rulerSource(id);
      if (!this.rulerIsCurrent(id)) return;
      const ids = s.input
        .trim()
        .split(/[\s,]+/)
        .map((token) => (/^\d+$/.test(token) ? Number(token) - 1 : -1));
      if (
        ids.length < 2 ||
        ids.length > 4 ||
        ids.some((i) => i < 0 || i >= f.symbols.length) ||
        new Set(ids).size !== ids.length
      ) {
        s.error = "Choose 2–4 distinct atom numbers from 1 to " + f.symbols.length + ".";
        return;
      }
      this.rulerSelect(id, ids);
      s.input = "";
    },
    rulerPin(id) {
      const s = this.rulers[id];
      if (!this.rulerIsCurrent(id) || !s.active || s.active.value == null || s.pins.length >= 8)
        return;
      const ids = s.active.ids;
      if (!s.pins.some((row) => row.join() === ids.join())) s.pins.push([...ids]);
      this.rulerSelect(id, []);
    },
    rulerUnpin(id, i) {
      if (!this.rulerIsCurrent(id)) return;
      this.rulers[id].pins.splice(i, 1);
      this.rulerRefresh(id);
    },
    rulerToggle(id, field) {
      const s = this.rulers[id];
      if (!this.rulerIsCurrent(id) || !["labels", "guides"].includes(field)) return;
      if (field === "labels" && id === "molImage") this.molecule.labels = !this.molecule.labels;
      else s[field] = !s[field];
      this.rulerRefresh(id);
    },
    rulerPublish(id) {
      const e = scenes.get(id),
        s = this.rulers[id];
      if (!this.rulerIsCurrent(id) || !e.canvas?.getBoundingClientRect().width) return;
      if (id === "molImage") this.stopMolecule();
      else if (id === "progressScene") this.monitorPause();
      else this.stopSeries();
      this.rulerRefresh(id);
      const title =
        id === "molImage"
          ? this.frameFormula() + " · frame " + (this.molecule.index + 1)
          : id === "progressScene"
            ? "Step " + this.monitor.snapshot.step + " · frame " + (this.monitor.frame + 1)
            : (id === "baselineImage" ? "Pinned · " : "Current · ") +
              this.rulerSource(id).structure_id;
      this.pubCanvas(
        e.canvas,
        title,
        [s.description, ...e.probes.map((p) => p.label + " " + p.text)].join(" · "),
      );
      s.notice = this.pub.message;
    },
    drawMolecule(id, frame, reset = false, selected = [], labels = false) {
      const canvas = this.$refs?.[id];
      if (!canvas || !frame || typeof canvas.getContext !== "function") return;
      const cam = (!reset && scenes.get(id)?.cam) || fresh();
      const entry = { canvas, frame, raw: frame, cam, selected, labels, atoms: [] };
      if (this.rulers[id]) {
        this.rulers[id].notice = "";
        this.rulerPrepare(id, entry);
      }
      scenes.set(id, entry);
      render(entry, this.chemistry, this.theme === "dark");
    },
    linkCamera(source, target) {
      const a = scenes.get(source),
        b = scenes.get(target);
      if (!a || !b || !b.canvas.offsetWidth) return;
      Object.assign(b.cam, { yaw: a.cam.yaw, pitch: a.cam.pitch, zoom: a.cam.zoom });
      render(b, this.chemistry, this.theme === "dark");
    },
    fitMolecule(id, zoom = 0) {
      const entry = scenes.get(id);
      if (!entry) return;
      if (zoom) entry.cam.zoom = Math.max(0.3, Math.min(entry.cam.zoom * zoom, 6));
      else entry.cam = fresh();
      render(entry, this.chemistry, this.theme === "dark");
    },
    rotateStart(id, e) {
      const obj = scenes.get(id);
      if (!obj) return;
      obj.cam.drag = { x: e.clientX, y: e.clientY, start: e.clientX, top: e.clientY };
      e.currentTarget.setPointerCapture?.(e.pointerId);
    },
    rotateView(id, e) {
      const obj = scenes.get(id),
        drag = obj?.cam.drag;
      if (!drag) return;
      obj.cam.yaw += (e.clientX - drag.x) * 0.014;
      obj.cam.pitch -= (e.clientY - drag.y) * 0.014;
      drag.x = e.clientX;
      drag.y = e.clientY;
      render(obj, this.chemistry, this.theme === "dark");
    },
    rotateEnd(id, e) {
      const obj = scenes.get(id),
        drag = obj?.cam.drag;
      if (!drag) return;
      obj.cam.drag = null;
      if (
        (!this.rulers[id] && id !== "trackImage") ||
        e.type === "pointercancel" ||
        Math.hypot(e.clientX - drag.start, e.clientY - drag.top) > 4
      )
        return;
      const rect = obj.canvas.getBoundingClientRect();
      const atom = obj.atoms.find(
        (a) =>
          Math.hypot(a.x - e.clientX + rect.left, a.y - e.clientY + rect.top) <
          Math.max(a.size + 3, 6),
      );
      if (atom && id === "trackImage") this.geoPick(atom.i);
      else if (atom && id === "molImage") this.pickAtom(atom.i);
      else if (atom) {
        const ids = this.rulers[id].ids;
        this.rulerSelect(
          id,
          ids.includes(atom.i)
            ? ids.filter((v) => v !== atom.i)
            : ids.length >= 4
              ? [atom.i]
              : [...ids, atom.i],
        );
      }
    },
    redrawScenes() {
      for (const item of scenes.values())
        if (item.canvas.isConnected && item.canvas.offsetWidth)
          render(item, this.chemistry, this.theme === "dark");
    },
    measureAtoms(points) {
      const [a, b, c, d] = points;
      if (!a || !b) return "";
      const u = diff(a, b);
      if (!c) return unit(u).toFixed(4) + " Å";
      const v = diff(c, b),
        den = unit(u) * unit(v);
      if (!den) return "Undefined";
      if (!d)
        return (
          ((Math.acos(Math.max(-1, Math.min(1, dot(u, v) / den))) * 180) / Math.PI).toFixed(2) + "°"
        );
      const n1 = cross(u, v),
        n2 = cross(diff(d, c), v);
      if (unit(n1) * unit(n2) < 1e-12) return "Undefined";
      return (
        ((Math.atan2(dot(cross(n1, n2), v) / unit(v), dot(n1, n2)) * 180) / Math.PI).toFixed(2) +
        "°"
      );
    },
  };
}

function moleculeWorkbench() {
  return {
    molecule: {
      frames: [],
      index: 0,
      source: "",
      format: "",
      mode: "file",
      smiles: "",
      text: "",
      goal: "energy",
      selected: [],
      labels: false,
      timer: null,
      play: false,
      prior: null,
      changed: false,
      folder: "",
      study: "My-study",
      all: false,
      begin: 0,
      busy: false,
      error: "",
      message: "",
      charge: 0,
      multiplicity: 1,
      output: "",
      revision: 0,
    },
    currentFrame() {
      return this.molecule.frames[this.molecule.index];
    },
    selectedAtoms() {
      const d = this.molecule,
        f = this.currentFrame();
      return f ? d.selected.map((i) => f.symbols[i] + (i + 1)).join(" – ") : "";
    },
    measureSelection() {
      const d = this.molecule,
        f = this.currentFrame();
      if (!f || d.selected.length < 2) return "";
      return this.measureAtoms(d.selected.map((i) => f.positions[i]));
    },
    moleculeElectrons() {
      const f = this.currentFrame();
      if (!f) return 0;
      return (
        f.symbols.reduce((v, s) => v + (this.chemistry.elements[s]?.[0] || 0), 0) -
        this.molecule.charge
      );
    },
    hydrogenNotice:
      "Hydrogens without coordinates are omitted. Check the atom list before continuing.",
    spinNotice() {
      const d = this.molecule,
        n = this.moleculeElectrons(),
        m = d.multiplicity;
      if (!this.currentFrame()) return "";
      return Number.isInteger(d.charge) &&
        Number.isInteger(m) &&
        m > 0 &&
        n >= m - 1 &&
        (n - m + 1) % 2 === 0
        ? n + " electrons · parity consistent"
        : "Check charge and multiplicity for this electron count.";
    },
    frameFormula(frame = this.currentFrame()) {
      if (!frame) return "";
      const counts = new Map();
      for (const atom of frame.symbols) counts.set(atom, (counts.get(atom) || 0) + 1);
      const order = (s) => (!counts.has("C") ? 2 : s === "C" ? 0 : s === "H" ? 1 : 2);
      return [...counts.keys()]
        .sort((a, b) => order(a) - order(b) || a.localeCompare(b))
        .map((s) => s + (counts.get(s) > 1 ? counts.get(s) : ""))
        .join("");
    },
    tableAtoms() {
      const d = this.molecule,
        f = this.currentFrame();
      return f
        ? f.symbols
            .slice(d.begin, d.begin + 12)
            .map((symbol, i) => ({ symbol, idx: i + d.begin, point: f.positions[i + d.begin] }))
        : [];
    },
    stopMolecule() {
      clearTimeout(this.molecule.timer);
      this.molecule.play = false;
    },
    toggleMolecule() {
      const d = this.molecule;
      if (d.play || d.frames.length < 2) {
        this.stopMolecule();
        return;
      }
      d.play = true;
      const advance = () => {
        if (!d.play || this.page !== "molecules") {
          this.stopMolecule();
          return;
        }
        this.selectFrame((d.index + 1) % d.frames.length);
        d.timer = setTimeout(advance, 450);
      };
      advance();
    },
    renderFrame(reset = false) {
      const d = this.molecule;
      this.$nextTick?.(() => {
        if (this.page === "molecules")
          this.drawMolecule("molImage", this.currentFrame(), reset, d.selected, d.labels);
      });
    },
    selectFrame(n, initial = false) {
      const d = this.molecule;
      d.index = Number(n);
      const f = this.currentFrame();
      if (!f) return;
      d.begin = 0;
      d.selected = [];
      d.prior = null;
      d.charge = f.charge ?? 0;
      d.multiplicity = f.multiplicity ?? (this.moleculeElectrons() % 2 === 0 ? 1 : 2);
      this.renderFrame(initial);
    },
    async readMoleculeFile(event) {
      const input = event.target,
        file = input.files?.[0];
      input.value = "";
      if (!file) return;
      if (file.size > 4194304) {
        this.molecule.error = "Choose a structure file up to 4 MiB.";
        return;
      }
      try {
        const contents = await file.text();
        await this.importMolecule(file.name.split(".").pop().toLowerCase(), contents, file.name);
      } catch {
        this.molecule.error = "Cannot read the selected text file.";
      }
    },
    async sampleMolecule() {
      const row = this.library.rows.find((r) => r.id === this.waterReference?.id);
      if (row?.xyz) await this.importMolecule("xyz", row.xyz, row.system);
    },
    acceptFrames(frames, label, format = "") {
      this.rulerReset("molImage");
      const d = this.molecule;
      const formula = frames[0].symbols.join(".");
      const same = frames.every(
        (f) =>
          f.symbols.join(".") === formula &&
          f.charge === frames[0].charge &&
          f.multiplicity === frames[0].multiplicity,
      );
      Object.assign(d, {
        frames,
        source: label,
        format,
        prior: null,
        changed: false,
        output: "",
        message: "",
        error: "",
        all: frames.length > 1 && same,
      });
      this.selectFrame(0, true);
    },
    async importMolecule(format, text, label) {
      const d = this.molecule;
      if (!text.trim() || d.busy || this.page !== "molecules") return;
      this.stopMolecule();
      if (d.changed && !window.confirm("Replace unsaved charge or multiplicity changes?")) return;
      d.busy = true;
      d.error = "";
      d.message = "";
      const request = ++d.revision;
      try {
        const result = await this.privateRequest("molecules", { action: "read", format, text });
        if (d.revision !== request || this.page !== "molecules") return;
        if (!result?.frames?.length) {
          d.error = this.flash || "No usable molecular frames found.";
          return;
        }
        this.acceptFrames(result.frames, label, format);
      } finally {
        d.busy = false;
      }
    },
    pickAtom(index) {
      const d = this.molecule;
      this.stopMolecule();
      d.selected = d.selected.includes(index)
        ? d.selected.filter((v) => v !== index)
        : d.selected.length === 4
          ? [index]
          : [...d.selected, index];
      d.begin = Math.floor(index / 12) * 12;
      this.renderFrame();
    },
    undoState() {
      const d = this.molecule;
      if (!d.prior || d.busy) return;
      this.stopMolecule();
      const { field, original, value, changed } = d.prior;
      this.currentFrame()[field] = original;
      d[field] = value;
      Object.assign(d, { prior: null, changed, error: "", output: "", message: "" });
    },
    editState(field, input) {
      const d = this.molecule,
        value = Number(input.value);
      if (
        !input.value.trim() ||
        !Number.isInteger(value) ||
        value < (field === "charge" ? -999 : 1) ||
        value > 999
      ) {
        input.value = d[field];
        d.error = "Use a whole number for charge and a positive integer for multiplicity.";
        return;
      }
      this.stopMolecule();
      d.prior = {
        field,
        original: this.currentFrame()[field],
        value: d[field],
        changed: d.changed,
      };
      Object.assign(d, { changed: true, error: "", output: "", message: "" });
      d[field] = value;
      this.currentFrame()[field] = value;
    },
    chooseStudyFolder() {
      return this.openBrowse({
        mode: "folder",
        title: "Choose an existing folder on this device",
        onPick: (path) => {
          this.molecule.folder = path;
        },
      });
    },
    async writeMolecule(action) {
      const d = this.molecule,
        f = this.currentFrame(),
        study = action === "study";
      if (!f || d.busy || this.page !== "molecules") return;
      this.stopMolecule();
      d.error = "";
      d.message = "";
      d.output = "";
      if (study && !/^[\p{L}\p{N}][\p{L}\p{N}\u0020._-]{0,95}$/u.test(d.study.trim())) {
        d.error = "Enter one new study folder name without path separators.";
        return;
      }
      const frames = d.all ? d.frames : [f];
      if (
        d.all &&
        frames.some(
          (item) =>
            (item.charge ?? 0) !== d.charge ||
            (item.multiplicity ?? d.multiplicity) !== d.multiplicity,
        )
      ) {
        d.error =
          "Charges or multiplicities differ. Save the current frame only or align their states.";
        return;
      }
      const destination = study
        ? joinPath(d.folder.trim() || "~", d.study.trim())
        : d.folder.trim() || "~";
      const changed = this.savedPath
        ? this.dirty()
        : this.library.starter !== JSON.stringify(this.cfg);
      const title = study
        ? "Create and open a new study at " + destination + "?"
        : "Save a new XYZ file in " + destination + "?";
      const caution =
        study && (changed || this.rawEdit) ? "\nThis replaces the unsaved Builder draft." : "";
      if (
        !window.confirm(
          title +
            "\n" +
            this.poolCount(frames.length, "frame") +
            " · charge " +
            d.charge +
            " · multiplicity " +
            d.multiplicity +
            (frames.some((item) => item.unplaced_hydrogens) ? "\n" + this.hydrogenNotice : "") +
            "\nOnly Cartesian coordinates, elements, charge and multiplicity are copied. No calculation starts." +
            caution,
        )
      )
        return;
      d.busy = true;
      try {
        const reply = await this.privateRequest("molecules", {
          action,
          folder: destination,
          goal: d.goal,
          charge: d.charge,
          multiplicity: d.multiplicity,
          frames: frames.map(({ symbols, positions }) => ({ symbols, positions })),
          confirm: true,
        });
        if (!reply) {
          d.error = this.flash || "Check the selected folder and structure.";
          return;
        }
        if (d.all || d.frames.length === 1) d.changed = false;
        d.prior = null;
        d.output = reply.xyz || reply.path;
        d.message = "Saved · " + d.output;
        if (!study || this.page !== "molecules") return;
        if (await this.loadConfigFrom(reply.path, { reason: "open", force: true })) {
          await this.showPage("builder");
          this.showTab("left", "builder");
          this.showTab("right", "plan");
          this.flash = "Study created. Check the plan, software and charge state before running.";
        }
      } finally {
        d.busy = false;
      }
    },
  };
}

function planCanvas() {
  return {
    graph: {
      open: false,
      source: "",
      target: "",
      record: "",
      scale: 1,
      notice: "",
      adding: false,
      filter: "",
    },
    openGraph() {
      if (this.rawEdit || !this.rolesEnabled()) return;
      Object.assign(this.graph, {
        open: true,
        scale: 1,
        adding: !this.roleNodes().length,
        filter: "",
      });
      this.resetLink();
      this.$nextTick?.(() => {
        const box = this.$refs?.planGraph;
        if (box && !box.open) box.showModal();
        this.centerRole();
      });
    },
    resetLink() {
      Object.assign(this.graph, { source: "", target: "", record: "", notice: "" });
    },
    closeGraph() {
      this.$refs?.planGraph?.close();
      this.graph.open = false;
      this.resetLink();
    },
    graphFocus(id) {
      this.resetLink();
      this.graph.adding = false;
      Object.assign(this.scientific, { selected: id, picking: false, replacing: "", record: "" });
    },
    centerRole() {
      this.$nextTick?.(() =>
        this.$refs?.graphPaper
          ?.querySelector(".cr-node[aria-pressed='true']")
          ?.scrollIntoView({ block: "nearest", inline: "center" }),
      );
    },
    zoomGraph(delta) {
      this.graph.scale = delta === 0 ? 1 : Math.max(0.55, Math.min(1.4, this.graph.scale + delta));
      this.centerRole();
    },
    editOnGraph() {
      const id = this.selectedRole()?.id;
      this.closeGraph();
      if (id) this.selectRole(id);
    },
    graphList() {
      const q = this.graph.filter.trim().toLowerCase();
      return (this.schema.roles?.roles || []).filter(
        (r) => !q || [r.id, r.name, r.kind, r.unit].join(" ").toLowerCase().includes(q),
      );
    },
    graphAdd(code) {
      if (this.rawEdit || this.scientific.busy) return;
      this.scientific.replacing = "";
      this.chooseRole(code);
      this.graphFocus(this.selectedRole()?.id || "");
      this.centerRole();
    },
    graphConnect(id) {
      this.graphFocus(id);
      this.graph.source = id;
      this.graph.notice = "Choose a highlighted destination for this role’s output.";
      if (!this.roleNodes().some((n) => this.graphRecords(n.id).length)) {
        this.graph.notice = "No later role accepts this output. Add a compatible role first.";
      }
    },
    graphRecords(id) {
      const source = this.roleNodes().find((n) => n.id === this.graph.source);
      const target = this.roleNodes().find((n) => n.id === id);
      if (!source || !target) return [];
      const outputs = new Set(this.rolePorts(source.role, "outputs"));
      return this.rolePorts(target.role, "inputs").filter(
        (code) =>
          outputs.has(code) && this.roleSourceOptions(target, code).some((n) => n.id === source.id),
      );
    },
    graphChoose(id) {
      const d = this.graph;
      if (!d.source || d.source === id) {
        this.graphFocus(id);
        return;
      }
      const choices = this.graphRecords(id);
      if (!choices.length) {
        d.notice = "Select a later role with a matching input, or cancel this connection.";
        d.target = "";
        d.record = "";
        return;
      }
      d.target = id;
      d.record = choices[0];
      d.notice = "Choose the record to share. Check the role requirements before running.";
    },
    graphCommit() {
      const d = this.graph;
      if (!this.graphRecords(d.target).includes(d.record) || this.scientific.busy || this.rawEdit)
        return;
      const target = this.roleNodes().find((n) => n.id === d.target);
      const prior = this.roleConnected(target, d.record);
      if (
        prior &&
        prior !== d.source &&
        !window.confirm("Replace the existing source and clear dependent review evidence?")
      )
        return;
      this.wireRole(d.target, d.record, d.source);
      this.graphFocus(d.target);
      this.centerRole();
    },
    graphDisconnect(link) {
      if (this.rawEdit || this.scientific.busy) return;
      if (!window.confirm("Disconnect this record and clear dependent review evidence?")) return;
      this.wireRole(link.target, link.record, "");
      this.graphFocus(link.target);
    },
    graphLinks() {
      const id = this.selectedRole()?.id;
      return (this.activeRolePlan()?.links || []).filter(
        (edge) => edge.target === id || edge.source === id,
      );
    },
    graphLayout() {
      // Rank by actual incoming data. Nodes without links remain independent roots.
      const plan = this.activeRolePlan(),
        rows = [],
        byId = new Map(),
        nodes = [],
        edges = [];
      for (const node of plan?.nodes || []) {
        const parents = plan.links
          .filter((e) => e.target === node.id)
          .map((e) => byId.get(e.source))
          .filter(Boolean);
        const level = parents.reduce((v, n) => Math.max(v, n.level + 1), 0);
        const row = Math.max(rows[level] || 0, parents[0]?.row || 0);
        const item = {
          node,
          level,
          row,
          x: 28 + level * 287,
          y: 32 + row * 164,
          order: nodes.length + 1,
        };
        rows[level] = row + 1;
        byId.set(node.id, item);
        nodes.push(item);
      }
      const lanes = new Map();
      for (const edge of plan?.links || []) {
        const a = byId.get(edge.source),
          b = byId.get(edge.target);
        if (!a || !b || a.order >= b.order) continue;
        const key = a.order + "-" + b.order,
          lane = lanes.get(key) || 0;
        lanes.set(key, lane + 1);
        const x = a.x + 205,
          y = a.y + 57,
          endX = b.x,
          endY = b.y + 57;
        const mid = (x + endX) / 2,
          dy = Math.ceil(lane / 2) * (lane % 2 ? -23 : 23);
        let path =
          "M" +
          x +
          " " +
          y +
          " C" +
          (x + 42) +
          " " +
          y +
          " " +
          (endX - 42) +
          " " +
          endY +
          " " +
          endX +
          " " +
          endY;
        let cy = (y + endY) / 2;
        if (b.level > a.level + 1) {
          cy = Math.min(a.y, b.y) - 18;
          path = "M" + x + " " + y + " h18 V" + cy + " H" + (endX - 18) + " V" + endY + " H" + endX;
        }
        edges.push({ edge, path: path + " m-7 -4 l7 4 -7 4", left: mid - 20, top: cy - 10 + dy });
      }
      return {
        nodes,
        edges,
        width: Math.max(1, rows.length) * 287 - 26,
        height: Math.max(1, ...rows) * 164 + 12,
      };
    },
  };
}

function resultExplorer() {
  return {
    analysis: {
      field: "energy_hartree",
      unit: "kcal",
      series: "all",
      timer: null,
      playing: false,
      baseline: null,
      notice: "",
      point: 0,
    },
    fieldsOfEnergy: [
      { id: "energy_hartree", title: "Electronic energy" },
      { id: "gibbs_hartree", title: "Gibbs energy" },
      { id: "enthalpy_hartree", title: "Enthalpy" },
      { id: "energy_zpe_hartree", title: "With zero-point energy" },
    ],
    seriesIndices() {
      const d = this.analysis,
        s = this.resultStep();
      if (!s) return [];
      if (d.series === "all") return s.observations.map((_, i) => i);
      if (d.series === "selected") return s.selected || [];
      return s.paths?.[Number(d.series)]?.points || [];
    },
    timelineLabel() {
      if (this.analysis.series === "all") return "Observation order";
      if (this.analysis.series === "selected") return "Selection order";
      return "Recorded path order";
    },
    selectSeries(value) {
      const d = this.analysis;
      this.stopSeries();
      d.series = value;
      const list = this.seriesIndices();
      if (!list.length) {
        d.series = "all";
        this.showObservation(this.catalog.rowIndex);
        return;
      }
      this.showObservation(list[0], 0);
    },
    stopSeries() {
      clearTimeout(this.analysis.timer);
      this.analysis.playing = false;
    },
    toggleSeries() {
      const d = this.analysis,
        list = this.seriesIndices();
      if (d.playing || list.length < 2) {
        this.stopSeries();
        return;
      }
      d.playing = true;
      const tick = () => {
        if (!d.playing || this.page !== "results" || !this.resultStep()) {
          this.stopSeries();
          return;
        }
        const i = (d.point + 1) % list.length;
        this.showObservation(list[i], i);
        d.timer = setTimeout(tick, 600);
      };
      tick();
    },
    seekSeries(value) {
      this.stopSeries();
      const offset = Number(value),
        row = this.seriesIndices()[offset];
      if (row != null) this.showObservation(row, offset);
    },
    showObservation(index, offset = null) {
      const d = this.analysis;
      if (offset === null) this.stopSeries();
      this.catalog.rowIndex = Number(index);
      this.catalog.atomStart = 0;
      d.point = offset ?? this.seriesIndices().indexOf(Number(index));
      if (d.point < 0) {
        d.series = "all";
        d.point = Number(index);
      }
      this.paintResult(false);
    },
    readEnergy(step, row) {
      if (
        !row ||
        !step ||
        step.passthrough ||
        row.converged === false ||
        row.terminated_normally === false
      )
        return null;
      const value = row[this.analysis.field];
      return Number.isFinite(value) ? value : null;
    },
    signatureOf(step, row) {
      if (!step || !row) return "";
      const stoichiometry = (row.symbols || [])
        .map((s, i) => s + ":" + (row.isotopes?.[i] || 0))
        .sort();
      return JSON.stringify([
        stoichiometry,
        row.pbc ?? [false, false, false],
        row.cell_angstrom ?? null,
        step.charge,
        step.multiplicity,
        step.engine,
        step.operation,
        step.algorithm,
        step.basis,
        step.xc,
        step.fingerprint,
      ]);
    },
    energySeries() {
      const stage = this.resultStep(),
        d = this.analysis,
        indices = this.seriesIndices();
      const signature = this.signatureOf(stage, this.resultRow());
      let base = Infinity,
        top = -Infinity,
        count = 0;
      const points = indices.map((index) => {
        const row = stage.observations[index];
        const energy = this.readEnergy(stage, row);
        if (energy === null || this.signatureOf(stage, row) !== signature) return null;
        base = Math.min(energy, base);
        top = Math.max(energy, top);
        count++;
        return energy;
      });
      const factor = d.unit === "ha" ? 1 : this.chemistry[d.unit];
      const origin = d.unit === "ha" ? 0 : base;
      const unit = { ha: "Ha", kcal: "kcal/mol", kj: "kJ/mol" }[d.unit];
      const data = points.map((v) => (v === null ? null : (v - origin) * factor));
      return {
        data,
        unit,
        factor,
        count,
        low: count ? (base - origin) * factor : null,
        high: count ? (top - origin) * factor : null,
        value: data[d.point] ?? null,
        omitted: indices.length - count,
      };
    },
    formatEnergy(n) {
      return Number.isFinite(n) ? n.toFixed(this.analysis.unit === "ha" ? 9 : 4) : "Unavailable";
    },
    plotSeries() {
      const canvas = this.$refs?.energyPlot;
      if (!canvas || !canvas.offsetWidth) return;
      const chart = this.energySeries(),
        list = chart.data;
      const w = canvas.offsetWidth,
        h = canvas.offsetHeight,
        dpr = Math.min(
          4,
          Math.sqrt(9_200_000 / (w * h)),
          Math.max(3, window.devicePixelRatio || 1),
        );
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      const ctx = canvas.getContext("2d");
      ctx.scale(dpr, dpr);
      if (!chart.count) return;
      const a = this.analysis,
        range = chart.high - chart.low;
      const sx = (i) => (list.length === 1 ? w / 2 : 16 + (i * (w - 32)) / (list.length - 1));
      const sy = (v) => (!range ? h / 2 : h - 24 - ((h - 46) * (v - chart.low)) / range);
      ctx.lineWidth = 1;
      const dark = this.theme === "dark";
      ctx.strokeStyle = dark ? "#32475b" : "#d8e6ed";
      for (let i = 0; i < 4; i++) {
        const y = 22 + ((h - 46) * i) / 3;
        ctx.beginPath();
        ctx.moveTo(12, y);
        ctx.lineTo(w - 12, y);
        ctx.stroke();
      }
      ctx.beginPath();
      ctx.lineWidth = 2;
      ctx.strokeStyle = dark ? "#6bdfd2" : "#167b80";
      let gap = true;
      list.forEach((v, i) => {
        if (v === null) {
          gap = true;
          return;
        }
        if (gap) ctx.moveTo(sx(i), sy(v));
        else ctx.lineTo(sx(i), sy(v));
        gap = false;
      });
      ctx.stroke();
      list.forEach((v, i) => {
        if (v === null) return;
        ctx.fillStyle = dark ? "#6bdfd2" : "#147c82";
        ctx.beginPath();
        ctx.arc(sx(i), sy(v), list.length > 110 ? 1.2 : 3, 0, Math.PI * 2);
        ctx.fill();
      });
      const x = sx(a.point);
      ctx.beginPath();
      ctx.moveTo(x, 11);
      ctx.lineTo(x, h - 18);
      ctx.lineWidth = 1;
      ctx.strokeStyle = dark ? "#8bcaff" : "#204c77";
      ctx.stroke();
      if (chart.value !== null) {
        ctx.beginPath();
        ctx.arc(x, sy(chart.value), 5, 0, Math.PI * 2);
        ctx.fillStyle = dark ? "#8bcaff" : "#154975";
        ctx.fill();
        ctx.lineWidth = 2;
        ctx.strokeStyle = "#fff";
        ctx.stroke();
      }
      ctx.fillStyle = dark ? "#c9d9ec" : "#466276";
      ctx.font = "11px system-ui";
      ctx.textAlign = "center";
      ctx.fillText("1", sx(0), h - 6);
      if (list.length > 1) ctx.fillText(String(list.length), sx(list.length - 1), h - 6);
    },
    jumpToPoint(event) {
      const box = event.currentTarget.getBoundingClientRect();
      const fraction = Math.min(
        1,
        Math.max(0, (event.clientX - box.left - 16) / Math.max(1, box.width - 32)),
      );
      this.seekSeries(Math.round(fraction * (this.seriesIndices().length - 1)));
    },
    plotGeometry(id, row, reset) {
      if (row?.symbols?.length && row.symbols.length <= 1500) {
        const { symbols, positions_angstrom: positions, bonds } = row;
        const guides =
          bonds ??
          this.seedGuides(
            symbols.map((el, i) => {
              const [x, y, z] = positions[i];
              return { el, x, y, z, radius: this.chemistry.elements[el]?.[1] };
            }),
          );
        this.drawMolecule(id, { symbols, positions, guides, bonds }, reset);
      }
    },
    paintResult(reset = false) {
      if (!this.desktopMode || this.page !== "results") return;
      this.$nextTick?.(() => {
        if (!this.resultRow()) return;
        this.plotGeometry("resultImage", this.resultRow(), reset);
        if (this.analysis.baseline)
          this.plotGeometry("baselineImage", this.analysis.baseline.row, true);
        this.plotSeries();
      });
    },
    pinResult(clear = false) {
      const s = this.resultStep(),
        r = this.resultRow();
      this.stopSeries();
      if (clear) this.analysis.baseline = null;
      else if (s && r) {
        const { observations: _observations, paths: _paths, ...context } = s;
        const details = {
          row: r,
          step: context,
          summary: this.catalog.detail.summary,
          index: this.catalog.rowIndex,
        };
        this.analysis.baseline = JSON.parse(JSON.stringify(details));
      }
      this.paintResult(true);
    },
    resultDifference() {
      const a = this.analysis,
        ref = a.baseline,
        s = this.resultStep(),
        r = this.resultRow();
      if (!ref || !r) return "";
      if (!s.fingerprint || this.signatureOf(s, r) !== this.signatureOf(ref.step, ref.row)) {
        return "Difference withheld. Composition, cell, charge, spin or calculation settings do not match.";
      }
      const current = this.readEnergy(s, r),
        previous = this.readEnergy(ref.step, ref.row);
      if (previous === null || current === null)
        return "Difference unavailable for these observations.";
      const { factor, unit } = this.energySeries();
      return "Current − pinned " + this.formatEnergy((current - previous) * factor) + " " + unit;
    },
    projectedValue(stage, row) {
      const value = this.readEnergy(stage, row);
      return value === null ? "Energy unavailable" : value.toFixed(10) + " Ha";
    },
    async editResultMolecule() {
      const d = this.molecule,
        s = this.resultStep(),
        r = this.resultRow();
      if (!this.desktopMode || !s || !r || d.busy) return;
      if (r.pbc?.some(Boolean) || r.cell_angstrom || r.symbols.length > 1500) {
        this.analysis.notice = "Molecules supports isolated structures up to 1,500 atoms.";
        return;
      }
      if (
        !window.confirm(
          "Copy these coordinates, elements, charge and multiplicity to Molecules? Atom IDs, isotope labels and results stay with the original record." +
            (d.changed ? " Unsaved charge or multiplicity changes will be replaced." : ""),
        )
      )
        return;
      const copy = {
        symbols: r.symbols,
        positions: r.positions_angstrom,
        charge: s.charge,
        multiplicity: s.multiplicity,
      };
      const label = this.catalog.detail.summary.label + " · " + r.structure_id;
      await this.showPage("molecules");
      if (this.page === "molecules") this.acceptFrames([JSON.parse(JSON.stringify(copy))], label);
    },
  };
}

function builder() {
  return {
    ...rolePlanner(),
    ...planCanvas(),
    ...resultExplorer(),
    ...figureStudio(),
    ...desktopStart(),
    ...reactionNetwork(),
    ...orbitalLab(),
    ...catalystScreening(),
    ...guidedTutorials(),
    ...workspaceStudio(),
    ...researchHub(),
    ...(typeof protocolStudio === "function" ? protocolStudio() : {}),
    ...(typeof metalLabStudio === "function" ? metalLabStudio() : {}),
    ...(typeof flowStudio === "function" ? flowStudio() : {}),
    ...(typeof landscapeStudio === "function" ? landscapeStudio() : {}),
    ...(typeof spectroscopyStudio === "function" ? spectroscopyStudio() : {}),
    ...(typeof atomisticStudio === "function" ? atomisticStudio() : {}),
    ...(typeof navigationStudio === "function" ? navigationStudio() : {}),

    ...barrierStudio(),
    ...(typeof modelingStudio === "function" ? modelingStudio() : {}),
    ...(typeof bondingStudio === "function" ? bondingStudio() : {}),
    ...(typeof mechanismStudio === "function" ? mechanismStudio() : {}),
    ...(typeof dynamicsStudio === "function" ? dynamicsStudio() : {}),

    ...pathStudio(),
    ...publicationStudio(),
    ...moleculeScenes(),
    ...moleculeWorkbench(),
    ...jobCenter(),
    ...runMonitor(),
    ...geometryStudio(),
    ...moleculeStudio(),
    ...studyStudio(),
    ...visualStudio(),
    ...cloudCare(),
    ...projectCare(),
    ...desktopTools(),
    ...Object.assign({}, ...(window.chemrefinePanels || []).map((panel) => panel.setup())),
    token: sessionToken(),
    staticMode: false,
    serverHost: "",
    capabilities: null,
    desktopMode: false,
    theme: "light",
    themeNotice: "",
    themeSaving: false,
    setTheme(mode) {
      const dark =
        mode === "dark" ||
        (mode !== "light" && window.matchMedia?.("(prefers-color-scheme: dark)")?.matches);
      this.theme = dark ? "dark" : "light";
      if (globalThis.document?.documentElement) document.documentElement.dataset.theme = this.theme;
    },
    async toggleTheme() {
      this.setTheme(this.theme === "dark" ? "light" : "dark");
      this.themeNotice = "";
      this.$nextTick?.(() => {
        this.redrawScenes();
        this.plotSeries();
      });
      if (!this.desktopMode) {
        storage("localStorage", "setItem", "cr-theme", this.theme);
        return;
      }
      // Native windows use a different port each time. Serialize writes so a slower
      // first response cannot undo the last choice made while switching rapidly.
      if (this.themeSaving) return;
      this.themeSaving = true;
      try {
        let selected;
        do {
          selected = this.theme;
          const saved = await this.api(
            "POST",
            "/api/desktop/theme",
            { theme: selected },
            { quiet: true },
          );
          this.themeNotice = saved?.theme === selected ? "" : "Theme could not be saved.";
        } while (this.theme !== selected);
      } finally {
        this.themeSaving = false;
      }
    },
    workerCatalog: {},
    hostDetails: false,
    supports(feature) {
      return this.capabilities?.[feature] !== false;
    },
    ready: false,
    fatal: "",
    schema: {}, // Alpine evaluates topFields and executableKeys before bootstrap returns.
    cfg: { steps: [] },
    execRows: [],
    stepKeys: [], // stable per-card identity; see rekeySteps()
    fromTemplate: {},
    taskReviews: {},
    methodDrafts: {}, // Unparseable JSON stays on its own card, outside the YAML.
    _uid: 0,
    // One entry per drawn label: its sprite, its texture height, the atom it names, and how
    // far in front of that atom it has to sit to clear the atom's own sphere.
    _atomLabels: [],
    _labelSync: false, // guards the re-entrant show() the view-change callback issues
    _labelViewKey: "", // the camera the labels are currently sized and pushed for
    yamlText: "",
    rawEdit: false,
    // Which panel each column shows. Dotted (`tabs.left`), not two flat scalars, and read
    // through showTab() rather than assigned inline: the asset guards resolve a bare name
    // in an expression only when it is dotted or called, so `x-show="leftTab === 'agent'"`
    // and `@click="leftTab = 'agent'"` would both be checked by nothing at all.
    tabs: { left: "builder", right: "plan" },
    report: null,
    flash: "",
    savedPath: null,
    // The YAML as it stands on disk, set whenever we write or read the file. dirty() is
    // the comparison; without it the agent reload could not tell "adopt this" from
    // "you have unsaved edits I am about to throw away".
    savedText: "",
    savedSource: "", // Original on-disk text before the builder adds defaults.
    // A write the agent made that the form has not taken up, because taking it up would
    // have discarded unsaved edits: { path } until the user answers.
    pendingReload: null,
    runStatus: null,
    executions: { generation: 0, busy: false, report: null, detail: null, message: "" },
    runFailures: null,
    runResults: null,
    resultsStep: "",
    // Which step the four targeted actions act on; "" means all of them. Held on the
    // component rather than read off the <select> at click time so the Run/Resume buttons
    // can say, before they are pressed, that they do not take one.
    runTarget: "",
    _statusTimer: null,
    _statusGen: 0,
    _resultGen: 0,
    statusIssue: "",
    _chatGen: 0,
    _checkGen: 0,
    chat: {
      detail: "",
      msgs: [],
      pending: [],
      decisions: {},
      draft: "",
      busy: false,
      provider: storage("localStorage", "getItem", CHAT_KEYS.provider) || CHAT_DEFAULTS.provider,
      model: storage("localStorage", "getItem", CHAT_KEYS.model) || CHAT_DEFAULTS.model,
      baseUrl: storage("localStorage", "getItem", CHAT_KEYS.baseUrl) || CHAT_DEFAULTS.baseUrl,
      // Deliberately NOT from localStorage, and deliberately not written there either:
      // this is a live credential, and the browser profile outlives the session it was
      // typed for. It lives here for as long as the tab does, and goes out per request.
      apiKey: "",
      // The preflight verdict, in its own state rather than sharing `detail`, which
      // chatAvailability() overwrites unconditionally. Shared, every probe would wipe the
      // check result, and the panel re-probes on each tab switch. `ok: null` is "not
      // checked yet", distinct from a failed check.
      check: { ok: null, findings: [], busy: false },
      // Field shapes per provider, served by /api/agent/availability. Never copied into
      // this file: a second copy of the URLs would beat CHEMREFINE_LLM_BASE_URL.
      presets: {},
    },
    browse: {
      open: false,
      mode: "save",
      title: "",
      path: "",
      parent: "",
      entries: [],
      filename: "input.yaml",
      onPick: null,
      // The typed-path box. Every other path field on this page can be typed or pasted;
      // without this box the modal would be the one place a path can only be walked to,
      // which is a long way to click on a cluster tree whose interesting directory is eight
      // levels down.
      typed: "",
    },
    // The last few workflows opened, newest first. Paths only, never file contents: this
    // is a browser profile, and it outlives the session that wrote to it.
    recents: readRecents(),
    tmpl: { open: false, step: null, path: "", text: "" },
    // `structures` is what /api/structure-list answered for the chosen step: one row per
    // structure, carrying its own mode table. Held here rather than fetched per keystroke
    // so the two combo boxes offer what the step actually holds without a request each.
    viewer: {
      step: "input",
      structureId: "",
      modeIndex: "",
      busy: false,
      note: "",
      structures: [],
      // Off by default: labels on a 60-atom structure are a wall of text, and the pane's
      // first job is to show the molecule. See atomLabel() for what the modes mean.
      labels: "off",
      // Whether a drag is currently over the drop zone — the only feedback a drag gets.
      dragging: false,
    },
    _gl: null, // the 3Dmol viewer instance, once the bundle is in
    _model: null, // the drawn model — labels and the unit cell both attach to it
    _glLib: null, // the in-flight or settled load of the vendored bundle
    _timer: null,

    // Library and compute settings stay outside the editable YAML.
    page: "builder",
    library: {
      rows: [],
      scope: "All",
      paper: "",
      caseId: "",
      matches: [],
      preview: null,
      role: "",
      query: "",
      engine: "",
      category: "",
      selected: "",
      destination: "",
      message: "",
      error: "",
      copying: false,
      starter: "",
    },
    compute: {
      machine: {},
      targets: [],
      clouds: [],
      services: [],
      selected: "",
      busy: false,
      message: "",
      checked: "",
      result: "",
    },
    ssh: { name: "", directory: "", runs: [], plan: null, busy: false, message: "", revision: 0 },
    batch: {
      name: "",
      directory: "",
      partition: "cpu-preempt",
      account: "",
      cpus: 4,
      gpus: 0,
      memory: 8,
      minutes: 15,
      python: "",
      partitions: [],
      checked: "",
      ready: false,
      busy: false,
      plan: null,
      runs: [],
      message: "",
      epoch: 0,
    },
    setupWorker: {
      busy: false,
      name: "",
      message: "",
      extra: "core",
      source: "auto",
      minutes: 60,
      current: null,
      disconnected: false,
    },
    workerPython() {
      return (
        this.slurmProfile()?.worker_python ||
        "~/.local/share/chemrefine/workers/" + this.schema.chemrefine_version + "/bin/python"
      );
    },
    workerExtras() {
      return [
        ...new Set(Object.values(this.schema.engines || {}).flatMap((d) => d.backend_extras || [])),
      ].sort();
    },
    workerMode(machine) {
      const w = this.setupWorker;
      if (w.source !== "auto") return w.source;
      return machine.kind === "cluster" &&
        this.schedulerHost(machine.host) &&
        this.workerOfflineSupported()
        ? "offline"
        : "online";
    },
    workerOfflineSupported() {
      return Object.hasOwn(this.workerCatalog, this.setupWorker.extra);
    },
    workerSourceHint() {
      const selected = this.workerCatalog[this.setupWorker.extra];
      return selected
        ? "Linux x86-64, glibc 2.28+, Python 3.11 or 3.12. Verify and cache " +
            selected.count +
            " wheels (up to " +
            selected.mib +
            " MiB) here, then verify them again on the host. No host internet required."
        : "Choose an engine with a catalog or download on the host.";
    },
    workerLimitOK() {
      const t = Number(this.setupWorker.minutes);
      return Number.isInteger(t) && t >= 1 && t <= 180;
    },
    workerTime() {
      const seconds = this.setupWorker.current?.elapsed || 0;
      return Math.floor(seconds / 60) + "m " + (seconds % 60) + "s";
    },
    workerLog() {
      const events = this.setupWorker.current?.events || [];
      return events
        .filter((e) => e.stage !== "heartbeat")
        .map((e) => e.seconds + "s  " + e.message)
        .join("\n");
    },
    workerProgress() {
      const items = this.setupWorker.current?.events || [];
      const last = items[items.length - 1];
      if (
        last &&
        ["cached", "downloaded", "downloading", "received"].includes(last.stage) &&
        last.total
      ) {
        return Math.floor((100 * last.current) / last.total);
      }
      return null;
    },
    async followWorker(reply) {
      const w = this.setupWorker;
      while (reply) {
        w.current = reply;
        w.name = reply.name;
        w.message = reply.message;
        if (reply.state !== "running") {
          if (reply.state === "complete")
            w.message = "Verified · " + reply.python + ". No job was submitted.";
          return reply;
        }
        await new Promise((resolve) => setTimeout(resolve, 1500));
        reply = await this.privateRequest("worker-status", { attempt: reply.attempt });
      }
      w.disconnected = true;
      w.message =
        (this.flash || "Setup status unavailable.") +
        " Check the latest setup before starting another.";
      return null;
    },
    async latestWorker() {
      const w = this.setupWorker;
      if (!this.desktopMode || this.staticMode || w.busy) return;
      w.busy = true;
      w.disconnected = false;
      try {
        const reply = await this.privateRequest("worker-status", { attempt: "" });
        if (reply) await this.followWorker(reply);
        else {
          w.message = this.flash;
          w.disconnected = true;
        }
      } finally {
        w.busy = false;
      }
    },
    async selectEnvironment(machine, select) {
      const key = select.value;
      select.value = machine.worker_key;
      if (
        !this.desktopMode ||
        this.staticMode ||
        this.setupWorker.busy ||
        this.slurm.busy ||
        this.batch.busy
      )
        return;
      const reply = await this.privateRequest("worker-select", {
        name: machine.name,
        host: machine.host,
        key,
      });
      if (!reply) return;
      this.batch.python = "";
      await this.refreshCompute();
      this.compute.message =
        "Worker selected for future jobs. Existing runs keep their own environment.";
    },
    async installWorker(machine, repair = false) {
      const w = this.setupWorker;
      if (
        this.staticMode ||
        !this.desktopMode ||
        this.page !== "compute" ||
        !machine.host ||
        w.busy ||
        !this.supports("remote") ||
        !this.workerLimitOK()
      )
        return;
      const extra = w.extra,
        mode = this.workerMode(machine),
        minutes = Number(w.minutes);
      if (mode === "offline" && !this.workerOfflineSupported()) return;
      const epoch = this.batch.epoch;
      const source =
        mode === "offline"
          ? "Download verified Linux wheels on this computer and send them over SSH. The host installs offline."
          : "The host will download Python packages from its package index.";
      if (
        !window.confirm(
          (repair ? "Create a separate replacement for ChemRefine " : "Install ChemRefine ") +
            this.schema.chemrefine_version +
            " (" +
            extra +
            ") on " +
            machine.host +
            "? " +
            source +
            " This creates a private worker under ~/.local/share/chemrefine/workers. " +
            "Remote installation limit: " +
            minutes +
            " minutes after upload. No jobs will run.",
        )
      )
        return;
      Object.assign(w, {
        busy: true,
        name: machine.name,
        current: null,
        disconnected: false,
        message: "Starting private worker setup…",
      });
      try {
        const start = await this.privateRequest("worker-start", {
          name: machine.name,
          host: machine.host,
          confirm: true,
          extra,
          mode,
          timeout_minutes: minutes,
          ...(repair ? { repair: true } : {}),
        });
        const reply = await this.followWorker(start);
        if (
          reply?.state === "complete" &&
          reply.python &&
          this.page === "compute" &&
          epoch === this.batch.epoch
        ) {
          machine.worker_python = reply.python;
          if (reply.environment) {
            const opt = reply.environment;
            machine.worker_key = opt.key;
            machine.environments = [
              ...(machine.environments || []).filter((x) => x.key !== opt.key),
              opt,
            ];
          }
        }
        if (
          reply?.state === "complete" &&
          machine.kind === "cluster" &&
          this.page === "compute" &&
          epoch === this.batch.epoch &&
          !this.batch.busy
        ) {
          this.chooseCluster(machine);
          this.batch.python = reply.python;
        }
      } finally {
        w.busy = false;
      }
    },
    waterReference: null,
    desktopBuild: "",
    slurm: {
      water: false,
      scratch: false,
      busy: false,
      operation: "",
      elapsed: 0,
      review: null,
      approvedInput: "",
      repeat: false,
      message: "",
      error: "",
      task: "",
      job: null,
      report: null,
      page: "setup",
      destination: "",
      saved: "",
      watch: "",
      timer: null,
      index: 0,
      disconnected: false,
    },
    slurmProfile() {
      return this.clusterTargets().find((target) => target.name === this.batch.name);
    },
    slurmG2() {
      return this.schedulerHost(this.slurmProfile()?.host);
    },
    slurmStations() {
      return this.sshTargets().filter((target) => target.kind === "ssh");
    },
    slurmStation() {
      return this.slurmStations().find((t) => t.name === this.slurm.destination);
    },
    slurmFolder() {
      return this.openBrowse({
        mode: "folder",
        title: "Choose a workflow or batch folder",
        onPick: (path) => {
          this.slurm.water = false;
          this.batch.directory = path;
          this.resetCluster();
        },
      });
    },
    async slurmShortcut(source) {
      if (this.page !== "compute") await this.showPage("compute");
      if (this.page !== "compute" || this.slurm.busy) return;
      const machine =
        this.slurmProfile() ||
        this.clusterTargets().find((t) => this.schedulerHost(t.host)) ||
        this.clusterTargets()[0];
      if (machine) this.chooseCluster(machine);
      this.resetCluster();
      this.slurm.page = "setup";
      this.slurm.water = source === "water";
      if (this.slurm.water) {
        Object.assign(this.batch, {
          cpus: 4,
          gpus: 0,
          memory: 8,
          minutes: 15,
          python: "",
          partition: "cpu-preempt",
        });
        this.slurm.scratch = true;
      }
      if (source === "saved" && this.savedPath) this.batch.directory = parentDir(this.savedPath);
      this.$nextTick?.(() => this.$refs?.slurmDesk?.scrollIntoView({ block: "start" }));
    },
    slurmSelection() {
      const { directory, ...job } = this.clusterPayload();
      return {
        job,
        directory: this.slurm.water ? "" : directory,
        water: this.slurm.water,
        scratch: this.slurmG2() || this.slurm.scratch,
      };
    },
    slurmPause() {
      const d = this.slurm;
      clearTimeout(d.timer);
      d.timer = null;
      d.watch = "";
    },
    slurmTick(run) {
      const d = this.slurm;
      if (d.watch !== run.run_id) return;
      clearTimeout(d.timer);
      d.timer = setTimeout(() => {
        if (d.watch !== run.run_id) return;
        if (d.busy || this.batch.busy) this.slurmTick(run);
        else this.slurmTask({ action: "collect", run_id: run.run_id });
      }, 20000);
    },
    slurmActive(job) {
      return ["queued", "running", "cancelling"].includes(job?.state);
    },
    slurmCanReview() {
      return (
        !!this.slurmProfile() &&
        !!this.batch.partition.trim() &&
        (this.slurm.water || !!this.batch.directory.trim()) &&
        this.supports("remote") &&
        !this.setupWorker.busy &&
        !this.slurm.busy &&
        !this.batch.busy
      );
    },
    async slurmReview() {
      if (!this.slurmCanReview()) return;
      this.resetCluster();
      this.slurmPause();
      this.slurm.page = "setup";
      const selection = this.slurmSelection();
      this.slurm.approvedInput = JSON.stringify(selection);
      await this.slurmTask({ action: "review", selection });
    },
    slurmCanSubmit() {
      const d = this.slurm;
      return (
        !!d.review &&
        (!d.review.repeat || d.repeat) &&
        this.slurmCanReview() &&
        d.approvedInput === JSON.stringify(this.slurmSelection())
      );
    },
    async slurmSubmit() {
      const d = this.slurm,
        p = d.review;
      if (!this.slurmCanSubmit()) return;
      if (
        !window.confirm(
          "Submit one Slurm job to " +
            p.profile +
            " · " +
            p.partition +
            "?\n" +
            p.cpus +
            " CPUs · " +
            p.gpus +
            " GPUs · " +
            p.memory_gb +
            " GB · " +
            p.minutes +
            " minutes\n" +
            (p.scratch ? "Stage in ~/scratch. " : "Use the worker state folder. ") +
            (p.repeat
              ? "This creates a new run and preserves the completed one."
              : "The verified files will be sent now."),
        )
      )
        return;
      const request = { action: "submit", run_id: p.run_id, confirm: true, repeat: d.repeat };
      d.review = null;
      d.repeat = false;
      d.report = null;
      d.job = null;
      d.index = 0;
      d.page = "jobs";
      await this.slurmTask(request);
    },
    slurmShow(job, collect = false) {
      const d = this.slurm;
      if (d.busy || this.batch.busy) return;
      this.slurmPause();
      this.resetCluster();
      Object.assign(d, { job, report: null, saved: "", destination: "", index: 0, page: "jobs" });
      if (job.state === "complete" && job.result_sha256) return this.slurmReport(0);
      if (collect) {
        d.watch = job.run_id;
        return this.slurmTask({ action: "collect", run_id: job.run_id });
      }
    },
    async slurmJobs() {
      if (this.slurm.busy || this.batch.busy) return;
      this.slurm.page = "jobs";
      this.slurm.review = null;
      await this.clusterAction("runs");
    },
    slurmReport(index) {
      const d = this.slurm;
      if (!d.job || d.busy) return;
      d.index = Number(index);
      d.report = null;
      d.saved = "";
      return this.slurmTask({ action: "report", run_id: d.job.run_id, index: d.index });
    },
    async slurmCancel(job) {
      if (!job?.job_id || this.slurm.busy || this.batch.busy) return;
      this.slurmPause();
      await this.clusterAction("cancel", job);
      this.slurm.job = this.batch.runs.find((r) => r.run_id === job.run_id) || job;
    },
    async slurmSave() {
      const d = this.slurm,
        report = d.report;
      if (!report || d.busy) return;
      await this.openBrowse({
        mode: "folder",
        title: "Save report and steps.csv in a new subfolder",
        onPick: (parent) => {
          if (d.report === report)
            this.slurmTask({
              action: "save",
              run_id: report.run_id,
              index: report.workflow_index,
              parent,
            });
        },
      });
    },
    slurmSend() {
      const d = this.slurm,
        r = d.report,
        t = this.slurmStation();
      if (!r || !t || d.busy) return;
      if (
        !window.confirm(
          "Send only the JSON report and steps.csv for job " +
            r.job_id +
            " to " +
            t.name +
            " (" +
            t.host +
            ")?\nThe destination is ~/ChemRefine-reports/" +
            r.run_id +
            "-" +
            (r.workflow_index + 1) +
            "/. No input files, logs or credentials will be copied.",
        )
      )
        return;
      return this.slurmTask({
        action: "send",
        name: t.name,
        host: t.host,
        confirm: true,
        run_id: r.run_id,
        index: r.workflow_index,
      });
    },
    async slurmTask(body) {
      const d = this.slurm;
      if (d.busy || this.staticMode || !this.desktopMode) return;
      Object.assign(d, {
        busy: true,
        error: "",
        message: "Contacting the desktop…",
        elapsed: 0,
        task: body.action,
      });
      let show = null;
      try {
        let reply = await this.privateRequest("slurm", body);
        while (reply?.busy) {
          d.operation = reply.operation;
          d.message = reply.message;
          d.task = reply.action;
          d.elapsed = reply.elapsed || 0;
          await new Promise((resolve) => setTimeout(resolve, 1500));
          reply = await this.privateRequest("slurm", {
            action: "status",
            operation: reply.operation,
          });
        }
        d.message = "";
        d.disconnected = !reply;
        if (!reply || reply.error) {
          this.slurmPause();
          d.error = reply?.error || this.flash || "The request stopped.";
          if (!reply) d.error += " Reconnect to the last action or open Jobs. Do not submit again.";
          return;
        }
        if (reply.plan) {
          if (
            body.action !== "review" ||
            d.approvedInput !== JSON.stringify(this.slurmSelection())
          ) {
            d.error = "The selection changed. Review the current inputs again.";
            return;
          }
          d.review = reply.plan;
          d.repeat = false;
          this.batch.partitions = reply.plan.partitions || this.batch.partitions;
          this.batch.message = "";
        } else if (reply.job) {
          const job = reply.job;
          d.job = job;
          d.page = "jobs";
          this.batch.runs = [job, ...this.batch.runs.filter((r) => r.run_id !== job.run_id)];
          if (reply.action === "submit") d.watch = job.run_id;
          if (this.slurmActive(job)) this.slurmTick(job);
          else {
            this.slurmPause();
            if (job.state === "complete") show = job;
          }
        } else if (reply.report) {
          d.report = reply.report;
          d.page = "jobs";
          d.job = this.batch.runs.find((r) => r.run_id === reply.report.run_id) || d.job;
        } else if (reply.saved) d.saved = "Saved · " + reply.saved;
        else if (reply.sent) d.saved = "Transfer verified · " + reply.sent;
        else d.message = "No active Slurm request in this session. Open Jobs to reconnect.";
      } finally {
        d.busy = false;
      }
      if (show) await this.slurmReport(0);
    },
    schedulerHost(host) {
      return /^(g2|ganymede2(?:\.(?:circ\.)?utdallas\.edu)?|g2-l-0[12])\.?$/i.test(host || "");
    },
    chooseClusterByName() {
      const target = this.clusterTargets().find((t) => t.name === this.batch.name);
      this.resetCluster(true);
      if (target) this.chooseCluster(target);
    },
    clusterTargets() {
      return this.compute.targets.filter((t) => t.kind === "cluster");
    },
    async g2Preset() {
      if (this.page !== "compute" || this.compute.busy) return;
      this.connection.kind = "cluster";
      const pending = this.connectionChanged();
      Object.assign(this.connection, { name: "Ganymede2", host: "g2", cores: "4", gpus: "" });
      await pending;
      this.$nextTick?.(() => this.$refs?.sshHost?.focus());
    },
    chooseCluster(machine, scroll = true) {
      const b = this.batch;
      if (!machine || b.busy) return;
      this.resetCluster(true);
      Object.assign(b, {
        name: machine.name,
        partition: this.schedulerHost(machine.host) ? "cpu-preempt" : "",
        cpus: Math.min(4, machine.max_cores),
        gpus: 0,
        account: "",
        python: "",
        minutes: 15,
        memory: 8,
      });
      this.slurm.page = "setup";
      this.slurm.scratch = this.schedulerHost(machine.host);
      if (scroll)
        this.$nextTick?.(() =>
          (this.desktopMode ? this.$refs?.slurmDesk : this.$refs?.batchPanel)?.scrollIntoView({
            block: "nearest",
          }),
        );
    },
    resetCluster(connection = false) {
      this.slurm.review = null;
      this.slurm.repeat = false;
      this.slurm.approvedInput = "";
      this.slurm.error = "";
      const b = this.batch;
      b.epoch++;
      b.plan = null;
      b.message = "";
      if (connection) Object.assign(b, { checked: "", ready: false, partitions: [] });
    },
    clusterPayload() {
      const b = this.batch;
      return {
        name: b.name,
        directory: b.directory.trim(),
        partition: b.partition.trim(),
        account: b.account.trim(),
        cpus: Number(b.cpus),
        gpus: Number(b.gpus),
        memory_gb: Number(b.memory),
        minutes: Number(b.minutes),
        python: b.python.trim() || this.workerPython(),
      };
    },
    async clusterAction(action, run = null) {
      const b = this.batch;
      if (this.staticMode || b.busy || this.page !== "compute") return;
      const payload = this.clusterPayload();
      if (!this.supports("remote") && !["plan", "runs"].includes(action)) return;
      const connection = { name: payload.name, python: payload.python };
      const id = JSON.stringify(connection);
      const snapshot = JSON.stringify(payload);
      let request;
      if (action === "check") {
        if (!b.name) return;
        this.resetCluster(true);
        request = connection;
      } else if (action === "plan") {
        if (!b.name || !payload.directory || !payload.partition) return;
        this.resetCluster();
        request = payload;
      } else if (action === "launch") {
        if (!b.ready || b.checked !== id || !b.plan?.approval || b.plan.snapshot !== snapshot)
          return;
        if (
          !window.confirm(
            "Submit one Slurm job to " +
              b.name +
              " on " +
              payload.partition +
              " for up to " +
              payload.minutes +
              " minutes? Only submit trusted workflows.",
          )
        )
          return;
        request = { ...payload, approve: b.plan.approval };
        b.plan = null;
      } else if (action === "recover" || action === "cancel") {
        if (!run?.run_id) return;
        request = { run_id: run.run_id };
        if (action === "cancel") {
          if (
            !run.job_id ||
            !window.confirm(
              "Cancel Slurm job " +
                run.job_id +
                " on " +
                run.profile +
                "? Running work may be lost.",
            )
          )
            return;
          request.confirm = true;
        }
      } else if (action !== "runs") return;
      const epoch = b.epoch;
      b.busy = true;
      b.message = {
        plan: "Reviewing local files…",
        check: "Checking Slurm and worker imports. A cold start can take up to two minutes…",
        launch: "Transferring and submitting once…",
        recover: "Checking Slurm and verifying any completed results…",
        cancel: "Requesting cancellation…",
        runs: "Reading local receipts…",
      }[action];
      try {
        const response = await this.api(
          request ? "POST" : "GET",
          "/api/cluster/" + action,
          request,
        );
        if (epoch !== b.epoch || this.page !== "compute") return;
        if (!response) {
          b.message = this.flash;
          return;
        }
        b.message = "";
        if (action === "check") {
          b.partitions = response.partitions;
          b.ready = response.ready;
          b.checked = id;
          b.message = response.message;
          if (!b.partition && b.partitions.length === 1) b.partition = b.partitions[0];
        } else if (action === "plan") {
          if (snapshot === JSON.stringify(this.clusterPayload()))
            b.plan = { ...response, snapshot };
        } else if (action === "runs") {
          b.runs = response.runs;
          if (!b.runs.length) b.message = "No Slurm runs on this device.";
        } else {
          b.runs = [response, ...b.runs.filter((row) => row.run_id !== response.run_id)];
          b.message =
            response.message ||
            (action === "launch"
              ? "Submission recorded. Use Check and collect to refresh status."
              : "Updated the saved job receipt.");
        }
      } finally {
        b.busy = false;
      }
    },
    sshTargets() {
      return this.compute.targets.filter(
        (t) => t.host && t.kind !== "cluster" && !this.schedulerHost(t.host),
      );
    },
    clearSSH() {
      this.ssh.revision++;
      this.ssh.message = "";
      this.ssh.plan = null;
    },
    sshFromBuilder() {
      if (!this.savedPath) return;
      this.clearSSH();
      this.ssh.directory = parentDir(this.savedPath);
      this.ssh.message = "Review checks files saved to disk. Unsaved edits are excluded.";
    },
    async sshRequest(action, runId) {
      if (!this.supports("remote") && ["launch", "recover"].includes(action)) return;
      const s = this.ssh;
      if (this.staticMode || s.busy || this.page !== "compute") return;
      const name = s.name,
        directory = s.directory.trim();
      let body;
      if (action === "plan") {
        if (!name || !directory) return;
        this.clearSSH();
        body = { name, directory };
      } else if (action === "launch") {
        if (
          !s.plan ||
          s.plan.profile !== name ||
          s.plan.directory !== directory ||
          !s.plan.approval
        )
          return;
        if (
          !window.confirm(
            `Send ${s.plan.files.length} files to ${name} and run ${s.plan.workflows} workflows? Only approve trusted inputs.`,
          )
        )
          return;
        body = { name, directory, approve: s.plan.approval };
        this.clearSSH();
      } else if (action === "recover") body = { run_id: runId };
      const revision = s.revision;
      s.busy = true;
      s.message = action === "plan" ? "Checking local inputs…" : "Reading SSH run records…";
      try {
        const response = await this.api(
          body ? "POST" : "GET",
          body ? `/api/remote/${action}` : "/api/remote",
          body,
        );
        if (s.revision !== revision) return;
        if (!response) {
          s.message = this.flash;
          return;
        }
        s.message = "";
        if (action === "list") s.runs = response.runs;
        else if (action === "plan") s.plan = { ...response, directory };
        else {
          s.runs = [response, ...s.runs.filter((r) => r.run_id !== response.run_id)];
          if (!response.result_sha256)
            s.message =
              "Use Check and collect to retrieve the original run. Do not resubmit if the connection was interrupted.";
        }
      } finally {
        s.busy = false;
      }
    },
    fit: { generation: 0, busy: false, resources: [], message: "" },
    ibm: {
      legacy: false,
      instances: [],
      selected: "",
      busy: false,
      message: "",
      linked: "",
      revision: 0,
    },
    sshSetup: { aliases: [], checked: "", message: "", busy: false, revision: 0 },
    async privateRequest(route, body) {
      if (!this.desktopMode || this.staticMode) return null;
      this.flash = "";
      try {
        const response = await fetch("/api/compute/" + route, {
          method: "POST",
          headers: { "Content-Type": "application/json", "X-ChemRefine-Token": this.token },
          cache: "no-store",
          mode: "same-origin",
          referrerPolicy: "same-origin",
          credentials: "omit",
          redirect: "error",
          body: JSON.stringify(body),
        });
        const reply = await response.json();
        if (response.ok) return reply;
        this.flash = reply.error || "Connection failed. Please try again.";
      } catch {
        this.flash = "Could not reach ChemRefine. Reopen the desktop application and try again.";
      }
      return null;
    },
    resetIBM(keepKey = false) {
      if (!keepKey && this.$refs?.ibmKey) this.$refs.ibmKey.value = "";
      const state = this.ibm;
      Object.assign(state, {
        instances: [],
        selected: "",
        busy: false,
        linked: "",
        message: "",
        revision: state.revision + 1,
      });
      this.compute.message = "";
    },
    chooseIBMMode() {
      this.resetIBM();
      this.ibm.legacy = !this.ibm.legacy;
      this.connection.account = "";
      this.connection.instance = "";
    },
    ibmResult(devices) {
      return devices.length
        ? "Available devices · " + devices.join(", ")
        : "Access verified. This instance has no devices available.";
    },
    async connectIBM() {
      const state = this.ibm;
      if (
        this.page !== "compute" ||
        !this.desktopMode ||
        this.staticMode ||
        state.busy ||
        this.compute.busy ||
        this.connection.kind !== "ibm" ||
        state.legacy
      )
        return;
      const input = this.$refs?.ibmKey;
      if (!input?.value?.trim()) {
        state.message = "Paste your IBM Cloud API key first.";
        return;
      }
      const connecting = state.instances.length > 0;
      const instance = state.selected;
      if (connecting && !state.instances.some((r) => r.crn === instance)) {
        state.message = "Select one instance to connect.";
        return;
      }
      const revision = ++state.revision;
      const name = this.connection.name.trim() || "ibm-quantum";
      state.busy = true;
      state.message = connecting
        ? "Checking device access…"
        : "Finding your IBM Quantum instances…";
      try {
        const reply = connecting
          ? await this.privateRequest("ibm-connect", { name, key: input.value.trim(), instance })
          : await this.privateRequest("ibm-instances", { key: input.value.trim() });
        if (state.revision !== revision) return;
        if (!reply) {
          state.message = this.flash;
          return;
        }
        if (!connecting) {
          state.instances = reply.instances;
          state.selected = reply.instances.length === 1 ? reply.instances[0].crn : "";
          state.message = reply.instances.length
            ? ""
            : "No instances found. Create one in IBM Quantum or check your account permissions.";
          return;
        }
        input.value = "";
        state.instances = [];
        state.selected = "";
        state.linked = name;
        this.connection.name = "";
        state.message = this.ibmResult(reply.backends);
        if (await this.refreshCompute()) {
          this.compute.checked = name;
          this.compute.result = state.message;
        }
      } finally {
        if (state.revision === revision) state.busy = false;
      }
    },
    async openSshSetup() {
      this.connection.kind = "ssh";
      await this.showPage("compute");
      await this.connectionChanged();
      this.$nextTick?.(() => this.$refs?.sshHost?.focus());
    },
    async connectionChanged() {
      this.resetIBM();
      this.ibm.legacy = false;
      this.connection.account = "";
      this.connection.instance = "";
      this.connection.host = "";
      const setup = this.sshSetup;
      const revision = ++setup.revision;
      Object.assign(setup, { checked: "", message: "", aliases: [], busy: false });
      if (this.connection.kind === "elastic") {
        this.connection.kind = "ibm";
        await this.showPage("cloud");
      } else if (this.desktopMode && ["ssh", "cloud", "cluster"].includes(this.connection.kind)) {
        const reply = await this.api("GET", "/api/compute/ssh-aliases", undefined, { quiet: true });
        if (revision === setup.revision) setup.aliases = reply?.aliases || [];
      }
    },
    async testSSH(machine) {
      const setup = this.sshSetup;
      if (this.page !== "compute" || !machine.host || setup.busy || !this.supports("remote"))
        return;
      const revision = ++setup.revision;
      Object.assign(setup, {
        checked: machine.name,
        message: "Checking the SSH login and remote worker…",
        busy: true,
      });
      try {
        const reply = await this.api("POST", "/api/compute/ssh-check", { name: machine.name });
        if (setup.revision !== revision) return;
        setup.message = reply
          ? "SSH verified · ChemRefine " + reply.version + " is ready. Review a folder in SSH runs."
          : this.flash;
        if (reply) {
          this.clearSSH();
          this.ssh.name = machine.name;
        }
      } finally {
        if (revision === setup.revision) setup.busy = false;
      }
    },
    connection: {
      kind: "ibm",
      name: "",
      account: "",
      instance: "",
      host: "",
      cores: "4",
      gpus: "",
    },

    // Pools assign independent workflows to existing profiles. Editing a pool
    // never changes a workflow or gives the placement planner launch authority.
    pools: {
      rows: [],
      runs: [],
      name: "",
      directory: "",
      busy: false,
      message: "",
      formMessage: "",
      plan: null,
      confirmed: false,
      revision: 0,
    },
    poolDraft: {
      name: "",
      members: [{ key: 0, profile: "here", minutes: "15", startup_minutes: "0", hourly_usd: "0" }],
      max_workers: "1",
      max_cpus: "4",
      max_gpus: "0",
      deadline_minutes: "60",
      budget_usd: "0",
      allow_cloud: false,
    },
    poolCount(n, unit) {
      return `${n} ${unit}${n === 1 ? "" : "s"}`;
    },
    poolTargets() {
      return [
        ...this.compute.targets
          .filter((t) => t.kind !== "cluster" && !this.schedulerHost(t.host))
          .map((item) => ({ name: item.name, label: this.targetName(item) })),
        ...this.compute.clouds.map((item) => ({
          name: item.name,
          label: `${item.name} · ${item.provider.toUpperCase()} · ${item.region}`,
        })),
      ];
    },
    poolCloud(name) {
      return this.compute.clouds.some((item) => item.name === name);
    },
    poolUsed(name) {
      return this.poolDraft.members.some((member) => member.profile === name);
    },
    addPoolMember() {
      const available = this.poolTargets().find((item) => !this.poolUsed(item.name));
      if (!available) return;
      this.poolDraft.members.push({
        key: ++this._uid,
        profile: available.name,
        minutes: "15",
        startup_minutes: "0",
        hourly_usd: "0",
      });
    },
    poolDefinition() {
      const draft = this.poolDraft;
      const members = draft.members.map((item) => ({
        profile: item.profile,
        minutes: Number(item.minutes),
        startup_minutes: Number(item.startup_minutes),
        hourly_usd: this.poolCloud(item.profile) ? 0 : Number(item.hourly_usd),
      }));
      const policy = { allow_cloud: draft.allow_cloud };
      for (const k of ["max_workers", "max_cpus", "max_gpus", "deadline_minutes", "budget_usd"])
        policy[k] = Number(draft[k]);
      return { name: draft.name.trim(), members, policy };
    },
    selectedPool() {
      return this.pools.rows.find((pool) => pool.name === this.pools.name);
    },
    clearPoolReview() {
      this.pools.revision++;
      this.pools.plan = null;
      this.pools.confirmed = false;
      this.pools.message = "";
    },
    async updatePools(action = "refresh") {
      const state = this.pools;
      if (state.busy || this.staticMode) return;
      const creating = action === "save";
      const removing = action === "remove";
      if (
        removing &&
        (!this.selectedPool() ||
          !window.confirm(`Remove ${state.name} from saved pools? Existing runs will continue.`))
      )
        return;
      const definition = this.poolDefinition();
      if (
        creating &&
        !definition.policy.allow_cloud &&
        definition.members.some((item) => this.poolCloud(item.profile))
      ) {
        state.formMessage = "Enable cloud use or remove the cloud profile.";
        return;
      }
      this.clearPoolReview();
      state.formMessage = "";
      state.busy = true;
      try {
        if (!creating && !removing) await this.refreshCompute();
        const body = creating ? definition : removing ? { name: state.name } : undefined;
        const reply = await this.api(
          body ? "POST" : "GET",
          removing ? "/api/pools/remove" : "/api/pools",
          body,
        );
        if (!reply) {
          if (creating) state.formMessage = this.flash;
          else state.message = this.flash;
          return;
        }
        state.rows = reply.pools;
        state.runs = reply.runs;
        if (creating) {
          state.name = definition.name;
          this.poolDraft.name = "";
          state.formMessage = "Pool saved. Review a batch before launching.";
        }
        if (!this.selectedPool()) state.name = state.rows[0]?.name || "";
      } finally {
        state.busy = false;
      }
    },
    poolFromBuilder() {
      if (!this.savedPath) return;
      this.clearPoolReview();
      this.pools.directory = parentDir(this.savedPath);
      this.pools.message = "Review uses the folder on disk. Unsaved edits are excluded.";
    },
    async reviewPool() {
      if (!this.supports("pools")) return;
      const state = this.pools;
      if (state.busy || this.staticMode || !this.selectedPool() || !state.directory.trim()) return;
      this.clearPoolReview();
      const { revision, name, directory } = state;
      state.busy = true;
      state.message = "Checking inputs and planning assignments…";
      try {
        const plan = await this.api("POST", "/api/pools/plan", {
          name,
          directory: directory.trim(),
        });
        if (state.revision !== revision || name !== state.name || directory !== state.directory)
          return;
        state.message = plan ? "" : this.flash;
        if (plan) state.plan = { ...plan, requestedDirectory: directory };
      } finally {
        state.busy = false;
      }
    },
    poolActive(run) {
      return ["pending", "running", "recovery_required"].includes(run.state);
    },
    async poolAction(action, run = null) {
      if (!this.supports("pools")) return;
      const state = this.pools;
      if (state.busy || this.staticMode) return;
      let body;
      if (action === "launch") {
        const plan = state.plan;
        if (
          !plan ||
          !state.confirmed ||
          plan.name !== state.name ||
          plan.requestedDirectory !== state.directory ||
          !plan.approval
        )
          return;
        if (
          !window.confirm(
            `Launch ${this.poolCount(plan.workflows, "workflow")} on ${this.poolCount(plan.workers, "worker")} in ${plan.name}? Files may leave this host and charges may exceed the estimate.`,
          )
        )
          return;
        body = { name: plan.name, directory: plan.directory, approve: plan.approval };
      } else {
        if (!["recover", "stop"].includes(action) || !run || !this.poolActive(run)) return;
        if (
          action === "stop" &&
          !window.confirm(
            `Stop new work for ${run.run_id}? Already submitted jobs may finish and incur charges.`,
          )
        )
          return;
        body = { run_id: run.run_id };
      }
      this.clearPoolReview();
      state.busy = true;
      try {
        const result = await this.api("POST", `/api/pools/${action}`, body);
        if (!result) {
          state.message = this.flash;
          return;
        }
        state.runs = [result, ...state.runs.filter((entry) => entry.run_id !== result.run_id)];
        state.message = "Request recorded. Refresh to check progress.";
      } finally {
        state.busy = false;
      }
    },

    // Paid work is separate from ordinary Run. Only reviewing a particular
    // folder and profile can supply a one-time launch approval.
    cloudProviders: [
      {
        id: "aws",
        title: "Amazon Web Services",
        region: "us-east-1",
        identity:
          "Use a dedicated AWS profile on this host. Sign in to your organization’s AWS account and confirm the intended role.",
        setup: "aws configure",
      },
      {
        id: "runpod",
        title: "RunPod",
        region: "US",
        identity:
          "Use the RunPod account configured on this host. Select a country code for GPU workers.",
        setup: "runpod config",
        scope: "catalog:read",
        prefix: "rpa_",
        keyGuide: "https://docs.runpod.io/get-started/api-keys",
      },
      {
        id: "do",
        title: "DigitalOcean",
        region: "nyc3",
        identity:
          "Use a dedicated doctl context on this host. Verify the intended team before launching Droplets.",
        setup: "doctl auth init",
        scope: "regions:read",
        prefix: "dop_v1_",
        keyGuide: "https://docs.digitalocean.com/reference/api/create-personal-access-token/",
      },
      {
        id: "gcp",
        title: "Google Compute Engine",
        region: "us-central1",
        identity:
          "Use this host’s Google Cloud application default credentials. Select a project with Compute Engine enabled.",
        setup: "gcloud init\ngcloud auth application-default login",
      },
      {
        id: "azure",
        title: "Microsoft Azure",
        region: "eastus",
        identity:
          "Use the Azure CLI account on this host. Select the subscription intended for these workers.",
        setup: "az login\naz account set --subscription SUBSCRIPTION",
      },
      {
        id: "oci",
        title: "Oracle Cloud Infrastructure",
        region: "us-ashburn-1",
        identity:
          "Use the OCI profile on this host. Verify its tenancy, compartment and region before launching.",
        setup: "oci setup config",
      },
    ],
    cloudSetup: {
      limits: false,
      remember: false,
      regions: [],
      message: "",
      hostMessage: "",
      hostOK: false,
      busy: false,
      generation: 0,
    },
    clearCloudSetup() {
      const s = this.cloudSetup;
      if (this.$refs?.cloudKey) this.$refs.cloudKey.value = "";
      Object.assign(s, {
        limits: false,
        remember: false,
        regions: [],
        message: "",
        hostMessage: "",
        hostOK: false,
        busy: false,
        generation: s.generation + 1,
      });
    },
    cloudLimits() {
      if (this.cloudSetup.busy || this.cloud.busy) return;
      if (this.$refs?.cloudKey?.value) {
        this.cloudSetup.message = "Check the key or clear the field before continuing.";
        return;
      }
      this.cloudSetup.limits = true;
      this.cloud.formMessage = "";
    },
    async checkCloudAccount(action) {
      const s = this.cloudSetup;
      if (this.page !== "cloud" || !this.desktopMode || this.staticMode || s.busy || s.limits)
        return;
      const vendor = this.currentVendor();
      const host = action === "host";
      if (host ? !this.supports("cloud") : !vendor.scope) return;
      const body = { action, provider: vendor.id };
      if (
        action === "forget" &&
        !window.confirm(
          `Forget the saved ${vendor.title} catalog key on this computer? Profiles and running workers will be kept.`,
        )
      )
        return;
      if (!host) {
        // Keep secrets outside reactive state, profile data and browser storage.
        const input = this.$refs?.cloudKey;
        if (action === "catalog") {
          if (!input?.value) {
            s.message = "Paste a key first or choose Use saved key.";
            return;
          }
          body.key = input.value;
          body.remember = s.remember;
        }
        if (input) input.value = "";
        s.regions = [];
      }
      const generation = ++s.generation;
      const message = host ? "hostMessage" : "message";
      if (host) s.hostOK = false;
      s.busy = true;
      s[message] = action === "forget" ? "Removing saved key…" : "Checking access…";
      try {
        const reply = await this.privateRequest("cloud-connect", body);
        if (
          generation !== s.generation ||
          this.page !== "cloud" ||
          vendor.id !== this.elastic.provider
        )
          return;
        if (!reply) {
          s[message] = this.flash;
        } else if (host) {
          s.hostOK = true;
          s.hostMessage =
            "SkyPilot verified compute access. Check capacity and prices before launch.";
        } else if (action === "forget") {
          s.message = "Catalog key removed from this computer.";
        } else {
          s.regions = reply.regions;
          if (!s.regions.includes(this.elastic.region)) this.elastic.region = "";
          const storage =
            !reply.saved && body.remember
              ? "Could not save the key. Unlock your credential store and retry to remember it."
              : reply.saved
                ? "Using a saved key."
                : "Key used once.";
          s.message = `Catalog access verified. ${s.regions.length} region${s.regions.length === 1 ? "" : "s"}. ${storage}`;
        }
      } finally {
        if (generation === s.generation) s.busy = false;
      }
    },
    elastic: {
      provider: "aws",
      name: "",
      region: "",
      cpus: "4",
      memory_gb: "8",
      gpus: "0",
      accelerator: "",
      image_id: "",
      max_workers: "1",
      max_minutes: "60",
      hourly_usd: "",
      budget_usd: "",
    },
    cloud: {
      name: "",
      workers: "1",
      directory: "",
      plan: null,
      busy: false,
      confirmed: false,
      runs: [],
      refreshId: 0,
      message: "",
      formMessage: "",
      timer: null,
    },
    currentVendor() {
      return this.cloudProviders.find((v) => v.id === this.elastic.provider);
    },
    cloudInstall() {
      return `python -m pip install 'skypilot[${this.elastic.provider}]==0.15.0'`;
    },
    switchProvider() {
      this.clearCloudSetup();
      const gpu = this.elastic.provider === "runpod";
      Object.assign(this.elastic, {
        region: "",
        image_id: "",
        accelerator: "",
        gpus: gpu ? "1" : "0",
        hourly_usd: "",
      });
      this.cloud.formMessage = "";
    },
    selectedCloud() {
      return this.compute.clouds.find((p) => p.name === this.cloud.name);
    },
    cloudLabel(item) {
      const vendor = this.cloudProviders.find((v) => v.id === item.provider);
      return `${item.name} · ${vendor.title} · ${item.region}`;
    },
    cloudShape(item) {
      const gpu = item.gpus ? ` · ${item.gpus} × ${item.accelerator}` : "";
      return `${item.cpus} vCPUs · ${item.memory_gb} GB${gpu} per worker`;
    },
    async openCloud() {
      this.spending.open = false;
      this.clearReview();
      await this.refreshCompute();
      if (!this.selectedCloud()) this.cloud.name = this.compute.clouds[0]?.name || "";
      this.cloud.message = this.compute.message;
      await this.refreshCloudRuns();
    },
    async cloudFromBuilder() {
      if (!this.supports("cloud")) return;
      if (!this.savedPath) return;
      this.cloud.directory = parentDir(this.savedPath);
      this.clearReview();
      await this.showPage("cloud");
      this.cloud.message =
        "Only files saved on disk are included. Review any unsaved edits in Builder first.";
    },
    clearReview() {
      this.cloud.plan = null;
      this.cloud.confirmed = false;
      this.cloud.message = "";
    },
    async saveCloud() {
      if (this.cloud.busy) return;
      this.cloud.busy = true;
      const p = { ...this.elastic, kind: "elastic" };
      for (const k of [
        "cpus",
        "gpus",
        "memory_gb",
        "max_workers",
        "max_minutes",
        "hourly_usd",
        "budget_usd",
      ])
        p[k] = Number(p[k]);
      for (const k of ["accelerator", "image_id"]) p[k] = p[k].trim() || null;
      try {
        if (await this.updateInventory("POST", "/api/compute", p)) {
          this.clearReview();
          this.cloud.name = p.name;
          this.elastic.name = "";
          this.clearCloudSetup();
          this.cloud.formMessage = "Profile saved. Test launch access before starting workers.";
        } else this.cloud.formMessage = this.compute.message;
      } finally {
        this.cloud.busy = false;
      }
    },
    async forgetCloud() {
      const item = this.selectedCloud();
      if (!item || this.cloud.busy) return;
      await this.unlink(item);
      this.clearReview();
      if (!this.selectedCloud()) this.cloud.name = "";
      this.cloud.message = this.compute.message;
    },
    async testCloud() {
      if (!this.supports("cloud")) return;
      if (!this.cloud.name || this.cloud.busy) return;
      this.cloud.busy = true;
      const name = this.cloud.name;
      this.cloud.message = "Checking provider access…";
      try {
        const response = await this.api("POST", "/api/compute/check-cloud", { name });
        if (name === this.cloud.name)
          this.cloud.message = response?.ok
            ? "Compute access verified. Capacity is checked at launch."
            : this.flash;
      } finally {
        this.cloud.busy = false;
      }
    },
    cloudRequest() {
      const { name, directory, workers } = this.cloud;
      return { name, directory: directory.trim(), workers: Number(workers) };
    },
    async reviewCloud() {
      if (!this.supports("cloud")) return;
      if (this.cloud.busy) return;
      const request = this.cloudRequest();
      this.clearReview();
      this.cloud.busy = true;
      this.cloud.message = "Checking inputs…";
      try {
        const plan = await this.api("POST", "/api/compute/plan", request);
        if (JSON.stringify(this.cloudRequest()) !== JSON.stringify(request)) return;
        this.cloud.plan = plan;
        this.cloud.message = plan ? "" : this.flash;
      } finally {
        this.cloud.busy = false;
      }
    },
    async launchCloud() {
      if (!this.supports("cloud")) return;
      const plan = this.cloud.plan;
      if (
        !plan ||
        plan.image_required ||
        this.cloudBlocked() ||
        !this.cloud.confirmed ||
        this.cloud.busy
      )
        return;
      const { profile, directory, workers, approval } = plan;
      if (
        !window.confirm(
          `Launch ${workers} billable workers for ${this.cloudLabel(profile)}? This uploads the reviewed files and may exceed the estimate.`,
        )
      )
        return;
      this.clearReview();
      this.cloud.busy = true;
      this.cloud.message = "Checking access and staging approved inputs…";
      try {
        const run = await this.api("POST", "/api/compute/launch", {
          name: profile.name,
          directory,
          workers,
          approve: approval,
        });
        this.cloud.message = run
          ? `Run ${run.run_id} submitted. Check worker status below.`
          : this.flash;
        await this.refreshCloudRuns();
      } finally {
        this.cloud.busy = false;
      }
    },
    canStopCloud(batch) {
      return batch.workers.some(
        (w) => !["complete", "cancelled", "failed", "refused"].includes(w.state),
      );
    },
    canRecoverCloud(batch) {
      return !batch.stopping && this.canStopCloud(batch);
    },
    cloudProgress(batch) {
      const counts = new Map();
      for (const w of batch.workers) counts.set(w.state, (counts.get(w.state) || 0) + 1);
      const summary = Array.from(counts, ([s, n]) => `${n} ${s.replaceAll("_", " ")}`).join(" · ");
      return counts.has("cleanup_required")
        ? `${summary} · Check SkyPilot and provider billing immediately`
        : summary;
    },
    cloudRecoveryNote(batch) {
      if (batch.stopping) return "";
      const states = new Set(batch.workers.map((w) => w.state));
      if (states.has("transfer_failed"))
        return "Transfer failed. Recover now to retry collection before SkyPilot deletes idle workers. The idle timeout is 10 minutes.";
      if (states.has("recovery_required"))
        return "Monitoring was interrupted. Recover to reconnect to existing workers. SkyPilot may delete idle workers after 10 minutes.";
      if (states.has("cleanup_required"))
        return "Release is unconfirmed. Recover to retry cleanup and verify the workers in your provider console.";
      return "";
    },
    resultName(batch, index, source) {
      const worker = index % batch.count;
      const folder = batch.workers[worker]?.result_dir || String(worker).padStart(3, "0");
      return `${folder}/${String(index).padStart(6, "0")} · ${source}`;
    },
    async refreshCloudRuns() {
      clearTimeout(this.cloud.timer);
      const id = ++this.cloud.refreshId;
      const data = await this.api("GET", "/api/compute/runs");
      if (id !== this.cloud.refreshId) return;
      if (!data) {
        this.cloud.message = this.flash;
        return;
      }
      this.cloud.runs = data.runs;
      if (this.page === "cloud" && data.runs.some((batch) => this.canStopCloud(batch))) {
        this.cloud.timer = setTimeout(() => this.refreshCloudRuns(), 8000);
      }
    },
    async recoverCloud(batch) {
      if (!this.supports("cloud")) return;
      if (this.staticMode || this.cloud.busy || !this.canRecoverCloud(batch)) return;
      this.cloud.busy = true;
      this.cloud.message = "Requesting recovery for existing workers…";
      try {
        const response = await this.api("POST", "/api/compute/recover", { run_id: batch.run_id });
        this.cloud.message = response
          ? "Recovery requested. Check worker status below. No new workers were launched."
          : this.flash;
        await this.refreshCloudRuns();
      } finally {
        this.cloud.busy = false;
      }
    },
    async stopCloud(batch) {
      if (!this.supports("cloud")) return;
      if (
        this.staticMode ||
        !this.canStopCloud(batch) ||
        this.cloud.busy ||
        !window.confirm(
          `Stop and delete workers for ${batch.run_id}? Uncollected results may be lost.`,
        )
      )
        return;
      this.cloud.busy = true;
      try {
        const response = await this.api("POST", "/api/compute/down", {
          run_id: batch.run_id,
          confirm: true,
        });
        this.cloud.message = response
          ? "Stop requested. Watch status until all workers are released."
          : this.flash;
        await this.refreshCloudRuns();
      } finally {
        this.cloud.busy = false;
      }
    },

    // Read-only searches and reviews are separate from the explicit local write.
    catalog: {
      query: "",
      engine: "",
      evidence: "",
      rows: [],
      offset: 0,
      more: false,
      selected: "",
      detail: null,
      stepIndex: 0,
      rowIndex: 0,
      atomStart: 0,
      generation: 0,
      loading: false,
      initialized: false,
      error: "",
      message: "",
      verifying: false,
      integrity: "",
    },
    archive: {
      open: false,
      path: "",
      label: "",
      producer: "",
      review: null,
      revision: 0,
      busy: false,
      confirmed: false,
      message: "",
    },
    clearArchive() {
      this.archive.revision++;
      this.archive.review = null;
      this.archive.confirmed = false;
      this.archive.message = "";
    },
    openArchive(open = true) {
      if (this.staticMode || this.page !== "results" || this.archive.busy) return;
      this.clearArchive();
      this.archive.open = open;
      if (open && this.savedPath) this.archive.path = this.savedPath;
      this.catalog.message = "";
    },
    archiveSource() {
      const a = this.archive;
      return { config_path: a.path.trim(), producer: a.producer.trim(), label: a.label.trim() };
    },
    async catalogPost(operation, body) {
      let error = "Could not reach the local catalog. Check the GUI connection.";
      const data = await this.api("POST", `/api/catalog/${operation}`, body, {
        quiet: true,
        onFailure: (e) => {
          error = e.error || error;
        },
      });
      return { data, error };
    },
    async archiveRun(confirm = false) {
      const a = this.archive;
      if (this.staticMode || this.page !== "results" || !a.open || a.busy) return;
      const source = this.archiveSource();
      if (Object.values(source).some((value) => !value)) return;
      const request = { ...source };
      if (confirm) {
        const review = a.review;
        if (
          !a.confirmed ||
          !review?.approval ||
          !review.summary?.revision ||
          JSON.stringify(source) !== review.source
        )
          return;
        request.revision = review.summary.revision;
        request.approval = review.approval;
      }
      this.clearArchive();
      const revision = a.revision;
      a.busy = true;
      try {
        const { data, error } = await this.catalogPost(confirm ? "archive" : "preview", request);
        if (
          a.revision !== revision ||
          this.page !== "results" ||
          JSON.stringify(source) !== JSON.stringify(this.archiveSource())
        )
          return;
        if (!data) {
          a.message = error;
          return;
        }
        if (!confirm) {
          if (
            data.summary?.label !== source.label ||
            data.summary?.producer !== source.producer ||
            !data.summary?.revision ||
            !data.approval
          ) {
            a.message = "Review did not match this request. Check the entries and try again.";
            return;
          }
          a.review = { ...data, source: JSON.stringify(source) };
          return;
        }
        if (data.revision !== request.revision) {
          a.message = "Could not verify the reply. Refresh the catalog before retrying.";
          return;
        }
        a.open = false;
        a.label = "";
        const state = this.catalog;
        state.query = "";
        state.engine = "";
        state.evidence = "";
        state.message = data.created
          ? "Run archived on this host."
          : "This revision is already archived.";
        await this.searchCatalog(0, data.revision);
      } finally {
        a.busy = false;
      }
    },
    async searchCatalog(offset = 0, preferred = "") {
      if (this.staticMode || this.page !== "results") return;
      const c = this.catalog;
      const generation = ++c.generation;
      c.loading = true;
      c.rows = [];
      if (!preferred) c.message = "";
      c.error = "";
      c.integrity = "";
      this.stopSeries();
      c.detail = null;
      c.selected = "";
      c.more = false;
      c.offset = offset;
      const request = {
        query: c.query.trim(),
        evidence: c.evidence || null,
        engine: c.engine.trim() || null,
        offset,
      };
      const { data, error } = await this.catalogPost("search", request);
      if (this.page !== "results" || generation !== c.generation) return;
      c.loading = false;
      if (!Array.isArray(data?.rows)) {
        c.error = data ? "Unexpected catalog response. Reload the GUI." : error;
        return;
      }
      c.initialized = data.initialized;
      c.rows = data.rows;
      c.more = data.more;
      c.limit = data.limit;
      const first = c.rows.find((row) => row.revision === preferred) || c.rows[0];
      if (first) await this.showResult(first.revision);
    },
    async showResult(revision) {
      const c = this.catalog;
      if (
        this.staticMode ||
        this.page !== "results" ||
        !c.rows.some((row) => row.revision === revision)
      )
        return;
      const generation = ++c.generation;
      c.loading = true;
      c.selected = revision;
      c.error = "";
      this.stopSeries();
      c.detail = null;
      const { data, error } = await this.catalogPost("detail", { revision });
      if (generation !== c.generation || this.page !== "results") return;
      c.loading = false;
      if (data?.summary?.revision !== revision || !Array.isArray(data?.manifest?.steps)) {
        c.error = data ? "Could not verify this revision. Refresh the results." : error;
        return;
      }
      c.detail = data;
      this.selectResultStep(data.manifest.steps.length - 1);
    },
    async verifyCatalog() {
      const c = this.catalog;
      if (this.staticMode || this.page !== "results" || !c.initialized || c.verifying) return;
      c.verifying = true;
      c.integrity = "";
      const generation = c.generation;
      try {
        const { data, error } = await this.catalogPost("verify", {});
        if (this.page !== "results" || generation !== c.generation) return;
        c.integrity = data
          ? `Integrity checked · ${this.poolCount(data.runs, "run")} · ${this.poolCount(data.observations, "observation")} · ${this.poolCount(data.objects, "object")}`
          : error;
      } finally {
        c.verifying = false;
      }
    },
    selectResultStep(index) {
      const c = this.catalog;
      c.stepIndex = Number(index);
      this.stopSeries();
      this.analysis.notice = "";
      c.rowIndex = this.resultStep()?.selected?.[0] ?? 0;
      c.atomStart = 0;
      this.analysis.series = "all";
      this.analysis.point = c.rowIndex;
      this.paintResult(true);
    },
    resultStep() {
      return this.catalog.detail?.manifest.steps[this.catalog.stepIndex];
    },
    resultRow() {
      return this.resultStep()?.observations[this.catalog.rowIndex];
    },
    resultMeasurements() {
      const row = this.resultRow();
      if (!row) return [];
      const fields = [
        ["Energy (Ha)", this.resultValue(row.energy_hartree)],
        ["Gibbs energy (Ha)", row.gibbs_hartree],
        ["Enthalpy (Ha)", row.enthalpy_hartree],
        ["Energy with ZPE (Ha)", row.energy_zpe_hartree],
        ["Converged", this.resultValue(row.converged)],
        ["Normal termination", row.terminated_normally],
        [
          "Imaginary frequencies (cm⁻¹)",
          row.imaginary_freqs?.map((mode) => mode[1]).join(", ") ?? null,
        ],
        ["Parent structure", row.parent_id],
        ["Resolved from", row.resolved_from],
        ["Evaluation ID", row.evaluation_id],
      ];
      return fields.filter(([, value]) => value != null);
    },
    resultEvidence(summary) {
      return summary.evidence === "scientific" ? "Scientific evidence" : "Cache evidence";
    },
    resultSummary(summary) {
      return `${this.poolCount(summary.steps, "step")} · ${this.poolCount(summary.observations, "observation")} · ${this.poolCount(summary.attempts, "attempt")}`;
    },
    resultValue(value) {
      if (value == null) return "Not recorded";
      if (typeof value === "boolean") return value ? "Yes" : "No";
      return String(value);
    },
    atomRows() {
      const row = this.resultRow();
      const start = this.catalog.atomStart;
      return (row?.symbols || []).slice(start, start + 50).map((symbol, i) => {
        const index = i + start;
        return {
          index,
          symbol,
          id: row.atom_ids?.[index],
          source: row.source_rows?.[index],
          xyz: row.positions_angstrom?.[index],
          force: row.forces_ev_per_a?.[index],
        };
      });
    },

    // The browser sends only local selectors. Changes require a separate signed review.
    team: {
      listed: false,
      reader: null,
      submitted: "",
      submittedKind: "",
      lookup: "",
      projects: [],
      project: "",
      identity: "",
      actor: "",
      query: "",
      kind: "",
      records: [],
      offset: 0,
      more: false,
      limit: 25,
      entry: null,
      graph: null,
      step: 0,
      ordinal: 0,
      busy: false,
      generation: 0,
      error: "",
      notice: "",
    },
    draft: { kind: "", members: [], review: null, confirmed: false },
    teamRole() {
      return this.team.projects.find((item) => item.project === this.team.project)?.role;
    },
    teamWrite() {
      return ["owner", "maintainer", "contributor"].includes(this.teamRole());
    },
    canSaveProjectRecord(kind) {
      return (
        kind === "create" ||
        (this.teamWrite() && ["working", "workflow", "result", "dataset"].includes(kind))
      );
    },
    teamActionTitle() {
      return {
        create: "Create a project",
        workflow: "Register a workflow",
        working: "Register a saved role workflow",
        result: "Add a local result",
        dataset: "Assemble a dataset",
      }[this.draft.kind];
    },
    teamConfirmTitle() {
      return {
        create: "Create project",
        workflow: "Save workflow version",
        working: "Save role workflow version",
        result: "Add result",
        dataset: "Save dataset",
      }[this.draft.kind];
    },
    teamConsent() {
      return this.draft.kind === "create"
        ? "Create this project on this host."
        : "Save this version in the local project.";
    },
    teamRevision(ref) {
      return String(ref || "").slice(0, 12);
    },
    teamNode(ref) {
      const node = this.team.graph?.nodes.find((item) => item.revision === ref);
      return node
        ? `${node.title} · ${node.kind === "result" ? this.teamRevision(node.version) : node.version}`
        : this.teamRevision(ref);
    },
    resetTeamReview() {
      this.draft.review = null;
      this.draft.confirmed = false;
      this.team.error = "";
    },
    resetTeamDraft() {
      this.draft = {
        kind: "",
        name: "",
        key: "",
        version: "1.0",
        title: "",
        members: [],
        review: null,
        confirmed: false,
        candidates: [],
        source: "",
        workflow: "",
        workflows: [],
        filter: "",
        offset: 0,
        more: false,
      };
    },
    // A late network reply must not repopulate a switched workspace or approve a new draft.
    stopProjectRead(notice = "") {
      const t = this.team;
      if (!t.reader) return;
      t.generation++;
      const pending = t.reader;
      t.reader = null;
      t.busy = false;
      t.lookup = "";
      t.error = notice;
      pending.abort();
    },
    submitProjectSearch(form, clear = false) {
      const t = this.team;
      if (!form || !t.project || this.page !== "projects" || this.staticMode) return;
      // A pasted value or the WebKit clear control can change a field before x-model.
      // Read the submitted controls as one pair, including empty strings.
      const query = form.elements.namedItem("query"),
        kind = form.elements.namedItem("kind");
      if (clear) {
        query.value = "";
        kind.value = "";
      }
      if (t.reader) {
        if (
          !clear &&
          t.query === query.value &&
          t.submittedKind === kind.value &&
          t.submitted === query.value.trim()
        )
          return;
        this.stopProjectRead();
      }
      if (t.busy) return;
      t.query = query.value;
      t.kind = kind.value;
      return this.searchTeam();
    },
    async teamCall(action, fields = {}, lookup = "") {
      const t = this.team;
      if (this.staticMode || this.page !== "projects" || t.busy) return null;
      const generation = t.generation;
      const reader = lookup ? new AbortController() : null;
      t.reader = reader;
      t.lookup = lookup;
      const deadline = reader
        ? setTimeout(() => {
            if (t.generation === generation && t.reader === reader)
              this.stopProjectRead(
                "Project search timed out. Check the connection and search again.",
              );
          }, 20000)
        : null;
      t.busy = true;
      t.error = "";
      let error = "Could not reach the project. Check the GUI connection.";
      try {
        const local = action.startsWith("/");
        const data = await this.api(
          action === "/api/workflows" ? "GET" : "POST",
          local ? action : `/api/team/${action}`,
          action === "/api/workflows" ? undefined : local ? fields : { ...fields, remote: false },
          {
            quiet: true,
            signal: reader?.signal,
            onFailure: (e) => {
              error = e.error || error;
            },
          },
        );
        if (generation !== t.generation || this.page !== "projects") return null;
        if (!data) t.error = error;
        return data;
      } finally {
        if (deadline !== null) clearTimeout(deadline);
        if (generation === t.generation) {
          t.busy = false;
          t.reader = null;
          t.lookup = "";
        }
      }
    },
    async openProjects(preferred = "") {
      const t = this.team;
      if (this.staticMode || this.page !== "projects" || t.busy) return;
      if (this.draft.members.length && !window.confirm("Discard the current dataset selection?"))
        return;
      this.resetTeamDraft();
      this.resetCare();
      Object.assign(t, {
        projects: [],
        listed: false,
        project: "",
        submitted: "",
        entry: null,
        graph: null,
        records: [],
        identity: "",
        actor: "",
        notice: "",
      });
      const data = await this.teamCall("projects");
      if (!data) return;
      t.projects = data.projects;
      t.identity = data.identity;
      t.actor = data.actor;
      const selected = t.projects.find((item) => item.project === preferred) || t.projects[0];
      if (selected) await this.selectTeam(selected.project);
      else await this.beginTeam("create");
    },
    async selectTeam(name) {
      const t = this.team;
      if (t.busy || !t.projects.some((item) => item.project === name)) return;
      if (this.draft.members.length && !window.confirm("Discard the current dataset selection?"))
        return;
      this.resetTeamDraft();
      this.resetCare();
      Object.assign(t, { project: name, query: "", kind: "", notice: "" });
      await this.searchTeam();
    },
    async searchTeam(offset = 0, revision = "") {
      const t = this.team;
      if (!t.project || t.busy || this.staticMode || this.page !== "projects") return;
      t.entry = null;
      t.graph = null;
      t.listed = false;
      t.records = [];
      t.submitted = t.query.trim();
      t.submittedKind = t.kind;
      t.offset = offset;
      t.more = false;
      const label = t.submitted ? "Searching for “" + t.submitted + "”…" : "Loading versions…";
      const response = await this.teamCall(
        "search",
        {
          project: t.project,
          query: t.submitted,
          kind: t.kind || null,
          offset,
        },
        label,
      );
      if (!response) return;
      if (!Array.isArray(response.records)) {
        t.error = "Invalid project search response. Refresh this project.";
        return;
      }
      Object.assign(t, {
        records: response.records,
        listed: true,
        offset,
        more: response.more,
        limit: response.limit,
      });
      const first = revision || t.records[0]?.revision;
      if (first) await this.showTeamRecord(first);
    },
    noTeamRecords() {
      const t = this.team;
      return !!t.project && t.listed && !t.records.length && !t.entry && !t.busy && !t.error;
    },
    async showTeamRecord(revision) {
      const t = this.team;
      if (!t.project || t.busy || !revision || this.staticMode || this.page !== "projects") return;
      t.graph = null;
      t.entry = null;
      const record = await this.teamCall(
        "get",
        { project: t.project, revision },
        "Loading version details…",
      );
      if (!record) return;
      if (record.summary?.revision !== revision || record.summary.kind !== record.document?.kind) {
        t.error = "Could not verify the selected version. Refresh the project.";
        return;
      }
      t.entry = record;
      t.step = 0;
      t.ordinal = 0;
    },
    async loadTeamGraph() {
      const t = this.team;
      if (!t.entry) return;
      const graph = await this.teamCall("graph", {
        project: t.project,
        revision: t.entry.summary.revision,
      });
      if (graph) t.graph = graph;
    },
    async teamFromLocal(kind) {
      if (this.staticMode) return;
      await this.showPage("projects");
      if (this.teamWrite()) await this.beginTeam(kind);
      else
        this.team.notice =
          "Select or create a project you can edit, then choose the version to add.";
    },
    async beginTeam(kind) {
      const t = this.team;
      if (this.staticMode || this.page !== "projects" || t.busy) return;
      if (kind && !this.canSaveProjectRecord(kind)) return;
      if (this.draft.members.length && !window.confirm("Discard the current dataset selection?"))
        return;
      this.resetTeamDraft();
      t.notice = "";
      t.error = "";
      const d = this.draft;
      d.kind = kind;
      if (kind === "working") d.source = this.savedPath || "";
      if (kind) this.$nextTick?.(() => this.$refs.teamDraft?.scrollIntoView({ block: "nearest" }));
      if (kind === "workflow") {
        const data = await this.teamCall("/api/workflows", undefined);
        if (data) {
          d.candidates = data.workflows;
          d.source = this.chosenWorkflow()?.id || d.candidates[0]?.id || "";
        }
      }
      if (kind === "result") {
        await this.localTeamResults();
        if (d !== this.draft || t.error) return;
        const response = await this.teamCall("search", {
          project: t.project,
          query: "",
          kind: "workflow",
          offset: 0,
        });
        if (response) d.workflows = response.records;
      }
      if (kind === "dataset" && t.entry?.summary.kind !== "result") {
        t.query = "";
        t.kind = "result";
        await this.searchTeam();
      }
    },
    async localTeamResults(offset = 0) {
      const d = this.draft;
      if (d.kind !== "result") return;
      this.resetTeamReview();
      const response = await this.teamCall("/api/catalog/search", {
        query: d.filter.trim(),
        offset,
      });
      if (!response) return;
      const current = this.catalog.detail?.summary;
      if (
        !offset &&
        !d.filter &&
        current &&
        !response.rows.some((row) => row.revision === current.revision)
      )
        response.rows.unshift(current);
      Object.assign(d, {
        candidates: response.rows,
        offset,
        limit: response.limit,
        more: response.more,
      });
      d.source =
        (response.rows.find((row) => row.revision === this.catalog.selected) || response.rows[0])
          ?.revision || "";
    },
    teamStep() {
      return this.team.entry?.document.manifest?.steps[this.team.step];
    },
    addTeamMember() {
      const d = this.draft,
        t = this.team,
        stage = this.teamStep();
      if (d.kind !== "dataset" || !stage || d.members.length >= 1000 || t.busy) return;
      const observation = stage.observations[t.ordinal];
      if (!observation) return;
      this.resetTeamReview();
      const member = {
        result: t.entry.summary.revision,
        step: stage.number,
        ordinal: t.ordinal,
        split: "unspecified",
      };
      const same = d.members.find(
        (m) => m.result === member.result && m.step === member.step && m.ordinal === member.ordinal,
      );
      d.members.push({
        ...member,
        uid: ++this._uid,
        split: same?.split || member.split,
        title: t.entry.summary.title,
        structure: observation.structure_id,
      });
    },
    setTeamSplit(member, split) {
      this.resetTeamReview();
      for (const other of this.draft.members) {
        if (
          member.result === other.result &&
          member.step === other.step &&
          member.ordinal === other.ordinal
        )
          other.split = split;
      }
    },
    moveTeamMember(index, delta) {
      const d = this.draft;
      const dest = index + delta;
      if (!d.members[index] || !d.members[dest] || this.team.busy) return;
      this.resetTeamReview();
      const [member] = d.members.splice(index, 1);
      if (delta) d.members.splice(dest, 0, member);
    },
    teamRequest() {
      const d = this.draft,
        t = this.team;
      const change = { kind: d.kind };
      if (d.kind === "working")
        Object.assign(change, {
          path: d.source.trim(),
          key: d.key.trim(),
          version: d.version.trim(),
          title: d.title.trim(),
        });
      else if (d.kind === "workflow") change.identifier = d.source;
      else if (d.kind === "result")
        Object.assign(change, { revision: d.source, workflow: d.workflow || null });
      else if (d.kind === "dataset")
        Object.assign(change, {
          key: d.key.trim(),
          version: d.version.trim(),
          title: d.title.trim(),
          members: d.members.map(({ result, step, ordinal, split }) => ({
            result,
            step,
            ordinal,
            split,
          })),
        });
      return { project: d.kind === "create" ? d.name.trim() : t.project, change };
    },
    async reviewTeam() {
      const d = this.draft,
        t = this.team;
      if (
        !this.canSaveProjectRecord(d.kind) ||
        t.busy ||
        this.staticMode ||
        this.page !== "projects"
      )
        return;
      this.resetTeamReview();
      const request = this.teamRequest(),
        key = JSON.stringify(request);
      const data = await this.teamCall("review", request);
      if (!data || d !== this.draft || JSON.stringify(this.teamRequest()) !== key) return;
      const review = data.review;
      if (
        !data.approval ||
        review?.kind !== d.kind ||
        review.project !== request.project ||
        review.remote !== false ||
        review.identity !== t.identity ||
        review.actor !== t.actor
      ) {
        t.error = "The destination or account changed. Refresh Projects and review again.";
        return;
      }
      d.review = { ...review, keyString: key, approval: data.approval };
      this.$nextTick?.(() => this.$refs.teamApproval?.scrollIntoView({ block: "nearest" }));
    },
    async confirmTeam() {
      const d = this.draft,
        t = this.team,
        review = d.review;
      if (
        !review ||
        !d.confirmed ||
        !this.canSaveProjectRecord(d.kind) ||
        t.busy ||
        this.staticMode ||
        this.page !== "projects"
      )
        return;
      const request = this.teamRequest();
      if (
        review.keyString !== JSON.stringify(request) ||
        review.remote !== false ||
        review.identity !== t.identity ||
        review.actor !== t.actor
      )
        return;
      this.resetTeamReview();
      const done = await this.teamCall("confirm", { ...request, approval: review.approval });
      if (!done || d !== this.draft) return;
      this.resetTeamDraft();
      if (d.kind === "create") {
        await this.openProjects(request.project);
        return;
      }
      t.kind = "";
      t.query = "";
      t.notice =
        done.created === false
          ? "This version is already in the project."
          : "Version saved to project.";
      if (done.backup_warning) t.notice = done.backup_warning;
      await this.searchTeam(0, done.revision);
    },

    async showPage(page, archive = false) {
      if (this.page === "tools" && page !== "tools" && this.vendorFlow.state.phase !== "idle")
        this.leaveVendor();
      if (
        this.page === "projects" &&
        this.draft.members.length &&
        !window.confirm("Discard the current dataset selection?")
      )
        return;
      this.resetCare();
      this.stopProjectRead();
      this.team.generation++;
      this.team.busy = false;
      this.resetTeamDraft();
      this.catalog.generation++;
      this.catalog.loading = false;
      this.catalog.message = "";
      this.clearArchive();
      this.archive.open = false;
      this.clearSSH();
      this.clearPoolReview();
      this.clearFit();
      this.clearExecutions();
      this.clearCloudSetup();
      this.cloud.refreshId++;
      clearTimeout(this.cloud.timer);
      if (this.page === "compute" && page !== "compute") {
        this.resetCluster(true);
        this.resetIBM();
        this.sshSetup.revision++;
        this.sshSetup.busy = false;
      }
      this.stopJobView();
      this.stopMonitoring();
      this.geoStop();
      this.stopSeries();
      this.stopMolecule();
      this.pathStop();
      this.mechanismStop?.();
      this.landscapeStop?.();
      this.atomisticStop?.();
      this.spectroscopyStop?.();
      this.metalLabStop?.();
      this.flowStop?.();
      this.navigationLeave?.(page);
      this.hubStop();
      if (this.page !== "sessions") this.desk.prior = this.page;
      this.molecule.revision++;
      if (this.page !== page) {
        this.studioLeave();
        if (this.tabs.left === "quantum") this.showTab("left", "builder");
      }
      this.page = page;
      if (this.desktopMode && !this.staticMode && ["home", "sketch", "orbitals"].includes(page))
        this.openWorkbench();
      if (this.desktopMode && typeof window.scrollTo === "function") window.scrollTo(0, 0);
      if (page === "jobs") await this.readJobs();
      if (page === "monitor") await this.openMonitor();
      if (page === "geometry") this.geoPaint();
      if (page === "pathways") await this.pathOpen();
      if (page === "hub") await this.hubOpen?.();
      if (page === "protocols") await this.protocolOpen?.();
      if (page === "metal-lab") await this.metalLabOpen?.();
      if (page === "flow") await this.flowOpen?.();
      if (page === "landscape") await this.landscapeOpen?.();
      if (page === "spectroscopy") await this.spectroscopyOpen?.();
      if (page === "atomistic") await this.atomisticOpen?.();

      if (page === "modeling") await this.modelingOpen?.();
      if (page === "bonding") await this.bondingOpen?.();
      if (page === "mechanisms") await this.mechanismOpen?.();
      if (page === "dynamics") await this.dynamicsOpen?.();

      if (page === "sessions") await this.sessionsOpen();
      if (page === "orbital-lab") await this.orbitalLabOpen();
      if (page === "network") await this.networkOpen();
      if (page === "screening") await this.screeningOpen();
      if (page === "publication") await this.pubOpen();
      if (page === "studies") await this.openStudies();
      if (page === "visuals") this.openVisuals();
      if (page === "tools") await this.toolTask();
      if (page === "projects") await this.openProjects(this.team.project);
      if (page === "results") {
        if (archive) this.openArchive();
        await this.searchCatalog(0, this.catalog.selected);
      }
      if (page === "pools") await this.updatePools();
      if (page === "cloud") await this.openCloud();
      if (page === "compute") {
        await this.refreshCompute();
        if (this.desktopMode && !this.batch.name && this.clusterTargets().length === 1)
          this.chooseCluster(this.clusterTargets()[0], false);
      }
      if (["library", "molecules", "home"].includes(page) && !this.library.rows.length) {
        this.library.error = "Loading workflows…";
        const catalog = await this.api("GET", "/api/workflows");
        this.library.rows = catalog?.workflows || [];
        this.library.error = catalog ? "" : this.flash;
      }
      if (this.page === page && page === "home") await this.homeSnapshot();
      if (this.page === page && page === "molecules") this.renderFrame();
    },
    libraryEngines() {
      return Array.from(new Set(this.library.rows.flatMap((entry) => entry.engines))).sort();
    },
    libraryCategories() {
      return Array.from(new Set(this.library.rows.map((entry) => entry.category))).sort();
    },
    libraryTasks(row) {
      if (row?.step_titles?.length) return row.step_titles;
      if (row?.roles?.length && this.rolesEnabled())
        return row.roles.map((id) => this.roleName(id));
      return (row?.operations || []).map((name) => {
        const engine = this.schema.engines?.[name];
        return taskDescription(engine ? engine.starter_operation || "@template" : name).title;
      });
    },
    librarySequence(row) {
      const tasks = this.libraryTasks(row);
      const output = [];
      for (const title of tasks) {
        if (output.at(-1)?.title === title) output.at(-1).count++;
        else output.push({ title, count: 1 });
      }
      return output
        .map(({ title, count }) => (count === 1 ? title : title + " × " + count))
        .join(" → ");
    },
    publicationGroups() {
      const papers = new Map();
      let tutorials = 0;
      for (const entry of this.library.rows) {
        if (!entry.paper) {
          if (entry.doi) tutorials++;
          continue;
        }
        if (!papers.has(entry.paper))
          papers.set(entry.paper, {
            id: entry.paper,
            title: entry.paper_title,
            publication: entry.publication,
            count: 0,
          });
        papers.get(entry.paper).count++;
      }
      if (tutorials)
        papers.set("tutorials", { id: "tutorials", title: "Original tutorials", count: tutorials });
      return [...papers.values()];
    },
    publicationCases() {
      const { rows, paper } = this.library;
      const cases = new Map();
      const shared = [];
      for (const entry of rows) {
        if (!entry.case || (paper && entry.paper !== paper)) continue;
        if (!cases.has(entry.case))
          cases.set(entry.case, {
            id: entry.case,
            title: entry.case_title,
            paper: entry.paper,
            count: 0,
          });
        cases.get(entry.case).count++;
        shared.push(...(entry.also_in || []));
      }
      // A shared reactant appears in every applicable case but only once in the paper.
      for (const id of shared) if (cases.has(id)) cases.get(id).count++;
      return [...cases.values()];
    },
    publicationSummary() {
      const rows = this.library.rows.filter((entry) => entry.paper);
      return [
        this.poolCount(new Set(rows.map((entry) => entry.paper)).size, "source"),
        this.poolCount(new Set(rows.map((entry) => entry.case)).size, "case"),
        this.poolCount(rows.length, "calculation"),
      ].join(" · ");
    },
    setLibraryScope(scope) {
      if (this.library.scope === scope) return;
      Object.assign(this.library, { scope, paper: "", caseId: "" });
    },
    selectPublication(paper) {
      Object.assign(this.library, { paper, caseId: "" });
    },
    selectPublicationCase(id) {
      const item = this.publicationCases().find((row) => row.id === id);
      if (item) this.library.paper = item.paper;
      this.library.caseId = item?.id || "";
    },
    resetLibraryFilters() {
      Object.assign(this.library, {
        paper: "",
        caseId: "",
        role: "",
        category: "",
        engine: "",
        query: "",
      });
    },
    workflowMatches() {
      const { rows, engine, query, scope, category, paper, caseId, role } = this.library;
      const normalize = (s) => s.normalize("NFKC").toLowerCase().replaceAll("ω", "w");
      const words = normalize(query).trim().split(/\s+/).filter(Boolean);
      const examples = scope === "Paper examples";
      const matches = rows.filter((item) => {
        if (examples) {
          if (!item.doi) return false;
          if (paper && (item.paper || "tutorials") !== paper) return false;
          if (caseId && item.case !== caseId && !item.also_in?.includes(caseId)) return false;
        }
        if (role && !item.roles?.includes(role)) return false;
        if (category && item.category !== category) return false;
        if (engine && !item.engines.includes(engine)) return false;
        if (scope === "CPU only" && item.gpu) return false;
        if (!words.length) return true;
        const { xyz: _xyz, suggested_folder: _folder, ...metadata } = item;
        const text = normalize([...Object.values(metadata), ...this.libraryTasks(item)].join(" "));
        return words.every((word) => text.includes(word));
      });
      // Keep the original DOI tutorials available after the independent reconstructions.
      if (examples && !paper) matches.sort((a, b) => Number(!a.paper) - Number(!b.paper));
      return matches;
    },
    chosenWorkflow(matches = this.workflowMatches()) {
      return matches.find((item) => item.id === this.library.selected) || matches[0];
    },
    selectWorkflow(id) {
      if (this.library.selected !== id)
        Object.assign(this.library, { selected: id, destination: "", message: "" });
    },
    refreshLibrary() {
      // One reactive pass per change, shared by the list and the entire preview.
      const matches = this.workflowMatches();
      const preview = this.chosenWorkflow(matches) || null;
      if (this.library.selected !== (preview?.id || "")) {
        this.selectWorkflow(preview?.id || "");
        this.$refs?.workflowList?.scrollTo?.(0, 0);
      }
      Object.assign(this.library, { matches, preview });
    },
    workflowSoftware(row) {
      return row?.engines?.map((engine) => this.softwareTitle(engine)).join(", ") || "";
    },
    async pickWorkflowParent() {
      const row = this.chosenWorkflow();
      if (!row) return;
      await this.openBrowse({
        mode: "folder",
        title: "Choose a parent folder for the new study",
        onPick: (path) => {
          if (this.chosenWorkflow()?.id !== row.id) return;
          this.library.destination = joinPath(path, row.suggested_folder?.slice(2) || row.id);
          this.library.message = "";
        },
      });
    },
    async copyExample() {
      const row = this.chosenWorkflow();
      const dir = this.library.destination.trim() || row?.suggested_folder;
      if (!row || this.library.copying || !dir) return;
      const changed = this.savedPath
        ? this.dirty()
        : this.library.starter !== JSON.stringify(this.cfg);
      if (
        (changed || this.rawEdit) &&
        !window.confirm("Replace unsaved builder edits with a new copy?")
      )
        return;
      this.library.message = "";
      this.library.copying = true;
      try {
        const result = await this.api(
          "POST",
          "/api/workflows/copy",
          {
            identifier: row.id,
            version: row.version,
            destination: dir,
          },
          {
            quiet: true,
            onFailure: (error) => {
              this.library.message = error.error || "";
            },
          },
        );
        if (!result) {
          this.library.message ||= "Could not reach the application. Reconnect and try again.";
          return;
        }
        if (await this.loadConfigFrom(result.path, { reason: "open", force: true })) {
          this.library.destination = "";
          this.library.rows = []; // Refresh the suggested unused folder on the next visit.
          this.page = "builder";
          this.showTab("left", "builder");
          this.showTab("right", "plan");
          this.flash = "Working copy opened. Review paths, software and templates before running.";
        } else this.library.message = `Copy saved at ${result.path}. ${this.flash}`;
      } finally {
        this.library.copying = false;
      }
    },
    // Display guides only. Use the Geometry viewer's 3D distance criterion before
    // projecting the first frame. These guides never become model bonds or bond orders.
    seedGuides(atoms) {
      const pairs = [];
      for (const [i, a] of atoms.entries()) {
        if (!a.radius) continue;
        for (let j = i + 1; j < atoms.length; j++) {
          const b = atoms[j];
          if (!b.radius) continue;
          const distance = Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
          // The H₃ scans start with H₂ at 0.74–0.76 Å and a distant H atom.
          const limit = a.el === "H" && b.el === "H" ? 0.8 : 1.18 * (a.radius + b.radius);
          if (distance > 0.32 && distance < limit) pairs.push([i, j]);
        }
      }
      return pairs;
    },
    // Prefer a view where spheres do not eclipse one another or hide a bond end-on.
    seedView(points, wide = false) {
      const views = [
        [0.64, -0.93],
        [0.64, 0.93],
        [-0.64, -0.93],
        [-0.64, 0.93],
        [0, 0],
        [0, Math.PI / 2],
        [Math.PI / 2, 0],
      ];
      if (wide) {
        // A few axis-aligned views leave the bridged ring almost end-on.
        // Sample a hemisphere once per Home example, never during a drag.
        const turn = Math.PI * (3 - Math.sqrt(5));
        const samples = 160;
        for (let i = 1; i <= samples; i++) views.push([i * turn, Math.asin(i / samples)]);
      }
      let best = points,
        leastOverlap = Infinity;
      for (const [yaw, pitch] of views) {
        const c = Math.cos(yaw),
          s = Math.sin(yaw),
          u = Math.cos(pitch),
          v = Math.sin(pitch);
        const view = points.map((a) => {
          const t = a.x * s - a.z * c;
          return { ...a, x: a.x * c + a.z * s, y: a.y * u + t * v, z: a.y * v - t * u };
        });
        let overlap = 0;
        for (let i = 1; i < view.length && overlap < leastOverlap; i++) {
          const a = view[i];
          for (let j = 0; j < i; j++) {
            const b = view[j];
            const gap = Math.hypot(a.x - b.x, a.y - b.y) / (a.size + b.size);
            overlap += Math.max(0, 1.5 - gap) ** 2;
          }
        }
        if (overlap < leastOverlap) {
          best = view;
          leastOverlap = overlap;
          if (!overlap) break;
        }
      }
      if (!wide || best.length < 2) return best;
      // Align the long axis with the wide preview by rotating the entire view.
      const cx = best.reduce((sum, p) => sum + p.x, 0) / best.length;
      const cy = best.reduce((sum, p) => sum + p.y, 0) / best.length;
      let xx = 0,
        xy = 0,
        yy = 0;
      for (const p of best) {
        xx += (p.x - cx) ** 2;
        xy += (p.x - cx) * (p.y - cy);
        yy += (p.y - cy) ** 2;
      }
      const angle = Math.atan2(2 * xy, xx - yy) / 2;
      const c = Math.cos(angle),
        s = Math.sin(angle);
      return best.map((p) => ({ ...p, x: p.x * c + p.y * s, y: p.y * c - p.x * s }));
    },
    seedPoints(xyz) {
      if (!xyz) return [];
      const dark = this.theme === "dark";
      const colors = {
        H: "#e7edf3",
        O: "#db5056",
        N: "#457ad7",
        C: dark ? "#829cb6" : "#415970",
        Cl: "#309665",
        P: "#ed923d",
        Fe: "#ad634d",
      };
      const lines = xyz.split("\n");
      const count = Number(lines[0]);
      if (!Number.isInteger(count) || count < 1 || count + 2 > lines.length) return [];
      const points = lines.slice(2, count + 2).map((line) => {
        const [el, ...coords] = line.trim().split(/\s+/);
        const [x, y, z] = coords.map(Number);
        const [, radius, tint] = this.chemistry.elements[el] || [];
        const size = el === "H" ? 0.205 : 0.32;
        return { el, x, y, z, radius, size, color: colors[el] || tint || "#7395ac" };
      });
      return points.every((a) => [a.x, a.y, a.z].every(Number.isFinite)) ? points : [];
    },
    drawSeed(xyz) {
      if (!xyz) return;
      const canvas = this.$refs.seed;
      const ctx = canvas.getContext("2d");
      const { width, height } = canvas;
      ctx.clearRect(0, 0, width, height);
      const dark = this.theme === "dark";
      const points = this.seedPoints(xyz);
      if (!points.length) return;
      const atoms = this.seedView(points);
      const guides = this.seedGuides(points).map(([i, j]) => [atoms[i], atoms[j]]);
      atoms.sort((a, b) => a.z - b.z);
      const bounds = (key) => {
        const values = atoms.map((a) => a[key]);
        const min = Math.min(...values);
        const max = Math.max(...values);
        return [(min + max) / 2, max - min + 1.1];
      };
      // Fit collinear structures to the long axis of the preview without moving atoms.
      if (atoms.length > 1) {
        const dx = atoms[1].x - atoms[0].x;
        const dy = atoms[1].y - atoms[0].y;
        const length = Math.hypot(dx, dy);
        if (
          length > 0 &&
          atoms.every((a) => Math.abs(dx * (a.y - atoms[0].y) - dy * (a.x - atoms[0].x)) < 1e-6)
        ) {
          for (const a of atoms) {
            a.x = (a.x * dx + a.y * dy) / length;
            a.y = 0;
          }
        }
      }
      const [cx, w] = bounds("x");
      const [cy, h] = bounds("y");
      const scale = Math.min((width - 90) / w, (height - 24) / h);
      const px = (a) => width / 2 + (a.x - cx) * scale;
      const py = (a) => height / 2 - (a.y - cy) * scale;
      // Paint short cylinders behind both spheres, so the bond never obscures an atom.
      ctx.lineCap = "round";
      const diameter = Math.max(2.5, 0.14 * scale);
      for (const [a, b] of guides.sort(([a, b], [c, d]) => a.z + b.z - c.z - d.z)) {
        const dx = px(b) - px(a);
        const dy = py(b) - py(a);
        const length = Math.hypot(dx, dy);
        if (length < 1) continue;
        const nx = (dy * diameter) / (2 * length);
        const ny = (-dx * diameter) / (2 * length);
        const shade = ctx.createLinearGradient(px(a) - nx, py(a) - ny, px(a) + nx, py(a) + ny);
        shade.addColorStop(0, dark ? "#7990a9" : "#526e87");
        shade.addColorStop(0.6, dark ? "#d6e8f9" : "#b6cbdc");
        shade.addColorStop(1, dark ? "#90a7bd" : "#607f99");
        ctx.beginPath();
        ctx.moveTo(px(a), py(a));
        ctx.lineTo(px(b), py(b));
        ctx.lineWidth = diameter;
        ctx.strokeStyle = shade;
        ctx.stroke();
      }
      const ball = (a, x, y, r) => {
        const surface = ctx.createRadialGradient(x - r * 0.32, y - r * 0.4, 0, x, y, r);
        surface.addColorStop(0, "#ffffff");
        surface.addColorStop(0.48, a.color);
        surface.addColorStop(1, a.el === "H" ? "#9eb0c4" : "#273f56");
        ctx.fillStyle = surface;
        ctx.beginPath();
        ctx.arc(x, y, r, 0, Math.PI * 2);
        ctx.fill();
      };
      for (const a of atoms) {
        ball(a, px(a), py(a), Math.max(atoms.length <= 8 ? 8 : 2, scale * a.size));
      }
      // Keep a dissociated third atom at its true separation. Add a magnified
      // key when the two remaining spheres hide their entire stick at this scale.
      if (atoms.length === 3 && guides.length === 1) {
        const [a, b] = guides[0];
        const distance = Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
        if (distance * scale >= 16) return;
        const x = width / 2;
        const y = height / 2;
        ctx.save();
        ctx.fillStyle = dark ? "#152739" : "#f7fbff";
        ctx.fillRect(x - 166, y - 87, 332, 174);
        ctx.strokeStyle = dark ? "#94b6ce" : "#7493ac";
        ctx.lineWidth = 2;
        ctx.strokeRect(x - 166, y - 87, 332, 174);
        ctx.lineWidth = 16;
        ctx.beginPath();
        ctx.moveTo(x - 53, y - 21);
        ctx.lineTo(x + 53, y - 21);
        ctx.stroke();
        ball(a, x - 53, y - 21, 36);
        ball(b, x + 53, y - 21, 36);
        ctx.font = "25px system-ui";
        ctx.textAlign = "center";
        ctx.fillStyle = dark ? "#deedff" : "#26465d";
        ctx.fillText(`Detail · ${a.el}–${b.el} · ${distance.toFixed(3)} Å`, x, y + 56);
        ctx.restore();
      }
    },

    // This is a read-only comparison against disk. It cannot select a target,
    // authorize work, or test provider credentials. Forget even in-flight answers
    // when a file, profile, or page changes (including saves to the same path).
    clearFit() {
      this.fit = { generation: this.fit.generation + 1, busy: false, resources: [], message: "" };
    },
    async checkWorkflowFit() {
      if (
        this.staticMode ||
        this.page !== "compute" ||
        !this.savedPath ||
        this.compute.busy ||
        this.fit.busy
      )
        return;
      this.clearFit();
      const { generation } = this.fit;
      const path = this.savedPath;
      this.fit.busy = true;
      let failure = "Could not check the saved workflow. Check the connection and try again.";
      try {
        const report = await this.api(
          "POST",
          "/api/compute/resources",
          { config_path: path },
          {
            quiet: true,
            onFailure: (error) => {
              failure = error.error || failure;
            },
          },
        );
        if (
          this.fit.generation !== generation ||
          this.savedPath !== path ||
          this.page !== "compute"
        )
          return;
        if (!report) this.fit.message = failure;
        else if (report.schema !== "chemrefine.resources/1" || !Array.isArray(report.resources))
          this.fit.message = "Unsupported resource report. Reload the GUI and try again.";
        else if (!report.resources.length) this.fit.message = "No compute targets to compare.";
        else this.fit.resources = report.resources;
      } finally {
        if (this.fit.generation === generation) this.fit.busy = false;
      }
    },
    fitName(resource) {
      if (resource.route === "cloud") return this.cloudLabel(resource);
      if (resource.route === "remote") return `${resource.name} · SSH transfer`;
      return this.targetName(resource);
    },
    fitStatus(status) {
      return (
        { fits: "Fits declared limits", blocked: "Blocked", unknown: "Unknown" }[status] ||
        "Not assessed"
      );
    },
    fitLimits(resource) {
      const gpu = resource.accelerator
        ? `${resource.gpus} × ${resource.accelerator}`
        : (resource.gpus ?? "unknown");
      const memory = resource.memory_gb == null ? "unknown" : `${resource.memory_gb} GB`;
      const unit = resource.route === "cloud" ? " per worker" : "";
      return `CPU ${resource.cpus} · GPU ${gpu} · Memory ${memory}${unit}`;
    },
    fitStep(step) {
      const tasks = step.ntasks === 1 ? "1 task" : `${step.ntasks} tasks`;
      const threads = step.cpus_per_task === 1 ? "1 CPU" : `${step.cpus_per_task} CPUs`;
      const memory = step.memory_mb == null ? "Memory unspecified" : `${step.memory_mb} MB`;
      return `Step ${step.step} · ${step.engine} · ${tasks} × ${threads} · GPU ${step.gpus} · ${memory}`;
    },

    async updateInventory(method, url, body) {
      this.resetCluster(true);
      this.clearSSH();
      if (this.compute.busy) return false;
      this.clearFit();
      this.compute.busy = true;
      this.compute.message = "";
      try {
        const reply = await this.api(method, url, body);
        if (!reply) {
          this.compute.message = this.flash;
          return false;
        }
        const previous = this.setupTargets();
        Object.assign(this.compute, reply, { checked: "", result: "" });
        const machines = this.setupTargets();
        for (const { name, host, kind } of previous) {
          if (machines.some((t) => t.name === name && t.host === host && t.kind === kind)) continue;
          const setup = this.engineSetup;
          setup.targets = setup.targets.filter((n) => n !== name);
          delete setup.sources["host-" + name];
          if (setup.programTarget === name) {
            setup.programTarget = "here";
            this.resetProgramSetup();
          }
        }
        if (this.compute.selected && !reply.targets.some((t) => t.name === this.compute.selected)) {
          this.compute.selected = "";
          this.compute.message =
            "The selected profile was removed. Review dispatch before running.";
        }
        return true;
      } finally {
        this.compute.busy = false;
      }
    },
    async refreshCompute() {
      return this.updateInventory("GET", "/api/compute");
    },
    targetName(machine) {
      const types = {
        local: "Local",
        slurm: "Slurm",
        ssh: "SSH",
        cluster: "Remote Slurm",
        cloud: "Cloud VM",
      };
      return machine.name === "here" ? "This computer" : `${machine.name} · ${types[machine.kind]}`;
    },
    targetSummary(machine) {
      const gpu = machine.max_gpus === null ? "GPU auto" : `${machine.max_gpus} GPU limit`;
      return `${machine.host || this.compute.machine.hostname} · ${machine.max_cores} CPUs · ${gpu}`;
    },
    canSelect(machine) {
      return (
        this.supports("run") &&
        !machine.host &&
        (machine.kind !== "slurm" || (this.supports("slurm") && this.compute.machine.slurm))
      );
    },
    selectCompute(machine) {
      this.compute.selected = this.compute.selected === machine.name ? "" : machine.name;
    },
    async saveConnection() {
      if (this.connection.kind === "ibm" && this.desktopMode && !this.ibm.legacy)
        return this.connectIBM();
      const { name, kind, host, cores, gpus, account, instance } = this.connection;
      const profile = { name: name.trim(), kind };
      if (kind === "ibm")
        Object.assign(profile, { account: account.trim(), instance: instance.trim() });
      else {
        profile.max_cores = Number(cores);
        profile.max_gpus = gpus === "" ? null : Number(gpus);
        if (["ssh", "cloud", "cluster"].includes(kind)) profile.host = host.trim();
        if (kind !== "cluster" && this.schedulerHost(profile.host)) {
          this.compute.message = "Ganymede 2 requires Remote Slurm. Choose Remote Slurm via SSH.";
          return;
        }
      }
      if (await this.updateInventory("POST", "/api/compute", profile)) {
        Object.assign(this.connection, { name: "", account: "", instance: "", host: "" });
        this.compute.message =
          kind === "ibm" ? "Reference saved. Test access to verify it." : "Target saved.";
        if (profile.kind === "cluster") {
          this.chooseCluster(profile);
          this.compute.message =
            "Cluster saved. Check the scheduler and partitions before submitting.";
        } else if (profile.host) {
          this.ssh.name = profile.name;
          this.sshSetup.checked = "";
          this.compute.message = "Target saved. Choose Test connection under Execution targets.";
        }
      }
    },
    async unlink(item) {
      const message =
        item.kind === "ibm"
          ? item.account?.startsWith("desktop-ibm-")
            ? "This also deletes the local key for this profile. Your IBM account stays active."
            : "The IBM SDK will keep the saved account."
          : "Running jobs will continue.";
      if (!window.confirm(`Remove ${item.name}? ${message}`)) return;
      if (await this.updateInventory("DELETE", `/api/compute/${encodeURIComponent(item.name)}`)) {
        if (this.ibm.linked === item.name) this.resetIBM();
        this.sshSetup.revision++;
        this.sshSetup.busy = false;
        this.sshSetup.checked = "";
      }
    },
    async checkService(service) {
      if (this.compute.busy) return;
      this.compute.busy = true;
      this.compute.message = "";
      this.compute.checked = service.name;
      this.compute.result = "Checking access…";
      try {
        const reply = await this.api("POST", "/api/compute/check", { name: service.name });
        this.compute.result = reply ? this.ibmResult(reply.backends) : this.flash;
      } finally {
        this.compute.busy = false;
      }
    },

    // ---------------- boot ----------------
    async init() {
      // One page, three worlds, told apart by how the probe ends. Served by the local
      // Flask app, /api/bootstrap answers 200 (or 401 when the token is stale or the
      // URL lost its query — same server, wrong key). Copied onto the static docs
      // site, the probe still *answers* — the docs host says 404, it never refuses
      // the connection — and only schema.json exists, baked at docs build time. And a
      // bookmark on a dead port gets no answer at all: the fetch throws. The dispatch
      // reads the actual status, because the signals are easy to misread: a 401 read as
      // "no server" would send the local page into playground mode, and a 404 read as
      // "server said no" would hide the published playground behind a stale-token banner.
      let data = null;
      let status = null; // stays null when nothing answered on this origin at all
      let adopted = false; // whether a launched config already went through adopt()
      try {
        const code = new URLSearchParams((window.location.hash || "").slice(1)).get("launch");
        if (code) history.replaceState(null, "", window.location.pathname);
        const probe = await fetch("/api/bootstrap", {
          headers: code ? { "X-ChemRefine-Launch": code } : { "X-ChemRefine-Token": this.token },
          cache: "no-store",
        });
        status = probe.status;
        if (probe.ok) data = await probe.json();
      } catch {
        // Connection refused — a dead port, not the docs copy; handled below.
      }
      this.setTheme(data?.desktop ? data.theme : storage("localStorage", "getItem", "cr-theme"));
      if (status === 401) {
        this.fatal = this.token
          ? "This tab's session token is stale — the server was restarted. Open the " +
            "URL printed by `chemrefine gui` again."
          : "This tab has no session token — it stays with the tab that opened the URL " +
            "`chemrefine gui` printed. Open that exact URL.";
        this.ready = true;
        return;
      }
      if (status === null) {
        this.fatal =
          "No server is answering on this port — the bookmark outlived its session. " +
          "Run `chemrefine gui` and open the URL it prints.";
        this.ready = true;
        return;
      }
      if (data) {
        if (data.session_token) {
          this.token = data.session_token;
          storage("sessionStorage", "setItem", "cr-token", this.token);
        }
        this.capabilities = data.capabilities || null;
        this.desktopMode = !!data.desktop;
        if (data.chemistry) this.chemistry = data.chemistry;
        this.workerCatalog = data.worker_catalog || {};
        this.waterReference = data.water_reference || null;
        this.desktopBuild = data.desktop_build || "";
        if (data.update_checks) this.toolTask();
        if (this.desktopMode) {
          document.addEventListener("click", desktopLink, true);
          document.addEventListener("auxclick", desktopLink, true);
          document.addEventListener("drop", (event) => event.preventDefault(), true);
        }
        if (data.heartbeat)
          setInterval(() => this.api("POST", "/api/desktop/ping", {}, { quiet: true }), 30000);
        this.schema = data.schema;
        this.serverHost = data.host || "";
        if (data.initial) {
          this.savedPath = data.initial.path;
          this.savedSource = data.initial.yaml_text;
          // Through adopt(), like every other route from YAML text to a populated form.
          adopted = await this.adopt(data.initial.yaml_text);
        }
      } else {
        // Any other *answered* status is the static docs copy (its host says 404).
        this.staticMode = true;
        this.flash = "";
        try {
          this.schema = await (await fetch("schema.json")).json();
        } catch {
          this.fatal = "Could not load the schema — reload the page.";
          this.ready = true;
          return;
        }
      }
      if (!adopted) this.refreshForm(); // adopt() has already done this for a loaded config
      if (!this.staticMode) {
        this.refreshCompute();
        if (!data.initial) {
          this.library.starter = JSON.stringify(this.cfg);
          this.showPage(this.desktopMode ? "home" : "library");
        }
      }
      this.ready = true;
      if (this.desktopMode && !this.staticMode)
        this.$nextTick?.(() => {
          this.sessionsInit();
          this.navigationInit?.();
        });
      if (this.savedPath) {
        // A launched config is on disk and the form now mirrors it, so record that —
        // otherwise savedText stays "" and dirty() answers true from the first paint,
        // which would make the agent's very first write arrive as "you have unsaved edits"
        // for a user who has typed nothing at all.
        await this.recordOnDisk();
      } else {
        this.syncYaml();
      }
    },

    seedWorkflowDefaults() {
      // Workflow settings are spelled out in the file, like every shipped example — a
      // config that states its template_dir, charge and max_cores reads as a complete
      // protocol. (Step knobs stay deviation-only: a step listing every default would
      // bury the two lines that matter.) Only fills what the loaded config omits.
      for (const field of this.topFields) {
        if (field.fallback === "" || this.cfg[field.key] !== undefined) continue;
        this.cfg[field.key] =
          field.kind === "number"
            ? field.fallbackNum
            : field.kind === "checkbox"
              ? field.fallback === "true"
              : field.fallback;
      }
    },

    // `quiet` suppresses the flash on a failed request, for a caller whose answer is a
    // convenience rather than the thing the user asked for — the structure lists behind the
    // combo boxes, where "this step has not run yet" is the ordinary case and announcing it
    // on every step change is noise. It never suppresses the null return: the caller still
    // has to cope with not getting an answer. `onFailure` hands a refused request's body to
    // a caller that needs more from it than the flash — the chat reads what is still pending.
    async api(method, url, body, { quiet = false, onFailure, signal } = {}) {
      if (this.staticMode) return this.staticApi(url, body);
      const options = { method, headers: { "X-ChemRefine-Token": this.token } };
      if (signal) options.signal = signal;
      if (body !== undefined) {
        options.headers["Content-Type"] = "application/json";
        options.body = JSON.stringify(body);
      }
      let response;
      try {
        response = await fetch(url, options);
      } catch {
        if (!quiet) {
          this.flash = "the ChemRefine server is unreachable — is `chemrefine gui` still running?";
        }
        return null;
      }
      const data = await response.json().catch(() => ({}));
      if (!response.ok) {
        if (!quiet) this.flash = data.error || `${response.status} error`;
        if (onFailure) onFailure(data);
        return null;
      }
      return data;
    },

    staticApi(url, body) {
      // The playground's stand-ins. YAML runs on vendored js-yaml here ONLY — the
      // local GUI keeps emission server-side, the system's single implementation.
      if (url === "/api/yaml") {
        // Ordered the way the server's _canonical_order orders: jsyaml writes keys in
        // click order, and a fresh session's cfg leads with `steps`.
        const ordered = canonicalConfigOrder(body.config, this.schema);
        return { yaml_text: jsyaml.dump(ordered, { noRefs: true }) };
      }
      if (url === "/api/parse") {
        try {
          const config = jsyaml.load(body.yaml_text);
          if (!config || typeof config !== "object" || Array.isArray(config)) {
            this.flash = "config is not a YAML mapping";
            return null;
          }
          return { config };
        } catch (err) {
          this.flash = `malformed YAML: ${err.message}`;
          return null;
        }
      }
      this.flash = "not available in the online playground — pip install chemrefine[gui]";
      return null;
    },

    withSteps(config) {
      // `steps:` written but empty parses as null, and a half-typed raw edit can leave
      // a scalar there; either one would make every later cfg.steps.map/length throw
      // and blank the builder for good. The *entries* get the same guard: a mid-edit
      // `- ` parses as a null entry, whose card would render broken and whose
      // renumber() (`null.step = i + 1`) would throw on every remove/move, desyncing
      // the panes.
      const merged = { steps: [], ...config };
      if (!Array.isArray(merged.steps)) merged.steps = [];
      merged.steps = merged.steps.filter((s) => s && typeof s === "object" && !Array.isArray(s));
      return merged;
    },

    // ---------------- schema-derived field lists ----------------
    setStudyInput(value) {
      this.setTop(
        this.topFields.find((field) => field.key === "input"),
        value,
      );
    },
    get topFields() {
      if (!this.schema) return [];
      // Presentation order only (the emitted YAML uses the schema's canonical order):
      // where things live, what the molecule is, what resources it gets, how it runs.
      const curated = [
        "input",
        "template_dir",
        "output_dir",
        "scratch_dir",
        "charge",
        "multiplicity",
        "max_cores",
        "max_gpus",
        "job_timeout_seconds",
        "dispatch",
        "slurm_template",
        "slurm_array",
      ];
      const rank = Object.fromEntries(curated.map((key, i) => [key, i]));
      return fieldSpecs(this.schema.config, ["steps", "executables", "role_plan"]).sort(
        (a, b) => (rank[a.key] ?? 99) - (rank[b.key] ?? 99),
      );
    },
    // The task is the operation already carried in YAML. Only the unresolved
    // "use template" choice needs transient state while software is unassigned.
    taskKey(step, index) {
      if (step.operation) return operationKey(step.operation);
      if (!step.engine) return this.fromTemplate[this.stepKeys[index]] ? "@template" : "";
      const descriptor = this.descriptorFor(step);
      if (descriptor?.capabilities?.includes("artifact") && descriptor.starter_operation)
        return descriptor.starter_operation;
      const defaults = Object.entries(descriptor?.operation_profiles || {});
      return defaults.find(([, profile]) => profile.default)?.[0] || "@template";
    },
    taskChoices(step, index) {
      const codes = new Set(this.schema.operations || []);
      for (const d of Object.values(this.schema.engines || {})) {
        for (const op of d.operations || []) codes.add(op);
        if (d.starter_operation) codes.add(d.starter_operation);
      }
      const current = this.taskKey(step, index);
      if (current) codes.add(current);
      codes.add("@template");
      const order = new Set([...Object.keys(TASK_DESCRIPTIONS), ...codes]);
      return Array.from(order).filter((code) => codes.has(code));
    },
    canImplement(engine, task) {
      const descriptor = this.schema.engines?.[foldEngineName(engine)];
      return (
        !!descriptor &&
        (task === "@template" ||
          descriptor.operations?.includes(task) ||
          descriptor.starter_operation === task)
      );
    },
    choicesForTask(step, index) {
      const task = this.taskKey(step, index);
      if (!task) return [];
      // Include a saved selection even when a plugin is missing or the input
      // uses a custom script label. Never silently substitute the first match.
      return this.engineNamesFor(step).filter(
        (engine) =>
          foldEngineName(engine) === foldEngineName(step.engine) || this.canImplement(engine, task),
      );
    },
    taskDetails(step, index) {
      return taskDescription(this.taskKey(step, index));
    },
    softwareTitle(engine) {
      const descriptor = this.schema.engines?.[foldEngineName(engine)];
      if (!descriptor) return engine ? engine + " (unavailable)" : "Choose software";
      const label = descriptor.label;
      if (!label) return engine;
      const sameName =
        label.toLowerCase().replaceAll("-", "") === engine.toLowerCase().replaceAll("-", "");
      return sameName ? label : label + " · " + engine;
    },
    taskHelp(step, index) {
      if (!step.engine)
        return "Select software for this task. Check its availability on the worker before running.";
      const descriptor = this.descriptorFor(step);
      if (!descriptor)
        return "This software is absent from the registry. Choose an available implementation.";
      const task = this.taskKey(step, index);
      if (task === "@template")
        return "The template or software default determines this calculation.";
      if (!descriptor.operations?.length)
        return "The template defines the calculation. The task name serves as a label.";
      if (!this.canImplement(step.engine, task))
        return "This software does not declare the selected task. Review the saved operation.";
      if (descriptor.template_driven)
        return "Check that your template requests this calculation before running.";
      return "Choose a method and review its inputs below.";
    },
    chooseTask(index, task) {
      const step = this.cfg.steps[index];
      const key = this.stepKeys[index];
      if (task === this.taskKey(step, index)) return;
      if (step.engine && !this.canImplement(step.engine, task)) delete step.engine;
      if (task === "@template") {
        delete step.operation;
        this.fromTemplate[key] = true;
      } else {
        step.operation = task;
        delete this.fromTemplate[key];
      }
      if (step.options || step.template || step.nms || this.savedPath) this.taskReviews[key] = true;
      this.syncYaml();
    },
    resetTaskSettings(index) {
      if (
        !window.confirm(
          "Clear the template override, software options and mode sampling for this step? Template files on disk will be kept.",
        )
      )
        return;
      const step = this.cfg.steps[index];
      delete step.template;
      delete step.options;
      delete step.nms;
      delete this.methodDrafts[this.stepKeys[index]];
      this.syncYaml();
    },
    reviewTask(index) {
      this.showTab("left", "builder");
      this.$nextTick(() => {
        const card = document.getElementById("task-" + this.stepKeys[index]);
        if (!card) return;
        card.open = true;
        card.scrollIntoView({ block: "start" });
        card.querySelector("select")?.focus({ preventScroll: true });
      });
    },
    planSelection(step) {
      const sample = step.sample;
      if (!sample) return "";
      const method = {
        min: "Lowest energies",
        max: "Highest energies",
        boltzmann: "Boltzmann selection",
      };
      const rule = method[sample.method] || sample.method || "Selection";
      if (sample.count != null) return rule + " · " + this.poolCount(sample.count, "structure");
      if (sample.percent_cumulative != null) return rule + " · " + sample.percent_cumulative + "%";
      return rule;
    },
    descriptorFor(step) {
      // The step's engine as the config reads it — `engine:` in any case — so a step
      // naming an engine in capitals gets that engine's operations, fields and template, as
      // the loader and the run give it. Every lookup of a step's engine goes through here.
      const descriptor = this.schema.engines?.[foldEngineName(step.engine)];
      const profiles = descriptor?.operation_profiles;
      if (!profiles) return descriptor;
      const operation = String(step.operation ?? "")
        .toLowerCase()
        .replaceAll("+", "_");
      const profile = operation
        ? profiles[operation]
        : Object.values(profiles).find((item) => item.default);
      if (!profile) return descriptor;
      return {
        ...descriptor,
        ...profile,
        template_suffix: profile.template_driven ? descriptor.template_suffix : null,
      };
    },
    methodName(step) {
      const value = step.options?.algorithm;
      return value?.name ?? value ?? "";
    },
    setMethod(index, name) {
      const step = this.cfg.steps[index];
      delete this.methodDrafts[this.stepKeys[index]];
      const options = { ...step.options };
      const existing = options.algorithm?.options;
      if (!name) delete options.algorithm;
      else options.algorithm = existing ? { name, options: existing } : name;
      this.setStep(index, "options", options);
    },
    setMethodOptions(index, raw) {
      const step = this.cfg.steps[index];
      const name = this.methodName(step);
      const key = this.stepKeys[index];
      this.report = null;
      try {
        const settings = JSON.parse(raw.trim() || "{}");
        if (!settings || Array.isArray(settings) || typeof settings !== "object") {
          throw new Error("Expected a JSON object");
        }
        const algorithm = Object.keys(settings).length ? { name, options: settings } : name;
        if (this.flash === this.methodDrafts[key]?.message) this.flash = "";
        delete this.methodDrafts[key];
        this.setStep(index, "options", { ...step.options, algorithm });
      } catch (error) {
        this.flash = `Invalid algorithm options: ${error.message}`;
        this.methodDrafts[key] = { raw, message: this.flash };
      }
    },
    methodOptionsReady() {
      if (this.rawEdit) return true;
      const issues = this.cfg.steps.flatMap((_, index) => {
        const draft = this.methodDrafts[this.stepKeys[index]];
        return draft
          ? [
              {
                kind: "JSON",
                loc: ["steps", index, "options", "algorithm", "options"],
                message: draft.message,
              },
            ]
          : [];
      });
      if (issues.length) this.report = { ok: false, issues, warnings: [] };
      return !issues.length;
    },
    setMethodSource(index, source) {
      const options = { ...this.cfg.steps[index].options };
      if (source === "previous") options.source = source;
      else if (source) options.source = { step: /^\d+$/.test(source) ? Number(source) : source };
      else delete options.source;
      this.setStep(index, "options", options);
    },
    setMethodRoot(index, raw) {
      const options = { ...this.cfg.steps[index].options };
      const source = { ...options.source };
      if (raw === "") delete source.root;
      else source.root = Number(raw);
      this.setStep(index, "options", { ...options, source });
    },
    sourceChoices(step, index) {
      const engine = foldEngineName(step.engine);
      return this.cfg.steps.slice(0, index).filter((s) => foldEngineName(s.engine) === engine);
    },
    sourceSelected(step, prior) {
      // Alpine's :selected needs a boolean even for unnamed earlier steps.
      const source = step.options?.source?.step;
      return (
        String(source) === String(prior.step) || (Boolean(prior.name) && source === prior.name)
      );
    },
    engineNamesFor(step) {
      // The registered names, plus the step's own when it names none of them (a typo, or
      // an engine this environment does not have), so the select never shows a value it
      // cannot hold.
      const names = Object.keys(this.schema.engines ?? {}).sort();
      if (step.engine && !this.descriptorFor(step)) names.unshift(step.engine);
      return names;
    },
    get executableKeys() {
      if (!this.schema) return [];
      // Every key a registered engine reads from `executables:`, for the name field's
      // suggestions: what the engines declare, not a list of program names kept here.
      const keys = Object.values(this.schema.engines ?? {}).flatMap((d) => d.executable_keys);
      return [...new Set(keys)].sort();
    },
    operationsFor(step) {
      // The engine's own declared vocabulary; an engine that declares none treats the
      // field as a label. The step's current value is offered too, so a select never
      // shows a value it cannot hold.
      const ops = [...(this.descriptorFor(step)?.operations ?? [])];
      if (step.operation && !ops.includes(step.operation)) ops.unshift(step.operation);
      return ops;
    },
    get nmsFields() {
      return fieldSpecs(this.schema.nms);
    },
    nmsFieldsFor(step) {
      // Knobs only meaningful for one target stay hidden until that target is chosen;
      // passthroughKeys still counts the full set as declared, so nothing gets flagged.
      const target = step.options?.target || "minimum";
      return this.nmsFields.filter((field) => {
        if (field.key === "num_random_displacements" || field.key === "seed") {
          return target === "random";
        }
        if (field.key === "ts_mode_index") return target === "ts";
        return true;
      });
    },
    engineFields(step) {
      const descriptor = this.descriptorFor(step);
      if (!descriptor?.options_schema) return [];
      return fieldSpecs(descriptor.options_schema, ["backend_python"]);
    },
    sampleFields(step) {
      if (!step.sample) return [];
      const byMethod = { boltzmann: "BoltzmannSample", min: "MinSample", max: "MaxSample" };
      const name = byMethod[step.sample.method];
      return name ? fieldSpecs(this.schema.config.$defs[name], ["method"]) : [];
    },
    isTemplateDriven(step) {
      return Boolean(this.descriptorFor(step)?.template_driven);
    },
    templatePlaceholder(step) {
      const descriptor = this.descriptorFor(step);
      const suffix = descriptor?.template_suffix;
      return suffix ? `step${step.step}.${suffix} (default)` : "(no template)";
    },
    passthroughKeys(step) {
      const declared = new Set(
        engineAndNmsKeys(this.engineFields(step), step.nms ? this.nmsFields : []),
      );
      if (this.descriptorFor(step)?.methods) {
        declared.add("algorithm");
        declared.add("source");
      }
      return Object.keys(step.options || {}).filter((key) => !declared.has(key));
    },

    // ---------------- mutations (every one funnels into syncYaml) ----------------
    setTop(field, raw) {
      if (field.kind === "number" && raw === "") return; // mid-keystroke, not a clear
      // keepDefault: a workflow setting stays in the file even at its default value.
      const value = coerceField(field, raw, true);
      if (value === undefined) delete this.cfg[field.key];
      else this.cfg[field.key] = value;
      this.syncYaml();
    },
    setStep(index, key, value) {
      if (value === undefined) delete this.cfg.steps[index][key];
      else this.cfg.steps[index][key] = value;
      this.syncYaml();
    },
    setEngine(index, engine) {
      const step = this.cfg.steps[index];
      const key = this.stepKeys[index];
      if (step.engine || step.options || step.template || this.savedPath)
        this.taskReviews[key] = true;
      delete this.fromTemplate[key];
      step.engine = engine;
      this.syncYaml();
    },
    setOption(index, field, raw) {
      const step = this.cfg.steps[index];
      const options = { ...(step.options || {}) };
      const value = coerceField(field, raw);
      if (value === undefined) delete options[field.key];
      else options[field.key] = value;
      if (Object.keys(options).length) step.options = options;
      else delete step.options;
      this.syncYaml();
    },
    setSampleMethod(index, method) {
      if (!method) delete this.cfg.steps[index].sample;
      else this.cfg.steps[index].sample = { method };
      this.syncYaml();
    },
    setSample(index, field, raw) {
      const sample = this.cfg.steps[index].sample;
      const value = coerceField(field, raw);
      if (value === undefined) delete sample[field.key];
      else sample[field.key] = value;
      this.syncYaml();
    },
    setStepCharge(index, raw) {
      // The step's baseline is the *inherited* workflow charge: stepping starts there,
      // and an override equal to it is no override at all — the YAML stays clean.
      if (raw === "") return; // mid-keystroke ("-", "1e"): never rewrite the box
      const inherited = this.cfg.charge ?? 0;
      const n = Number(raw);
      this.setStep(index, "charge", Number.isNaN(n) || n === inherited ? undefined : n);
    },
    setStepMult(index, raw) {
      // Same inherit-baseline rule, with the schema's floor of 1 enforced on typing.
      if (raw === "") return;
      const inherited = this.cfg.multiplicity ?? 1;
      const n = Math.max(1, Math.round(Number(raw)));
      this.setStep(index, "multiplicity", Number.isNaN(n) || n === inherited ? undefined : n);
    },

    // ---------------- executables (dict → editable rows) ----------------
    syncExecRows() {
      this.execRows = Object.entries(this.cfg.executables || {}).map(([name, path]) => ({
        name,
        path: String(path),
      }));
    },
    writeExecBack() {
      const entries = this.execRows
        .filter((row) => row.name.trim())
        .map((row) => [row.name.trim(), row.path]);
      const names = entries.map(([name]) => name);
      const duplicate = names.find((name, i) => names.indexOf(name) !== i);
      if (duplicate) {
        this.flash = `two executables named "${duplicate}" — only the last path is kept`;
      }
      if (entries.length) this.cfg.executables = Object.fromEntries(entries);
      else delete this.cfg.executables;
      this.syncYaml();
    },
    addExec() {
      this.execRows.push({ name: "", path: "" });
    },
    removeExec(index) {
      this.execRows.splice(index, 1);
      this.writeExecBack();
    },
    setExecName(index, name) {
      this.execRows[index].name = name;
      this.writeExecBack();
    },
    setExecPath(index, path) {
      this.execRows[index].path = path;
      this.writeExecBack();
    },
    browseExec(index) {
      this.openBrowseWith(
        `Pick the ${this.execRows[index].name || "executable"} binary`,
        (path) => {
          this.execRows[index].path = path;
          this.writeExecBack();
        },
      );
    },

    addStep() {
      // Each task can require different software, including within a single study.
      this.cfg.steps.push({ step: this.cfg.steps.length + 1 });
      this.stepKeys.push(++this._uid);
      this.syncYaml();
    },
    removeStep(index) {
      delete this.fromTemplate[this.stepKeys[index]];
      delete this.taskReviews[this.stepKeys[index]];
      delete this.methodDrafts[this.stepKeys[index]];
      this.cfg.steps.splice(index, 1);
      this.stepKeys.splice(index, 1);
      this.renumber();
    },
    moveStep(index, delta) {
      const steps = this.cfg.steps;
      const [moved] = steps.splice(index, 1);
      steps.splice(index + delta, 0, moved);
      const [key] = this.stepKeys.splice(index, 1);
      this.stepKeys.splice(index + delta, 0, key);
      this.renumber();
    },
    rekeySteps() {
      // x-for keyed by array index makes DOM state (a collapsed card, focus, the
      // template modal) stick to the *slot*: move a step and the collapse stays behind
      // on whatever lands there. These ids follow the step object instead.
      this.stepKeys = this.cfg.steps.map(() => ++this._uid);
      this.methodDrafts = {};
      this.fromTemplate = {};
      this.taskReviews = {};
    },
    renumber() {
      this.cfg.steps.forEach((step, i) => {
        step.step = i + 1;
      });
      // Three panels name a step by number, and after renumbering that number means a
      // different step (or none) — so each must let go rather than keep serving the old
      // one under a selector that has silently snapped back to "—". A stale Run target
      // would disable Run and Resume (`:disabled="!!runTarget"`) against a step that no
      // longer exists.
      const gone = (chosen) =>
        chosen && !this.cfg.steps.some((s) => String(s.step) === String(chosen));
      if (gone(this.resultsStep)) {
        this.resultsStep = "";
        this.runResults = null;
      }
      if (gone(this.runTarget)) this.runTarget = "";
      // "input" is not a step number and never goes stale — the seeds outlive any
      // renumbering — so it must survive a guard written for step selections.
      if (this.viewer.step !== "input" && gone(this.viewer.step)) {
        this.viewer.step = "input";
        this.viewer.note = "";
      }
      this.syncYaml();
    },

    // ---------------- the two panes ----------------
    syncYaml() {
      if (this.rawEdit) return; // text is the source of truth right now
      this.queueRoleReview();
      this.report = null;
      clearTimeout(this._timer);
      this._timer = setTimeout(() => this.emitYaml(), 150);
    },
    async emitYaml() {
      const timer = this._timer;
      clearTimeout(timer);
      const data = await this.api("POST", "/api/yaml", { config: this.cfg });
      if (!data || this.rawEdit) return false;
      // A newer edit may be waiting, or another caller already flushed this edit.
      if (timer !== this._timer) return this._timer === null && this.yamlText === data.yaml_text;
      this.yamlText = data.yaml_text;
      this._timer = null;
      return true;
    },
    downloadYaml() {
      const blob = new Blob([this.yamlText], { type: "text/yaml" });
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.download = "input.yaml";
      link.click();
      URL.revokeObjectURL(link.href);
    },
    async copyYaml() {
      // 127.0.0.1 is a secure context, so the async Clipboard API is available;
      // the execCommand path covers browsers that still refuse it.
      try {
        await navigator.clipboard.writeText(this.yamlText);
        this.flash = "YAML copied to clipboard";
      } catch {
        const box = document.getElementById("yaml");
        box.select();
        document.execCommand("copy");
        window.getSelection().removeAllRanges();
        this.flash = "YAML copied to clipboard";
      }
    },
    async leaveRawEdit() {
      if (this.rawEdit) return; // entering text mode: nothing to apply
      this.rawEdit = true; // hold the mode until the text parses
      await this.applyRaw();
    },
    // The one path from "some YAML text" to "the form shows it". init(), applyRaw() and
    // the agent reload all need the same five steps in the same order, and each is
    // load-bearing: withSteps guards a `steps:` that parsed as null or a scalar,
    // seedWorkflowDefaults fills the fields the file omits, rekeySteps issues fresh card
    // identities so DOM state does not stick to a slot, syncExecRows rebuilds the
    // executables table. A third hand-written copy is how two of them drift.
    async adopt(yamlText) {
      const parsed = await this.api("POST", "/api/parse", { yaml_text: yamlText });
      if (!parsed?.config) return false;
      this.cfg = this.withSteps(parsed.config);
      this.refreshForm();
      this.syncYaml();
      return true;
    },
    // The tail of adopt(), split out only because init()'s *empty* form needs the same
    // treatment without any YAML to parse. The starter step lives here, so a stepless file
    // shows the same seeded step whether opened from the command line or through Open….
    refreshForm() {
      this.resetRoleView();
      this.seedWorkflowDefaults(); // the form shows them; the file states them
      this.rekeySteps();
      if (!this.cfg.steps.length && !this.rolesEnabled()) this.addStep();
      this.syncExecRows();
    },
    async applyRaw() {
      if (await this.adopt(this.yamlText)) {
        this.rawEdit = false;
        this.queueRoleReview();
        this.flash = "text applied to the form";
      }
    },

    // ---------------- actions ----------------
    async validateNow() {
      if (this.playgroundRefuses("validation runs the real models, so it")) return;
      if (!this.methodOptionsReady()) return;
      // A control's change event can fire immediately before the Validate click.
      if (!this.rawEdit && this._timer !== null && !(await this.emitYaml())) return;
      const base = this.savedPath ? parentDir(this.savedPath) : null;
      const text = this.yamlText;
      const report = await this.api("POST", "/api/validate", {
        yaml_text: text,
        base_dir: base,
      });
      if (
        text === this.yamlText &&
        (this.rawEdit || this._timer === null) &&
        this.methodOptionsReady()
      ) {
        this.report = report;
      }
    },
    async scaffold() {
      const data = await this.api("POST", "/api/scaffold", { config_path: this.savedPath });
      if (data) {
        this.clearFit();
        this.flash = `scaffold: ${data.written.length} written, ${data.kept.length} kept`;
      }
    },

    // ---------------- run dashboard ----------------
    // History is a snapshot of the saved workflow. Status polling and opening
    // the Run panel must never read it or trigger reconciliation.
    clearExecutions() {
      this.executions = {
        generation: this.executions.generation + 1,
        busy: false,
        report: null,
        detail: null,
        message: "",
      };
    },
    async refreshExecutions(runId = null) {
      if (this.staticMode || this.page !== "builder" || !this.savedPath || this.executions.busy)
        return;
      if (runId) {
        if (!this.executions.report?.runs.some((entry) => entry.run_id === runId)) return;
        this.executions.detail = null;
        this.executions.message = "";
      } else this.clearExecutions();
      const { generation } = this.executions;
      const request = { config_path: this.savedPath };
      if (runId) request.run_id = runId;
      this.executions.busy = true;
      let failure = "Could not read execution history. Check the server connection.";
      try {
        const report = await this.api("POST", "/api/executions", request, {
          quiet: true,
          onFailure: (error) => {
            failure = error.error || failure;
          },
        });
        if (
          generation !== this.executions.generation ||
          this.savedPath !== request.config_path ||
          this.page !== "builder"
        )
          return;
        if (!report) this.executions.message = failure;
        else if (
          report.schema !== "chemrefine.executions/1" ||
          !Array.isArray(report.runs) ||
          !Array.isArray(report.pending)
        )
          this.executions.message = "Unsupported execution history. Reload the GUI and try again.";
        else if (runId) {
          const [entry] = report.runs;
          if (entry?.run_id !== runId || !Array.isArray(entry.attempts)) {
            this.executions.message = "Could not verify this run. Refresh history and try again.";
            return;
          }
          this.executions.detail = { runId, attempts: entry.attempts, truncated: report.truncated };
        } else this.executions.report = report;
      } finally {
        if (generation === this.executions.generation) this.executions.busy = false;
      }
    },
    executionTime(seconds) {
      return seconds == null ? "" : new Date(seconds * 1000).toLocaleString();
    },
    executionLabel(entry) {
      const target = entry.step_target == null ? "" : ` · step ${entry.step_target}`;
      return `${this.actionSpec(entry.action).label}${target} · ${this.executionTime(entry.started_at)}`;
    },
    pendingLabel(attempt) {
      const kind = attempt.local ? "Local process" : "Slurm job";
      const id = attempt.job_id == null ? "ID unknown" : attempt.job_id;
      const batch = attempt.batch ? ` · batch ${attempt.batch}` : "";
      const tasks = attempt.task_count === 1 ? "1 task" : `${attempt.task_count} tasks`;
      return `${kind} ${id}${batch} · ${tasks}`;
    },
    async refreshStatus() {
      const path = this.savedPath;
      const generation = ++this._statusGen;
      const current = () => generation === this._statusGen && path === this.savedPath;
      clearTimeout(this._statusTimer);
      this._statusTimer = null;
      if (!path) return;
      // A manual refresh or a launch can overtake a poll. Keep stale failures
      // out of the flash as well as stale data out of the Run panel.
      let issue;
      const options = {
        quiet: true,
        onFailure: (err) => {
          issue = err.error;
        },
      };
      const body = { config_path: path };
      const status = await this.api("POST", "/api/status", body, options);
      if (!current()) return;
      const active = this.runStatus?.driver && this.runStatus.running;
      const valid = typeof status?.running === "boolean";
      if (valid) this.runStatus = status;
      // During startup the driver may not hold a lock yet. A failed status
      // request is not evidence that a previously live process has finished.
      if (this.runStatus?.running) {
        this._statusTimer = setTimeout(() => current() && this.refreshStatus(), 5000);
      }
      if (!valid) {
        this.statusIssue =
          issue ||
          (this.runStatus?.running
            ? "Run status unavailable. Retrying…"
            : "Run status unavailable. Refresh to check again.");
        return;
      }
      this.statusIssue = "";
      if (status.driver && status.running) this.runResults = null;
      if (active && status.driver?.phase === "finished" && this.resultsStep) {
        this.loadResults(this.resultsStep);
      }
      const failures = await this.api("POST", "/api/failures", body, options);
      if (!current()) return;
      this.runFailures = failures;
      if (!failures) this.statusIssue = issue || "Could not refresh the failure list.";
    },
    // The published playground has no server behind it, so everything that reads or writes
    // the disk stops here. One wording in one place, so every caller refuses the same fact
    // in the same sentence. Answers whether it refused, so a caller is one line.
    playgroundRefuses(what) {
      if (!this.staticMode) return false;
      this.flash = `${what} needs the local chemrefine gui — pip install 'chemrefine[gui]'`;
      return true;
    },
    // The recovery vocabulary is the schema document's `actions` — name, label, blurb and
    // whether it aims at a step — served by the same server that runs it, so the buttons,
    // the dialogs and `start_run`'s refusals cannot disagree and a new action reaches this
    // page with no edit here. An action the document does not carry is described as
    // itself rather than as "undefined", and treated as targeted, which is the safe guess.
    actionSpec(name) {
      const known = this.schema?.actions || [];
      return (
        known.find((a) => a.name === name) || {
          name,
          label: name,
          blurb: `run ${name}`,
          takes_target: true,
        }
      );
    },
    // A button's title is its confirmation's sentence, plus the one fact the two
    // whole-pipeline actions add: they take no step, and `start_run` refuses one.
    actionTitle(action) {
      const sentence = action.blurb.charAt(0).toUpperCase() + action.blurb.slice(1);
      return action.takes_target ? `${sentence}.` : `${sentence}. Takes no step.`;
    },
    // Whether this action aims at one step. Offering a step to one that does not would
    // be a 400 after the click rather than a control that says what it accepts.
    takesTarget(action) {
      return this.actionSpec(action).takes_target;
    },
    async launch(action) {
      if (!this.supports("run") || this.roleRunBlocked()) return;
      // Only the four that accept one, and only when a step is actually chosen.
      const target = this.takesTarget(action) && this.runTarget ? this.runTarget : null;
      for (const panel of window.chemrefinePanels || []) {
        if (await panel.review?.(this, action, target)) return;
      }
      const where = target ? ` step ${target} of ` : " on ";
      const rebuild = action === "rebuild-cache" || action === "rebuild-nms";
      const profile = rebuild ? null : this.compute.selected || null;
      const dispatch = profile ? `compute profile ${profile}` : "workflow dispatch settings";
      const request = { config_path: this.savedPath, action, target, compute_profile: profile };
      let caution = "";
      if (this.desktopMode) {
        const preview = await this.api("POST", "/api/run-review", request);
        if (!preview || request.config_path !== this.savedPath) return;
        const files = preview.files
          .slice(0, 8)
          .map((f) => f.kind + " · " + f.file + (f.missing ? " (missing)" : ""));
        if (preview.files.length > 8) files.push("… and " + (preview.files.length - 8) + " more");
        caution = [
          "",
          "Run only a trusted workflow. Scripts, headers and programs can execute commands with your permissions.",
          preview.steps +
            " steps · " +
            preview.programs +
            " configured programs · dispatch " +
            preview.dispatch,
          ...files,
          "Review SHA-256 · " + preview.digest,
          "Continue?",
        ].join("\n");
        request.approval = preview.ticket;
      }
      if (
        !window.confirm(
          action +
            where +
            request.config_path +
            "?\nThis will " +
            this.actionSpec(action).blurb +
            (rebuild ? " — no jobs will be submitted." : " using " + dispatch + ".") +
            caution,
        )
      )
        return;
      const started = await this.api("POST", "/api/run", request);
      if (started) {
        this.clearExecutions();
        this.flash = `${action} started (pid ${started.pid}); log: ${started.log}`;
        this.refreshStatus();
      }
    },
    // One page forward or back, by the RESULTS_PAGE the fetch uses.
    pageResults(direction) {
      this.loadResults(this.resultsStep, this.runResults.offset + direction * RESULTS_PAGE);
    },
    async loadResults(step, offset = 0) {
      const generation = ++this._resultGen;
      this.resultsStep = step;
      this.runResults = null;
      const driver = this.runStatus?.driver;
      if (!step || (driver && this.runStatus.running)) return;
      const path = this.savedPath;
      const page = await this.api("POST", "/api/results", {
        config_path: path,
        step: Number(step),
        limit: RESULTS_PAGE,
        offset,
      });
      // A prior step's energies must never accompany the current step's report.
      if (
        generation === this._resultGen &&
        step === this.resultsStep &&
        path === this.savedPath &&
        driver?.pid === this.runStatus?.driver?.pid
      ) {
        this.runResults = page;
      }
    },

    // A method, not a getter: the asset guards resolve a bare name in an expression only
    // when it is dotted or called, so `dirty` as a getter would be checked by nothing.
    dirty() {
      return this.yamlText !== this.savedText || Object.keys(this.methodDrafts).length > 0;
    },

    // ---------------- panels ----------------
    showTab(side, id) {
      if (side === "left" && this.tabs.left !== id)
        for (const panel of window.chemrefinePanels || []) panel.leave?.(this);
      this.tabs[side] = id;
      // Opening the agent re-probes availability. Note what this must NOT do: touch the check
      // verdict. As a tab it fires on every switch, so anything destructive in here becomes a
      // per-click side effect — which is why arming lives in armCheck(), driven by settings
      // changes rather than by visibility.
      if (side === "left" && id === "agent") this.chatAvailability();
      // Mounted here rather than at init(), and this is not a preference. 3Dmol sizes its
      // canvas from the container's offsetWidth, and compensates for a hidden one only
      // when the *container's own* inline display is "none" — but x-show sets that on the
      // panel, so a viewer built while its tab is inactive reads 0 and stays 0.
      if (side === "right" && id === "structure") {
        this.mountViewer();
        this.loadStructureList(); // so the boxes offer something the moment the pane opens
      }
    },

    // A structure id and a mode number belong to the step that was showing when they were
    // typed. Carried to the next step, one bad request would become permanent: the mode
    // box is hidden on the seeds view, so its value would be invisible as well as wrong.
    chooseViewerStep(step) {
      if (String(step) === String(this.viewer.step)) return;
      this.viewer.step = step;
      this.viewer.structureId = "";
      this.viewer.modeIndex = "";
      this.viewer.note = "";
      this.viewer.structures = []; // the previous step's ids are not this step's ids
      this.loadStructureList();
    },

    // What this step holds, so the two boxes can offer it. Failure is deliberately quiet in
    // the pane: the lists are a convenience, both boxes stay typable without them, and a
    // step that has not run yet is the ordinary case rather than an error to announce.
    async loadStructureList() {
      if (this.staticMode || !this.savedPath || !this.viewer.step) return;
      const asked = this.viewer.step;
      const url = apiUrl("/api/structure-list", {
        config_path: this.savedPath,
        step: this.viewer.step === "input" ? "" : this.viewer.step,
      });
      const data = await this.api("GET", url, undefined, { quiet: true });
      // The step can change while this is in flight, and the answer belongs to the step
      // that asked for it — offering step 1's ids under step 2 is worse than offering none.
      if (data && String(asked) === String(this.viewer.step)) {
        this.viewer.structures = data.structures;
      }
    },

    // The label beside a structure id in the dropdown — what distinguishes one from another
    // when the ids are "0", "1", "2". A mode count answers "which of these is the TS?".
    structureHint(row) {
      if (!row.modes) return "no frequency data";
      const count = Object.keys(row.modes).length;
      const imaginary = (row.imaginary || []).length;
      if (!count) return "no modes";
      return imaginary ? `${count} modes, ${imaginary} imaginary` : `${count} modes`;
    },

    // The mode list for whichever structure is named, or for the first one when the box is
    // blank — which is the structure Show would pick, so the modes offered are that
    // structure's modes and not some other one's.
    modeChoices() {
      const rows = this.viewer.structures;
      if (!rows.length) return [];
      const row = this.viewer.structureId
        ? rows.find((r) => String(r.id) === String(this.viewer.structureId))
        : rows[0];
      if (!row?.modes) return [];
      const imaginary = new Set((row.imaginary || []).map(String));
      return Object.keys(row.modes)
        .map(Number)
        .sort((a, b) => a - b)
        .map((index) => ({
          index,
          // The frequency is the whole point of the list: "mode 6" answers nothing, and
          // −820 cm⁻¹ (imaginary) is the reaction coordinate you came to look at.
          label: `${row.modes[index].toFixed(1)} cm⁻¹${imaginary.has(String(index)) ? " (imaginary)" : ""}`,
        }));
    },

    // ---------------- structure viewer ----------------
    // Loaded on first use, never at boot: the bundle is six times the rest of the
    // frontend put together, and someone who never opens this tab never pays for it. The
    // promise is cached, so two fast clicks inject one script tag.
    loadViewerLib() {
      if (!this._glLib) {
        this._glLib = new Promise((resolve, reject) => {
          if (window.$3Dmol) return resolve(window.$3Dmol);
          const tag = document.createElement("script");
          tag.src = "static/vendor/3dmol.min.js"; // relative, like every other asset here
          tag.onload = () => {
            // A bundle that loads but defines nothing is a rejection: resolved as
            // `undefined`, every later Show would return at mountViewer's guard in silence —
            // no note, no flash, for the rest of the session. Load and define are separate
            // facts.
            if (window.$3Dmol) return resolve(window.$3Dmol);
            this._glLib = null;
            reject(new Error("the 3Dmol bundle loaded but defined nothing"));
          };
          tag.onerror = () => {
            // Drop the cached rejection: keeping it would make one dropped request
            // disable the Structure tab until the page is reloaded.
            this._glLib = null;
            reject(new Error("could not load the 3Dmol bundle"));
          };
          document.head.appendChild(tag);
        });
      }
      return this._glLib;
    },
    // `force` is for the callers that have something to draw regardless of a workflow —
    // a dropped or opened file. Without it, opening the tab with nothing saved would fetch
    // half a megabyte of viewer to render a sentence about saving first.
    async mountViewer({ force = false } = {}) {
      if (this.staticMode) return; // the playground has no server to ask for geometry
      if (!force && !this.savedPath) return;
      try {
        const lib = await this.loadViewerLib();
        const host = document.getElementById("viewer");
        if (!host) return;
        if (!this._gl) {
          // `antialias` is not the geometry-smoothing flag it reads as. The bundle renders
          // the scene into its own framebuffer and then blits it with one of two shaders —
          // `this._antialias ? screenaa : screen` — and `screenaa` is an FXAA pass. FXAA
          // finds high-contrast edges and redistributes pixels along them, which is exactly
          // the wrong treatment for black bold glyphs on white: it is what turns the numbers
          // uneven and blocky. The labels are in that pass, because the depth-tested sprites
          // are drawn before renderFrameBuffertoScreen().
          //
          // Turning it off costs nothing here and `upscale` is why. The GLViewer constructor
          // defaults `antialias` to true and the Renderer then defaults `upscale` to whatever
          // `antialias` is, so dropping one silently drops the other; passing it explicitly
          // keeps the backing store at >= 2 device pixels per CSS pixel. That 2x supersample
          // is what actually smooths the sphere and stick silhouettes on an ordinary display,
          // and `screen` is a straight 1:1 texture fetch that leaves the glyphs alone.
          this._gl = lib.createViewer(host, {
            backgroundColor: "white",
            antialias: false,
            upscale: true,
          });
          // The only camera hook in the bundle. It fires from inside show(), *after*
          // renderer.render(), so what it writes reaches the screen one show() later —
          // hence the second show() here, and hence the guard, because that show()
          // re-enters this very callback and would otherwise recurse without end.
          this._gl.setViewChangeCallback(() => {
            if (this._labelSync) return;
            this._labelSync = true;
            try {
              if (this._syncLabels()) this._gl.show();
            } finally {
              this._labelSync = false;
            }
          });
        }
        // Both paths, every time: a viewer built while the tab was hidden still has to be
        // told the container has a size now.
        this._gl.resize();
        this._gl.render();
      } catch (err) {
        // createViewer throws a bare string on a WebGL failure, not an Error.
        this.viewer.note = `the 3D viewer could not start: ${err.message || err}`;
      }
    },
    // ---------------- a single structure file, on its own ----------------
    // Deliberately not loadConfigFrom(): that opens a *workflow* and brings its tree with
    // it — steps, cache, seeds, the Run panel. This answers "what is in this file" and
    // stops, which is why it neither touches savedPath nor disturbs whatever workflow is
    // open. The two doors look similar and must never become one.
    async showStructureFile(body, label) {
      this.viewer.busy = true;
      this.viewer.note = "";
      try {
        if (this._gl) this._gl.stopAnimate();
        const data = await this.api("POST", "/api/structure-file", body);
        if (!data) {
          this.viewer.note = `could not read ${label} — see the message below`;
          return;
        }
        await this.mountViewerFor(data.text);
        // The formula and the atom count, because a file that parsed into the wrong thing
        // (a unit cell where a supercell was meant) looks fine and reads wrong.
        const cell = data.periodic ? ", periodic" : "";
        this.viewer.note = `${data.path} — ${data.formula}, ${data.atoms} atoms${cell}`;
      } finally {
        this.viewer.busy = false;
      }
    },
    // Draw extended-XYZ text that came from anywhere. The tail showStructure() shares,
    // minus the animation: a file on disk carries no mode to play.
    // Draw extended-XYZ text, from wherever it came. `force` is what tells mountViewer it
    // has something to show without a workflow open — a dropped or opened file — and is off
    // for the pane's own Show, which cannot be reached without one.
    //
    // Both draw paths come through here.
    async mountViewerFor(text, { force = true } = {}) {
      await this.mountViewer({ force });
      if (!this._gl) return;
      this.discardLabels();
      this._gl.removeAllModels();
      this._model = this._gl.addModel(text, "xyz", { assignBonds: false });
      this._gl.setStyle({}, MODEL_STYLE);
      // The cell and any labels together — drawLabels() re-adds the cell, because clearing
      // labels clears its a/b/c corner labels with them.
      this.drawLabels();
      this._gl.zoomTo();
    },
    // A file dropped from the user's own machine, which over a forwarded port is not the
    // machine this server runs on: the browser hands over contents and a basename, never
    // a path, so the contents are what travel.
    async dropStructure(event) {
      this.viewer.dragging = false;
      const file = event.dataTransfer?.files?.[0];
      if (!file) return;
      const text = await file.text();
      await this.showStructureFile({ name: file.name, text }, file.name);
    },
    // A file on the machine the server runs on, through the same browser modal everything
    // else uses — which is also the only way to reach a cluster's own files from here.
    async openStructureFile() {
      await this.openBrowse({
        mode: "pick",
        title: "Open a structure file…",
        onPick: (path) => this.showStructureFile({ path }, path),
      });
    },

    // Pick a numbering. Only drawLabels(), deliberately: it relabels a model that is already
    // there and returns at once when there is none, so choosing a numbering with an empty
    // pane costs nothing. Calling mountViewer() here would fetch half a megabyte of viewer
    // in order to label no atoms.
    chooseLabels(mode) {
      this.viewer.labels = mode;
      this.drawLabels();
    },

    // Take every label off the viewer and free what it holds. One method, because the two
    // halves have to happen together and in this order: removeAllLabels() detaches the
    // sprites and renders once, and only then is it safe to delete the textures they were
    // drawing with. It does not free them itself — it splices its array and leaves every
    // Label, its SpriteMaterial, its GL texture and its backing canvas alive — so without
    // this a session that opens ten structures keeps the labels of all ten.
    //
    // Clearing `_atomLabels` is the other half. Left set when the viewer is emptied, every
    // camera move for the rest of the session would re-size and re-push sprites that are no
    // longer in the scene, and force one extra full show() on a blank canvas to do it.
    discardLabels() {
      if (!this._gl) return;
      // Read off the viewer's own list, not off `_atomLabels`, so it covers the a/b/c
      // unit-cell labels that `_atomLabels` never holds.
      const stale = this._gl.labels.slice();
      // Cleared BEFORE removeAllLabels(), and that order is the whole of this. The bundle's
      // removeAllLabels() detaches every sprite, empties its own list, and then renders —
      // and rendering fires the view-change callback, which lands back in _syncLabels().
      // With `_atomLabels` still set, that sync runs against labels the viewer has just
      // stopped listing, and a re-rasterise inside it ends on `modelGroup.add(sprite)`,
      // putting back a sprite nothing can ever take out again: removeAllLabels() iterates
      // the list this one is no longer in. That is the previous molecule's numbers standing
      // beside the new one at the smallest size the code can draw, a fresh set per Open…
      //
      // Cleared first, that re-entrant sync hits its own `!_atomLabels.length` guard and
      // returns without touching anything.
      this._atomLabels = [];
      this._labelViewKey = "";
      this._gl.removeAllLabels();
      // Freed after the detach, never before: the sprites have to be off the scene before
      // their textures go. That constraint is real and is not the one above.
      for (const label of stale) label.dispose();
    },
    // The cell and the atom labels, redrawn together. They are one operation because
    // removeAllLabels() takes the a/b/c corner labels addUnitCell adds down with the atom
    // ones — so clearing atom numbering would silently remove a periodic structure's box.
    // Cheap enough to call on every change: it relabels an existing model, nothing refetches.
    drawLabels() {
      if (!this._gl || !this._model) return;
      this.discardLabels();
      // No branch of our own for periodic vs molecular: 3Dmol draws a box only when the
      // extended XYZ carried a Lattice="…", and nothing when it did not.
      this._gl.addUnitCell(this._model);
      if (this.viewer.labels !== "off") {
        // One tally per redraw, so element ordinals restart with the structure rather than
        // climbing across every one that has been shown.
        const counts = {};
        const mode = this.viewer.labels;
        for (const atom of this._model.selectedAtoms({})) {
          const text = atomLabel(atom, mode, counts);
          if (text === null) continue;
          // One stylespec object per label, and that is not fussiness. addPropertyLabels()
          // builds a single spec and rewrites its `.position` for each atom in turn, while
          // Label keeps the spec by reference (`this.stylespec = t || {}`) — so every label
          // it makes shares the LAST atom's coordinates. Invisible until something calls
          // setContext() again, which the bundle does by itself when a lost WebGL context
          // comes back, and then the whole numbering piles onto one atom.
          const label = this._gl.addLabel(
            text,
            { ...LABEL_STYLE, position: { x: atom.x, y: atom.y, z: atom.z } },
            undefined,
            true, // no show() per label: _syncLabels() and the render() below are the redraw
          );
          // Not a stylespec key — setContext() forwards only map, useScreenCoordinates,
          // alignment, depthTest and screenOffset — so the material is written directly.
          // Without it every antialiased glyph edge writes depth and bites a hole in
          // whatever draws after it.
          label.sprite.material.depthWrite = false;
          this._atomLabels.push({
            label,
            sprite: label.sprite,
            fontSize: LABEL_STYLE.fontSize,
            // The ink's size in texels, not the canvas's. setContext() gives the canvas
            // `1.25 * fontSize + 2 * padding` of height and `measureText(text) + 2 * padding`
            // of width (borderThickness is forced to 0 when showBackground is false), so the
            // glyphs own LABEL_CAP_EM * fontSize of the first and all but the padding of the
            // second. Sizing off these is what lets one budget bound the height and another
            // bound the width — the canvas box can only ever express the height, so a
            // three-character label would sprawl.
            inkHeight: LABEL_CAP_EM * LABEL_STYLE.fontSize,
            inkWidth: Math.max(1, label.canvas.width - 2 * LABEL_STYLE.padding),
            anchor: { x: atom.x, y: atom.y, z: atom.z },
            // Its own radius, not a flat margin: the push is also the depth a neighbour has
            // to beat to occlude this label, so it should be as small as will clear.
            push: this._model.getRadiusFromStyle(atom, { scale: SPHERE_SCALE }) + LABEL_CLEARANCE,
          });
        }
      }
      this._syncLabels();
      this._gl.render();
    },

    // Put every label at the size and depth this camera calls for, and say whether anything
    // moved — so the many show() calls that are not camera moves (removeAllLabels, addLabel,
    // setBackgroundColor, a resize to the same size) cost nothing.
    //
    // Float writes only. SpritePlugin re-reads sprite.scale and the sprite's matrix on every
    // frame, so nothing here touches a canvas or uploads a texture. The rebuild route —
    // setLabelStyle() with a larger fontSize — would cost a backing-store reallocation, a
    // rasterise and a texImage2D per label per frame, which is why it is not taken. It would
    // not leak: setLabelStyle() calls dispose() before setContext(), and Texture.dispose()
    // dispatches the event the renderer registered deleteTexture against. A bare setContext()
    // is the one that leaks, and nothing here calls it.
    // Redraw one label's texture at `fontSize` texels and take its new measurements.
    //
    // Mirrors what the bundle's own setLabelStyle() does — remove, dispose, restyle,
    // setContext, add — minus its per-label show(), because the caller redraws once for all
    // of them. The dispose is not optional: setContext() replaces the canvas, the material
    // and the Texture and frees none of them, so a rebuild without it leaks a GL texture per
    // label per rebuild. setContext() also resets the sprite's scale and position, which the
    // caller sets immediately afterwards, and builds a fresh material, so depthWrite has to
    // be re-applied here.
    _rasteriseLabel(entry, fontSize) {
      const { label } = entry;
      this._gl.modelGroup.remove(label.sprite);
      label.dispose();
      label.stylespec = { ...label.stylespec, fontSize };
      label.setContext();
      this._gl.modelGroup.add(label.sprite);
      label.sprite.material.depthWrite = false;
      entry.fontSize = fontSize;
      entry.inkHeight = LABEL_CAP_EM * fontSize;
      entry.inkWidth = Math.max(1, label.canvas.width - 2 * LABEL_STYLE.padding);
    },

    // The scale that fits this label's ink inside both budgets and the legibility bounds.
    _labelScale(entry, perAngstrom) {
      return Math.min(
        LABEL_INK_MAX_PX / entry.inkHeight,
        Math.max(
          LABEL_INK_MIN_PX / entry.inkHeight,
          Math.min(
            (LABEL_INK_HEIGHT * perAngstrom) / entry.inkHeight,
            (LABEL_INK_WIDTH * perAngstrom) / entry.inkWidth,
          ),
        ),
      );
    },

    _syncLabels() {
      if (!this._gl || !this._atomLabels.length) return false;
      const view = this._gl.getView(); // [x, y, z, zoom, qx, qy, qz, qw]
      // The whole view, not a chosen subset of it. view[0..2] is modelGroup.position, and it
      // counts: panning slides the model and the camera together, but with each atom pushed
      // along its own ray, a pan changes where the camera sits relative to each atom, so a
      // pan that returned early here would leave every label on the ray it wanted before the
      // pan — 4.4 px off its atom at the default zoom, the very error the ray push removes.
      const key = `${view.join("|")}|${this._gl.HEIGHT}`;
      if (key === this._labelViewKey) return false;
      this._labelViewKey = key;

      // Toward the camera, in the coordinates the anchors are written in. modelGroup carries
      // only a translation and rotationGroup carries the whole rotation, so this is the third
      // ROW of the matrix the view quaternion builds — R transposed applied to the world +z
      // the camera looks down, which is the inverse rotation because R is orthonormal.
      // Unit length by construction, so it needs no normalising.
      //
      // The factors of two are not decoration. Without them the vector is still exactly
      // right for the identity and for any rotation about z, and wrong everywhere else —
      // zero for a half-turn about y — so labels would sit correctly until the moment the
      // structure was turned, and then be swallowed by their own atoms.
      const [qx, qy, qz, qw] = view.slice(4);
      const nx = 2 * (qx * qz - qw * qy);
      const ny = 2 * (qy * qz + qw * qx);
      const nz = 1 - 2 * (qx * qx + qy * qy);

      // CSS pixels per Angstrom at the model plane. The projection's vertical half-angle is
      // fov/2 — makePerspective takes tan(fov/2) — and HEIGHT is already CSS pixels, because
      // the device pixel ratio cancels out of the sprite's own size formula.
      const distance = Math.max(1, this._gl.CAMERA_Z - view[3]);
      // The projection's vertical half-angle — makePerspective takes tan(fov/2) — with
      // HEIGHT already in CSS pixels, because the device pixel ratio cancels out of the
      // sprite's own size formula. Hoisted because the only term that varies from one label
      // to the next is the depth underneath it.
      const tanHalfFov = Math.tan((Math.PI / 360) * this._gl.fov);
      const pxPerAngstromAt = (depth) => this._gl.HEIGHT / (2 * depth * tanHalfFov);

      // The camera, in the coordinates the anchors are written in. Labels hang off
      // modelGroup, which carries only the translation view[0..2]; rotationGroup carries the
      // whole rotation R and the translation (0, 0, view[3]); and the camera itself never
      // moves from (0, 0, CAMERA_Z). Setting R*(C + t) + (0,0,view[3]) equal to that gives
      // C = distance*n - t, reusing the n above — which is R transposed applied to +z, i.e.
      // the direction of the camera, not of the push.
      const cx = nx * distance - view[0];
      const cy = ny * distance - view[1];
      const cz = nz * distance - view[2];

      // Device pixels the renderer actually puts on screen per CSS pixel. Read off the
      // renderer rather than off `window`, because `upscale` holds it at two or more and
      // that is what the label texture is really being stretched across.
      const dpr = this._gl.getRenderer().devicePixelRatio || 1;

      for (const entry of this._atomLabels) {
        // Toward the camera from this atom. One vector read twice: the push below wants its
        // direction, the size wants its component along the view.
        const dx = cx - entry.anchor.x;
        const dy = cy - entry.anchor.y;
        const dz = cz - entry.anchor.z;

        // This atom's OWN depth — exactly the `w` the perspective divide uses for a point at
        // the anchor, not an approximation of it. That is the whole of this: it is the same w
        // the sphere beside it is drawn with. The sphere imposter offsets its billboard in
        // CLIP space and zeroes adjust.z, so all four corners carry the centre's w and the
        // drawn radius is exactly r/depth. One scene-wide figure therefore cannot track
        // anything — at 3Dmol's own default zoom the nearest atom of an 8 A-deep molecule
        // sits 14% nearer than the rotation centre and the farthest 14% further, so a
        // hydrogen at the front would draw 0.52 of its own blob and an identical hydrogen at
        // the back 0.68 of its own. Zoomed in three times that spread is 0.35 against 0.85.
        // On this depth the ratio is LABEL_INK_HEIGHT / 2r at every depth, every orientation,
        // every zoom and every pane size.
        //
        // The anchor, never the pushed sprite position. The push exists to clear the label
        // from its own sphere in the depth buffer, and it is element-dependent — 0.45 A for
        // hydrogen against 0.575 for carbon — so sizing off it would restore a smaller copy
        // of this same bug (+9.9% at 5 A, +2.3% at 20 A) and make an H and a C at one depth
        // differ in size for no physical reason.
        const depth = dx * nx + dy * ny + dz * nz;

        // Hidden rather than clamped, and hidden exactly when its own sphere is. Both are
        // clipped whole rather than sliced — the sprite shader forces w = 1 before adding
        // the quad's corners, the imposter zeroes adjust.z, so in each case all four corners
        // share one z — and setSlabAndFog() holds camera.near at 1 or more unconditionally.
        // Clamping instead would hand _labelScale a depth nobody can see, pin the scale to
        // its ceiling and drive a full texture rebuild for an invisible label, then another
        // on the way back. Reachable in ordinary use: each wheel notch multiplies the
        // distance by 0.68, so six of them from the default zoom put a front atom behind the
        // camera.
        entry.sprite.visible = depth >= 1;
        if (!entry.sprite.visible) continue;

        // Fit the ink box inside both budgets, then hold it between the legibility bounds.
        // Two budgets, because one number cannot bound a box whose width is the text's.
        const perAngstrom = pxPerAngstromAt(depth);
        let k = this._labelScale(entry, perAngstrom);

        // One texel per device pixel is a sharp label; anything else is a resampled one.
        // Re-rasterise when it has drifted out of the band, at the size it is actually being
        // drawn — this is the only thing that makes a label as crisp as the spheres beside
        // it, which have no texture to outgrow.
        const texels = k * dpr;
        if (texels > LABEL_TEXELS_HI || texels < LABEL_TEXELS_LO) {
          const wanted = Math.round(entry.fontSize * texels);
          const fontSize = Math.min(LABEL_FONT_MAX, Math.max(LABEL_FONT_MIN, wanted));
          if (fontSize !== entry.fontSize) {
            this._rasteriseLabel(entry, fontSize);
            k = this._labelScale(entry, perAngstrom);
          }
        }
        entry.sprite.scale.set(k, k, 1);

        // Along this atom's own ray to the camera, never along a shared axis. The sprite
        // shader projects the anchor and divides by w before it adds the quad's corners, so
        // every point on the line from the eye through an atom lands on the same pixel: move
        // the anchor along that line and the label stays exactly on its atom, at every
        // orientation and zoom. Pushing along the view axis instead leaves x and y untouched
        // in eye space while shortening the depth, which under the perspective divide throws
        // the label radially outward — nothing at the centre of the pane, most at the edge,
        // and swinging around as the structure turns. That is the drift, and this is its
        // exact cure, not an approximation of one.
        const ray = Math.hypot(dx, dy, dz) || 1;
        const step = entry.push / ray;
        entry.sprite.position.set(
          entry.anchor.x + dx * step,
          entry.anchor.y + dy * step,
          entry.anchor.z + dz * step,
        );
      }
      return true;
    },
    async showStructure() {
      if (this.playgroundRefuses("the structure view reads a run tree, so it")) return;
      if (!this.savedPath || !this.viewer.step) return;
      this.viewer.busy = true;
      this.viewer.note = "";
      try {
        // No `step` at all is what asks for the input seeds; sending step="input" would
        // be read as a step *name*, since a step may be named anything. apiUrl() drops
        // every empty value, so the sentinel is the only case needing a line of its own.
        const url = apiUrl("/api/structure", {
          config_path: this.savedPath,
          step: this.viewer.step === "input" ? "" : this.viewer.step,
          structure_id: this.viewer.structureId,
          mode_index: this.viewer.step === "input" ? "" : this.viewer.modeIndex,
        });
        // Stop the old animation before anything can return early, or a failed Show
        // leaves the previous structure oscillating as though it were the answer.
        if (this._gl) this._gl.stopAnimate();
        const data = await this.api("GET", url);
        if (!data) {
          // Into the pane's own line as well as `flash`, which lives below the Run panel
          // and the report — a screen away from where the user is looking. Blanking this
          // and saying nothing would make a failure look like nothing happening.
          this.viewer.note = "could not show that — see the message below";
          // A mode that cannot be drawn must not follow the user to the next structure.
          // Sticky, this one field would turn one bad request into "now I cannot show
          // anything at all".
          this.viewer.modeIndex = "";
          return;
        }
        await this.mountViewerFor(data.text, { force: false });
        if (!this._gl) return;
        // From the answer, not from the form: the server decides whether a mode came back,
        // and reading the boxes again here is how the two could disagree.
        if (data.mode_index !== null && data.mode_index !== undefined) {
          // The same extended-XYZ file carries three displacement columns per atom, which
          // is what 3Dmol reads as dx/dy/dz; vibrate() only builds the frames, animate()
          // plays them.
          this._model.vibrate(10, 1, true);
          this._gl.animate({ loop: "backAndForth", interval: 60 });
        }
        this._gl.render();
        const where = data.step === null ? "seed" : `step ${data.step}`;
        this.viewer.note = `${where} · ${data.structure_id}`;
      } finally {
        this.viewer.busy = false;
      }
    },

    // ---------------- agent chat ----------------
    saveChatSettings() {
      // Three keys, not four: `chat.apiKey` is a live credential and is never persisted.
      // Adding it here would be the natural-looking edit and the wrong one.
      for (const [field, key] of Object.entries(CHAT_KEYS)) {
        storage("localStorage", "setItem", key, this.chat[field]);
      }
    },
    async chatAvailability() {
      if (this.staticMode) return;
      const state = await this.api("GET", "/api/agent/availability");
      if (!state) return;
      this.chat.presets = state.presets || {};
      if (!state.installed) this.chat.detail = state.detail;
      else if (!state.configured && !this.chat.model) {
        this.chat.detail = "pick a model in the settings below (or set CHEMREFINE_LLM_MODEL)";
      } else this.chat.detail = "";
    },

    // Methods, not getters, and called with () from the markup on purpose: the asset
    // guards resolve a bare `name` in an expression only when it is dotted or called, so
    // `get needsApiKey()` read as `needsApiKey` would be checked by nothing at all and a
    // rename would ship green. The existing getters predate that guard.

    // The shape of the selected provider: which fields mean anything, and where it points
    // when nobody says otherwise. Server-supplied, so there is one preset table.
    providerShape() {
      return this.chat.presets[this.chat.provider] || { default_url: null, needs_key: true };
    },
    needsBaseUrl() {
      return this.providerShape().default_url === null; // only `custom` has nowhere to go
    },
    needsApiKey() {
      return this.providerShape().needs_key === true;
    },
    // Green light for Send. A check must have passed for the settings as they stand;
    // armCheck() takes it away the moment any of them changes.
    chatReady() {
      return this.chat.check.ok === true;
    },

    armCheck() {
      // Disarm on *settings change*, never from chatAvailability() — that runs on every
      // panel open, and once the panel is a tab it runs on every switch, which would drop
      // a passing verdict mid-conversation.
      this._checkGen += 1; // orphan any probe still in flight for the old settings
      this.chat.check = { ok: null, findings: [], busy: false };
    },
    async runCheck() {
      if (this.playgroundRefuses("the agent drives a real tree, so it")) return;
      // A probe takes a second or two, and the settings can change under it. The
      // generation is what makes the answer belong to the settings that asked for it:
      // armCheck() bumps it, so a verdict that arrives for superseded settings is
      // dropped rather than re-arming Send against an endpoint nobody checked.
      const generation = ++this._checkGen;
      this.chat.check.busy = true;
      try {
        const data = await this.api("POST", "/api/agent/check", this._chatPayload({}));
        if (generation !== this._checkGen) return; // the settings moved on
        // A refused request leaves ok null — unchecked, not failed — and `flash` explains.
        if (data) this.chat.check = { ok: data.ok, findings: data.findings, busy: false };
      } finally {
        if (generation === this._checkGen) this.chat.check.busy = false;
      }
    },

    // Reload the config the agent just wrote, into the form the user is watching.
    // Refuses to clobber unsaved edits: it offers instead, through pendingReload.
    // Answers whether the path was dealt with: false means it did not load and the caller
    // is still holding the only route back to it (the browser dialog, or the offer banner).
    // `failure` is a chat turn's failure to report with the load: the turn saved the config
    // and then failed, and a notice that said only "loaded" would read as a success.
    async loadConfigFrom(path, { force = false, reason = "agent", failure = "" } = {}) {
      if (this.staticMode) return true; // the playground has no server to read a file from
      this.clearFit();
      this.clearExecutions();
      if (!force && (this.dirty() || this.rawEdit)) {
        // rawEdit counts as dirty even when the text matches: syncYaml() early-returns
        // while raw editing, so adopting underneath it would desync the two panes.
        this.pendingReload = { path, reason };
        return true; // handed over to the offer, which is now the route back
      }
      const data = await this.api("GET", apiUrl("/api/load", { path }));
      if (!data) return false; // flash explains; the form keeps what it had
      if (!(await this.adopt(data.yaml_text))) return false;
      this.savedPath = data.path;
      this.savedSource = data.yaml_text;
      this.pendingReload = null;
      if (this.rawEdit) {
        this.rawEdit = false;
        this.queueRoleReview();
      }
      this.recents = rememberRecent(this.recents, data.path);
      this.forgetPreviousWorkflow();
      await this.recordOnDisk();
      // Only the agent's own writes steal the tab. Open… is how you go and *look* at a
      // finished run, and yanking the pane back to the YAML is precisely the wrong answer
      // when the tab you opened it on was the Structure one.
      if (reason !== "open") this.showTab("right", "yaml");
      const loaded = `the agent wrote ${data.path} — loaded into the builder`;
      this.flash =
        reason === "open" ? `loaded ${data.path}` : failure ? `${failure}; ${loaded}` : loaded;
      return true;
    },

    // Everything on the page that describes the workflow that *was* loaded rather than the
    // form itself. Without this, Open… would leave the previous run's status table, failure
    // count and results rows on screen under the new file's name — they only refresh when
    // the Run panel is toggled — and point the viewer at a step number the new config may
    // not have.
    clearRunView() {
      this._statusGen++;
      this._resultGen++;
      clearTimeout(this._statusTimer);
      this._statusTimer = null;
      this.statusIssue = "";
      this.runStatus = this.runFailures = this.runResults = null;
      this.resultsStep = "";
    },
    forgetPreviousWorkflow() {
      this.clearFit();
      this.clearExecutions();
      this.clearRunView();
      this.report = null; // validation of a file that is no longer the one in the form
      this.tmpl = { open: false, step: null, path: "", text: "" };
      this.viewer = {
        ...this.viewer,
        step: "input",
        structureId: "",
        modeIndex: "",
        note: "",
        structures: [],
      };
      this.runTarget = ""; // a step number that meant something in the workflow just closed
      this.loadStructureList(); // savedPath is the new file by now, so these are its seeds
      // Nulling runStatus empties the panel; only its own @toggle and Refresh button ever
      // refill it, so without this an expanded Run panel would go blank on Open… and stay
      // blank.
      this.refreshStatus();
      // The drawn molecule belongs to the old tree too; leaving it up (still animating)
      // reads as the new workflow's answer.
      if (this._gl) {
        this._gl.stopAnimate();
        this.discardLabels();
        this._gl.removeAllModels();
        // Detached with the models it points at. drawLabels() guards on `_model`, so
        // left set, choosing a numbering on the blank canvas would re-label — and re-box —
        // the structure just cleared off it.
        this._model = null;
        this._gl.render();
      }
    },
    // Emit the current form and record the result as what is on disk. Awaited, not left
    // to syncYaml()'s debounce, because the caller is about to be judged clean or dirty
    // against it. The *emitted* YAML, not the file's bytes: seedWorkflowDefaults() adds
    // keys the file omits, so comparing against the file itself reads dirty at once.
    async recordOnDisk() {
      const emitted = await this.api("POST", "/api/yaml", { config: this.cfg });
      if (emitted) {
        this.yamlText = emitted.yaml_text;
        this.savedText = emitted.yaml_text;
      }
    },
    async acceptPendingReload() {
      const offer = this.pendingReload;
      if (!offer) return;
      // Cleared first so loadConfigFrom() cannot re-offer the same path to itself, but put
      // back if the load fails: the banner is the only thing that still names that file,
      // and losing it on a failed accept would lose the agent's write for good.
      this.pendingReload = null;
      const loaded = await this.loadConfigFrom(offer.path, {
        force: true,
        reason: offer.reason ?? "agent",
      });
      if (!loaded) this.pendingReload = offer;
      else if (offer.recovery) await this.monitorAfterReload(offer);
      else if (offer.canvas && this.savedPath === offer.path) await this.flowImportBuilder();
    },
    dismissPendingReload() {
      this.pendingReload = null;
    },

    _chatPayload(extra) {
      const payload = { provider: this.chat.provider, ...extra };
      if (this.chat.model) payload.model = this.chat.model;
      if (this.chat.baseUrl) payload.base_url = this.chat.baseUrl;
      // Only when the selected provider actually takes one. The key survives a provider
      // switch (so going back does not mean retyping it), but sending it to an endpoint
      // whose field the panel has hidden would hand a credential to a host the user did
      // not intend it for — a local vLLM box, say.
      if (this.chat.apiKey && this.needsApiKey()) payload.api_key = this.chat.apiKey;
      // Sourced from savedPath, not from chat state, though every line around it reads
      // this.chat.*: it is the file the *builder* has open, which is what the agent
      // should be told about.
      if (this.savedPath) payload.config_path = this.savedPath;
      return payload;
    },
    async _chatTurn(extra, { onFailure } = {}) {
      const generation = ++this._chatGen;
      this.chat.busy = true;
      let failed = {}; // a failed turn's body: the calls it ran before failing may have saved
      try {
        const data = await this.api("POST", "/api/agent/chat", this._chatPayload(extra), {
          onFailure: (body) => {
            failed = body;
            if (onFailure) onFailure(body);
          },
        });
        if (!data) {
          // The flash explains the failure; a config an approved call saved before it is
          // on disk all the same, and the form must not go on showing the old one.
          if (failed.wrote_config && generation === this._chatGen) {
            await this.loadConfigFrom(failed.wrote_config, { failure: failed.error });
          }
          return false;
        }
        if (generation !== this._chatGen) return true; // a reset won the race: drop it
        if (data.pending) {
          this.chat.pending = data.pending;
          this.chat.decisions = {};
        } else if (data.reply !== null && data.reply !== undefined) {
          this.chat.msgs.push({ who: "agent", text: data.reply });
        }
        // Outside that branch on purpose: an approved write and a fresh batch of approval
        // cards arrive in the same turn, so a reload hung off the reply branch would be
        // skipped exactly while the agent is working steadily. After the generation guard
        // above, so a turn a reset has orphaned cannot rewrite the form.
        if (data.wrote_config) await this.loadConfigFrom(data.wrote_config);
        return true;
      } catch (err) {
        this.flash = `chat request failed: ${err}`;
        return false;
      } finally {
        // Only if this turn is still the current one: an orphaned turn resolving late
        // would otherwise clear the flag belonging to the turn that replaced it, and the
        // panel would accept a second message while the first was still running.
        if (generation === this._chatGen) this.chat.busy = false;
      }
    },
    async sendChat() {
      const message = this.chat.draft.trim();
      // Gated here as well as on the button: the input's @keydown.enter reaches this
      // directly, so a :disabled attribute alone would leave the Enter path live.
      if (!message || this.chat.busy || !this.chatReady()) return;
      this.chat.msgs.push({ who: "you", text: message });
      this.chat.draft = "";
      await this._chatTurn({ message });
    },
    async decide(callId, allow) {
      // Every pending call needs a verdict before the run can resume.
      this.chat.decisions[callId] = allow;
      if (Object.keys(this.chat.decisions).length < this.chat.pending.length) return;
      const approvals = { ...this.chat.decisions };
      const heldPending = this.chat.pending;
      this.chat.pending = [];
      this.chat.decisions = {};
      const generation = this._chatGen;
      let stillPending; // what the server says is left to answer, when it says
      const landed = await this._chatTurn(
        { approvals },
        {
          onFailure: (data) => {
            if ("pending" in data) stillPending = data.pending;
          },
        },
      );
      // A resume that never reached the run — busy, unreachable, refused before it started —
      // must not swallow the verdicts: without the cards the suspended run has nothing left
      // to answer it. One that did reach it is another matter: the approved calls ran before
      // the model was asked anything, the server says nothing is pending, and the same cards
      // answered again would run those calls twice. Restore unless a reset intervened — and
      // restore what the server says is waiting when it says: this page's cards can be stale
      // (another tab moved the chat on), and cards the server no longer holds would be
      // refused on every answer. The verdicts kept are the ones for calls still waiting.
      if (!landed && stillPending !== null && this._chatGen === generation + 1) {
        const cards = stillPending ?? heldPending;
        this.chat.pending = cards;
        this.chat.decisions = Object.fromEntries(
          Object.entries(approvals).filter(([id]) => cards.some((card) => card.id === id)),
        );
      }
    },
    async resetChat() {
      // Reset everything the user can see — conversation AND the settings drawer —
      // and say so: a reset that only clears hidden server state looks broken.
      // Local state clears FIRST, so reset works even when the server call cannot
      // (a stuck busy flag, a dropped connection).
      this._chatGen += 1; // orphan any in-flight turn
      this.chat.msgs = [];
      this.chat.pending = [];
      this.chat.decisions = {};
      this.chat.draft = "";
      this.chat.busy = false;
      this.chat.provider = CHAT_DEFAULTS.provider;
      this.chat.model = "";
      this.chat.baseUrl = "";
      this.chat.apiKey = "";
      this.armCheck(); // the verdict belonged to settings that no longer exist
      for (const key of Object.values(CHAT_KEYS)) storage("localStorage", "removeItem", key);
      this.flash = "agent chat reset — conversation cleared, provider settings back to defaults";
      try {
        await this.api("POST", "/api/agent/chat", { reset: true });
      } catch {
        // Local state is already fresh; the server forgets on its next reset/turn.
      }
      this.chatAvailability();
    },

    // ---------------- browse / save ----------------
    // browseField, beside browseExec: both fill one path field from the picker.
    async browseField(fieldKey) {
      await this.openBrowseWith(`Pick ${fieldKey}`, (path) => {
        this.cfg[fieldKey] = path;
        this.syncYaml();
      });
    },
    // Where a modal should open: beside the file being worked on, since the next path is
    // almost always a sibling of it. Every picker starts here.
    startDir() {
      return this.savedPath ? parentDir(this.savedPath) : null;
    },
    // The one opener; its three callers differ only in a mode string, a title and whether
    // they carry an onPick.
    async openBrowse({ mode, title, onPick = null }) {
      this.browse = { ...this.browse, open: true, mode, onPick, title };
      await this.navigate(this.startDir());
    },
    async openBrowseWith(title, onPick) {
      await this.openBrowse({ mode: "pick", title, onPick });
    },
    async openConfig() {
      // The counterpart to Save…, and the only way to look at a finished run without
      // restarting: `chemrefine gui <path>` opens a config only once, at launch.
      await this.openBrowse({ mode: "open", title: "Open a workflow…" });
    },
    async openConfigFrom(path) {
      // Closed only once the file has actually loaded, the way saveTo() does it. Closing
      // first would let a directory, an unreadable file or a bad ~user dismiss the browser
      // and throw away wherever you have navigated to, leaving a flash and no way back.
      if (await this.loadConfigFrom(path, { reason: "open" })) this.browse.open = false;
    },
    async openSave() {
      if (!this.methodOptionsReady()) return;
      await this.openBrowse({ mode: "save", title: "Save workflow as…" });
    },
    async navigate(path) {
      const data = await this.api("GET", apiUrl("/api/browse", { path }));
      if (data) {
        this.browse.path = data.path;
        this.browse.parent = data.parent;
        this.browse.entries = data.entries;
        // The box follows the listing, so it always shows where you are and is a starting
        // point to edit rather than an empty field to retype.
        this.browse.typed = data.path;
      }
    },
    // What the typed box means depends on what the modal is for, and the server is the one
    // that knows whether a path is a directory: /api/browse answers with the listing for a
    // directory and a 400 for anything else. So a directory navigates, and anything that is
    // not one is treated as the chosen file — which is how a full path pasted straight in
    // opens a workflow, fills a path field, or names a save target, without walking to it.
    async goToTyped() {
      const typed = this.browse.typed.trim();
      if (!typed) return;
      const listing = await this.api("GET", apiUrl("/api/browse", { path: typed }), undefined, {
        quiet: true,
      });
      if (listing) {
        this.browse.path = listing.path;
        this.browse.parent = listing.parent;
        this.browse.entries = listing.entries;
        this.browse.typed = listing.path;
        return;
      }
      // Not a directory: the same three jobs pickFile() does, on a path rather than a row.
      // `name` is only read in save mode, where it is the filename box's new contents.
      // The whole path as the name, not its basename. joinPath() exists so that an absolute
      // or ~ name replaces the directory rather than hanging off it, and stripping to the
      // basename here would take that decision away from it: typing an absolute path in
      // save mode would write the file into whatever directory the listing happens to be
      // showing.
      if (this.browse.mode === "folder") {
        await this.navigate(typed);
        return;
      }
      await this.pickFile({ path: typed, name: typed });
    },
    pickHere() {
      // Directory fields (template_dir, output_dir, scratch_dir) are chosen by
      // navigating *into* the folder and taking it — clicking a file never applied.
      if (this.browse.onPick) this.browse.onPick(this.browse.path);
      this.browse.open = false;
    },
    // `async` so a caller can wait for the open to finish — goToTyped() needs to. The other
    // two branches are still synchronous: an async function's body runs straight through
    // until its first await.
    async pickFile(entry) {
      if (this.browse.mode === "open") {
        await this.openConfigFrom(entry.path);
      } else if (this.browse.mode === "pick" && this.browse.onPick) {
        this.browse.onPick(entry.path);
        this.browse.open = false;
      } else {
        this.browse.filename = entry.name;
      }
    },
    async saveTo() {
      if (
        !this.methodOptionsReady() ||
        (!this.rawEdit && this._timer !== null && !(await this.emitYaml()))
      )
        return;
      const path = joinPath(this.browse.path, this.browse.filename || "input.yaml");
      const yamlText = this.yamlText;
      const data = await this.api("POST", "/api/save", { path, yaml_text: yamlText });
      if (data) {
        this.clearFit();
        this.clearExecutions();
        if (this.savedPath !== data.path || this.savedSource !== yamlText) this.clearRunView();
        this.savedPath = data.path;
        this.savedSource = yamlText;
        // Exactly the string that was written, so dirty() is a comparison and not a guess.
        this.savedText = yamlText;
        this.browse.open = false;
        this.flash = `saved ${data.path}`;
      }
    },

    // ---------------- template editor ----------------
    observation: {
      role: "",
      node: "",
      source: "",
      inputs: "",
      settings: "",
      pending: false,
      result: null,
      error: "",
      demo: false,
    },
    inspectRoleInputs(code, id) {
      const node = this.roleNodes().find((item) => item.id === id && item.role === code);
      const action = this.schema.roles?.actions?.[code];
      if (!node || !action) return;
      const inputs = this.roleInputs(node);
      this.observation = {
        node: id,
        role: code,
        source: JSON.stringify(this.cfg),
        pending: false,
        error: "",
        inputs: JSON.stringify(inputs, null, 2),
        settings: JSON.stringify(
          Object.keys(node.settings || {}).length ? node.settings : action.settings,
          null,
          2,
        ),
        result: null,
        demo: false,
      };
      this.$refs.roleAction.showModal();
    },
    exampleEvidence() {
      const a = this.observation;
      const example = this.schema.roles?.actions?.[a.role];
      if (!example || a.pending) return;
      if (
        a.inputs !== "{}" &&
        !window.confirm(
          "Replace the open editor inputs with this synthetic example? The saved workflow stays unchanged.",
        )
      )
        return;
      Object.assign(a, {
        result: null,
        error: "",
        demo: true,
        inputs: JSON.stringify(example.inputs, null, 2),
        settings: JSON.stringify(example.settings, null, 2),
      });
    },
    roleAcceptsXYZ(code) {
      return ["T50", "T51"].includes(code);
    },
    async importRoleRecords(event) {
      const a = this.observation;
      const file = event.target.files?.[0];
      if (!file || a.pending) return;
      event.target.value = "";
      try {
        if (file.size > 1048576) throw new Error();
        const text = await file.text();
        let data;
        if (file.name.toLowerCase().endsWith(".xyz")) {
          if (!this.roleAcceptsXYZ(a.role)) throw new Error();
          const lines = text.trim().split(/\r?\n/);
          const count = Number(lines[0]);
          if (!Number.isInteger(count) || count < 1 || count > 96 || lines.length !== count + 2)
            throw new Error();
          const atoms = [],
            xyz = [];
          for (const line of lines.slice(2)) {
            const [element, ...values] = line.trim().split(/\s+/);
            if (
              !/^[A-Z][a-z]?$/.test(element) ||
              values.length !== 3 ||
              !values.map(Number).every(Number.isFinite)
            )
              throw new Error();
            atoms.push({ id: element + (atoms.length + 1), element, isotope: 0 });
            xyz.push(values.map(Number));
          }
          data = {
            D01: { id: "frame-1", unit: "angstrom", atoms, xyz },
            D13: { scope: "isolated Cartesian XYZ with row-local atom IDs" },
          };
        } else {
          data = JSON.parse(text);
          if (!data || typeof data !== "object" || Array.isArray(data)) throw new Error();
        }
        const node = this.roleNodes().find((n) => n.id === a.node);
        a.inputs = JSON.stringify(
          { ...data, ...this.roleInputs({ ...node, inputs: {} }) },
          null,
          2,
        );
        a.demo = false;
        a.result = null;
        a.error = "";
      } catch {
        a.error =
          "Choose a JSON object up to 1 MiB. Contact evidence also accepts a single plain XYZ frame in angstrom with up to 96 atoms.";
      }
    },
    async evaluateEvidence() {
      const a = this.observation;
      if (a.pending || this.staticMode) return;
      a.pending = true;
      a.result = null;
      a.error = "";
      const original = a.inputs,
        settings = a.settings;
      try {
        const response = await this.api("POST", "/api/roles/evaluate", {
          role: a.role,
          inputs: JSON.parse(original),
          settings: JSON.parse(settings),
        });
        if (original !== a.inputs || settings !== a.settings) return;
        if (response) a.result = response;
        else a.error = this.flash;
      } catch {
        a.error = "Enter valid JSON objects for both the scientific inputs and settings.";
      } finally {
        a.pending = false;
      }
    },
    applyEvidence() {
      const a = this.observation;
      if (!a.result || a.pending || a.demo) return;
      if (
        a.source !== JSON.stringify(this.cfg) ||
        !this.writeRoleEvidence(a.node, a.result, a.result.inputs)
      ) {
        a.error = "The plan changed. Reopen this task and evaluate its current inputs.";
        return;
      }
      this.$refs.roleAction.close();
    },
    async openTemplate(step) {
      const key = step.name || step.step;
      const data = await this.api(
        "GET",
        apiUrl("/api/template", {
          config_path: this.savedPath,
          step: key,
        }),
      );
      // No hint appended on failure: `api()` has already written the server's own reason,
      // and read_template's is "template … does not exist yet (scaffold_templates writes a
      // starter)" — which says it better. A hint appended here would be redundant when that
      // is the reason and nonsense when it is not (glued onto "the ChemRefine server is
      // unreachable — is `chemrefine gui` still running?").
      if (data) this.tmpl = { open: true, step: step.step, path: data.path, text: data.text };
    },
    async saveTemplate() {
      const data = await this.api("POST", "/api/template", {
        config_path: this.savedPath,
        step: this.tmpl.step,
        text: this.tmpl.text,
      });
      if (data) {
        this.clearFit();
        this.flash = `saved ${data.path}`;
        this.tmpl.open = false;
      }
    },
  };
}

/** The union of declared option keys for the passthrough note. */
function engineAndNmsKeys(engineFields, nmsFields) {
  return engineFields.concat(nmsFields).map((field) => field.key);
}
