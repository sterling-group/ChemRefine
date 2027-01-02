// biome-ignore lint/correctness/noUnusedVariables: composed by the desktop builder.
function guidedTutorials() {
  const items = lessonChapters().map(([id, page, title, mode, instructions, check]) => ({
    id,
    page,
    title,
    mode,
    steps: instructions.map(([control, text, destination]) => ({
      control,
      text,
      page: destination || page,
    })),
    check,
  }));
  const pages = [...new Set(items.map((row) => row.page))];
  const byID = new Map(items.map((row) => [row.id, row]));
  const embeddedPanels = { 75: "transfer", 76: "mode", 77: "irc" };
  const normalize = (text) =>
    String(text || "")
      .toLowerCase()
      .normalize("NFKD")
      .replace(/[‐-―·]/g, " ")
      .replace(/\s+/g, " ")
      .trim();
  const cleanProgress = (data) => {
    const id = byID.has(data?.id) ? data.id : "";
    const done = [
      ...new Set(Array.isArray(data?.done) ? data.done.filter((k) => byID.has(k)) : []),
    ];
    const positions = {};
    for (const item of items) {
      const value = data?.positions?.[item.id];
      if (Number.isInteger(value) && value >= 0 && value < item.steps.length)
        positions[item.id] = value;
    }
    return { id, done, positions };
  };
  let previous = null,
    spot = null,
    timeout = null,
    detach = null;
  const removeSpot = () => {
    if (timeout !== null) clearTimeout(timeout);
    timeout = null;
    spot?.classList.remove("lesson-focus");
    spot = null;
  };
  const visible = (element) =>
    !!element?.getClientRects().length && window.getComputedStyle(element).visibility === "visible";
  const navigatorFor = (page) =>
    Array.from(document.querySelectorAll(".workspace-nav button")).find((b) =>
      b
        .getAttribute("@click")
        ?.includes(page === "quantum" ? "qOpen(" : "showPage('" + page + "')"),
    );
  return {
    guide: {
      open: false,
      pointer: false,
      left: false,
      query: "",
      scope: "all",
      filter: "all",
      list: true,
      note: "",
      count: items.length,
      ...cleanProgress(),
    },
    lessonDraft() {
      return cleanProgress(this.guide);
    },
    lessonRestore(data) {
      this.lessonPointer(false);
      removeSpot();
      Object.assign(this.guide, cleanProgress(data), {
        note: "",
        open: false,
        list: true,
        query: "",
        scope: "all",
        filter: "all",
      });
    },
    lessonPages() {
      return pages;
    },
    lessonPageLabel(page) {
      if (!page) return "";
      if (page === "quantum")
        return (
          (typeof document !== "undefined" && navigatorFor(page)?.textContent.trim()) || "Quantum"
        );
      return this.destinations[page] || page;
    },
    lessonItem() {
      return byID.get(this.guide.id) || null;
    },
    lessonNumber() {
      return this.guide.positions[this.guide.id] || 0;
    },
    lessonStep() {
      return this.lessonItem()?.steps[this.lessonNumber()];
    },
    lessonCurrentPage() {
      return this.page === "builder" && this.tabs?.left === "quantum" ? "quantum" : this.page;
    },
    lessonTarget() {
      return this.lessonStep()?.page;
    },
    lessonHere() {
      const item = this.lessonItem();
      if (!item || this.lessonTarget() !== this.lessonCurrentPage()) return false;
      return (
        this.page !== "pathways" ||
        !embeddedPanels[item.id] ||
        this.way?.tab === embeddedPanels[item.id]
      );
    },
    lessonResults() {
      const g = this.guide,
        terms = normalize(g.query).split(" ").filter(Boolean);
      return items.filter((item) => {
        if (g.scope !== "all" && item.page !== g.scope) return false;
        if (g.filter === "done" && !g.done.includes(item.id)) return false;
        if (g.filter === "next" && g.done.includes(item.id)) return false;
        if (g.filter === "new" && Number(item.id) < 68) return false;
        if (!terms.length) return true;
        const words = normalize(
          [
            item.id,
            item.title,
            item.mode,
            this.lessonPageLabel(item.page),
            ...item.steps.map((step) => step.text + " " + step.control),
            item.check,
          ].join(" "),
        );
        return terms.every((term) => words.includes(term));
      });
    },
    lessonShow() {
      if (!this.desktopMode || this.staticMode) return;
      const g = this.guide;
      g.note = "";
      if (g.open) {
        this.lessonHide();
        return;
      }
      if (typeof document !== "undefined") previous = document.activeElement;
      g.open = true;
      this.$nextTick?.(() => {
        (g.list ? this.$refs.lessonSearch : this.$refs.lessonTitle)?.focus({ preventScroll: true });
      });
    },
    lessonHide() {
      removeSpot();
      this.guide.open = false;
      this.guide.note = "";
      previous?.focus?.({ preventScroll: true });
      previous = null;
    },
    lessonKeys(event) {
      if (
        !this.desktopMode ||
        this.staticMode ||
        event.defaultPrevented ||
        event.repeat ||
        event.isComposing ||
        event.ctrlKey ||
        event.metaKey ||
        event.altKey
      )
        return;
      const g = this.guide;
      const inside = event.target?.closest?.(".lesson-box");
      const typing = event.target?.closest?.("input,textarea,select,[contenteditable=true]");
      if (event.key === "Escape" && g.open && (inside || !typing)) this.lessonHide();
      else if (event.key === "?" && !typing) this.lessonShow();
      else if (!typing && inside && !g.list && g.open && event.key === "ArrowRight")
        this.lessonStepBy(1);
      else if (!typing && inside && !g.list && g.open && event.key === "ArrowLeft")
        this.lessonStepBy(-1);
      else return;
      event.preventDefault();
    },
    lessonBrowse(scope = "all") {
      removeSpot();
      const g = this.guide;
      Object.assign(g, {
        list: true,
        note: "",
        scope: pages.includes(scope) ? scope : "all",
        query: "",
        filter: "all",
      });
      this.$nextTick?.(() => this.$refs.lessonSearch?.focus({ preventScroll: true }));
    },
    lessonSelect(id, restart = false) {
      if (!byID.has(id)) return;
      removeSpot();
      const g = this.guide;
      g.id = id;
      g.note = "";
      g.list = false;
      if (restart || !Object.hasOwn(g.positions, id)) g.positions[id] = 0;
      this.$nextTick?.(() => this.$refs.lessonTitle?.focus({ preventScroll: true }));
    },
    lessonStepBy(delta) {
      const g = this.guide,
        item = this.lessonItem();
      if (!item || ![1, -1].includes(delta)) return;
      removeSpot();
      g.note = "";
      g.positions[item.id] = Math.min(
        item.steps.length - 1,
        Math.max(0, this.lessonNumber() + delta),
      );
    },
    lessonMark() {
      const g = this.guide,
        item = this.lessonItem();
      if (!item || this.lessonNumber() !== item.steps.length - 1) return;
      if (g.done.includes(item.id)) g.done = g.done.filter((k) => k !== item.id);
      else g.done.push(item.id);
      g.note = "";
    },
    lessonNext() {
      const g = this.guide,
        index = items.indexOf(this.lessonItem());
      for (let offset = 1; offset < items.length; offset++) {
        const candidate = items[(index + offset) % items.length];
        if (!g.done.includes(candidate.id)) return candidate;
      }
      return null;
    },
    // Opening a lesson never touches the application state. Only this explicit
    // navigation button may switch workspace. Never synthesize a product click.
    async lessonGo() {
      const item = this.lessonItem();
      if (!item || this.lessonHere() || !this.desktopMode || this.staticMode) return;
      const g = this.guide;
      g.note = "";
      removeSpot();
      const target = this.lessonTarget();
      if (target === "quantum") {
        if (!this.qOpen) {
          g.note = "The optional quantum panel is unavailable in this installation.";
          return;
        }
        await this.qOpen();
      } else {
        if (this.lessonCurrentPage() !== target) await this.showPage(target);
        const tab = embeddedPanels[item.id];
        if (g.open && g.id === item.id && tab && this.page === "pathways" && this.way?.tab !== tab)
          await this.pathTab(tab);
      }
      if (g.open && g.id === item.id && !this.lessonHere())
        g.note = "Continue when the workspace is ready.";
    },
    lessonLocate() {
      const g = this.guide,
        item = this.lessonItem();
      if (!item) return;
      removeSpot();
      const term = this.lessonStep().control;
      const targets = [
        ...document.querySelectorAll(
          "header button.theme-switch, #workspace button, #workspace [aria-label], #workspace summary, #workspace label, #workspace h2, #workspace h3, main button, main summary, main label, main h2, main h3",
        ),
      ];
      // All targets are labels, never typed form values. A match only scrolls
      // and outlines an element. It cannot submit, select or toggle anything.
      const needle = normalize(term);
      const candidates = targets
        .map((el) => [el, normalize(el.getAttribute("aria-label") || el.textContent)])
        .filter(([, name]) => name.length <= 160 && name.includes(needle))
        .sort((a, b) => a[1].length - b[1].length);
      const match = this.lessonHere() ? candidates.find(([el]) => visible(el))?.[0] : null;
      const nav = navigatorFor(this.lessonTarget());
      spot = match || (!this.lessonHere() && visible(nav) ? nav : null);
      if (!spot) {
        g.note =
          "Look for “" +
          term +
          "” after completing the prerequisites. Some controls only appear with compatible data.";
        return;
      }
      g.note = match
        ? "Highlighted “" + term + "”."
        : "Choose " + this.lessonPageLabel(this.lessonTarget()) + " in the sidebar.";
      spot.scrollIntoView({ block: "center", inline: "nearest", behavior: "instant" });
      spot.classList.add("lesson-focus");
      const a = spot.getBoundingClientRect(),
        b = this.$refs.lessonBox.getBoundingClientRect();
      if (a.right > b.left && a.left < b.right && a.bottom > b.top && a.top < b.bottom)
        g.left = !g.left;
      timeout = setTimeout(removeSpot, 3800);
    },
    lessonPointer(on) {
      detach?.();
      detach = null;
      this.guide.pointer = false;
      if (!on || !this.desktopMode || this.staticMode) return;
      const cursor = this.$refs.lessonCursor,
        pulse = this.$refs.lessonPulse;
      if (!cursor || !pulse) return;
      this.guide.pointer = true;
      const hide = () => {
        cursor.hidden = pulse.hidden = true;
      };
      const move = (e) => {
        if (!Number.isFinite(e.clientX) || !Number.isFinite(e.clientY)) return;
        cursor.hidden = false;
        cursor.style.transform = "translate3d(" + e.clientX + "px," + e.clientY + "px,0)";
      };
      const click = (e) => {
        move(e);
        pulse.hidden = false;
        pulse.style.transform = cursor.style.transform;
        pulse.classList.remove("lesson-pop");
        void pulse.offsetWidth;
        pulse.classList.add("lesson-pop");
      };
      document.addEventListener("pointermove", move, true);
      document.addEventListener("pointerdown", click, true);
      document.documentElement.addEventListener("pointerleave", hide);
      window.addEventListener("blur", hide);
      detach = () => {
        document.removeEventListener("pointermove", move, true);
        document.removeEventListener("pointerdown", click, true);
        document.documentElement.removeEventListener("pointerleave", hide);
        window.removeEventListener("blur", hide);
        hide();
      };
    },
  };
}

// Stable IDs 01–67 match the existing recording syllabus. No browser or filesystem source is required.
function lessonChapters() {
  return [
    [
      "01",
      "home",
      "Find the right workspace",
      "Local",
      [
        [
          "Load example",
          "Start a practice session and load nicotinamide. Keep any unsaved work separate.",
        ],
        ["Frontier orbitals", "Rotate the structure. Check the formula and find its frontier gap."],
        ["Start a study", "Choose a study goal and read the example workflow before opening it."],
      ],
      "You can identify the current molecule and the first operation in the proposed study.",
    ],
    [
      "02",
      "home",
      "Choose light or dark mode",
      "Local",
      [
        ["Dark mode", "Note the current theme, then switch it in the top toolbar."],
        [
          "Start a study",
          "Compare the goal cards, labels and the molecular preview in the two themes.",
        ],
        ["Dark mode", "Return to your preferred appearance. Check a second workspace."],
      ],
      "Both themes keep the same structure, settings and selection.",
    ],
    [
      "03",
      "library",
      "Read the bond preview",
      "Local",
      [
        ["All", "Browse all workflows and search for ethylene glycol."],
        [
          "Conformer screening",
          "Select the ethylene glycol example and inspect the input geometry.",
        ],
        [
          "Input geometry",
          "Trace both C–O contacts and the C–C contact. Compare another structure.",
        ],
      ],
      "The preview suggests connectivity from coordinates. It cannot assign a unique bond order.",
    ],
    [
      "04",
      "library",
      "Find a paper calculation",
      "Local",
      [
        ["Paper examples", "Filter to paper examples. Choose a paper and a scientific case."],
        [
          "Scientific case",
          "Find the H₃ transfer example. Inspect all five frames and the validation notes.",
        ],
        ["CPU only", "Clear the filters and compare CPU-only workflows."],
      ],
      "The source record distinguishes published inputs, reconstruction and measured validation.",
    ],
    [
      "05",
      "library",
      "Make a working copy",
      "Local",
      [
        ["All", "Find a water single point. Review the included input and geometry files."],
        [
          "Open builder",
          "Choose a new empty lesson directory. Use the copy-and-open control for this example.",
        ],
        [
          "Workflow settings",
          "In Builder inspect the copied input, template and destination before editing.",
        ],
      ],
      "A working copy has its own files. The original library item remains available.",
    ],
    [
      "06",
      "molecules",
      "Measure a water molecule",
      "Local",
      [
        ["Load water", "Load water, enable labels and fit the molecule to the view."],
        ["Labels", "Clear the selection and pick O followed by H. Read the separation in Å."],
        ["Clear", "Clear again. Pick H, O, H in the atom table to get the bond angle."],
      ],
      "O is the angle vertex. Rotating the view leaves both measurements unchanged.",
    ],
    [
      "07",
      "molecules",
      "Understand structure formats",
      "Local",
      [
        [
          "File",
          "Open a MOL with known connectivity. Compare it with XYZ coordinates of the same structure.",
        ],
        [
          "SMILES",
          "Enter CCO and generate a 3D ethanol structure. Inspect explicit hydrogen positions.",
        ],
        ["Export XYZ", "Check charge and spin before saving an XYZ to a new lesson directory."],
      ],
      "The coordinate file omits bond declarations. Preserve the graph separately.",
    ],
    [
      "08",
      "molecules",
      "Turn coordinates into a study",
      "Local",
      [
        [
          "Play",
          "Open a multi-frame XYZ with fixed atom order. Play it, pause and select the first frame.",
        ],
        [
          "Use all frames",
          "Check that charge and spin apply to every frame before choosing a batch.",
        ],
        [
          "Create and open in Builder",
          "For a first study use one water frame, neutral singlet, single-point energy and a fresh output folder.",
        ],
      ],
      "The working copy opens in Builder without submitting a calculation.",
    ],
    [
      "09",
      "geometry",
      "Track ordered frames and contacts",
      "Local",
      [
        [
          "Track",
          "From Molecules choose Track & constrain on an ordered trajectory. Verify each element and index first.",
        ],
        ["Play", "Select atoms 1 and 2. Step through the frames, watching the tracked distance."],
        ["Changing contacts", "Inspect changing contacts and compare with the plotted values."],
      ],
      "An index labels the same atom in every frame only if the original order is preserved.",
    ],
    [
      "10",
      "geometry",
      "Freeze atoms and set a target",
      "Local",
      [
        ["Freeze selected", "On a water frame choose O and freeze it in a practice draft."],
        [
          "Set target",
          "Pick O and one H. Enter a 1.05 Å target. Separate conflicting rules into different drafts.",
        ],
        [
          "Original",
          "Compare the original and trial geometries and inspect the active constraints.",
        ],
      ],
      "A requested constraint is distinguishable from a converged result.",
    ],
    [
      "11",
      "sketch",
      "Sketch, move and undo",
      "Local",
      [
        ["Draw", "In an empty practice sketch, place carbon and connect oxygen."],
        ["Move", "Check the bond order. Move the oxygen and erase it."],
        ["Undo", "Undo the deletion. Try Redo, restore the sketch and add hydrogens."],
      ],
      "The saturated neutral C–O structure has formula CH₄O.",
    ],
    [
      "12",
      "sketch",
      "Check imported bonds and relax geometry",
      "Local",
      [
        ["Suggest bonds", "Open a water XYZ. Review the proposed O–H contacts and formal charges."],
        ["Confirm bonds", "Confirm only verified bonds and charges."],
        [
          "Relax geometry",
          "In a separate draft generate CCO from SMILES. Compare the initial geometry and a relaxed copy.",
        ],
      ],
      "A force-field relaxation provides a starting geometry. The electronic energy remains unknown.",
    ],
    [
      "13",
      "sketch",
      "Pin measurements and export a figure",
      "Local",
      [
        [
          "Measure",
          "Build CCCC. Pick the first two carbons, then three, then four in chain order.",
        ],
        ["Pin", "Pin each distance, angle or dihedral before starting the next measurement."],
        [
          "Image",
          "Move an end atom slightly. Check how the pinned values update and review the figure controls.",
        ],
      ],
      "The atom order and units accompany each measurement.",
    ],
    [
      "14",
      "sketch",
      "Place a fragment intelligently",
      "Local",
      [
        ["Fragments", "Build benzene from c1ccccc1. Select a ring carbon bearing hydrogen."],
        [
          "Preview",
          "Choose Hydroxyl and preview its attachment. Inspect bond length and contacts.",
        ],
        ["Attach group", "Discard the first preview, try another site, then attach and undo."],
      ],
      "The sketch changes only when you accept a placement.",
    ],
    [
      "15",
      "sketch",
      "Control fragment orientation",
      "Local",
      [
        [
          "Fragments",
          "In fresh benzene choose Custom SMILES and enter *OC. The star marks the attachment site.",
        ],
        ["Twist", "Preview, adjust Twist and compare Best fit. Note the first bonded atom."],
        ["Discard", "Discard the trial and compare *CO at the same site."],
      ],
      "The two attachment orders connect different elements to the ring.",
    ],
    [
      "16",
      "sketch",
      "Scan a torsion and select a conformer",
      "Local",
      [
        [
          "Torsion scan",
          "Start with butane and select C1–C2–C3–C4. Drag the dihedral and return to Original.",
        ],
        [
          "Step size",
          "Use a 15° rigid step for a local 24-point profile. Compare a relaxed profile.",
        ],
        ["Original", "Select a low-energy conformer and compare its geometry with the original."],
      ],
      "A periodic scan should not double-count the endpoints as distinct conformers.",
    ],
    [
      "17",
      "sketch",
      "Review a quantum torsion scan",
      "Engine",
      [
        ["Torsion scan", "Prepare a rigid 60° scan of butane with explicit hydrogens."],
        [
          "Quantum single points",
          "Choose HF, STO-3G and a singlet. Check the same atoms and geometries at each angle.",
        ],
        [
          "Review quantum scan",
          "Inspect the number of frames and local CPU limits. Stop at the review.",
        ],
      ],
      "Single-point evaluations leave each supplied geometry fixed.",
    ],
    [
      "18",
      "sketch",
      "Save and reuse the molecular graph",
      "Local",
      [
        ["Fit", "Load nicotinamide. Rotate, fit and check the style before exporting a 4K figure."],
        [
          "Export structure",
          "Save a structure with its graph as MOL or SDF, plus coordinates as XYZ.",
        ],
        ["Use in Molecules", "Reopen the SDF and inspect its atoms and bonds in Molecules."],
      ],
      "The graph file carries information absent from the XYZ.",
    ],
    [
      "19",
      "sketch",
      "Fill an iron coordination site",
      "Local",
      [
        [
          "Catalyst",
          "Under Centre choose the single-metal iron N4Py example and open the complex.",
        ],
        ["Sites", "Inspect the five Fe–N contacts using Shell only, Polyhedron and Sites."],
        [
          "Ligands",
          "Choose water at site F. Check the proposed orientation and close contacts before attaching.",
        ],
      ],
      "The remaining coordination vacancy is filled by one donor.",
    ],
    [
      "20",
      "sketch",
      "Place a bidentate ligand",
      "Local",
      [
        ["Centre", "Use a square-planar Ni(II) template in a practice complex."],
        [
          "Find atoms",
          "Under Ligands enter NCCN. Select the first and last nitrogens in donor order.",
        ],
        [
          "Preview placement",
          "Choose adjacent free sites or Auto-select and inspect the chelate geometry.",
        ],
      ],
      "Both donors bind the same centre. Check strain before accepting.",
    ],
    [
      "21",
      "sketch",
      "Change a metal assembly",
      "Local",
      [
        ["Metals", "Start with one empty centre. Preview a second centre offset by 3 Å along X."],
        [
          "Add another metal",
          "Accept the trial and switch between M1 and M2. Check the active geometry.",
        ],
        [
          "Move partner sphere",
          "Move the partner sphere. Review the metal separation and attached ligands.",
        ],
      ],
      "Both coordination spheres remain distinguishable after the change.",
    ],
    [
      "22",
      "sketch",
      "Rebuild a shared chloride bridge",
      "Local",
      [
        ["Clusters", "Load the ruthenium arene dimer. Find one shared chloride."],
        [
          "Remove",
          "Preview removing that bridge. In a disposable copy, accept and inspect both vacancies.",
        ],
        [
          "Bridge",
          "Choose chloride and the two Ru sites. Inspect both metal–donor distances before accepting.",
        ],
      ],
      "One bridging atom occupies sites on two metals.",
    ],
    [
      "23",
      "sketch",
      "Compare spanning and three-centre bridges",
      "Local",
      [
        ["Clusters", "Open the copper acetate paddlewheel and trace both donors of one acetate."],
        [
          "Bridge",
          "Compare a shared donor with a ligand that spans two centres through different donors.",
        ],
        ["Centre", "Switch to the triiron oxo core. Count how many metals share the oxygen."],
      ],
      "Donor count and metal count describe different aspects of a bridge.",
    ],
    [
      "24",
      "sketch",
      "Build a sandwich complex",
      "Local",
      [
        ["Centre", "Create an Fe(II) centre with a linear template."],
        [
          "π Face",
          "Choose a cyclopentadienyl ring at 1.65 Å centroid height. Check and attach one face.",
        ],
        ["Twist", "Preview the opposite face. Try a 36° twist and inspect the two centroids."],
      ],
      "The ring centroids sit on opposite sides of the metal.",
    ],
    [
      "25",
      "sketch",
      "Inspect hapticity and export a site report",
      "Local",
      [
        [
          "Clusters",
          "Inspect the ethene face in the Zeise anion and the arene in bis(benzene)chromium.",
        ],
        ["π Face", "Compare tilt, slip and Flip face on a preview, then discard the trial."],
        ["Charge", "Review charge and site assignments before saving a site report."],
      ],
      "η counts bound atoms on one face. μ describes how many metal centres a ligand bridges.",
    ],
    [
      "26",
      "sketch",
      "Optimize and replay a geometry",
      "Engine",
      [
        ["Electronic structure", "Use the stretched H₂ example and select Optimize."],
        [
          "Freeze",
          "Choose HF, def2-SVP, neutral singlet and freeze atom 1. Review without launching.",
        ],
        [
          "Review calculation",
          "With a completed result, replay the steps and inspect displacement and convergence.",
        ],
      ],
      "Only a converged final frame supports a claim about an optimized geometry.",
    ],
    [
      "27",
      "sketch",
      "Search for a ground-state candidate",
      "Engine",
      [
        ["Spin search", "On neutral H₂ select multiplicities one and three."],
        [
          "Relax each state",
          "Compare the fixed-geometry search with the option to relax each state independently.",
        ],
        [
          "Review calculation",
          "Inspect comparable completed energies, spin contamination and convergence flags.",
        ],
      ],
      "The lowest credible result is a candidate among the tested states.",
    ],
    [
      "28",
      "sketch",
      "Read magnetic coupling and spin colors",
      "Engine",
      [
        ["Coupling", "For stretched H₂ check HF, def2-SVP and local spin ½ at each site."],
        [
          "Spin colors",
          "In a completed result inspect the opposite-spin solution. Check the two local spin signs.",
        ],
        [
          "Spin multiplets",
          "Inspect the exchange convention and multiplet ladder before exporting.",
        ],
      ],
      "The sign of an exchange constant is meaningful only with its Hamiltonian convention.",
    ],
    [
      "29",
      "sketch",
      "Recognize an unresolved catalyst result",
      "Evidence",
      [
        [
          "Electronic structure",
          "Use a previously completed copper dimer result or inspect the small-example setup.",
        ],
        ["Coupling", "Check both centres, charge, local spins and stability diagnostics."],
        [
          "Spin colors",
          "Identify any failed convergence or delocalized spin before reading a ranking.",
        ],
      ],
      "A failed diagnostic can leave the magnetic assignment unresolved.",
    ],
    [
      "30",
      "orbitals",
      "Inspect the HOMO–LUMO gap",
      "Local",
      [
        ["Load example", "Open nicotinamide. Find the highest occupied and lowest vacant levels."],
        ["Pin gap", "Change the window size and pin the gap for comparison."],
        [
          "Orbital lab",
          "Open the selected frontier field and compare the phase colors in the lab.",
        ],
      ],
      "The gap is the difference of orbital energies, with the displayed units.",
    ],
    [
      "31",
      "orbitals",
      "Compare imported spin channels",
      "Local",
      [
        [
          "Import levels",
          "Paste a table with index, occupation, energy and spin. Check the selected energy unit.",
        ],
        [
          "Analyze",
          "Analyze separate alpha and beta series. Read any incomplete-occupation warnings.",
        ],
        ["Pin gap", "Pin each valid gap separately. Review the exported table and figure."],
      ],
      "The occupied and empty levels used for a gap come from one spin channel.",
    ],
    [
      "32",
      "orbitals",
      "Review a local orbital calculation",
      "Engine",
      [
        [
          "Calculate",
          "Build water with explicit hydrogens. Check geometry, charge and singlet multiplicity.",
        ],
        ["Review calculation", "Review method, basis size and local limits without launching."],
        [
          "Save figure",
          "With a completed result, inspect both frontier surfaces and review the data export.",
        ],
      ],
      "The displayed energies and fields belong to the same reviewed calculation.",
    ],
    [
      "33",
      "visuals",
      "Read a signed cube field",
      "Local",
      [
        ["Electronic surfaces", "Open a signed molecular orbital cube with known units."],
        ["Load field", "Start at contour 0.02. Rotate, lower opacity and compare the two signs."],
        ["XY slice", "Scrub through central planes and compare the sign change across a node."],
      ],
      "Reversing the entire phase leaves the orbital density unchanged.",
    ],
    [
      "34",
      "visuals",
      "Map a second field onto a density",
      "Local",
      [
        [
          "Electronic surfaces",
          "Choose electrostatic potential on density. Select aligned density and potential cubes in that order.",
        ],
        ["Load field", "Vary the density contour and the potential color limit separately."],
        ["XY slice", "Compare the colored 3D surface with a slice through the potential."],
      ],
      "Both files share axes, atom positions, dimensions and origin.",
    ],
    [
      "35",
      "visuals",
      "Plot IR, Raman and UV-Vis",
      "Local",
      [
        ["Spectra", "Choose IR transitions and load known frequencies and intensities."],
        [
          "Plot spectrum",
          "Compare sticks at width zero with a Gaussian width of 35 cm⁻¹. Repeat for Raman.",
        ],
        [
          "Measured trace",
          "Switch to a measured UV–Vis trace. Review axes and units before export.",
        ],
      ],
      "A broadened line model remains distinct from measured data.",
    ],
    [
      "36",
      "builder",
      "Design a workflow by task",
      "Local",
      [
        [
          "Workflow settings",
          "Open a disposable workflow. Check charge, multiplicity, input path and output folder.",
        ],
        ["Single-point energy", "Add a single-point task followed by a ranking step."],
        ["Check plan", "Review step order, expected records and missing inputs."],
      ],
      "Each step has an explicit input and produces a named result.",
    ],
    [
      "37",
      "builder",
      "Connect roles on the workflow map",
      "Local",
      [
        ["Workflow map", "Select an earlier source and a compatible later task."],
        ["Connect from here", "Choose the record that should feed the later task."],
        ["Disconnect", "Disconnect, undo, then check the plan and linked inputs."],
      ],
      "A connection should carry the scientific record the next task actually needs.",
    ],
    [
      "38",
      "builder",
      "Inspect evidence, YAML and templates",
      "Local",
      [
        [
          "Review examples",
          "Open a task with examples and inspect its settings, units and output records.",
        ],
        [
          "Return to my records",
          "Return to your own records. Compare Plan, input.yaml and Structure.",
        ],
        [
          "Structure",
          "Inspect a template in a disposable copy. Keep file paths relative where possible.",
        ],
      ],
      "The plan, input and template describe the same working copy.",
    ],
    [
      "39",
      "builder",
      "Understand run review and history",
      "Tour",
      [
        ["Run", "Open the run panel of a saved draft. Check the destination and selected steps."],
        ["Run on", "Inspect inputs, target and resources. Leave the submission unconfirmed."],
        ["History", "Compare a saved execution receipt with the selected workflow revision."],
      ],
      "A receipt identifies a past attempt without starting another.",
    ],
    [
      "40",
      "builder",
      "Use the Agent panel responsibly",
      "Tour",
      [
        ["Agent", "Open the Agent tab in a clean profile. Keep credentials hidden."],
        [
          "Connection",
          "Identify where the provider and connection would be configured. Do not send data.",
        ],
        [
          "Review",
          "Inspect approval controls. Review proposed edits and side effects before allowing a tool.",
        ],
      ],
      "Text suggestions and authorized actions are separate decisions.",
    ],
    [
      "41",
      "quantum",
      "Draft a local VQE task",
      "Local",
      [
        [
          "Draft local VQE",
          "From a blank unsaved workflow, use the quantum panel to draft a local VQE task.",
        ],
        ["Edit task", "Check statevector placement and choose a hydrogen geometry."],
        ["Workflow settings", "Review charge zero, multiplicity one and the generated workflow."],
      ],
      "The task points to a local simulator and includes a molecular input.",
    ],
    [
      "42",
      "quantum",
      "Estimate workload without hardware",
      "Local",
      [
        [
          "Estimate saved workflow",
          "Open a saved demonstration workflow beside its hydrogen coordinates.",
        ],
        ["Validate", "Validate the saved file. Estimate it without changing the placement."],
        [
          "Real QPU",
          "Compare simulated and real-device counts. Preserve unknown circuit counts as unknown.",
        ],
      ],
      "An estimate does not demonstrate hardware execution.",
    ],
    [
      "43",
      "quantum",
      "Review IBM access and results",
      "Tour",
      [
        [
          "IBM Quantum",
          "Inspect the collapsed account panel without connecting or revealing identifiers.",
        ],
        [
          "Run and results",
          "Read backend limits and the approval sequence using sanitized prior records only.",
        ],
        ["View results", "Inspect uncertainty in a completed simulator result."],
      ],
      "A sampled estimate includes statistical uncertainty. Device placement requires a separate decision.",
    ],
    [
      "44",
      "compute",
      "Compare local, SSH and Slurm routes",
      "Tour",
      [
        ["This computer", "Compare local work with the connection types in a clean profile."],
        [
          "Add a connection",
          "Locate software, worker and destination settings. Leave credentials and hosts blank.",
        ],
        [
          "Review transfer",
          "Trace the review and reconnection sequence without testing, transferring or running.",
        ],
      ],
      "You can identify where the files would go and which system would do the work.",
    ],
    [
      "45",
      "compute",
      "Understand scheduler review and collection",
      "Tour",
      [
        ["Remote Slurm", "Read the Prepare panel using a reference example or a saved workflow."],
        [
          "Worker Python",
          "Identify the interpreter, partition and requested resources without checking access.",
        ],
        [
          "Jobs",
          "Inspect the receipt and collection controls using an existing sanitized report only.",
        ],
      ],
      "A scheduler ID plus a recorded destination lets you resume tracking without resubmitting.",
    ],
    [
      "46",
      "cloud",
      "Read launch limits and billing controls",
      "Tour",
      [
        [
          "Launch limits",
          "Find the spending controls in a blank profile. Leave account settings untouched.",
        ],
        [
          "Plan before you spend",
          "Read through worker count, lifetime, reservations and estimated charges.",
        ],
        [
          "Recovery",
          "Locate recovery and release controls without provisioning or stopping anything.",
        ],
      ],
      "A cost estimate depends on duration and capacity. Actual billing must be verified.",
    ],
    [
      "47",
      "pools",
      "Plan one bounded local pool",
      "Local",
      [
        ["New pool", "Prepare a sample local pool. Keep remote and cloud workers off."],
        [
          "This computer",
          "Choose one worker, two CPUs, zero GPUs and a 30-minute deadline. Check the local rate.",
        ],
        ["Save", "Review the limit fields and use a unique name if saving a disposable draft."],
      ],
      "The planned pool is limited to this computer and has no active run.",
    ],
    [
      "48",
      "jobs",
      "Recover a receipt without duplicating work",
      "Evidence",
      [
        [
          "Needs attention",
          "Compare Active, Needs attention and Complete in a demonstration profile.",
        ],
        [
          "Open in Builder",
          "Inspect a finished receipt and locate the input revision and linked journal.",
        ],
        [
          "Monitor workflow",
          "Compare opening the workflow with following a recorded run. Do not retry an uncertain submission.",
        ],
      ],
      "The receipt and journal refer to one identified attempt.",
    ],
    [
      "49",
      "monitor",
      "Read geometry and convergence",
      "Evidence",
      [
        ["Use Builder file", "Open a local, completed demonstration workflow. Pause live updates."],
        ["Latest", "Choose a step and structure, then scrub older frames and return to Latest."],
        [
          "Energy",
          "Read energy, RMS gradient, displacement and SCF status together when available.",
        ],
      ],
      "A lower energy alone cannot establish convergence.",
    ],
    [
      "50",
      "monitor",
      "Interpret resources and alerts",
      "Tour",
      [
        [
          "Resources",
          "Inspect CPU and memory for an existing local result. Leave remote targets unchanged.",
        ],
        ["Job alerts", "Locate the alert conditions without changing notification settings."],
        ["Pause", "Pause screen updates and note which readings stop changing."],
      ],
      "Paused monitoring does not stop a running process. Missing GPU data is unknown.",
    ],
    [
      "51",
      "studies",
      "Build a parameter sweep",
      "Local",
      [
        [
          "Load water",
          "In the single-point grid load water with charge zero and multiplicity one.",
        ],
        ["Method", "Enter PBE and PBE0, def2-SVP and def2-TZVP, gas phase and one CPU per case."],
        [
          "Preview sweep",
          "Choose a new parent folder and preview the sweep. Review one input before writing.",
        ],
      ],
      "Two methods crossed with two bases give four planned cases.",
    ],
    [
      "52",
      "studies",
      "Benchmark signed differences",
      "Evidence",
      [
        ["Benchmarks", "Select compatible archived observations for the same energy difference."],
        ["From", "Check the From and To states, the reference source, conditions and units."],
        [
          "Add comparison",
          "Compare a second method in its own column and inspect signed deviations.",
        ],
      ],
      "Reversing the state order changes the sign of the difference.",
    ],
    [
      "53",
      "studies",
      "Cluster conformers",
      "Evidence",
      [
        [
          "Conformers",
          "Open an archived conformer set. Verify atom identity, order and energy field.",
        ],
        [
          "Temperature",
          "Set the RMSD threshold and temperature. Confirm row order only when established.",
        ],
        ["Cluster and rank", "Compare a representative, its members and their relative energies."],
      ],
      "The reported count depends on both the structures and the chosen threshold.",
    ],
    [
      "54",
      "studies",
      "Keep a notebook and export SI",
      "Evidence",
      [
        [
          "Notebook",
          "Choose a disposable archived revision and step. Record an observation separately from a hypothesis.",
        ],
        ["Save entry", "Add a source and save only to the intended practice revision."],
        [
          "Preview SI",
          "Review methods, units and provenance. Save the supporting information to an empty directory if needed.",
        ],
      ],
      "A reader can trace the observation back to its calculation.",
    ],
    [
      "55",
      "results",
      "Archive and find a calculation",
      "Evidence",
      [
        [
          "Archive a run",
          "Choose a completed local training run with its inputs and outputs intact.",
        ],
        [
          "Review archive",
          "Enter its source, label and producer. Inspect counts, warnings and destination.",
        ],
        [
          "Archived results",
          "After any deliberate practice archive, find the record again by label.",
        ],
      ],
      "The archived observation identifies a specific run, step and revision.",
    ],
    [
      "56",
      "results",
      "Compare two observations",
      "Evidence",
      [
        ["Archived results", "Choose one observation and record its method and state."],
        [
          "Pin structure",
          "Pin the structure and select a second compatible result. Compare the displayed units.",
        ],
        ["Copy to Molecules", "Inspect structure history or track atoms using the two records."],
      ],
      "The comparison uses the intended quantity, unit and geometry.",
    ],
    [
      "57",
      "results",
      "Draw a reaction energy profile",
      "Evidence",
      [
        [
          "Reaction diagram",
          "Choose compatible archived observations with established assignments.",
        ],
        [
          "Add state",
          "Add them in path order. Check labels, reference zero and any step warnings.",
        ],
        ["Export", "Move one state and undo it. Review each connection before saving a figure."],
      ],
      "The path uses one energy convention and a documented reference state.",
    ],
    [
      "58",
      "results",
      "Overlay structures and verify the fit",
      "Evidence",
      [
        ["Structure overlay", "Set reference and comparison structures with a verified atom map."],
        [
          "Fit atoms",
          "Select the subset used to align the structures. Choose a pair for measurement.",
        ],
        [
          "Overlay pair",
          "Rotate the view and compare the fitted subset RMSD with the all-atom RMSD.",
        ],
      ],
      "The reported deviation includes a defined atom selection and alignment.",
    ],
    [
      "59",
      "projects",
      "Create and register a workflow",
      "Local",
      [
        ["New project", "Choose a disposable training location and a unique project ID."],
        ["Review change", "Check the destination before confirming the practice project."],
        ["Register workflow", "Choose a bundled example. Review its files and intended revision."],
      ],
      "The registered workflow can be found under the project ID.",
    ],
    [
      "60",
      "projects",
      "Create an ordered dataset",
      "Evidence",
      [
        [
          "Add local result",
          "Use a trusted training archive in a practice project. Verify the associated workflow.",
        ],
        [
          "New dataset",
          "Choose a key, title and version. Add a result, step and observation in order.",
        ],
        ["Review change", "Check row order and source links before saving the training dataset."],
      ],
      "The ordered dataset can be traced to the chosen result revisions.",
    ],
    [
      "61",
      "projects",
      "Trace, compare and reproduce",
      "Evidence",
      [
        ["Trace provenance", "Open a version and follow one of its dependencies."],
        [
          "Compare versions",
          "Pin it and choose a second version of the same kind. Inspect the differences.",
        ],
        [
          "Reproduce in Builder",
          "Review a workflow copy using a fresh destination without rerunning it.",
        ],
      ],
      "The original and proposed reproduction have distinct destinations.",
    ],
    [
      "62",
      "projects",
      "Check backups and restore safely",
      "Local",
      [
        [
          "Back up",
          "Choose a disposable project and an empty backup folder. Verify the source and destination.",
        ],
        [
          "Restore points",
          "Locate a snapshot containing project.json. Leave retention settings unchanged.",
        ],
        [
          "Restore a snapshot",
          "Review its digest and a fresh destination. Stop before replacing existing data.",
        ],
      ],
      "A snapshot is only a recovery candidate until restoration is verified.",
    ],
    [
      "63",
      "tools",
      "Plan engine installation on multiple targets",
      "Tour",
      [
        ["Engines", "Inspect the list of available local engines and their dependencies."],
        ["Install on", "Compare separate and combined environments for this computer."],
        [
          "Review",
          "Check compatibility, disk space and the proposed interpreter. Stop before installation.",
        ],
      ],
      "The plan names a destination and an environment for each engine.",
    ],
    [
      "64",
      "tools",
      "Locate external programs and licenses",
      "Tour",
      [
        ["External programs", "Compare the existing executable and installation-folder options."],
        [
          "Use in Builder",
          "Find how a verified program would be linked to a workflow. Leave paths unchanged.",
        ],
        ["License", "Check the program’s licensing terms and the responsible installation method."],
      ],
      "A saved path is separate from a verified, licensed executable.",
    ],
    [
      "65",
      "tools",
      "Interpret a validation report",
      "Engine",
      [
        ["Validation", "Open an existing, sanitized scientific validation report."],
        ["Scientific contracts", "Select a case and read its observed value, reference and units."],
        [
          "Tolerance",
          "Compare the absolute deviation with its tolerance and identify skipped cases.",
        ],
      ],
      "A skipped check does not demonstrate a passing result.",
    ],
    [
      "66",
      "tools",
      "Check for updates from QUAC",
      "Tour",
      [
        ["Updates", "In the standalone app read the installed revision and release source."],
        ["Automatic updates", "Compare manual, notification and background download modes."],
        [
          "Save preferences",
          "Locate the apply and restart controls. Leave preferences unchanged during this walkthrough.",
        ],
      ],
      "An available download is distinct from an installed revision.",
    ],
    [
      "67",
      "tools",
      "Prepare safe support evidence",
      "Tour",
      [
        ["Diagnostics", "Inspect available report sections in a clean local profile."],
        [
          "Preview",
          "Review the summary privately. Check for file paths, identifiers and credentials before sharing.",
        ],
        [
          "Save private JSON",
          "Prepare a reproduction note with the build, steps and observed issue.",
        ],
      ],
      "A support example contains the minimum evidence needed to reproduce a problem.",
    ],
    [
      "68",
      "orbital-lab",
      "Read an orbital ladder and potential map",
      "Local",
      [
        [
          "Water · singlet",
          "Load the offline water calculation and inspect its occupied and virtual levels.",
        ],
        [
          "LUMO",
          "Select LUMO, then HOMO. Rotate both fields at the same angle and compare phases.",
        ],
        [
          "Electrostatic potential",
          "Inspect the density contour and potential color limit separately. Compare an XY slice.",
        ],
      ],
      "The potential and density share a grid. Changing the color limit leaves the geometry fixed.",
    ],
    [
      "69",
      "orbital-lab",
      "Compare spin channels and spin density",
      "Local",
      [
        [
          "OH · doublet",
          "Open the hydroxyl radical and check its multiplicity and spin expectation.",
        ],
        ["β spin", "Compare α and β occupations in their separate ladders."],
        [
          "Spin density",
          "Select the difference field. Compare signs on the surface and the central slice.",
        ],
      ],
      "The radical has nine electrons. Its α and β counts differ by one.",
    ],
    [
      "70",
      "orbital-lab",
      "Interpret a transition pair",
      "Local",
      [
        ["Water · singlet", "Choose the closed-shell example. Read the single-particle gap."],
        [
          "NTO pairs",
          "Compare the singlet excitation to the gap. Inspect the leading pair weight.",
        ],
        [
          "Particle",
          "Toggle Hole and Particle. Add a pair summary and your chosen view to the report.",
        ],
      ],
      "The pair weight describes a transition decomposition. It is independent of the oscillator strength.",
    ],
    [
      "71",
      "orbital-lab",
      "Decompose a transition matrix",
      "Local",
      [
        [
          "Import transition",
          "Open the transition editor. Keep the two-row example or enter a 2 × 2 diagonal matrix with values 0.60 and 0.80.",
        ],
        ["Decompose matrix", "Decompose the real occupied-by-virtual block. Choose each pair."],
        [
          "Add pair to report",
          "Read the coefficient signs and normalized weights. Compare the two pairs.",
        ],
      ],
      "The example gives 64% and 36%. Spatial orbitals require a wavefunction.",
    ],
    [
      "72",
      "network",
      "Compare reaction branches",
      "Local",
      [
        [
          "Competing paths",
          "Open the competing-path example. Trace the starting state, barriers and product branches.",
        ],
        [
          "Temperature",
          "Read the energy and standard-state conventions. Set a positive temperature and review any assumptions.",
        ],
        [
          "Recalculate",
          "Recalculate. Inspect product fractions and the temperature sweep before adding the figure to a report.",
        ],
      ],
      "The preferred path is evaluated with the stated kinetic model and conditions.",
    ],
    [
      "73",
      "network",
      "Track conformer populations",
      "Local",
      [
        ["Conformers", "Open the conformer example and inspect state degeneracies."],
        ["Energy unit", "Compare relative energies in a common unit. Check the temperature range."],
        [
          "Add to report",
          "Inspect the populations at two temperatures and capture the chosen view.",
        ],
      ],
      "An equilibrium population describes a specified ensemble, separate from a reaction rate.",
    ],
    [
      "74",
      "screening",
      "Screen catalyst geometries",
      "Local",
      [
        [
          "Pd / Pt / Ni comparison example",
          "Load the comparison example and check the proposed candidates and spin states.",
        ],
        [
          "Generate and measure",
          "Generate the small geometry set. Select an entry and inspect contact warnings.",
        ],
        [
          "Set reference",
          "Set a reference and compare a second candidate. Check mapped atoms before adding the map to a report.",
        ],
      ],
      "Geometric screening helps choose further tests. It does not establish catalytic activity.",
    ],
    [
      "75",
      "pathways",
      "From an H₃ study to a publication figure",
      "Local",
      [
        [
          "Hydrogen transfer",
          "Use the recorded example. Open Input and reference to check the workflow, DOI and method. Leave Review run untouched. The five-frame calculation is already included.",
        ],
        [
          "Electronic state",
          "Choose the neutral doublet. Inspect ROHF and CASSCF(3,3), the spin expectation and the three active occupations. Compare the two cation states only within their own energy references.",
        ],
        [
          "Play",
          "Play the five geometries. Pause at frame 3. Compare both H–H distances, the central energy and the endpoints. Record the sampled barrier in kJ/mol.",
        ],
        [
          "Add panel",
          "Return to the doublet. Add a structure panel at frame 3. Use the second Add panel beside the electronic state selector to capture the energy profile.",
        ],
        [
          "Build study report",
          "Choose Build study report. This brings the calculation into Publication as evidence, alongside your panels.",
        ],
        [
          "Evidence",
          "Verify Evidence identifies the recorded H₃ example. Confirm both panels belong to it. Describe the coordinate, relative zero and limitations in Interpretation.",
          "publication",
        ],
        [
          "Generate preview",
          "Generate the print proof. Review every page, axis unit, caption, reference and data source. Fix omissions before saving.",
          "publication",
        ],
        [
          "Save report and supporting files",
          "Choose a fresh local destination. Save the report and supporting files if desired. Compare the energy table with the five plotted points.",
          "publication",
        ],
      ],
      "The figure retains the calculation source. A sampled maximum alone cannot certify a transition state.",
    ],
    [
      "76",
      "pathways",
      "Inspect an imaginary mode",
      "Local",
      [
        ["Single mode", "Choose the single-mode example. Read the frequency and assignment."],
        ["Play", "Play the displacement and identify which bonds change in opposite directions."],
        [
          "Two modes",
          "Compare the second example. Check whether the motion supports the proposed chemistry.",
        ],
      ],
      "One imaginary frequency by itself cannot prove the intended reaction.",
    ],
    [
      "77",
      "pathways",
      "Follow a reaction path",
      "Local",
      [
        [
          "IRC endpoints",
          "Inspect the illustrative coordinates and check the atom order. This example is not a calculated IRC.",
        ],
        [
          "Play",
          "Step from the first frame to the last. Compare the changing contacts with the energy trace.",
        ],
        [
          "Reference reactant",
          "Inspect both endpoints and any contact warnings. For your own calculated path, compare two verified reference frames.",
        ],
      ],
      "The endpoints should agree with the proposed reactant and product identities.",
    ],
    [
      "78",
      "publication",
      "Assemble a multi-panel report",
      "Local",
      [
        [
          "Publication",
          "First add a field, energy profile or catalyst map in its workspace. Verify the report title and evidence.",
        ],
        [
          "Caption",
          "In Publication inspect panel order, titles and captions. Include method, units and a clear source.",
        ],
        [
          "Generate preview",
          "Preview the final page. Review the destination before exporting to a new folder.",
        ],
      ],
      "Check that every panel is legible and traces to its own source.",
    ],
    [
      "79",
      "sessions",
      "Recover a workspace draft",
      "Local",
      [
        ["Sessions", "Open Sessions and inspect the sections in a saved practice draft."],
        ["Save", "Keep a separate copy of the current draft before testing recovery."],
        [
          "Restore",
          "Check the revision and restore only the intended practice data. Recheck calculation settings before reuse.",
        ],
      ],
      "Restoring a draft must never be interpreted as confirmation to run a calculation.",
    ],
  ];
}
