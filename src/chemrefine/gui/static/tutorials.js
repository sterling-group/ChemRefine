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
          "header button.theme-switch, .nv-toolbar button, .nv-dock [aria-label], .nv-dock button, .nv-dock label, #workspace button, #workspace [aria-label], #workspace summary, #workspace label, #workspace h2, #workspace h3, #workspace strong, main button, main summary, main label, main h2, main h3",
        ),
      ];
      // All targets are labels, never typed form values. A match only scrolls
      // and outlines an element. It cannot submit, select or toggle anything.
      const needle = normalize(term);
      const candidates = targets
        .map((el) => {
          // Labels wrapping long option lists need only their visible caption.
          const label =
            el.tagName === "LABEL" && el.firstChild?.nodeType === 3
              ? el.firstChild.textContent.trim()
              : "";
          return [el, normalize(el.getAttribute("aria-label") || label || el.textContent)];
        })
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
    [
      "80",
      "hub",
      "Keep molecular evidence with a study",
      "Local",
      [
        [
          "Overview",
          "Start in Overview. Choose a practice study or create a separate one with New study.",
        ],
        [
          "Add from 3D builder",
          "Check the current builder molecule, then add a copy. Select its entry under Molecules to limit the evidence list.",
        ],
        [
          "Workspace or note",
          "Choose Notebook entry. Enter a label and a short observation including its source, conditions and uncertainty.",
        ],
        [
          "Add record",
          "Check the target molecule before adding the observation. Find the saved entry and note its record ID.",
        ],
        [
          "Draft and notes",
          "Cite the record ID in a sentence. Choose Save edits and check the revision. Review project export shows what would leave the study.",
        ],
      ],
      "Switch between the molecule and All records. Can you trace your claim back to its source and identify the saved revision?",
    ],
    [
      "81",
      "hub",
      "Explore a Pareto front and active learning",
      "Local",
      [
        [
          "Discovery",
          "Use a practice study. Open Discovery and inspect the metal, ligand, substituent and multiplicity choices.",
        ],
        [
          "Illustration",
          "Load the illustration to replace the practice design. Compare the observed barrier and selectivity on the teal Pareto front.",
        ],
        [
          "Next experiments",
          "Switch between expected improvement and highest uncertainty. Keep the objective and noise assumption fixed.",
        ],
        [
          "Rank designs",
          "Rank again. Compare the proposed rows, predicted means and uncertainties. Check which rows have a matching 3D structure.",
        ],
        [
          "Clear illustration",
          "Clear the example before using your own observations. Generate a fresh design and inspect its Input template.",
        ],
      ],
      "Can you distinguish a measured tradeoff from a model estimate? A candidate label by itself has no calculable geometry.",
    ],
    [
      "82",
      "hub",
      "Review a calculation batch and its dependencies",
      "Tour",
      [
        [
          "Experiments",
          "Choose a practice study, then open Experiments. Check any existing stages and execution receipts first.",
        ],
        [
          "Try water",
          "Select the water seed. Choose one pose and a compatible multiplicity. Inspect the basis and time limit.",
        ],
        [
          "Optimize before single-point energy",
          "Enable optimization to introduce a dependency. Decide whether reuse of matching successful calculations is appropriate.",
        ],
        [
          "Review local batch",
          "Review method, basis, stage order and resource bounds. Stop at Dismiss. Running or resuming a batch requires a separate decision.",
        ],
        [
          "Experiment graph",
          "For an existing run, inspect the parent state, attempts and input identity. A flagged parent can block dependent work.",
        ],
      ],
      "Explain which geometry a child stage needs and how you would check for interrupted or reused work before retrying.",
    ],
    [
      "83",
      "hub",
      "Audit benchmark coverage and version drift",
      "Local",
      [
        [
          "Validation",
          "Open Validation. Choose H₃ reference and inspect its observable, unit and provenance.",
        ],
        [
          "Illustrative regression",
          "Load the illustrative regression. Read the convergence and spin columns, including unknown observations.",
        ],
        [
          "Baseline version",
          "Check the baseline and tolerance. Match each method and version to the same reference cases.",
        ],
        [
          "Compare versions",
          "Compare MAE, RMSE and signed bias. Identify excluded rows and inspect the paired confidence intervals.",
        ],
        [
          "Signed residuals by case",
          "Change the tolerance and compare again. Identify a changed value that does or does not cross the new regression threshold.",
        ],
      ],
      "Can you explain both the paired-case denominator and the sign of a residual? Report coverage alongside accuracy.",
    ],
    [
      "84",
      "hub",
      "Review evidence locally and inspect optional sharing",
      "Tour",
      [
        [
          "Assistant",
          "Select a practice study with evidence. Open Assistant and choose one or two records whose original calculations you can inspect.",
        ],
        [
          "Review goal",
          "Choose Check reliability or Compare calculations. Ask a focused question without private details. Leave optional external review off.",
        ],
        [
          "Prepare review",
          "Prepare the local checks. Match each cited record ID to its source and flag any missing evidence.",
        ],
        [
          "Evidence note",
          "Decide which claims belong in the manuscript. A separate Swarm plan can expose text outside the study. Stop before any import or dispatch.",
        ],
      ],
      "Which statement is backed directly by a record and which needs another measurement? Never infer approval from a prepared review.",
    ],
    [
      "85",
      "hub",
      "Compare activation barriers and assign a design",
      "Evidence",
      [
        [
          "Discovery",
          "Open Discovery. Find Activation barriers. Check that competing channels start from one common reactant reference.",
        ],
        [
          "Two-path example",
          "Load the synthetic paths at 298.15 K. Compare the electronic ranking with the free-energy ranking and inspect how the barrier bounds overlap.",
        ],
        [
          "Kinetic share",
          "Compare the conditional kinetic shares with their worst-case ranges. State why this synthetic example cannot be assigned to a candidate.",
        ],
        [
          "Use Results profile",
          "For a real comparison choose an archived Gibbs profile or a network with original references. Match temperature, solvent, standard state and calculation settings.",
        ],
        [
          "Review barriers",
          "Check each source citation, mode, endpoint and convergence record. Verify that irreversible competition and equal prefactors are reasonable before reviewing.",
        ],
        [
          "Assign to design",
          "With a ranked design of your own, match the candidate and channel. Verify the source before assigning. Save study evidence can retain the checked profile separately.",
        ],
      ],
      "What does an overlap in barrier bounds allow you to conclude? Distinguish a direct-channel estimate from full network selectivity.",
    ],
    [
      "86",
      "modeling",
      "Draw in 2D and check a stereocenter in 3D",
      "Local",
      [
        [
          "Draw",
          "Choose Draw and start a New drawing. Click the center of the sheet to place a carbon.",
        ],
        [
          "Element",
          "Choose fluorine and drag from the carbon into blank space. Repeat from the same carbon with chlorine and bromine. Leave all bonds single.",
        ],
        [
          "Generate 3D",
          "Generate the conformer. Verify that one H completes the central carbon. Compare the atom positions with the wedge or dash on the drawing.",
        ],
        [
          "Stereochemistry",
          "Read the assigned R or S label. Choose the other configuration and compare the updated drawing and stereochemical SMILES.",
        ],
        [
          "Undo",
          "Undo the change and confirm that the assignment returns. For a stereogenic double bond, inspect E and Z in the same section.",
        ],
      ],
      "The two configurations have the same connectivity. Verify their labels from the 3D structures before transferring either one.",
    ],
    [
      "87",
      "modeling",
      "Move atoms with live relaxation and restraints",
      "Local",
      [
        [
          "Edit",
          "Load a finite, nonmetal molecule with explicit H and at least four connected atoms. Turn on Labels.",
        ],
        [
          "Relax while dragging",
          "Enable live relaxation. Drag an atom slightly and watch its neighbors respond. Hold Shift during a second drag to move in depth.",
        ],
        [
          "Pick an atom by number",
          "Choose two atoms for a distance. Set a nearby target. Repeat with three atoms for an angle or four for a signed dihedral.",
        ],
        [
          "Set target",
          "Use Set target after each selection. Check the ordered atom labels and the units of every restraint.",
        ],
        [
          "Relax",
          "Relax without a drag pin. Compare actual and target values and check the convergence message. Inspect Close contacts.",
        ],
      ],
      "Which degree of freedom was fixed during the drag? Explain why a harmonic restraint may retain a nonzero residual.",
    ],
    [
      "88",
      "modeling",
      "Find and enforce a symmetry operation",
      "Local",
      [
        [
          "Symmetry",
          "Start with a nearly symmetric water molecule. Open Symmetry and set the tolerance to 0.05 Å.",
        ],
        [
          "Find operations",
          "Search for a mirror and a C2 rotation. Compare the plane normal or axis with the current geometry.",
        ],
        [
          "Enforce",
          "Enforce a C2 match that exchanges the two hydrogens. Check the O–H distances by picking each pair in turn.",
        ],
        [
          "Find operations",
          "Repeat the search at tighter tolerance. Check whether that same operation remains and inspect close contacts.",
        ],
      ],
      "Can you verify the chosen operation independently? An incomplete search cannot rule out other symmetries.",
    ],
    [
      "89",
      "modeling",
      "Inspect a crystal and periodic contacts",
      "Evidence",
      [
        [
          "Cell",
          "Open Cell with a full-occupancy CIF 1.x structure. Start with one repeat in each direction.",
        ],
        [
          "Import CIF",
          "Import the file. Check the site count, lattice vectors and red, green and blue cell edges against the source.",
        ],
        [
          "Close contacts",
          "Compare the minimum-image contact distance with the direct Cartesian measurement between picked sites. Identify any close periodic copies.",
        ],
        [
          "Rebuild from original CIF",
          "Change one repeat to two and rebuild from the original file. Verify the corresponding cell vector and doubled site count.",
        ],
        [
          "Export cell",
          "Inspect the expanded CIF export settings. The resulting P1 file lists sites explicitly and omits bond and charge assignments.",
        ],
      ],
      "Can you explain a short contact between two sites that look far apart in the displayed cell?",
    ],
    [
      "90",
      "modeling",
      "Place explicit solvent and render a molecular animation",
      "Local",
      [
        [
          "Solvent",
          "Start with a small finite molecule. Choose water, a small count, a placement seed and a shell width.",
        ],
        [
          "Place solvent",
          "Add the solvent and inspect Close contacts. Undo, repeat with the same seed, then try a different seed.",
        ],
        [
          "Export",
          "Open Export and choose a ray-traced PNG. Check the camera direction and the image dimensions.",
        ],
        [
          "Export format",
          "Choose Turntable GIF for rigid rotation or select four consecutive atoms around an open-chain single bond for a torsion GIF.",
        ],
        [
          "Existing local folder",
          "Review the destination before saving. For a saved file, verify its JSON geometry and record any omitted guides in the figure caption.",
        ],
      ],
      "Distinguish the packed starting cluster from an equilibrated solvent ensemble, and the rigid animation from a dynamics trajectory.",
    ],
    [
      "91",
      "bonding",
      "Compare activation strain with a pinned reference",
      "Local",
      [
        [
          "Tables & comparisons",
          "Choose Activation strain. Load the synthetic example and identify the fixed, relaxed fragment references.",
        ],
        [
          "Pin reference",
          "Pin the table. In the current input change only the AB energy at coordinate 4 from −149.978 to −149.977 hartree, using an ASCII minus sign.",
        ],
        [
          "Analyze table",
          "Analyze again and select Total in Plot. Compare coordinate 4 with its matching reference label.",
        ],
        [
          "Values",
          "Check that the change is about +0.628 kcal/mol and the strain terms are unchanged. Check for unmatched labels before comparing other files.",
        ],
      ],
      "A sampled maximum identifies a point to investigate. What additional evidence would establish a saddle?",
    ],
    [
      "92",
      "bonding",
      "Trace orbital interactions and decomposition terms",
      "Local",
      [
        [
          "Tables & comparisons",
          "Open Tables & comparisons. Choose Energy decomposition and load the example. Check signs and whether dispersion has already been included.",
        ],
        [
          "Values",
          "Compare the signed component sum with the reported interaction. Inspect the residual at the compressed geometry.",
        ],
        [
          "Analysis",
          "Switch to ETS-NOCV channels. Compare the eigenvalue magnitudes with the signed orbital contributions. Check which channels were included.",
        ],
        [
          "Analysis",
          "Switch to NBO donor–acceptor. Find the largest reported E(2), identify the donor and acceptor and check the units of the gap.",
        ],
        [
          "Add findings",
          "Review the example provenance before adding any findings to a practice report.",
        ],
      ],
      "Can you distinguish a decomposition term, a deformation pair and a perturbative stabilization? None alone gives a bond dissociation energy.",
    ],
    [
      "93",
      "bonding",
      "Check topology, reactivity and multireference diagnostics",
      "Local",
      [
        [
          "Tables & comparisons",
          "Select QTAIM critical points. Inspect the signs of three ordered Hessian eigenvalues and verify their sum against the Laplacian.",
        ],
        [
          "Analysis",
          "Choose Condensed Fukui indices. Match all atoms across the three charge states. Check both sums and the dual descriptor.",
        ],
        [
          "Analysis",
          "Switch to Multireference occupations. Find the spatial orbitals furthest from zero and two and note the included orbital range.",
        ],
        [
          "Analysis",
          "Choose T1 and D1. Compare the saddle with its endpoints, keeping the reference and frozen-core convention fixed.",
        ],
      ],
      "Which observations warrant a higher-level check? Neither supplied critical points nor diagnostic thresholds alone establish chemical accuracy.",
    ],
    [
      "94",
      "bonding",
      "Read NCI, IGMH and localization fields",
      "Local",
      [
        [
          "3D fields",
          "Open 3D fields. Choose NCI and load the Gaussian pair demo. Identify the density source and sampled grid.",
        ],
        [
          "Isovalue",
          "Change the isovalue slightly. Compare the rotated surface with the signed-density interaction plot.",
        ],
        [
          "XY slice",
          "Switch to XY slice and scan neighboring planes. Record the color limit before comparing views.",
        ],
        [
          "Field",
          "Inspect IGMH inputs. Derivation needs two matching Hirshfeld-partitioned fragment densities. Review the different inputs for ELF and LOL.",
        ],
        [
          "Field",
          "For an ETS-NOCV deformation cube, check the channel identity and sign convention before interpreting integrated gain and loss.",
        ],
      ],
      "Can you identify which quantity sets the surface and which sets its color? Small features require grid and box convergence checks.",
    ],
    [
      "95",
      "mechanisms",
      "Map an elementary step and preview ammonia inversion",
      "Local",
      [
        [
          "Ammonia inversion",
          "In a practice draft select ammonia inversion. Check the neutral singlet and the repeated hydrogen rows in both endpoints.",
        ],
        [
          "Auto-map",
          "Inspect the proposed atom correspondence. Equivalent hydrogens can give competing matches.",
        ],
        [
          "Product row for each reactant atom",
          "Enter 1 2 3 4 for the supplied ordered example, then choose Preview map.",
        ],
        [
          "Play",
          "Play the interpolated geometry. Check that nitrogen crosses the plane of the three hydrogens and each hydrogen retains its identity.",
        ],
      ],
      "An interpolation can reveal a bad atom map. What evidence would be needed to turn this preview into a calculated reaction path?",
    ],
    [
      "96",
      "mechanisms",
      "Choose a saddle or intermediate search",
      "Engine",
      [
        [
          "Algorithm",
          "Compare climbing NEB with growing string. For the ammonia example keep five images and inspect the HF basis.",
        ],
        [
          "Waypoint or TS seed",
          "Inspect how a waypoint follows reactant atom order. Direct TS refinement starts from a saddle guess. Intermediate tests a candidate minimum.",
        ],
        [
          "Preview map",
          "Return to climbing NEB and review the ordered endpoints. Leave Second spin off for this practice setup.",
        ],
        [
          "Review local search",
          "Review the basis count, engine version and limits. Stop at Dismiss. No launch is needed to complete the review.",
        ],
      ],
      "How would you test whether a distinct minimum connects to both endpoints? Each adjacent step needs its own search.",
    ],
    [
      "97",
      "mechanisms",
      "Validate an IRC and compare competing saddles",
      "Evidence",
      [
        [
          "Recent searches",
          "Reopen a completed saddle search from this window. Record the ordered endpoints, charge, spin, method and basis.",
        ],
        [
          "Lowest vibration",
          "Inspect the lowest mode. Verify one significant imaginary frequency with the intended motion and check both endpoint frequency sets.",
        ],
        [
          "Stationary point checks",
          "Trace both IRC branches. Confirm each maps to a different optimized reference, then review gradients and spin diagnostics.",
        ],
        [
          "Competing searches",
          "Compare matched runs. Similar saddle geometries can indicate duplicate pathways. For a second-spin screen inspect clean sign-changing gaps.",
        ],
        [
          "Add diagram",
          "Check the reactant zero and energy convention before adding the electronic diagram to a practice report.",
        ],
      ],
      "A vertical gap bracket suggests a possible crossing. Which thermodynamic and nonadiabatic information is still missing?",
    ],
    [
      "98",
      "dynamics",
      "Simulate concentrations, selectivity and uncertainty",
      "Local",
      [
        [
          "Concentrations",
          "Open the example closed batch. Read the initial concentrations and follow each reactant through the intermediate to the product channels.",
        ],
        [
          "Solve trajectories",
          "Solve the example and compare the times of maximum intermediate concentration and product formation. Check for conservation and integration warnings.",
        ],
        [
          "Observation frame",
          "Move the time slider and switch between Light and Heavy. Compare the total product ratio with the isotope factor for the selected step.",
        ],
        [
          "Pressure order",
          "Inspect the temperature and pressure grid. Set extra pressure order to zero, solve again and compare rows at the same temperature.",
        ],
        [
          "Barrier σ",
          "Change the barrier uncertainty and solve again. Compare the light and heavy trajectories and the spread from sampled barriers.",
        ],
      ],
      "Can you explain why the final product fraction depends on observation time? A sensitivity scan is conditional on the supplied rate model.",
    ],
    [
      "99",
      "dynamics",
      "Trace energetic span around a catalytic cycle",
      "Local",
      [
        [
          "Energetic span",
          "Choose Energetic span. Read each ordered row as one intermediate and its following saddle. Keep a common free-energy reference.",
        ],
        [
          "Analyze cycle",
          "Check the net reaction free energy and run the analysis. Identify the turnover-determining transition state and intermediate.",
        ],
        [
          "Intermediate | G",
          "Inspect the pair contributions and compare the dominant span with the largest adjacent barrier. Change one saddle and analyze again.",
        ],
      ],
      "The cycle can cross its starting point between the determining states. How does the net reaction free energy enter that comparison?",
    ],
    [
      "100",
      "dynamics",
      "Combine conformers with qRRHO corrections",
      "Local",
      [
        [
          "Ensembles",
          "Open Ensembles and compare conformer energies, degeneracies and positive vibrational mode counts. Check that vibrational terms have not already been added.",
        ],
        [
          "Calculate ensemble",
          "Calculate the ensemble. Identify the most populated conformer and check that all Boltzmann weights sum to one within display precision.",
        ],
        [
          "qRRHO cutoff",
          "Change the low-frequency cutoff. Recalculate and compare the free-energy lowering and population shifts with the first result.",
        ],
      ],
      "Can you distinguish degeneracy from a duplicate conformer? Check the input energy reference before attributing a population shift to entropy.",
    ],
    [
      "101",
      "dynamics",
      "Estimate a kinetic isotope effect",
      "Local",
      [
        [
          "Isotope effect",
          "Choose Isotope effect. Match light and heavy spectra for the same reactant and saddle. Each transition state needs one negative mode.",
        ],
        [
          "Estimate isotope effect",
          "Estimate the light-to-heavy rate ratio. Check the sign of the heavy-minus-light activation free-energy difference.",
        ],
        [
          "Temperature",
          "Keep any external correction fixed and repeat at a second temperature. Compare the harmonic and low-frequency contributions.",
        ],
        [
          "Concentrations",
          "In Concentrations, distinguish the isotope dependence of a single step from a network’s apparent product ratio.",
        ],
      ],
      "Which terms came from vibrations and which were supplied separately? A transition-state estimate alone cannot establish tunneling.",
    ],
    [
      "102",
      "protocols",
      "Review a composite water calculation",
      "Local",
      [
        [
          "Water",
          "In a practice draft open Prepare workflow. Select Water with charge 0 and multiplicity 1. Keep the native engine.",
        ],
        [
          "Protocol",
          "Choose Optimize → frequencies → single point. Use PBE for geometry and modes and PBE0 for the final energy. Leave both bases on auto.",
        ],
        [
          "Review inputs",
          "Review the three stages. Compare the resolved orbital bases and the core model for each element. Check CPU cores and memory per rank.",
        ],
        [
          "File to inspect",
          "Read the templates and a rendered example. Find the geometry reference and compare the method at each stage. Stop before saving.",
        ],
      ],
      "Which stage supplies the final energy? Which output would you inspect to check the character of the optimized structure?",
    ],
    [
      "103",
      "protocols",
      "Check solvation, auxiliary bases and correlated refinement",
      "Local",
      [
        [
          "Water",
          "Use the neutral singlet water example with the native composite protocol. Choose an automatic basis for the final energy.",
        ],
        [
          "C-PCM solvent",
          "Choose water as the continuum. Set Waters to add to 2. Review inputs and find the solvent assembly before the optimization.",
        ],
        [
          "Single-point method",
          "Select RI-B2PLYP. Review again and identify the auxiliary correlation basis in the final stage.",
        ],
        [
          "Single-point method",
          "Switch to DLPNO-CCSD(T), review and locate TightPNO. Check resource notes and the singlet restriction. Leave the plan unsaved.",
        ],
      ],
      "How many atoms are added as explicit solvent? Explain why a continuum setting, a cluster geometry and an energy refinement answer different questions.",
    ],
    [
      "104",
      "protocols",
      "Inspect a GPU single point before choosing a target",
      "Local",
      [
        [
          "Engine",
          "Select the GPU option for neutral singlet water. Check which protocol and solvent options remain available.",
        ],
        [
          "Single-point method",
          "Select PBE0 with def2-SVP. Review the inputs and find the density-fitting and CUDA settings.",
        ],
        [
          "Generated files",
          "Inspect the generated script and workflow. Identify the GPU requirement and the CPU core budget. Stop before saving.",
        ],
      ],
      "What separate evidence would confirm that a compatible device and runtime are available? Generating a script does not reserve hardware.",
    ],
    [
      "105",
      "protocols",
      "Check SCF termination and review a recovery plan",
      "Evidence",
      [
        [
          "Analyze output",
          "Choose one completed or failed native job. Open its output or paste its log. Keep unrelated jobs separate.",
        ],
        [
          "Analyze log",
          "Compare termination, SCF and optimization verdicts. Distinguish electronic energy, zero-point correction and free energy. Check any imaginary modes.",
        ],
        [
          "Convergence history",
          "If present, compare the last SCF trace and the geometry gradient. Check the displayed history against the end of the original file.",
        ],
        [
          "Review SCF recovery",
          "For a reported SCF failure only, match the current native plan to the source job before reviewing recovery. Inspect the changed iteration settings and stop before saving.",
        ],
      ],
      "Which evidence would you need before trusting an energy from this log? Preserve the failed job separately from any proposed rerun.",
    ],
    [
      "106",
      "metal-lab",
      "Balance oxidation states and couple two iron spins",
      "Local",
      [
        [
          "Oxidation & spin",
          "Enter Fe, ligand charges 0 0 0 0 -1 -1 and total charge 0. Choose Enumerate. Verify Fe(II), six d electrons and multiplicities 1, 3 and 5.",
        ],
        [
          "Two Fe sites",
          "Load the two-site example. Select a row with local 2S equal to 4 at both sites. Check the coupled multiplicities.",
        ],
        [
          "Metal sites",
          "Enter Fe:2/3 Fe:2/3 and change the total charge to 1. Enumerate again. Find both possible orders of oxidation states +2 and +3.",
        ],
        [
          "Use local spins for broken symmetry",
          "With a matching reviewed sketch, inspect the proposed magnetic sites before using the broken-symmetry solver. Without a matching sketch, stay on the table.",
        ],
      ],
      "Why can a two-site formal assignment give several total spins? The local spin values are hypotheses to test.",
    ],
    [
      "107",
      "metal-lab",
      "Distinguish coordination isomers and mirror partners",
      "Local",
      [
        [
          "Coordination isomers",
          "Choose an octahedron and enter NH3 NH3 NH3 NH3 Cl Cl. Enumerate and select each row. Locate the two chloride sites.",
        ],
        [
          "Facial / meridional",
          "Change to the three-and-three example. Compare the trans pairs and decide which arrangement puts all three identical ligands on one face.",
        ],
        [
          "Mirror pair",
          "Study the tetrahedral A B C D pair. Compare numbered sites and the dashed receding bonds. Follow the mirror numbers in both directions.",
        ],
      ],
      "Can a rigid rotation superimpose the two tetrahedral drawings? Explain why the table keeps both hands.",
    ],
    [
      "108",
      "metal-lab",
      "Read a spin-crossover diagram and test an MECP seed",
      "Engine",
      [
        [
          "Spin crossover",
          "Use an isolated molecule with two allowed multiplicities. Choose a fixed anchor and list every moving atom, putting the distance partner first.",
        ],
        [
          "Review local calculation",
          "Choose increasing start and end distances. Check the state order and two energy evaluations per point. Dismiss to stop here, or inspect a completed scan.",
        ],
        [
          "Use selected point as MECP seed",
          "On a completed scan inspect the signed B minus A gap. Select a nearby sampled geometry if a crossing is bracketed. Transfer it as a seed without launching.",
        ],
        [
          "MECP search",
          "For an existing search compare the final energy gap, gradient difference and tangent residual. Check whether the optimizer reported a stationary candidate.",
        ],
      ],
      "What evidence distinguishes an interpolated crossing, a stationary point on the seam and a verified minimum on that seam?",
    ],
    [
      "109",
      "metal-lab",
      "Select a CASSCF active space with AVAS",
      "Engine",
      [
        [
          "Active space",
          "In a fresh practice draft inspect the methylene coordinates. Use HF, STO-3G, charge 0 and multiplicity 1.",
        ],
        [
          "Atomic targets",
          "Enter C 2p and set the projector threshold to 0.20. Leave CASSCF optimization off. Review the local calculation and dismiss.",
        ],
        [
          "Provenance and evidence",
          "On a completed selection inspect the retained occupied and virtual blocks. Compare the number of selected orbitals with the active electron count.",
        ],
        [
          "Also optimize with CASSCF",
          "Check the determinant count and optimization limits. If you have an optimized result, verify that its natural occupations sum to the active electron count.",
        ],
      ],
      "Which orbitals would you add to investigate ligand participation? A converged solution can still depend strongly on the target shells.",
    ],
    [
      "110",
      "metal-lab",
      "Audit a ligand dissociation energy",
      "Engine",
      [
        [
          "Ligand binding",
          "Start from a complex with explicit H. List the atom rows of one entire ligand, including its hydrogens. Number the first XYZ row 1.",
        ],
        [
          "Ligand charge",
          "Set the departing charge and the two fragment multiplicities. Verify the remainder charge and whether the fragment spins can couple to the parent.",
        ],
        [
          "Review local calculation",
          "Check that the two fragments account for every parent atom once. Inspect all three charges, multiplicities and the common method. Dismiss without starting.",
        ],
        [
          "Provenance and evidence",
          "For a completed result, subtract the parent energy from the two fragment energies combined. Compare its sign with the reported binding energy.",
        ],
      ],
      "Which relaxation, basis-set and environmental corrections would you need before comparing this vertical difference with a measured dissociation energy?",
    ],
    [
      "111",
      "metal-lab",
      "Interpret singlet–triplet spin-orbit coupling",
      "Evidence",
      [
        [
          "SOC input",
          "Use a known closed-shell singlet. Choose a root count and prepare the standalone input. Identify the directive requesting spin-orbit coupling.",
        ],
        [
          "SOC analysis",
          "Identify a completed external job by source, version and method. Paste only the SOCME table, including its title, units and Cartesian header.",
        ],
        [
          "Analyze coupling",
          "Check the Z, X, Y order. For one pair, square and sum all six real and imaginary components, then take the square root. Compare with Norm.",
        ],
        [
          "Add note",
          "Verify the selected triplet and singlet roots against the full output. Check that the RMS coupling is the norm divided by the square root of three.",
        ],
      ],
      "What assumption about the triplet sublevels enters the RMS value? Which parts of a transition rate are absent from this table?",
    ],
    [
      "112",
      "flow",
      "Trace a conditional conformer workflow",
      "Local",
      [
        [
          "Butane example",
          "In a practice graph load butane and fit the board. Trace the arrows from Structure through Conformers, Relax and Select.",
        ],
        [
          "Decision",
          "Select the Decision card on the board. Find the structure-count threshold. Predict which report receives one structure and which receives three.",
        ],
        [
          "Review to here",
          "Select the Relax card and review to that node. Check the proposed execution order, then dismiss.",
        ],
        [
          "Review graph",
          "Review the entire graph. Compare its time limit and electronic nodes with the partial review. Dismiss without launching.",
        ],
      ],
      "Does a decision partition individual conformers? Explain how the threshold routes the complete incoming set.",
    ],
    [
      "113",
      "flow",
      "Edit connections and check a reusable template",
      "Local",
      [
        [
          "Butane example",
          "Use a practice copy of the example. Drag the Ensemble card and confirm that its incoming connection still points to the same report.",
        ],
        [
          "Disconnect",
          "Select Ensemble and disconnect its incoming edge. Find the yes port on Decision. Choose it, then select Ensemble as the destination.",
        ],
        [
          "Undo",
          "Undo the new link and redo it. Review the graph to check the restored connection, then dismiss.",
        ],
        [
          "Template name",
          "Name the practice template and inspect the run limit. JSON includes the source coordinates. Leave Export template untouched until you want a local copy.",
        ],
      ],
      "Which parts of the graph describe execution and which only describe the layout? Explain why reopening a template needs a fresh review.",
    ],
    [
      "114",
      "flow",
      "Inspect Builder dependencies and recorded progress",
      "Evidence",
      [
        [
          "Import Builder",
          "Start from an existing Builder workflow with at least two stages. Finish any raw text edit, then import it into the canvas.",
        ],
        [
          "Connections",
          "Select a stage and inspect its scientific roles. Follow both execution order and explicit data links. Check any issues above the board.",
        ],
        [
          "Watch receipts",
          "For an unchanged saved workflow, compare the receipt status with an existing run. Pause updates after inspecting. No launch is needed.",
        ],
        [
          "Review this step in Builder",
          "Identify where to return to the saved step to edit the method. Moving the visual card leaves execution order intact.",
        ],
      ],
      "Which statuses describe a plan and which are backed by run receipts?",
    ],
    [
      "115",
      "landscape",
      "Plan a two-dimensional torsion surface",
      "Local",
      [
        [
          "Pentane",
          "In a practice workspace load pentane and turn on Atom numbers. Trace the two four-atom sequences on the carbon chain.",
        ],
        [
          "Scan setup",
          "Verify rows 1 2 3 4 for X and 2 3 4 5 for Y. Use 13 points per axis from -170 to 170 degrees.",
        ],
        [
          "Adaptive Gaussian process",
          "Choose adaptive sampling and set the evaluation budget to 33. Check whether the remaining coordinates can relax.",
        ],
        [
          "Review local scan",
          "Review the force field and count. Distinguish the 169 grid sites from the budget of 33 evaluations. Stop at review.",
        ],
      ],
      "If every planned evaluation succeeds, how many grid sites still depend on the model? Which coordinates remain constrained?",
    ],
    [
      "116",
      "landscape",
      "Check a minimum-barrier grid route",
      "Evidence",
      [
        [
          "Contours",
          "Start with a completed adaptive surface. Switch to Contours and inspect a measured site and an estimated site. Check the energy reference.",
        ],
        [
          "Uncertainty",
          "Inspect the model uncertainty near a ridge. Return to the energy view and compare the same coordinates.",
        ],
        [
          "Set start",
          "Choose a low-energy site as the start and a second site as the end. Read the relative rise and count estimated cells on the route.",
        ],
        [
          "Inspect highest point",
          "Check whether the highest point has measured coordinates. Evaluate route would request further calculations. Leave that action for a separate decision.",
        ],
      ],
      "Can the set of grid neighbors or the estimated energies change this route? A sampled maximum alone cannot establish a transition state.",
    ],
    [
      "117",
      "landscape",
      "Plot an external potential energy grid",
      "Evidence",
      [
        [
          "Import an external grid",
          "Prepare one evenly spaced rectangular table with at least three values on each axis. Keep one method and energy reference throughout.",
        ],
        [
          "Energy grid CSV",
          "Use the header x,y,energy_kj_mol. Include each coordinate pair exactly once. Record both coordinate units separately.",
        ],
        [
          "Plot grid",
          "Plot the table and inspect the reference minimum. Compare a relative height with the difference between the two original energy entries.",
        ],
        [
          "Selected grid site",
          "Select another site. Check whether the source supplies geometry. A scalar grid alone cannot recover atom positions.",
        ],
      ],
      "What belongs in a caption so a reader can reproduce your two axes and energy reference?",
    ],
    [
      "118",
      "atomistic",
      "Check an atomistic dynamics time scale",
      "Local",
      [
        [
          "Water · MMFF94",
          "Use the water example and show Atom IDs. Verify that rows 1 and 2 define an O–H distance.",
        ],
        [
          "Time step",
          "Inspect the 0.25 fs integration step, 400 steps and Save every 2. Calculate the elapsed simulation time and spacing between saved frames.",
        ],
        [
          "Friction",
          "Compare the ensemble shown with positive friction and with zero friction for unbiased dynamics. Restore the example settings.",
        ],
        [
          "Review settings",
          "Review inferred connectivity, saved frame count and force evaluations. Leave the run unconfirmed.",
        ],
      ],
      "Why is the elapsed time 100 fs while the first and last frames together give 201 saved configurations? Playback speed only changes the display.",
    ],
    [
      "119",
      "atomistic",
      "Compare ab initio and learned force models",
      "Engine",
      [
        [
          "Potential or input",
          "For neutral singlet water choose the ab initio Hartree–Fock option. Check the basis and the element limits.",
        ],
        [
          "Steps / window",
          "For an unbiased review set 100 steps, Save every 2 and Discard steps 20. Inspect the number of required gradient evaluations without starting the run.",
        ],
        [
          "Potential or input",
          "Change to the local machine-learning checkpoint. Check the system charge, spin and element coverage. A missing checkpoint blocks this route.",
        ],
        [
          "Review settings",
          "If a trusted checkpoint is available, review its recorded identity and training domain. Leave the run unconfirmed.",
        ],
      ],
      "Which evidence would show that the learned forces transfer to your molecule? Compare gradients on matched configurations before relying on a long trajectory.",
    ],
    [
      "120",
      "atomistic",
      "Compare metadynamics and umbrella windows",
      "Engine",
      [
        [
          "Argon",
          "Load the four-atom argon example. Verify the chosen pair and keep positive friction. Inspect the Lennard-Jones length and energy scales.",
        ],
        [
          "Protocol",
          "Choose Standard metadynamics. Note the Gaussian height, width and pace. Compare the pace in steps with the time between depositions.",
        ],
        [
          "Window centers",
          "Change to Umbrella windows. Inspect the ascending distances, spring constant and number of independent windows. Review settings without launching.",
        ],
        [
          "Distance landscape",
          "On a completed run inspect adjacent overlap and unsampled regions. Compare the effect of changing the equilibration discard in a separate analysis.",
        ],
      ],
      "What prevents you from treating biased occupancy or a short negative-bias trace as a converged free-energy profile?",
    ],
    [
      "121",
      "atomistic",
      "Follow a recorded trajectory through clusters",
      "Evidence",
      [
        [
          "Potential or input",
          "Choose Analyze recorded XYZ frames and load a small trajectory with fixed atom order and equal spacing. Check the labels in every frame.",
        ],
        [
          "Frame interval",
          "Enter the saved-frame interval in femtoseconds. Choose the two atom rows, discard count and RMSD clustering cutoff. Review before confirming analysis.",
        ],
        [
          "Time series",
          "For an analyzed trajectory compare distance with structural drift. Seek a point on the trace and identify the corresponding frame.",
        ],
        [
          "Conformational clusters",
          "Select a cluster leader and inspect per-atom RMS fluctuations. Check which frames contributed to the counts.",
        ],
      ],
      "What can coordinates alone tell you? Identify the missing energy, ensemble and sampling information before interpreting cluster populations.",
    ],
    [
      "122",
      "spectroscopy",
      "Simulate a spin-half EPR spectrum",
      "Local",
      [
        [
          "EPR",
          "In a practice draft open EPR and load the illustrative example. Verify the three principal g values and microwave frequency of 9.5 GHz.",
        ],
        [
          "Hyperfine",
          "Identify the single nucleus with spin 1 and isotropic A of 40 MHz. Compare the projection count with the three possible nuclear spin projections.",
        ],
        [
          "Powder average",
          "Turn off powder averaging and analyze the spectrum. Repeat with powder averaging enabled. Keep the linewidth and first-derivative setting fixed.",
        ],
        [
          "Atomic spin populations",
          "Compare the signed site sum with the input populations. Keep that information separate from the g tensor and fitted line shape.",
        ],
      ],
      "Which feature changes with orientation averaging? The simulation uses isotropic hyperfine couplings even when three values are supplied.",
    ],
    [
      "123",
      "spectroscopy",
      "Broaden XAS transitions and compare an absorption edge",
      "Local",
      [
        [
          "X-ray absorption",
          "Open X-ray absorption and load the example. Verify that the table contains transition energies in eV and oscillator strengths.",
        ],
        [
          "Gaussian FWHM",
          "Compare the illustrative spectrum at widths of 1.8 and 0.9 eV. Analyze after each change and check the summed strength before alignment.",
        ],
        [
          "External engine data",
          "For an already sampled spectrum, choose sampled absorption and use ascending energies. Verify the absorbing atom and edge in the source calculation.",
        ],
        [
          "Compare with experiment",
          "When measurements are available, match units and record any explicit shift. Review shared points, exclusions and amplitude scale before interpreting the residual.",
        ],
      ],
      "Can a chosen axis shift hide an absolute energy error? Report the unshifted peak alongside any comparison.",
    ],
    [
      "124",
      "spectroscopy",
      "Inspect infrared and Raman normal modes",
      "Local",
      [
        [
          "Infrared",
          "Choose Infrared and load the illustrative Molden example. Find its frequency, intensity and displacement data.",
        ],
        [
          "Analyze spectrum",
          "Analyze the example and select the line in Peak assignments. Locate the highlighted displacement and check its units.",
        ],
        [
          "Animate mode",
          "Animate the vibration and adjust Display amplitude. Pause before comparing the two atom positions. The displayed excursion is arbitrary.",
        ],
        [
          "Raman",
          "Switch to Raman and inspect a compatible example or your own Raman bands. Apply a frequency scale of 0.98, analyze and compare with scale 1.",
        ],
      ],
      "Which setting changes the band position and which only changes the animation? Explain why IR intensities and Raman activities should remain separate.",
    ],
    [
      "125",
      "spectroscopy",
      "Compare UV-visible absorption with a measured trace",
      "Local",
      [
        [
          "UV–Vis",
          "Choose UV–Vis and load the example. Check whether the imported transitions use energy or wavelength.",
        ],
        [
          "Input axis",
          "Select eV for a practice table. Enter two lines, 2.5 0.6 and 3.0 0.3, then analyze. Keep the axis shift at zero.",
        ],
        [
          "Peak assignments",
          "Check that the lower energy appears near 496 nm and the higher one near 413 nm. Change the Gaussian width and compare the two bands.",
        ],
        [
          "Import measured values",
          "For a compatible measurement use wavelength in nm and a positive signal. Inspect overlap and any shared peak assignments before quoting agreement.",
        ],
      ],
      "Why does a larger energy correspond to a shorter wavelength? Distinguish an assigned transition from the maximum of a broadened band.",
    ],
    [
      "126",
      "spectroscopy",
      "Resolve first-order NMR splitting and reference shifts",
      "Local",
      [
        [
          "NMR",
          "Choose NMR with Shift as the site value. Enter one practice site as 1.20 3 7:2 and set the spectrometer frequency to 400 MHz.",
        ],
        [
          "Analyze spectrum",
          "Use a narrow linewidth of 1 Hz. Check the three component strengths and their sum of 3. The coupling is 7 Hz to two equivalent spin-half partners.",
        ],
        [
          "Frequency · MHz",
          "Change to 800 MHz. Repeat the analysis and compare the component spacing in ppm while keeping J fixed in Hz.",
        ],
        [
          "Site values",
          "Inspect Shielding and the reference value. Use shielding data only with the matching reference in ppm.",
        ],
      ],
      "What happens to the spacing in ppm when the frequency doubles? Identify the independent-partner assumption in the splitting model.",
    ],
    [
      "127",
      "spectroscopy",
      "Check a mass spectrum and fragment hypotheses",
      "Local",
      [
        [
          "Mass spectrometry",
          "Load the ethanol example. Inspect the C2H6O composition and signed charge +1. Account for all adduct atoms explicitly for other ions.",
        ],
        [
          "Neutral SMILES",
          "Compare CCO with the ion formula. Verify the composition before asking for single-bond cleavage candidates.",
        ],
        [
          "Analyze spectrum",
          "Compare the most-abundant-isotope m/z with the nominal isotope envelope. Check what the centroid of each bin represents.",
        ],
        [
          "Possible fragments",
          "Choose a proposed product from the list and balance its formula plus the neutral loss against the parent. Inspect the associated cut and any mass error in ppm.",
        ],
      ],
      "Could two structures give the same mass match? A proposed composition and yield are separate questions.",
    ],
    [
      "128",
      "home",
      "Find a workspace with the command palette",
      "Tour",
      [
        [
          "Search",
          "Open Search with Cmd+K on Mac or Ctrl+K elsewhere using the default shortcuts. Enter energy surfaces. Use the arrow keys to inspect the highlighted result.",
        ],
        [
          "Search",
          "Press Esc to close the palette without choosing anything. Search again using a molecule name or study title. Distinguish a workspace from a workflow or a saved record.",
        ],
        [
          "Search",
          "Search for Preferences and shortcuts and open that command. Read the assignments for Compare molecules and Presentation mode. Close with Esc to keep the existing bindings.",
        ],
      ],
      "Which group identifies a workspace destination? Check the highlighted group before pressing Enter, especially when a command can save a session.",
    ],
    [
      "129",
      "sketch",
      "Keep two molecular drafts and a study in document tabs",
      "Tour",
      [
        [
          "Butane",
          "In a practice session load Butane in the 3D builder. Check the structure before pinning.",
        ],
        [
          "Pin molecule tab",
          "Pin the molecule, then pin a second copy. Keep the first tab unchanged. In the active copy make one small edit with Move.",
        ],
        [
          "Pin molecule tab",
          "Switch between the molecule tabs. Verify the two sets of coordinates and return to the original copy.",
        ],
        [
          "Active study",
          "If you have a practice study, select it in Study desk to open its study tab. Return to the molecule tab and check the selected structure.",
          "hub",
        ],
      ],
      "Which draft receives your next edit? Keep a session copy of any work you need before closing an inactive molecule tab.",
    ],
    [
      "130",
      "sketch",
      "Compare molecules in a linked split view",
      "Tour",
      [
        [
          "Compare molecules",
          "Prepare two molecule tabs, then open Compare molecules from the toolbar or use Cmd+J or Ctrl+J with the default bindings.",
        ],
        [
          "View A",
          "Choose one tab for View A and the other for View B. Use Fit both and enable Atom numbers.",
        ],
        [
          "Link rotation",
          "Enable Link rotation. Drag one molecule and watch the other turn. Disable linking to inspect one view independently.",
        ],
        [
          "Resize comparison panel",
          "Drag the panel edge to resize the comparison dock. Try Dock left or Dock right, then restore the original position and width.",
        ],
      ],
      "Can a shared camera establish atom correspondence? Use a mapped overlay for quantitative RMSD comparisons.",
    ],
    [
      "131",
      "publication",
      "Undo draft edits and use presentation mode",
      "Tour",
      [
        [
          "Title",
          "With a practice report, edit the title and move focus outside the text field. Check which workspace appears in the toolbar history.",
        ],
        [
          "Undo",
          "Use Cmd+Z or Ctrl+Z to restore the prior title. Add Shift to redo the edit. Inside a text field the editor handles its own history.",
        ],
        [
          "Presentation mode",
          "Check the draft for private details. Enter Presentation mode from the toolbar or use Cmd+E or Ctrl+E with the default bindings.",
        ],
        [
          "Print proof",
          "Inspect the panels and captions at presentation size. Use Esc or Exit presentation to return. Some windows cannot enter full screen.",
        ],
      ],
      "Which changes can local history restore? Running jobs, exports and files already saved on disk need separate handling.",
    ],
    [
      "132",
      "molecules",
      "From pentane to a surface, study and figure",
      "Local",
      [
        [
          "SMILES",
          "Start a practice draft. Choose SMILES in Molecules, enter CCCCC and select Generate 3D. Verify five carbons and twelve hydrogens.",
        ],
        [
          "Edit in 3D",
          "Choose Edit in 3D to copy the coordinates to the builder. Check the carbon row numbers. The frame arrives without an accepted bond graph.",
        ],
        [
          "Suggest bonds",
          "Choose Suggest bonds. Check the four C–C and twelve C–H bonds, their orders and the neutral charge. Correct any mismatch before proceeding.",
          "sketch",
        ],
        [
          "Confirm bonds & charges",
          "After checking every connection, confirm the bonds and charges. Verify 17 atoms, 16 bonds and no missing hydrogens.",
          "sketch",
        ],
        [
          "Add panel",
          "Add the starting molecule to a practice report. Record the carbon row numbers for the two adjacent torsions.",
          "sketch",
        ],
        [
          "From 3D builder",
          "Copy the draft into Energy surfaces. Enter four consecutive carbon rows per axis, usually 1 2 3 4 and 2 3 4 5. Set both ranges from -150 to 150 degrees.",
          "landscape",
        ],
        [
          "Review local scan",
          "Set five points per axis and turn off adaptive sampling. Review the 25 sites and force field. Stop here for a preview, or choose Calculate surface for the local exercise.",
          "landscape",
        ],
        [
          "Add panel",
          "With the completed surface open Contours. Check failed sites, measured coordinates and the relative energy reference before adding the figure.",
          "landscape",
        ],
        [
          "Add from 3D builder",
          "Select a practice study. Verify the original pentane is still in the builder. Add it once or select its existing entry in the study.",
          "hub",
        ],
        [
          "Workspace or note",
          "Choose Energy surfaces. Check the target molecule and only then use Add record to attach the result. Verify the study revision.",
          "hub",
        ],
        [
          "Caption",
          "In Publication, select Selected panels as Evidence. Caption both figures with the input, atom order, degree ranges, method and energy reference.",
          "publication",
        ],
        [
          "Generate preview",
          "Review the proof. Identify one low-energy region and explain the limits of the grid. Stop before saving.",
          "publication",
        ],
      ],
      "Can another reader reconstruct both torsions and locate the observation in your study? Describe a grid maximum as a lead for further testing.",
    ],
  ];
}
