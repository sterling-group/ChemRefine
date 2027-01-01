# Qiskit capabilities and known limitations

The `qiskit` engine supports single-point energies, electronic properties,
dynamics, circuit analysis and resource estimates. Local numerical validation
covers the solvers below within their documented domains. It does
not establish convergence, chemical accuracy, or physical quantum-hardware
performance for an arbitrary configuration.

`chemrefine schema` exposes registered components, strict options, provider
requirements, research status and supported domains without importing quantum
SDKs. Use that catalog together with these guides when choosing a workflow.
`standard` describes the supported component interface; `experimental` describes
a research implementation with explicit restrictions. Neither label is an
accuracy certificate. Installation and package ranges are documented in
[Installation](installing.md#qiskit-nature).

## Working capabilities

The following interfaces are implemented and have local validation. Research
methods remain experimental even when their numerical and artifact checks pass.
The table's scientific limitations are distinct from the catalog's component
interface status: for example, `ffsim_vqe`, `sqd` and `sqdrift` expose a
`standard` registry contract while their use as research workflows still needs
the documented convergence, sector and approximation checks.

| Capability | What works | Status and practical limits | Guide |
| --- | --- | --- | --- |
| Molecular preparation and exact reference | XYZ/PySCF or supplied MO integrals; frozen core and explicit active spaces; particle- and total-spin-filtered exact diagonalization. | Standard. Exact solving scales exponentially. Integral order, occupations and scalar energy offsets must be explicit. | [Single points](qiskit-sp.md), [Integral handoffs](qiskit-handoffs.md) |
| VQE and upstream ADAPT-VQE | Fixed-circuit optimization and adaptive UCC/external operator pools; callbacks, resource metrics and selected-operator diagnostics. | Standard. Completion is distinct from convergence. Upstream ADAPT requires `reps: 1` and has the stopping limitation below. | [Single points](qiskit-sp.md#vqe-versus-adapt-vqe) |
| Mappers, references and ansatze | JW, BK, parity reduction; Hartree–Fock and explicit determinants; UCCSD, supplied UCC, rank-selected UCC, EfficientSU2, RealAmplitudes and excitation-preserving circuits. | Standard. Explicit UCC needs excitations. `excitation_preserving` requires untapered JW. Particle conservation alone does not establish total spin. | [Component choices](qiskit-sp.md#built-in-components), [Additional choices](qiskit-sp.md#additional-circuit-and-search-choices) |
| Estimators, samplers and optimizers | Exact local expectations, basic/Aer finite shots, serialized Aer noise models, single/double Aer arithmetic; SLSQP, COBYLA, SPSA, L-BFGS-B, Powell, Nelder–Mead, CG, BFGS and sampler-backed QNSPSA. | Standard local components. Statistical precision and arithmetic precision are different controls. QNSPSA is unsupported by upstream ADAPT but supported by the owned adaptive drivers. | [Estimator semantics](qiskit-sp.md#estimators), [QNSPSA](qiskit-spectra.md#qnspsa) |
| Molecular spectra | VQD roots and complex qEOM; root/sector diagnostics and optional physical Hamiltonian residual measurements. | Experimental. VQD overlaps remain sampled. qEOM response residuals are distinct from physical eigenstate residuals; root ordering and accuracy need validation. | [Spectra](qiskit-spectra.md) |
| TETRIS and CEO adaptive solvers | Batched operator selection, QE/CEO pools, complex quadratures, explicit evolution synthesis, spin checks and energy-increase rollback. | Experimental. QE/CEO pools use JW or JW-based tapering; logical circuit counts exclude hardware routing. | [Adaptive solvers](qiskit-adaptive.md) |
| Native UCJ/LUCJ | `ffsim_vqe` optimizes balanced/unbalanced UCJ and restricted LUCJ in a fixed alpha/beta determinant sector. | Experimental, noiseless classical simulation of a quantum ansatz. Combinatorial state size and a strict final total-spin residual apply. No automatic coupled-cluster initialization. | [Fermionic workflows](qiskit-sp.md#ucj-and-lucj-with-ffsim) |
| Cartesian SQD and grouped SqDRIFT | Fixed-circuit samples or supplied counts, occupancy recovery and selected-subspace diagonalization; grouped fermionic qDRIFT preparation. | Experimental. Released preparation/Cartesian kernels require real shared spatial integrals, untapered JW, nonempty alpha/beta populations and at most 63 spatial orbitals. | [Sampling and SQD](qiskit-sp.md#sampling-and-sqd), [SqDRIFT](qiskit-sp.md#grouped-sqdrift) |
| Explicit SQD and retained determinant states | Exact sampled-determinant projection, multiple roots, complex/unrestricted Hamiltonians and integrity-checked complex state artifacts; state and transition RDMs. | Experimental. Supplied-count explicit projection avoids Cartesian closure and its determinant-width restriction. Memory and subspace budgets still apply; circuit preparation may have narrower limits. | [Sampled states](qiskit-states.md) |
| Active orbitals and sampled Krylov spaces | Active-orbital minimization, SKQD evolution powers and extended-SQD excitation expansion, with retained orbital frames and states. | Experimental. Only active orbitals are optimized. Approximate evolution affects sampled coverage; larger sampled spaces do not guarantee a correct-spin or accurate state. | [Orbitals and Krylov spaces](qiskit-states.md#optimize-active-orbitals) |
| Lattice dynamics | Complex hopping graphs, Hubbard/extended interactions and potentials, JW/BK/parity propagation, Lie/Suzuki formulas and bounded exact comparisons. | Experimental report. Check product-formula error by refining the time step. Time and energy units follow the model. | [Lattice API](qiskit-sp.md#fermionic-lattice-dynamics), [Reports](qiskit-experiment.md#lattice-trajectories) |
| Local encodings and flow sets | Graph BKSF and open-rectangle VC/DK; encoded references, constraints, observables and evolution circuits. | Experimental. Graph/component parity and square-lattice support restrictions apply. Pairing and arbitrary spin mixing are outside the interface. | [Local encodings](qiskit-encodings.md) |
| Reference-aware Z₂ tapering | Common transformation of the Hamiltonian, actual reference, pools and observables, including reference-sector verification. | Experimental. Retains one selected symmetry sector; omitted sectors cannot contribute roots. General non-Clifford references need explicit generators. | [Tapering](qiskit-tapering.md) |
| Variational dynamics | Measurement-based VarQITE/VarQRTE with the selected estimator, Euler/RK4 integration and metric diagnostics. | Experimental. Restricted circuit expressivity, metric regularization, step size and shot noise introduce distinct errors. | [Variational dynamics](qiskit-dynamics.md) |
| Grouped Pauli measurement | Commuting groups, pilot/production shot allocation, physical counts, covariance and uncertainty in a validated artifact. | Standard experiment. Finite-shot uncertainty is distinct from preparation error and model accuracy. | [Pauli measurement](qiskit-experiment.md#grouped-pauli-measurement) |
| Runtime Pauli estimation | Termwise expectations, TREX, gate-folding ZNE and optional verification of diagonal terms against a known Z symmetry. | Executor only. Verification checks an ideal state of at most 20 qubits. The aggregate standard error is unavailable. Small H₂ jobs have run on IBM Kingston. | [Pauli estimation](qiskit-experiment.md#estimate-pauli-terms-with-runtime), [H₂ example](qiskit-hardware.md#run-the-mitigated-estimator) |
| Fermionic shadows and RDM fitting | Fixed-N orbital-Haar and Majorana-Clifford acquisitions; setting-level uncertainty; complex D/Q/G-constrained CVXPY/SCS reconstruction. | Experimental. Shadow errors are not guaranteed confidence intervals. Necessary RDM constraints do not prove full representability or a variational energy bound. | [Shadows](qiskit-shadows.md), [RDM reconstruction](qiskit-rdm-reconstruction.md) |
| Double-factorized evolution | Actual JW evolution circuits, factor reconstruction, constant phases, compiled costs and bounded exact-reference comparisons. | Experimental. Supports complex shared one-body and real shared two-body integrals; factor truncation, evolution and gate synthesis have separate errors. | [Double factorization](qiskit-double-factorized.md) |
| Resource estimates | Pauli QPE/query bounds, provider DF/THC costs, optional Qualtran cost graphs and explicit surface-code/factory assumptions. | Analytical estimates rather than executable workloads. DF/THC have real shared-integral and provider lookup-table restrictions; THC factors are supplied, not fitted. Physical runtime is a lower bound under supplied assumptions. | [Resource reports](qiskit-resources.md) |
| Circuit cutting | Manual gate/wire cuts, partitions and automatic width planning, followed by physical sampling and signed reconstruction. | Working optional addon workflow. High sampling overhead can defeat narrow widths; automatic search need not prove optimality. No reconstruction standard error is inferred. | [Circuit cutting](qiskit-cutting.md) |
| Endpoint spacetime postselection | Signed coherent Pauli checks around Clifford payloads in an explicitly nonideal Aer model; retained joint counts and conditional estimates. | Experimental local simulation. Implements endpoint checks; distributed check search, non-Markovian learning and hardware execution are unsupported. | [Spacetime checks](qiskit-spacetime.md) |
| IBM Runtime and mitigation | Explicit executor/legacy APIs, layout-aware primitives, batching and mode ownership, typed mitigation, durable journals and known-ID retrieval. | Experimental. Physical checks cover small executor jobs on Kingston. Other targets, modes and device calibrations can differ. | [H₂ benchmark](qiskit-hardware.md), [Runtime](qiskit-runtime.md), [Recovery](qiskit-recovery.md) |
| Artifacts and cache | Portable integrals, bound logical circuits, determinant states and experiment bundles with integrity checks, cache invalidation and provenance. | Preserve each complete bundle to reproduce or verify results. | [Handoffs](qiskit-handoffs.md), [Artifacts](qiskit-experiment.md#outputs-and-recovery) |
| Local GUI | Edit component settings, estimate work, review IBM resource units (RU) and inspect quantum results alongside structure energies. | Read-only results require XYZ inputs. The GUI authorizes new hardware jobs only on a verified Open Plan instance with local dispatch. | [GUI walkthrough](../tutorials/qiskit-gui.md), [GUI checks](#what-the-gui-checks-exercised) |

## Validation and performance tools

Use [Quantum validation](../developer/quantum-validation.md) for the release gate,
separate CPU integration, cache-performance and CUDA checks, worker interpreter
selection, and the evidence expected before merging. The default pytest suite
does not replace the deliberately separate integration, performance or GPU runs.

Provider compatibility jobs exercise selected lower-bound and current package
stacks, retain environment and execution reports, and reject missing or skipped
required numerical checks. The aggregate coverage gate combines the ordinary
suite with separate provider workers. Coverage records which lines and branches
ran. The mutation gate checks whether the tests detect changes to selected
scientific predicates.

The standalone `scripts/quantum_validation.py` tool captures command outcomes,
source fingerprints and worker environments. `scripts/quantum_audit.py` records
dependency ownership, import edges and configuration compatibility. Its
registered-name grid is schema validation, not that many numerical simulations.

`scripts/quantum_benchmarks.py` runs a finite local workload matrix in isolated
workers, retaining unsupported configurations, errors and timeouts alongside
successful measurements. Timings include completed adapter operations rather
than GPU kernels alone. Warmups and measured repetitions remain separate;
compilation processes are bounded and worker process groups are cleaned up.
This tool does not submit remote quantum jobs.

`scripts/quantum_analysis.py` checks sample ordering, completion and positive
finite timings before aggregation. CPU/GPU ratios require matching source,
Python, numerical-provider versions and builds, hardware and recorded allocation.
Its tables-only mode can export unmatched campaigns without asserting speedups.
Run performance comparisons serially on an idle, controlled machine. A successful
comparison check cannot establish equal background load or turn a few timing
repeats into a statistical confidence interval.

## Known bugs and incomplete behavior

These remain actionable; they are separate from unsupported combinations that
configuration validation deliberately rejects.

| Issue | Current behavior | Practical response |
| --- | --- | --- |
| Aer CUDA tensor-network sampling | Some configurations fail inside cuTensorNet with `CUTENSORNET_STATUS_INTERNAL_ERROR`; others time out. The failure pattern was reproduced through direct Aer calls. Primitive decoding can also encounter unusable shot memory after the provider failure. | Treat the requested method as failed. Explicitly choose a validated statevector method, or density matrix within its memory budget, for affected work. No universal tensor-network support is claimed. |
| Upstream ADAPT initial stopping | Qiskit Algorithms 0.4 raises when every initial pool gradient is already below the threshold, instead of returning the initial state as a successful adaptive result. | Inspect the reference, pool and threshold, or select an owned adaptive driver with its documented stopping rules. |
| Ordinary VQE spin reporting | The standard VQE result does not expose the standardized total-spin eigenstate residual provided by native/adaptive research paths. `preserve_spin` conserves alpha/beta populations, not necessarily total `S²`. | Perform independent total-spin validation before accepting a singlet or other requested multiplicity. |
| Incomplete optimizer verdicts | Some upstream optimizer results omit a convergence flag. ChemRefine retains unknown convergence rather than inferring it from finite energy or normal return. | Inspect available termination data, increase budgets and compare repeated starts with a same-space reference. |
| VQE callback parameter history | The supported upstream callback does not reliably provide the full parameter vector. ChemRefine retains objective records and the final optimal point, without claiming a full parameter trajectory. | Save the final bound preparation circuit and integral bundle for replay. Intermediate optimizer restart requires additional custom checkpointing. |
| Transpiled upstream ADAPT metrics | The supported upstream driver does not expose the final circuit before compilation, so logical metrics can be unavailable while compiled metrics remain present. | Use the retained compiled metrics with their target settings; unavailable logical counts are not zero. |
| Native CPU and memory allocation | Worker OpenMP/BLAS settings and selected provider thread controls constrain planned work. They do not impose a process-wide CPU affinity, native-pool limit or operating-system memory cap. | Use scheduler/cgroup/affinity and memory controls when hard allocation enforcement is required. Algorithm allocation guards are planning checks. |

Successful execution also has scientific limits: insufficient optimization,
sampled-subspace coverage, spin contamination, ansatz bias and finite-shot noise
can produce poor results without a software defect. Strict spin-residual
rejections are scientific failures of the candidate state, not engine crashes.
Equal-spin `symmetrize_spin` is only available when alpha and beta populations
are equal; it is not a general repair for spin contamination. A small energy gap
is meaningful only against a reference using the same Hamiltonian, offsets,
particle sector and relevant spin/symmetry sector.

## Defects already corrected

These corrections are included in the branch and should not be reported as
remaining failures.

| Correction | Resulting behavior |
| --- | --- |
| Reference-aware UCC serialization | Supplied/rank-selected excitations, non-prefix determinants and tapered mapper state survive supported parallel compilation without local-closure or integral-tensor pickling failures. |
| Consumed-component compatibility checks | Known incompatible excitation-preserving mapper combinations fail before worker submission and surface as structured GUI errors. Unused components do not restrict an exact calculation. |
| Aer error preservation | Original provider failure details survive result decoding and remain available in pipeline/GUI failure records. This improves diagnosis; it does not repair cuTensorNet itself. |
| Shadow uncertainty typing | Standard-error tensors use the real `RDMStandardErrors` type while complex measured RDMs retain their own type. |
| Timing and provenance validation | Performance tooling rejects duplicated/incomplete measurements and unmatched source, provider/build, hardware and allocation provenance before calculating comparisons. It bounds its compilation pools and cleans up its isolated workers. |
| Direct numerical dependency | SciPy is declared in the optional Qiskit core rather than relying on transitive installation. |
| CUDA workflow runner paths | The manual workflow initializes temporary runner paths during execution. It requires the configured dedicated runner and reviewed `main`; successful local GPU checks do not establish a hosted workflow run. |

## What the GUI checks exercised

The default suite uses Flask tests and Node to check the local API, form
edits, approval rules, driver status and results. For a browser check, follow
the [offline GUI checklist](../developer/quantum-validation.md#check-the-local-gui).

Separate local Chromium checks used installed wheels. The build at
`4b3f4e0a` displayed all four H₂ steps and a standalone Bell measurement,
including its 4,096 shots. Simulated IBM responses exercised account setup,
device selection, RU display, approval and disconnect. At `ddef61c0`,
delayed local processes exercised both a refusal before the run lock and
a successful transition from **starting** through **running** to **finished**.
Changing the simulated instance blocked execution even with the same device
and balance.

These browser checks used no QPU time. A separate read-only check verified
access to Kingston on an Open Plan instance. The historical measurements
below used physical hardware.

## What the Kingston checks exercised

The original December 2026 tests on IBM Kingston used Runtime 0.50 in job mode with
mitigation and optional postselection disabled. They exercised one small
example of each path below. These historical checks predate the port to this
branch. Running the offline examples does not repeat those hardware measurements.

| Path | Work performed on the QPU | Work performed locally |
| --- | --- | --- |
| VQE, ADAPT-VQE, TETRIS-ADAPT and CEO-ADAPT | Energy or gradient measurements on tapered H₂ | Ansatz construction, operator selection and bounded optimization |
| qEOM and VQD | Reference and response observables for qEOM, overlap measurements for VQD | qEOM matrix solve, VQD energy objective and optimizer |
| SQD, extended SQD, SKQD and SqDRIFT | Circuit sampling | Construction and diagonalization of determinant subspaces |
| Pauli measurement, Pauli estimation and fermionic shadows | Bitstrings or expectation values | Grouping and moment reconstruction, followed by a separate RDM fit |
| Variational dynamics and circuit cutting | One VarQITE step's observables, gradients and metric, and a separate GHZ partition experiment | Integration, partitioning and signed reconstruction |

These checks used one optimizer iteration where applicable. A completed
job can return an unconverged result. A symmetry-reduced excited root
can belong to a different sector than the first excitation of the full
system. The sampled approaches can recover a complete small subspace,
so their final energies also reflect the classical solver.

Exact diagonalization, ffsim optimization and the two local trajectory
simulations have no Runtime primitive in their solver interfaces. Separate
hardware measurements checked a prepared exact eigenstate, an optimized
LUCJ circuit and one time point each for lattice and double-factorized
evolution. Resource estimates remain classical. This check excluded
spacetime postselection.

## Unverified and unsupported scope

The GUI still needs verification across browsers and with a live QPU
submission. Simulations cannot establish physical calibration quality,
provider availability or billing behavior. PEC/PEA calibration checks used
synthetic data. Multi-node SLURM and distributed multi-GPU scaling remain
unverified. A successful CUDA statevector test covers only the tested
simulator, precision and workload.

The `sp` operation does not provide nuclear gradients, geometry optimization or
frequency analysis. Standalone classical FCI/CASCI, CASSCF, coupled-cluster,
selected-CI reference and DMRG workflows are deferred; the exact and projected
diagonalizations inside quantum workflows remain available. Third-party automatic
entry-point discovery is not implemented: registration modules must load in both
the orchestrator and worker.

Complex Hamiltonian tensors are accepted by the integral interface, including
spin-resolved blocks. Its alpha/beta orbital-overlap array remains real, so a
general complex unrestricted orbital overlap is unsupported. Downstream methods
also retain their own narrower integral domains; loading a bundle successfully
does not establish that Cartesian SQD or a factorization provider can consume it.

Known unsupported configurations fail explicitly. Examples include CUDA with a
non-GPU reference/basic provider, upstream ADAPT with QNSPSA, incompatible QE/CEO
base encodings, non-Clifford spacetime payloads, and out-of-domain provider
factorizations. Runtime legacy fake backends do not implement mitigation, and
executor fake backends do not implement the required PEC/PEA noise learning.
Do not treat these rejections as bugs or silently substitute a different method.

## Reproducible checkpoints

Keep prepared integral bundles, final bound logical circuits, state/experiment
payloads, seeds, resolved options and environment provenance together. Saving only
an optimal parameter vector does not preserve its orbital frame, circuit ordering
or Hamiltonian. [Reproducible checkpoints](qiskit-checkpoints.md) gives executable
save/reload and energy-reconstruction examples. [Quantum handoffs](qiskit-handoffs.md)
explains portable integral and circuit formats; [provider recovery](qiskit-recovery.md) explains why a provider
job ID or journal is not a complete numerical checkpoint. Integrity checks detect
missing or corrupt payloads but do not reproduce the scientific calculation.
