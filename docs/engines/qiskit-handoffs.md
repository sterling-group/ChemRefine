# Quantum data and circuit handoffs

The public `chemrefine.engines.qiskit.api` interface exchanges electronic integrals
and bound preparation circuits through versioned JSON/NPZ bundles. Descriptors
record conventions and integrity digests; numeric payloads load without pickle.
Both files must travel together. Relative payload names make a bundle relocatable.

For a complete save/reload workflow and independent reconstruction of a final
energy, use [reproducible quantum checkpoints](qiskit-checkpoints.md). The
[support status](qiskit-status.md) separates validated artifact behavior from
known provider bugs and unverified hardware execution. These bundles preserve
numerical inputs and final states; they do not serialize optimizer internals.

## Molecular integral inputs

Set `options.integral_source.bundle_path` on a molecular `qiskit` step to reuse
integrals without running its PySCF driver. The bundle must include
`MolecularMetadata` with the same ordered atoms, geometry, charge and spin as the
incoming structure, and an explicit nuclear repulsion energy. The default geometry
tolerance is `1e-7` angstrom. `basis` remains a driver option and does not transform
supplied integrals; the bundle declares its own basis and tensor conventions.

`ElectronicStructureData.energy_offsets` carries named, finite electronic constants
for already reduced inputs. They are distinct from `nuclear_repulsion_energy`.
The molecular solver namespaces these constants as `input:<name>`, preserving them
alongside any new active-space or frozen-core contributions. Double-factorized
evolution includes them in energies and global phases; resource reports list them
separately from the nonconstant normalization.

`save_integrals` and `load_integrals` are the Python exchange functions. A producing
engine must explicitly supply valid MO tensors; this feature does not extract them
automatically from an ORCA/PySCF output or track orbital changes after a geometry
update. The [integral-input example](../get-started/qiskit.md#2-run-the-workflow)
uses a supplied H₂ bundle and the exact quantum reference solver.

Paths resolve against the YAML file. The scheduler/cache layer hashes both the
descriptor and its referenced payload, so changing only the numeric data changes
the input identity. Copy the whole input/output tree when relocating a run.

### Integral field conventions

For `n = num_spatial_orbitals`, the public input contract is:

| Field | Convention |
| --- | --- |
| `one_body_integrals`, `two_body_integrals` | Required finite arrays of shape `(n, n)` and `(n, n, n, n)` in orthonormal MO space. Real or complex Hamiltonian coefficients are accepted with the checked Hermitian symmetries. |
| `two_body_order` | Explicit `chemist` or `physicist` ordering; the default is `chemist`. No AO-to-MO or tensor-order inference is performed. |
| `num_alpha`, `num_beta` | Integer populations from zero through `n`; spin orbitals are all alpha orbitals followed by all beta orbitals. |
| `one_body_integrals_beta`, `two_body_integrals_beta_beta`, `two_body_integrals_beta_alpha` | Supply all three for unrestricted inputs, or omit all three for shared spatial integrals. They use the same dimensions and declared two-body ordering. |
| `overlap_alpha_beta` | Required for unrestricted inputs to construct the spin observable. Currently restricted to a finite **real** `(n, n)` array; general complex alpha/beta overlaps are unsupported. |
| `orbital_occupations`, `orbital_occupations_beta` | Real length-`n` arrays of `0` or `1` whose sums match the respective spin populations. If omitted, each spin fills its lowest-index orbitals. Retain explicit occupations for a non-prefix reference. |
| `orbital_energies`, `orbital_energies_beta` | Optional finite real length-`n` arrays; they do not replace the Hamiltonian tensors. |
| `multiplicity` | An allowed target spin multiplicity. If omitted, it defaults to `abs(num_alpha - num_beta) + 1`; provide it explicitly for another allowed total-spin sector. |
| `molecular_metadata` | Ordered element symbols, coordinates in angstrom and integer charge. Required by the molecular pipeline and frozen-core preparation; optional for a standalone model. |
| `nuclear_repulsion_energy`, `energy_offsets` | Hartree constants, retained separately and added once. Nuclear repulsion may be unknown for a standalone model, but is required by the molecular pipeline. |
| `provenance`, `metadata` | JSON-compatible producer and interpretation details. Record the basis and source calculation here; the schema does not require a particular basis label. |

The unrestricted interface does not make every downstream solver support every
complex input. Cartesian SQD, grouped SqDRIFT preparation and provider
factorizations have narrower real/shared-integral domains. Select a compatible
solver before treating a successfully loaded bundle as an executable workflow.
See the [typed data API](../api/engines_qiskit.md#preparing-molecular-problems).

## Bound preparation circuits

`bound_circuit(context, circuit, parameters, root=0)` binds a logical circuit using
its original Qiskit parameter order. Supply either the ordered values or a mapping
from the original parameter objects. The returned `BoundCircuit` contains the
bound circuit and its `CircuitDescription`.

```python
from pathlib import Path
from chemrefine.engines.qiskit.api import bound_circuit, load_circuit, save_circuit

# context is a mapped ElectronicStructureContext; circuit is its logical ansatz.
preparation = bound_circuit(context, circuit, optimal_parameters)
save_circuit(Path("root0.circuit.json"), preparation, max_bytes=33554432)
restored = load_circuit(Path("root0.circuit.json"), max_bytes=33554432)
```

Each bundle preserves parameter names and values, particle populations,
alpha-then-beta spin-orbital ordering, mapper and tapering metadata, active-space
selection, the mapped active Hamiltonian, separately named energy offsets, and
provenance. Qiskit Pauli labels place qubit zero on the right. The saved circuit is
bound and has no classical registers. It describes the logical state before
hardware routing; a later provider can compile it for another layout.

New circuit bundles use interpretation storage version 2: Pauli labels are rows
of ASCII `IXYZ` bytes in display order, coefficients and parameter values are
little-endian float64, and parameter names are UTF-8 bytes with little-endian
uint64 offsets. These arrays share the NPZ with the QPY circuit. Large Hamiltonians
and long parameter names therefore do not consume the JSON descriptor budget.
Readers still accept valid version 1 bundles with inline interpretation data;
`load_circuit` returns the same public `CircuitDescription` for either storage
version. Every root remains self-contained.

QPY version 13 is stored as a byte array inside the NPZ payload. Its compatibility
is numerically checked from Qiskit 2.5 to the supported Qiskit 1.4 floor. Older
Qiskit may warn about the newer producer version. Artifact recovery verifies the
descriptor, payload digest, array conventions, supported QPY version, complete
file and circuit headers, program count, register dimensions and declared section
bounds without importing Qiskit. These structural checks do not decode every
instruction; full circuit deserialization happens in the selected worker.

For this preparation, the reported energy is the expectation of
`description.active_hamiltonian` plus the sum of
`description.energy_offsets.values()`. It is a total molecular energy only when
the offsets include known nuclear repulsion; driver-independent inputs without
that constant retain an electronic-energy convention. Add constants exactly once. A
measurement of another supplied observable does not automatically include them.

## Export and consume in a pipeline

A [linked consumer](qiskit-experiment.md#link-a-report-to-a-structure) requests
the necessary export on the producing step automatically. To save the circuit
for later use or specify a size limit, set
`options.circuit_export: {max_bytes: 1048576}`.
`max_bytes` limits the sum of uncompressed numeric arrays for each root, including
QPY, Hamiltonian and parameter storage. ZIP/NPY framing is accounted for separately
by the bundle reader. The JSON descriptor has an independent 1 MiB limit, including
its final newline. Known interpretation size and fixed ansatz parameter storage
are checked before provider or optimizer construction. Adaptive circuit growth
and final QPY serialization retain runtime limits; a preflight pass does not
guarantee that a future circuit will fit. This storage limit is not a scheduler
memory reservation.

VQE, ADAPT-VQE, TETRIS-ADAPT, CEO-ADAPT and VQD advertise the `bound_circuit`
capability in their component catalog. VQD exports every computed physical root
after energy ordering. ADAPT exports the retained circuit after any rollback.
Exact, ffsim, sampled-subspace and qEOM response solvers do not provide this
export and reject the option during validation.

The normal molecular worker saves `stepN_ID_inp.rootR.circuit.json` and its NPZ
payload beside the raw result, and records their descriptors in
`engine_metadata.quantum_artifacts`. Scratch copy-back preserves both files.
Completion and cache reuse validate the required bundles locally. A malformed or
missing payload invalidates reuse; parsing and cache rebuilding do not contact a
provider. In the Python API, `run_problem(..., options={"algorithm": "vqe", "circuit_export": {}})`
returns transient `result.circuits`; call `save_circuit` to persist them.

The two-step example in `examples/tutorials/qiskit_handoffs/input.yaml`
solves H₂ from stored integrals, exports its VQE preparation, then measures `IIZZ`
(alpha-particle parity) with `operation: properties` and `pauli_measurement`.
It supplies the path to a single circuit explicitly. Run it from its directory with
`chemrefine run input.yaml`. The configured environment must include the selected
providers, or set `backend_python` to a compatible interpreter on both steps.
The artifact step passes molecular structures and their canonical energy through
unchanged; its measured observable lives in the experiment artifact.

??? example "Inspect the shipped two-step workflow"
    ```yaml
    --8<-- "examples/tutorials/qiskit_handoffs/input.yaml"
    ```

Circuit inputs accept either these JSON/NPZ bundles or raw QPY. Typed dependency
discovery includes the bundle's numeric payload. Orbital and Majorana shadow
experiments require a full Jordan–Wigner occupation register and refuse exported
parity/tapered preparations; their inversion cannot infer occupations from a
reduced register. Other experiments retain their own circuit-domain checks, such
as Clifford requirements for endpoint Pauli checks. Raw QPY callers remain
responsible for declaring a compatible scientific interpretation.
