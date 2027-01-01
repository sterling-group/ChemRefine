# Quantum resource estimates

Use `engine: qiskit` and `operation: resources`. Each method writes a
`resource_estimate` bundle and preserves molecular energies. These analytical
reports depend on the supplied model and budget. They do not execute phase
estimation on hardware.

For the number of Runtime jobs and shots in an existing configuration,
see [workload estimates](qiskit-hardware.md#estimate-the-optional-measurement).

The ordinary `qiskit` backend runs `pauli_resources` and `surface_code_resources`.
From a checkout with that backend, try the supplied two-qubit Hamiltonian.

```bash
chemrefine run examples/tutorials/qiskit_resources/pauli.yaml --dry-run
chemrefine run examples/tutorials/qiskit_resources/pauli.yaml
```

Its nonidentity coefficients give `normalization_hartree` of 1.4. The separate
`identity_offset_hartree` is −0.5. The budget and squared overlap bound
determine the number of controlled-walk queries.

Only `factorized_resources` requires the separate Python 3.12 worker with
OpenFermion and Qualtran. It is outside the combined `qiskit-toolkit` profile.
The example input generator runs in the shell's Python environment.

```bash
chemrefine backends install qiskit-resources --python 3.12
python examples/tutorials/qiskit_resources/make_inputs.py
chemrefine run examples/tutorials/qiskit_resources/df.yaml
```

For [linked reports](qiskit-experiment.md#link-a-report-to-a-structure), set
`options.source` to the molecular step. For `pauli_resources`, omit
`hamiltonian` to use the active Pauli operator in a circuit checkpoint.
For `factorized_resources`, omit `integral_bundle_path` to use exported real
shared active-space integrals. Still supply any required THC factors. The
surface-code calculation takes an explicit workload and machine assumptions.

## Pauli LCU and phase estimation

`pauli_resources` accepts a finite real dictionary of equal-width Pauli strings
in Hartree. Every Hermitian qubit Hamiltonian, including one obtained from complex
or unrestricted fermionic integrals, has real Pauli coefficients. Identity
coefficients are reported separately. The LCU normalization is the sum of the
absolute nonidentity coefficients; zero coefficients are discarded without an
approximation threshold.

`budget.energy_error_hartree` is divided among representation error, synthesis
error, and the remaining phase-estimation allowance. The first two are supplied
bounds. They are not inferred from an executable circuit. `target_overlap` is a
supplied lower bound on the **squared** target-state overlap. It defaults to one,
which assumes an eigenstate is already available. A smaller overlap increases
independent preparations. No state-preparation method or overlap certification is
included.

For a qubitized walk, energy depends on phase as `lambda*cos(2*pi*phase)` up to
an identity shift. The estimator chooses accuracy bits from this Lipschitz bound,
then adds the usual finite-register QPE success bits. Repetitions allocate half
the failure budget to missing the target and half to any inaccurate phase sample.
The reported success event is that all samples are accurate and the target is
sampled at least once; it does not identify which sample is the target. The
requested failure probability and overlap must be at least `1e-15`.

The query estimate deliberately uses conservative standard inverse-QFT QPE.
It is not an optimized phase-estimation cost or a quantum advantage claim.
See [qubitization](https://arxiv.org/abs/1610.06546) and the
[phase-estimation analysis](https://arxiv.org/abs/2111.10430).

An optional `oracle` supplies the cost of one **controlled** walk, including both
prepares and its reflection. Its `logical_qubits` includes system and workspace
but excludes the phase register. Gate categories remain separate, including
unsynthesized rotations. The report multiplies these supplied costs by queries;
inverse-QFT synthesis, initial-state preparation, routing, error correction, and
factories remain excluded. Without an oracle, the output contains no invented
gate count. `max_terms`, `max_phase_bits`, and `max_repetitions` bound allocations.

```yaml
algorithm:
  name: pauli_resources
  options:
    hamiltonian: {ZI: 0.8, IZ: -0.4, XX: 0.2, II: -0.5}
    budget:
      energy_error_hartree: 0.001
      synthesis_error_hartree: 0.0001
      failure_probability: 0.01
      target_overlap: 0.25
```

The snippet is an artifact step's `options` fragment. `budget` requires
`energy_error_hartree`; representation and synthesis bounds default to zero,
`failure_probability` to 0.01, and `target_overlap` to 1. The two supplied error
bounds must leave positive phase-estimation allowance. `max_terms` defaults to
1000000, `budget.max_phase_bits` to 128, and `budget.max_repetitions` to 1000000.

## DF, THC and provider cost graphs

`factorized_resources` reads the shared `electronic_structure` bundle through
`integral_bundle_path`. Integral and payload content participate in ordinary
ChemRefine cache fingerprints. Relative paths resolve beside the YAML file;
moving the complete input/output directory preserves references.

The current provider domain is at least two spatial orbitals with **real,
shared spatial integrals**. Equal explicitly materialized alpha/beta blocks are
accepted. Unequal unrestricted blocks, nonidentity alpha/beta overlap, or complex
coefficients fail before provider execution. Explicit chemist and physicist
orders are supported. Pauli estimates cover the broader mapped domain.

For `method: df`, OpenFermion's public `df.factorize` produces the retained
factors. The Coulomb matrix must be positive semidefinite within numerical
tolerance. `factorization_threshold` controls truncation. The retained rank is
read from the factor array rather than the provider's loop-index return value.

For `method: thc`, `thc_bundle_path` supplies real leaves `eta[P,p]` and a real
symmetric central matrix `zeta[P,Q]`. Their contraction is
`g[p,q,r,s] = sum_PQ eta[P,p]*eta[P,q]*zeta[P,Q]*eta[Q,r]*eta[Q,s]`.
Use `THCFactors` and `save_thc_factors` to write the portable bundle. This workflow
does not perform a THC fit. Changing the DF threshold under THC is rejected.

Both methods reconstruct the approximate integral tensor and compute the
conservative full-Fock operator bound `2*sum(abs(g-g_approx))`. A factorization
whose bound exceeds `representation_error_hartree` fails. This sufficient bound
can be much stricter than a molecule-specific energy error. The shifted
one-body term and normalization are consistently calculated from the approximate
tensor while retaining the input one-body integrals. Nuclear energy is reported
separately; scalar offsets do not consume queries. Named electronic constants
from an integral bundle are preserved in `input_energy_offsets_hartree`, alongside
the separate nuclear repulsion field, without changing normalization or query costs.

OpenFermion's public cost functions return per-step Toffolis, their own single-run
QPE Toffoli total, and logical qubits **including the system and phase register**.
The released QROM cost implementation also requires each lookup table to have
at least as many entries as its output payload has bits. Small systems or low
factorization ranks can violate this condition, even with otherwise valid
integrals. ChemRefine checks every affected lookup and reports an actionable
unsupported-domain error. It never pads factors or reduces precision to obtain
a cost. Use `pauli_resources` for general query bounds in that case. Successful
reports include the checked table sizes and payload widths. The runnable DF/THC
examples use synthetic eight-orbital, rank-32 factors within this provider domain.

Their `ceil(pi*lambda/(2*epsilon))` iteration formula does not certify the requested
failure probability. The report therefore retains it separately from the
conservative standard-QPE bound. Coefficient/rotation bit counts must be explicit;
their energy error remains the user's supplied synthesis bound.
See the [provider DF implementation](https://github.com/quantumlib/OpenFermion/tree/v1.8.1/src/openfermion/resource_estimates/df),
[THC implementation](https://github.com/quantumlib/OpenFermion/tree/v1.8.1/src/openfermion/resource_estimates/thc),
and [underlying resource formulas](https://arxiv.org/abs/2011.03494).

`qualtran_cost_graph: true` adds the DF `DoubleFactorizationBlockEncoding` graph's
native gate categories and signature width. It does not multiply that graph by
QPE queries: a block encoding and a controlled qubitized walk have different
overheads. Signature width is not a peak-workspace guarantee. The provider's
normalization/error certification and full circuit synthesis are not inferred.
`amplitude_bits_outer` and `amplitude_bits_inner` apply only to this graph;
changing them without enabling the graph fails. See the
[Qualtran DF documentation](https://qualtran.readthedocs.io/en/latest/bloqs/chemistry/df/double_factorization.html).

| Factorized control | Default | Contract |
| --- | --- | --- |
| `method` | `df` | `df` factorizes the input; `thc` requires `thc_bundle_path` and consumes supplied factors. |
| `factorization_threshold` | `1e-8` | Positive DF truncation control; leave at default for THC. |
| `coefficient_bits`, `rotation_bits` | `20`, `30` | Finite provider precisions; require a positive supplied `budget.synthesis_error_hartree`. |
| `initial_cost_guess` | `20000` | Positive starting cost for the provider's first QROM cost evaluation; the second evaluation uses that measured step cost. |
| `qualtran_cost_graph` | `false` | Optional DF graph; unsupported with THC. |
| `amplitude_bits_outer`, `amplitude_bits_inner` | `8`, `8` | Optional graph amplitude precisions; nondefault values require the graph. |
| `max_working_bytes` | `268435456` | Input bundle and estimated factorization workspace guard, separate from output size and scheduler memory. |

`budget` is required and uses the same QPE fields as the Pauli report. Relative
`integral_bundle_path` and optional `thc_bundle_path` are typed dependencies.

## Explicit physical assumptions

`surface_code_resources` accepts a separately supplied logical workload:
qubit count, logical cycles, and T/CCZ state counts. It does not infer a schedule
from an analytical gate count. All hardware assumptions are required, including
odd code distance, physical error, threshold, cycle duration, routing patches,
patch footprint, and the logical-error prefactor. Its stated phenomenological
per-patch/per-cycle error is `A*(p/p_threshold)**((d+1)/2)`.

Each consumed magic-state species requires an explicit factory count, footprint,
cycles per state, output error, and provenance. Factory error includes the
factory's internal faults. The runtime is the maximum of the supplied algorithm
cycles and ideal aggregate factory-throughput cycles. This is a **lower bound**
that excludes dependency stalls, warm-up, buffers, and decoder delays.

The fault union bound is evaluated at that runtime lower bound. A passing budget
at this lower bound does not certify a feasible scheduled machine; longer
runtime increases data-fault exposure. This model is for comparing declared
assumptions, not predicting hardware performance. The
[surface-code literature](https://arxiv.org/abs/1208.0928) motivates the scaling;
no hardware parameters are taken from the paper automatically.

Python entry points live in `resources.py` and `factorized_resources.py`. The
YAML adapters own only bundle loading and publication; ordinary report
validation, cache-only behavior, and resume/rebuild semantics apply.

Resource bundles intentionally contain no numerical arrays. The factorized
report records ranks, normalization, residual bounds and provider costs; it does
not archive the DF factor arrays or executable circuits. Preserve the original
integral and optional THC bundles, all payloads, bit precisions, provider versions
and physical assumptions to rerun the estimate. A surface-code report is not a
replacement for a scheduled logical workload or a hardware calibration.
