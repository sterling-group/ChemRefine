# Qiskit in five minutes

Calculate the ground-state energy of H₂ on **one CPU core** and compare it
with a known answer. The example uses saved molecular integrals and an exact
solver. It needs no GPU, scheduler, IBM account or quantum hardware. Allow
extra time for the first package download.

## 1. Install from a checkout

These commands use Python 3.12 and Bash on Linux, macOS or Windows via WSL.
Start in a ChemRefine checkout containing `examples/tutorials/qiskit_integrals/`.
Keep the sibling `qiskit_sp/` directory with it. That directory supplies
the geometry, integrals and worker template.

<details markdown="1">
<summary>Need the source files?</summary>

For a release that includes Qiskit, use the
[source checkout instructions](install.md#from-source-contributors).
To try [PR #94](https://github.com/sterling-group/ChemRefine/pull/94)
before it lands, clone the feature branch into a new directory.

```bash
git clone --depth 1 --branch quac88/qiskit/qiskit-implementation \
  https://github.com/sterling-group/ChemRefine.git ChemRefine-qiskit
cd ChemRefine-qiskit
```

</details>

From the directory containing `pyproject.toml`, create an environment and
install the molecular solver. Keep this shell open for the remaining steps.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[qiskit]'
chemrefine qiskit qualify
```

**Expect three passes.** Each mapping encodes the same two-electron problem
on qubits. The last digits can vary within the check's tolerance of 10⁻⁸ hartree.

```text
jordan_wigner  -1.137306035753 Eh  PASS
parity  -1.137306035753 Eh  PASS
bravyi_kitaev  -1.137306035753 Eh  PASS
```

If you already have the molecular worker installed, `chemrefine qiskit qualify`
also works from outside the checkout.

## 2. Run the workflow

```bash
cd examples/tutorials/qiskit_integrals
chemrefine validate input.yaml
chemrefine run input.yaml --dry-run
chemrefine run input.yaml
```

Validation should accept one step. The preview should show `engine=qiskit`,
`op=sp` and `exact`. The last command launches the calculation locally.
A `.slurm` filename in its log is normal. Bash runs the generated script.

## 3. Check the energy

```bash
head -n 2 outputs_integral_source/steps.csv
```

In the first data row, look for **−1.137306 hartree** in **Energy (Hartree)**.
This is the total energy, including nuclear repulsion, for neutral singlet
H₂ at 0.735 Å in the STO-3G basis. The neighboring value near −713.67 is
the same energy in kcal/mol. Agreement checks this specific calculation.

Run `chemrefine resume input.yaml` to verify reuse. With unchanged inputs,
the log should show `cache hit`. Use `run` when you intend to start over.

## Choose the next experiment

Return to the checkout root with `cd ../../..` before starting another guide.

| Goal | Next step |
| --- | --- |
| Compare an optimizer with the exact energy | [Run VQE, then measure a Bell circuit](../tutorials/qiskit.md) |
| See how simulated noise affects H₂ | [Open the local GUI and inspect four steps](../tutorials/qiskit-gui.md) |
| Plan an IBM experiment | [Estimate a fifth step offline](../engines/qiskit-hardware.md#inspect-the-sampler-plan) |
| Fix an installation or unexpected result | [Troubleshoot Qiskit](../engines/qiskit.md#troubleshooting) |
