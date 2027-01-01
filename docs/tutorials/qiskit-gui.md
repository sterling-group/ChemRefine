# Qiskit workspace

Open **Research → Qiskit** in the desktop sidebar, or **Builder → Qiskit**
in a local GUI session. Both open the same workflow. The left pane controls
the calculation. The right pane shows the plan, YAML, structure, run status
and results. The static documentation playground does not connect to IBM.

## Start locally

Choose **Open workflow…** for an existing file. Starting with an empty
desktop, choose **Draft local VQE** to create a single-point variational
quantum eigensolver step with a statevector estimator. This only edits the
draft. In **Builder**, choose a small XYZ input, check charge and multiplicity,
and review the basis, method and output directory. Select a fresh output
directory for a new study. Validate and save before estimating.

The desktop UI and calculation dependencies are separate. The statevector
example requires the `qiskit` engine. The simulated device below requires
`qiskit-runtime`. A source checkout with Python 3.12 can install everything
for the example in one virtual environment. Run these commands from the repository root.

```bash
python -m pip install --only-binary=pyscf -e '.[gui,qiskit-runtime]'
chemrefine gui examples/tutorials/qiskit_hardware/input.yaml
```

The example uses the adjacent `qiskit_sp` inputs. Keep the tutorial folders
together. These four steps run locally without an IBM account.

1. Under **Builder → Workflow settings**, set `output_dir` to a fresh folder
   such as `./outputs_gui`. Choose **Save…** and save `local.yaml` beside
   `input.yaml`. Choose **Validate**.
2. Open **Qiskit → Estimate saved workflow**. This reads the saved workflow
   and available local data. It does not submit a job. Confirm that **Real
   QPU** reports **0 jobs**. In step 4, `FakeManilaV2` is a local simulator.
   Some counts remain unknown until the solver saves the Hamiltonian.
3. Close the estimate and choose **Run and results**. Select **Workflow
   settings** under **Run on**, leave **all steps** selected and choose
   **Run**. Review the local files and approve only if you trust them.
4. After completion, select **View results** on each step. Inspect the
   values under **Quantum results**. Use **Refresh** if needed.

| Step | Interpretation |
| --- | --- |
| 1 · Exact | Reference electronic calculation for the selected molecular model. |
| 2 · VQE | Compare the variational energy to step 1 and check convergence. |
| 3 · Ideal measurements | Compare the sampled total energy with its standard error. |
| 4 · Noisy measurements | Inspect the effect of a simulated device on the same state. Sampling uncertainty excludes systematic noise. |

The structures table can still show the energy of the parent VQE calculation.
The separate quantum results show the measured values for each experiment.
Keep the output tree together so the app can verify the recorded results.
For a second view, use the [benchmark guide](../engines/qiskit-hardware.md)
and run this from the checkout root.

```bash
chemrefine qiskit report examples/tutorials/qiskit_hardware/local.yaml
```

## Choose an execution method

Under **Quantum execution** on a step, inspect each sampler or estimator.
Choose a local statevector, a local device simulation, or a verified IBM
device. Switching providers replaces provider-specific options. Recheck
the generated YAML, physical layout and execution limits, then validate
and save. A step that retrieves an existing job stays in retrieval mode.
Edit its YAML explicitly if a new calculation is intended.

Use **Edit task** to return to the corresponding scientific role and
algorithm settings in Builder. Steps without Runtime components need no
device selection. The estimate describes a fresh pass, even when a later
resume could reuse completed work.

## Optional IBM hardware review

The following checks can contact IBM. They are separate from the local example.

1. Open **Qiskit → Qiskit · IBM Quantum**. Choose a saved connection from
   Compute such as `chemrefine:lab`, or enter a saved SDK account name
   and its instance. In a trusted desktop session, **Connect an IBM Cloud
   API key** can find instances and save a verified connection on the
   displayed host. Use the password field only. Keep credentials out of
   workflow files. For a remote GUI host, use `chemrefine qiskit connect lab`
   on that host and enter the resulting managed name in the GUI.
2. Choose **Check devices and balance**. The panel requires an active device,
   a verified Open Plan and confirmed capacity. A balance in resource units
   (RU) is a snapshot. It reserves no capacity. Job and shot limits apply
   per Runtime adapter and do not cap RU usage.
3. To review the five-step example, open
   `examples/tutorials/qiskit_hardware/hardware.yaml`. Keep the original
   four steps intact. Set step 5 to the chosen IBM backend. Check account,
   layout and limits. Use local dispatch and **Workflow settings**. The GUI
   requires one device and account, with unresolved jobs blocking resubmission.
4. Save a new file beside the original, validate it and inspect **Estimate
   saved workflow**. Expect a real-device entry. For review only, choose
   **Resume** under **Run** and inspect the action, target and workload.
   Choose **Check IBM access and balance** to obtain the current instance
   fingerprint. Check the workflow files and digest shown by the desktop.
5. **Leave the confirmation field blank and choose Cancel** to end the
   walkthrough without submitting hardware work.

Only if you intend to consume shared RU, type the exact backend name and
choose **Authorize real hardware and start** within two minutes of the
live check. This approval applies once to the reviewed request. Changed
inputs or a different instance require another review.

Monitor driver startup and the terminal status in **Run**. After interruption
or an ambiguous failure, inspect the log and the
[provider journal](../engines/qiskit-recovery.md) before retrying. IBM may
already have accepted the request.
