# H₂ in the Qiskit GUI

Compare an exact molecular energy, a variational calculation and two
measurements of the same H₂ state. **Steps 1–4 run on your CPU.** You can
finish the comparison without an IBM account. The optional fifth step lets
you review a real quantum processor (QPU) request and cancel it.

## Open the offline example

Use a [source checkout and activated Python environment](../get-started/qiskit.md#1-install-from-a-checkout).
From the checkout root, install the GUI and IBM Runtime simulator together.

```bash
python -m pip install -e '.[gui,qiskit-runtime]'
chemrefine gui examples/tutorials/qiskit_hardware/input.yaml
```

The browser opens the local [workflow builder](../workflow/builder.md).
Use **Builder** on the left to edit the workflow. The right pane shows the
generated YAML and the **Run** panel. On a shared machine, follow the
[SSH instructions](../workflow/builder.md#from-a-cluster) and use `--no-browser`.

1. Under **Workflow settings**, set `output_dir` to `./outputs_gui`. Use a
   fresh directory if that name already contains results you need.
2. Choose **Save…** and save as `local.yaml` beside `input.yaml` in
   `examples/tutorials/qiskit_hardware/`. Keep the original files for the
   [command-line benchmark](../engines/qiskit-hardware.md#run-the-offline-comparison).
3. Choose **Validate**. Expand **Qiskit · IBM Quantum** and choose
   **Estimate saved workflow**. Leave **Saved account** empty.
4. Check the **Real QPU** subtotal. It must show **0 jobs**. Step 4 uses
   `FakeManilaV2`, a local simulator. Some counts can be `unknown` until
   the solver has saved the Hamiltonian.

<details markdown="1">
<summary>See the offline estimate after the first run</summary>

[![Local estimate shows four simulated Runtime jobs in step 4 and zero real QPU jobs](../assets/qiskit/estimate.png)](../assets/qiskit/estimate.png)

The estimate describes a fresh pass. A later **Resume** can reuse completed steps.

</details>

## Run and read the results

Close the estimate. Expand **Run** on the right, leave **all steps** selected
and choose **Run**. Confirm the local calculation. Once it finishes, choose
each step under **results for step**. Use **Refresh** if necessary.

| Step | What to check under **Quantum results** |
| --- | --- |
| 1 · Exact | The reference energy is about −1.137306 Eh (hartree). |
| 2 · VQE | The variational quantum eigensolver (VQE) should approach the same energy. Check convergence if reported. |
| 3 · Ideal | Finite sampling introduces uncertainty even for the ideal state. Read **Total energy** and **Standard error** together. |
| 4 · Noisy | The simulated device adds noise. Compare the measured total with steps 1 and 3. |

[![Step 4 shows a measured total of −1.0880446 Eh, standard error 0.0050352 Eh and 8,192 shots above the parent energy table](../assets/qiskit/results.png)](../assets/qiskit/results.png)

In this local run, the simulator used 512 pilot shots to allocate the
remaining 7,680 production shots. The measured total differs from the exact
reference by about 0.049 Eh, nearly ten sampling standard errors. The
reported uncertainty covers finite sampling and excludes systematic
errors from the noise model.
Your values can vary. Hover over a number for its full precision.

**Why are there two energies?** The table below the quantum results keeps
the parent VQE energy in kcal/mol for ranking structures. Steps 3 and 4
store their own measured energies in the experiment artifacts. Keep the
whole output directory. The [benchmark guide](../engines/qiskit-hardware.md#read-the-energy-comparison)
explains the energy offsets and uncertainty.

**You can stop here.** To print the comparison from a second terminal in
the same environment, run this command from the checkout root.

```bash
chemrefine qiskit report examples/tutorials/qiskit_hardware/local.yaml
```

## Optional · Connect an IBM account

The remaining screenshots use **fictional account, device and balance data**.
No hardware job was submitted. Select any screenshot to view it at full size.

Choose **Open…** and select `hardware.yaml` in the same directory.
Set `output_dir` to the same value as in `local.yaml` (`./outputs_gui` here).
Leave steps 1–4 unchanged. Expand **Qiskit · IBM Quantum**.

- **Already connected?** Enter the saved SDK profile name or a managed
  alias such as `chemrefine:lab` under **Saved account**. If the SDK profile
  can access several instances, enter a unique instance name or its exact
  Cloud Resource Name (CRN).
- **New connection?** Expand **Connect an IBM Cloud API key**. Check the
  displayed host, enter a connection name such as `lab` and use the masked
  field for your [IBM Cloud API key](../engines/qiskit-hardware.md#use-an-instance-bound-ibm-account).
  Choose **Find instances**, select the exact instance and choose
  **Verify and save connection**.

[![Connection form with the masked key field and a fictional Demo lab instance selected for verification](../assets/qiskit/connect.png)](../assets/qiskit/connect.png)

The managed connection uses the OS credential manager on the computer
running ChemRefine. The workflow stores the alias `chemrefine:lab`.
Keep the key and private instance details out of shared screenshots,
chat and YAML. **Disconnect** removes the local managed entry.
See [IBM credential handling](../internals/security.md#ibm-quantum-credentials).

## Check the balance and configure step 5

Choose **Check devices and balance**. This queries IBM without submitting a
job. Choose an active device in **IBM device**. In the example below, the
limit is 10 resource units (RU). The instance has used 2.5 RU and has
7.5 RU remaining. IBM can omit the separate allocation field.

[![Example Open Plan account with a limit of 10 RU and 7.5 RU remaining, with ibm_example selected](../assets/qiskit/devices.png)](../assets/qiskit/devices.png)

The GUI requires a verified Open Plan and a positive, confirmed balance.
The shared plan can also block submissions. A check reserves no capacity.
[Resource units](../engines/qiskit-hardware.md#reading-resource-units) have
no fixed conversion to seconds or shots.

1. Expand **Step 5 · hardware** and **Quantum execution**. Choose **Use**
   followed by your actual backend name. Step 4 must still show
   **Local simulation · FakeManilaV2**.
2. Check the account, backend and any physical layout in the generated
   YAML. For this example, keep **Max jobs** at 4, **Max nominal shots** at
   8192 and **Seconds per job** at 300. These limits apply per Runtime
   adapter. The time limit applies to each job and cannot cap RU usage.
3. Validate and **Save…** as `lab.yaml` in the same directory. Check the
   **Estimate saved workflow** preview. With the cached H₂ preparation,
   **Real QPU** should show **4 jobs** and **8192 nominal shots**.

[![Step 5 is configured for the illustrative hardware sampler with four jobs, 8,192 nominal shots and 300 seconds per job](../assets/qiskit/step-5.png)](../assets/qiskit/step-5.png)

### Confirm the local results are reusable

From the checkout root, check the new file without connecting to IBM.

```bash
chemrefine qiskit report examples/tutorials/qiskit_hardware/lab.yaml
```

Look for four completed rows. The hardware row should still say `missing`.
If the job count is unknown or a cache is stale, confirm both copies use
the same output directory and were saved through the GUI. A GUI save can
normalize a YAML number such as `default_precision: 0.0` to `0`, changing
the cache fingerprint. [Resolve any missing results](../engines/qiskit.md#troubleshooting)
before requesting hardware.

## Review without submitting

Under **Run**, leave **all steps** selected and choose **Resume** to
reuse the matching local work. Check the saved file, action, account,
backend and real-QPU subtotal. Choose **Check IBM access and balance**
to refresh the balance and display the instance fingerprint.

**For this walkthrough, leave the confirmation field empty and choose
Cancel.** No hardware authorization is needed to review the plan.

[![Review dialog with an example device, four planned QPU jobs, the instance fingerprint, an empty confirmation field and Cancel](../assets/qiskit/review.png)](../assets/qiskit/review.png)

### When you intend to use hardware

Only proceed if you intend to consume shared RU. Type the exact backend
name and select **Authorize real hardware and start** within two minutes
of the live check. The approval is valid once for the reviewed workflow,
action, backend and resolved instance. A changed file or a different
instance requires another review.

Watch the **Run** panel. **Starting** covers the driver's access checks.
**Running** means the GUI observed the run lock. Check for **finished**
or **failed**. A refusal can go directly from starting to failed.
After any interruption, inspect the driver log and
[provider journal](../engines/qiskit-recovery.md#local-inspection-and-explicit-retrieval)
before retrying. An earlier request may already have reached IBM.
