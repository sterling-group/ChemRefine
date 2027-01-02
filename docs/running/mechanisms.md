# Mechanism discovery

The **Mechanisms** workspace searches one elementary step at a time. It runs
locally through the installed CPU electronic engine. It accepts isolated H–Ne
systems with 3–12 explicit atoms, total charge between −4 and +4, multiplicity
1–7 and up to 100 basis functions. Natural masses are used throughout.

## Try ammonia inversion

1. Open **Mechanisms** and select **Ammonia inversion**. Keep the original
   atom order, neutral singlet, climbing-image NEB, HF/STO-3G and five images.
2. Play the geometry preview. It should move N through the plane of the three
   H atoms. Repeated elements can make the map ambiguous. A permutation of two
   H rows would give an entirely different correspondence.
3. Choose **Review local search** to check the engine version and basis size.
   The review does no SCF work. **Confirm and run locally** authorizes those
   precise inputs for one launch within five minutes. The worker can use two
   CPU threads, at most 1,100 electronic evaluations and 30 minutes of wall
   time. Stop a search in the workspace or close the window to cancel it.
4. Inspect the lowest vibration, endpoint frequencies and forward and reverse
   IRC matches. The validation example gave a barrier of about 46.61 kJ/mol
   and one imaginary mode near 1082i cm⁻¹ with PySCF 2.15.1. These are
   numerical checks for this small HF model, with no experimental calibration.
   Open **Export animated reaction path** to save a 1,152 × 648 GIF with the
   synchronized energy marker, an XYZ trajectory and a JSON numerical record.
   A fixed camera shows up to 96 calculated frames, including both minima
   and the saddle. The XYZ keeps every frame. Sticks are distance guides and
   the playback interval does not represent physical time.
5. Choose **Growing string** or **Direct TS**, refresh the preview and review
   that search separately. The comparison lists validated paths from the last
   eight launches with identical ordered endpoints, method, basis, charge,
   multiplicity and engine version. Near-zero TS RMSD can indicate repeated
   convergence to the same saddle. No automatic pathway degeneracy is assumed.

## Use your own endpoints

Draw each side in the sketcher or 3D builder, then use **From sketch** or
**From 3D** for the corresponding endpoint. Supply all atom positions,
including hydrogens and all fragments. Only coordinates, elements and the
electronic state transfer. Alternatively paste two plain XYZ frames in Å.
Periodic systems, explicit isotopes and extended property columns are outside
this workflow. Use compatible charge and spin metadata throughout.

**Auto-map** minimizes a sum of distances between element-sorted distance
fingerprints under an element-preserving assignment. Rigid fits preserve
handedness. Symmetric molecules, exchanges and fragment rearrangements may
need manual mapping. Enter the one-based product row corresponding to each
reactant row, then inspect the preview and adjust if needed. Distance-based
contact changes do not determine bond orders.

For up to six contact changes the tool proposes a geometric trial that
advances that contact toward the product before the others. Use **Intermediate**
to minimize a proposed structure and test its frequencies and separation from
both optimized endpoints. A distinct minimum is a candidate. Search both
adjacent steps to establish connectivity. A custom XYZ waypoint or saddle
guess must follow reactant row order. Try alternate seeds for competing routes.

## Read the evidence

The solver uses restricted HF for singlets, unrestricted HF otherwise, with
STO-3G or def2-SVP. It first optimizes the endpoints with L-BFGS-B. The
climbing-image nudged elastic band uses Cartesian tangents, projected gradients
and springs between neighboring images. The two-ended growing string follows
a geometric seed with transverse relaxation, then redistributes images by
Cartesian arc length. Both require maximum residual below 0.002 Eₕ/Å. The
highest internal image, or the supplied direct seed, goes to a lowest-mode
eigenvector-following search. Projected mass-weighted Hessians use central
differences of analytic gradients at ±0.002 Å.

An electronic energy diagram requires all of the following.

- The saddle and both IRC endpoints have maximum atomic gradient below
  0.0001 Eₕ/Å.
- Exactly one saddle frequency is below −30 cm⁻¹. All other saddle modes
  and all endpoint modes exceed 10 cm⁻¹ after translation and rotation removal.
- Both branches descend from opposite displacements along that mode using
  mass-weighted steepest descent. Initial steps of 0.035 Å √u halve as needed
  until energy decreases. Each endpoint matches a different optimized reference
  within 0.04 Å mapped RMSD after a proper rigid fit.
- Every sampled primary IRC spin expectation lies within 0.10 of S(S+1).

The sign of an eigenvector is arbitrary, so either branch may lead to the
reactant. The plot orders frames reactant to product. Time, zero-point,
thermal, tunneling and solvent corrections are absent. These criteria test
the numerical path on one model surface. They do not guarantee state
continuity, electronic stability, exhaustive mechanism enumeration or chemical
accuracy. Near degeneracies and bond dissociation merit higher-level methods.

**Second spin** evaluates vertical gaps on selected IRC frames. Only
sign-changing adjacent samples passing both spin checks bracket possible
crossings. The screen cannot determine a minimum-energy crossing point,
spin–orbit coupling or a nonadiabatic rate.

Use **Add diagram**, **Add frame to report** or **Add note** for a report.
Project records preserve calculated rows and their input digest. Reopening an
input draft never grants launch authority.
