---
status: accepted (plan agreed 2026-12-02); S1 done (ADR-0063, 0.4.0a13); S2 done (ADR-0064, 0.4.0a14); S3 done (ADR-0065, 0.4.0a15); S4 done (ADR-0066, 0.4.0a16): the port is complete
---

# Port of yamatsumi into akitsushima: CI-NEB and transition-state verification

Plan agreed with the user in the grilling of 2026-12-02 (Q1-Q25, all as
recommended).  It improves the existing `neb` and `tsa` commands with
the features of yamatsumi, a CI-NEB driver for VASP, and fixes how every
ported quantity is defined in akitsushima, so that an input or output of
one package can be read as the corresponding one of the other.  Each
stage gets its own ADR (ADR-0063 onwards).

## Context

- yamatsumi 1.0.0b1 (/Users/yusuke/Claude_Code/CI-NEB_VASP, ADR 0001-0019
  of that repository; "yamatsumi ADR n" below).  About 6100 lines.  It
  drives VASP single points, so its NEB force, optimisers, interpolation,
  profile and TS-verification logic are independent of the force source
  and can be ported; its INCAR guard, energy(sigma->0), smearing-entropy
  warning, VASP timeouts, WAVECAR reuse and MPI-environment sanitising are
  VASP-specific and are not.
- akitsushima 0.4.0a12:
  - `solvers/neb.py`: `NEBChain` (improved tangent, climbing image,
    linear interpolation with MIC) and `NEBOptimiser` (one FIRE over the
    concatenated chain).  Image forces are split over MPI ranks.
  - `solvers/tsa.py`: `TransitionStateAnalyser` (central-difference
    Hessian, modes in cm^-1, IRC by FIRE from +/- delta, Eyring rate
    with Q_TS/Q_IS = 1, optional Wigner factor).
  - No test is specific to NEB or TSA; they appear in the smoke,
    docstring and public-API tests and in `test_solvers.py`.
- Present mismatches between the two packages, and defects found while
  comparing them:
  1. `fmax`: akitsushima (relax and neb) uses max |F_i,alpha| over
     Cartesian components; yamatsumi, VTST and ASE use max_i |F_i|.
  2. Spring force: akitsushima k (R+ . tau - R- . tau) (the 1998 form);
     yamatsumi k (|R+| - |R-|) (the improved-tangent paper's form).
     yamatsumi's help gives the unit of k as eV/Ang; it is eV/Ang^2.
  3. `NEBOptimiser` logs its FIRE dt in "fs", but the FIRE runs with unit
     mass, so dt is dimensionless.  Defaults 0.05 / 0.5 against
     yamatsumi's 0.1 / 1.0.
  4. akitsushima wraps every image into the cell after each step (its
     cKDTree neighbour list needs coordinates inside the box) and takes
     MIC differences; yamatsumi never wraps (yamatsumi ADR 0001) and
     unwraps the final endpoint against the initial one on reading.
  5. `TransitionStateAnalyser` counts negative eigenvalues of the
     mass-weighted Hessian (eV/Ang^2/amu) against -1e-3 described as
     eV/Ang^2: the threshold and the quantity have different units.
     yamatsumi counts imaginary frequencies against a zero-mode tolerance
     in meV (yamatsumi ADR 0006).
  6. `parse_poscar` reads Selective Dynamics into `fix_atoms`, but
     `NEBChain` ignores it.
  7. The reference list of `solvers/neb.py` swaps the two 2000 papers:
     the climbing-image paper is Henkelman, Uberuaga & Jonsson, J. Chem.
     Phys. 113, 9901; the improved-tangent paper is Henkelman & Jonsson,
     J. Chem. Phys. 113, 9978.  (yamatsumi's README makes the same swap;
     its `neb_forces.py` cites 9901 correctly for the climbing image.)

## Decisions

### Scope and form

1. **Scope (Q1).**  Ported:
   - A, algorithm: bisection-tangent fallback for equal energies, spring
     force k (|R+| - |R-|), per-image SD / Quick-Min / FIRE with VTST
     semantics (yamatsumi ADR 0002), `step_size`, delayed climbing,
     separate tolerances for the climbing image and the rest (yamatsumi
     ADR 0016), `fix_atoms` masking, endpoint checks, IDPP, seeded image
     perturbation (yamatsumi ADR 0019).
   - B, output and analysis: path length s, F.tau, cubic Hermite spline
     and its maximum (yamatsumi ADR 0018), `neb.dat`, result JSON / text,
     exit codes (yamatsumi ADR 0015), intermediate-minimum and
     unrelaxed-endpoint warnings, Arrhenius estimate.
   - C, TS verification: verdicts `verified` / `consistent_partial` /
     `failed` / `not_checked` (yamatsumi ADR 0017), zero-mode tolerance,
     partial Hessian, eigenvector-tangent alignment from the Cartesian
     Hessian (yamatsumi ADR 0014).
   - D, durability, reduced: resume with the exact optimiser state
     (yamatsumi ADR 0012), `STOP` file, `max_walltime`.  Not ported: the
     run manifest that lets `--resume` inherit flags (yamatsumi ADR 0011)
     and the per-iteration path snapshots; a classical run is cheap
     enough to rerun.
2. **Command layout (Q2).**  `neb` is extended and, once converged,
   calls `TransitionStateAnalyser.verify()` (decision 17), default on.
   The verification logic lives in one place, `tsa.py`.  `tsa` keeps
   working on its own; IRC stays a `tsa` feature and is not run by `neb`.
3. **Compatibility (Q3).**  Existing YAML keys keep their names;
   yamatsumi's concepts get akitsushima-style snake_case keys
   (decision 5).  Behaviour changes are listed as **Breaking** in the
   CHANGELOG (decision 24).  akitsushima is an alpha release.
4. **Fixed cell.**  As in yamatsumi, the lattice is the same for every
   image; variable-cell NEB is out of scope.  MPI stays as it is: image
   forces are split over ranks and every rank runs the same optimiser
   step on the replicated forces.

### Definitions and the correspondence table

5. **YAML keys (Q12).**  Under `neb:`.  "same" in the yamatsumi column
   means the same flag name with dashes.

   | akitsushima key | yamatsumi | definition, unit | default |
   |---|---|---|---|
   | `n_images` (existing) | `--num-images` | intermediate images, endpoints excluded | 5 |
   | `k_spring` (existing) | `--spring-const` | spring constant, eV/Ang^2 | 5.0 |
   | `fmax` (existing) | `--force-tol` | tolerance of the climbing image; of every image while climbing is off; max component, eV/Ang (decision 6) | 0.05 |
   | `fmax_path` (new) | `--path-force-tol` | tolerance of the images other than the climbing image, eV/Ang | = `fmax` |
   | `max_steps` (existing) | `--max-iter` | maximum optimiser steps | 500 |
   | `climbing` (existing) | always on | climbing image on / off | true |
   | `ci_start_step` (new) | `--ci-start-iter` | first step with the climbing image on, counted from 0 | 0 |
   | `optimizer` (new) | `--optimizer` | `fire_global` / `fire` / `quickmin` / `sd` (decision 9) | `fire_global` |
   | `step_size` (new) | `--step-size` | cap on the displacement norm of any one atom in one step, Ang | 0.1 |
   | `sd_alpha` (new) | same | SD step per unit force, Ang^2/eV | 0.01 |
   | `quickmin_dt` (new) | same | Quick-Min time step, unit mass, dimensionless | 0.1 |
   | `fire_dt0`, `fire_dt_max` (new) | same | FIRE time steps, unit mass, dimensionless | 0.05 / 0.5 for `fire_global`, 0.1 / 1.0 for `fire` |
   | `fire_n_min`, `fire_f_inc`, `fire_f_dec`, `fire_alpha0`, `fire_f_alpha` (new) | same | FIRE constants (Bitzek et al., PRL 97, 170201 (2006)) | 5, 1.1, 0.5, 0.1, 0.99 |
   | `interpolation` (new) | `--path-interpolation` | `linear` / `idpp` | `linear` |
   | `perturb_images`, `seed` (new) | same | largest per-atom displacement of the perturbation, Ang; RNG seed | 0.0, 0 |
   | `intermediate_min_tol` (new) | same | warning threshold for an intermediate minimum, meV | 10 |
   | `verify_ts` (new) | `--skip-ts-verification` (inverse) | TS verification after convergence | true |
   | `ts_atoms`, `ts_radius` (new) | `--phonon-atoms`, `--phonon-radius` | partial Hessian: 1-based list such as `12,15-18`; radius around them, Ang | none |
   | `ts_delta` (new) | `--phonon-potim` | finite-difference displacement of the Hessian, Ang | 0.01 (decision 18) |
   | `zero_mode_tol` (new) | `--zero-mode-tol` | |nu| at or below which a mode is a zero mode, meV | measured in S3 (decision 19) |
   | `rate_estimate` (new) | same | `none` / `arrhenius` / `htst` (decision 21) | `none` |
   | `temperature`, `attempt_freq` (new) | same | K; Hz (arrhenius only) | 300, 1e13 |
   | `checkpoint`, `checkpoint_every`, `restart` (new) | `--resume`, `--reset-optimizer` | as in ADR-0031 | `<output_dir>/neb_checkpoint.npz`, 10, true |
   | `max_walltime` (new) | same | hours | none |

   The step number starts at 0 in akitsushima's logs and at 1 in
   yamatsumi's, so `ci_start_step: 0` corresponds to `--ci-start-iter 1`.
6. **`fmax` keeps the package convention (Q4).**  max |F_i,alpha| over
   Cartesian components, as in `relax`, for both `fmax` and `fmax_path`.
   yamatsumi's per-atom norm is at most sqrt(3) times larger for the
   same forces, so a run converged to `fmax` here may be up to that
   factor above yamatsumi's threshold.  `neb.log` and the result file
   state which definition is used.  `step_size`, in contrast, caps the
   per-atom displacement norm (yamatsumi's meaning) for every optimiser:
   the old cap was 0.1 Ang on the largest component.
7. **Spring force (Q6).**  F_s = k (|R_{i+1} - R_i| - |R_i - R_{i-1}|) tau,
   with tau the improved tangent (Henkelman & Jonsson, J. Chem. Phys.
   113, 9978 (2000)), k in eV/Ang^2.  It keeps the images equally spaced
   in 3N-dimensional distance.
8. **Coordinates (Q7).**  As in yamatsumi ADR 0001, the chain holds
   unwrapped Cartesian coordinates.  Only the copy passed to the force
   evaluation is wrapped into the cell.  Image differences are then
   plain differences, with no MIC.
   - On reading, the final endpoint is unwrapped against the initial one
     by whole lattice vectors (the shift that rounds the fractional
     difference); with `structure.images`, each image is unwrapped
     against the one before it.  Every moved atom is logged.
   - Written POSCARs keep the unwrapped coordinates (`write_poscar`
     does not wrap), so the images form a continuous path.
9. **Optimisers (Q5, Q13).**
   - `fire_global` (default): the existing FIRE over the concatenated
     chain, kept so earlier results can be reproduced (up to the
     Breaking changes of decision 24).
   - `fire`, `quickmin`, `sd`: one state per image, as in yamatsumi
     (`optimizers.py`), with the climbing image going through the same
     kernel as the others.
   - When the climbing image moves to another image, the per-image
     optimisers reset the old and the new climbing image (yamatsumi);
     `fire_global` zeroes the whole velocity and resets dt and alpha.
     The force along the tangent changes sign at the climbing image, so
     the old velocity carries momentum the wrong way along the path.
   - FIRE dt is shown as dimensionless (unit mass), not in fs.
10. **Climbing image.**  The highest-energy intermediate image.  Before
    `ci_start_step`, or with `climbing: false`, every image is a plain
    NEB image and every image must be below `fmax` (yamatsumi ADR 0016).
11. **Tangent fallback.**  When an image and both neighbours have equal
    energies, the energy-weighted tangent vanishes; the bisection
    tangent dR-/|dR-| + dR+/|dR+| of the improved-tangent paper is used
    instead, with a warning (yamatsumi `_tangent_kernel`).
12. **Fixed atoms.**  `fix_atoms` of the endpoints (Selective Dynamics)
    masks the true force, the NEB force after the spring term, and every
    optimiser velocity, as in yamatsumi.  A fixed degree of freedom
    therefore never moves and never enters the convergence check.
13. **Endpoint checks (Q21).**  Errors on any mismatch of atom count,
    species and their order, lattice (1e-4 Ang per element) or
    `fix_atoms`; with `structure.images`, every image is checked against
    the first.
14. **IDPP (Q17).**  yamatsumi's method: each intermediate image is
    relaxed on its own towards the linearly interpolated pair-distance
    matrix, weighted 1/d^4 (Smidstrup et al., J. Chem. Phys. 140, 214106
    (2014)), starting from the linear path; endpoints are untouched.  Not
    the NEB on the IDPP surface of that paper and ASE.
15. **Perturbation.**  yamatsumi ADR 0019: off by default; each
    intermediate image's free atoms move by a random vector whose
    largest per-atom norm is `perturb_images`; with no fixed atom, the
    mean is removed.  Seeded by `seed`.

### Output

16. **Files and exit codes (Q14).**  `output_dir` keeps its existing
    files and gains three.

    | akitsushima | yamatsumi | content |
    |---|---|---|
    | `neb.log` (extended) | `convergence_history.csv`, `history.jsonl` | one row per step: energies, max force of the climbing image and of the rest, CI index, optimiser state |
    | `neb_path.csv` (new column `force_along_path_eV_per_Ang`) | in `yamatsumi_result.*` | image, s (Ang), E, dE, F.tau |
    | `neb.dat` (new) | `neb.dat` | VTST nebbarrier.pl layout: image, s, dE, F.tau, image; no header |
    | `neb_result.json`, `neb_result.txt` (new) | `yamatsumi_result.json`, `.txt` | convergence, barriers, spline maximum, warnings, TS verdict, rate; the JSON keys follow yamatsumi's where the quantity exists in both |
    | `POSCAR_TS` (converged) / `POSCAR_CI` (not converged) | `TS_POSCAR` / `CI_POSCAR` | climbing image; a stale `POSCAR_TS` is removed when the result is unconverged |
    | `POSCAR_image_kkk` | `history/iter_NNNN/` | intermediate images |
    | `neb_profile.png` | `energy_profile.png` | dE against s with the Hermite spline |

    - The last column of `neb.dat` is yamatsumi's image directory name;
      here it is the image index, which is the same number.
    - Exit codes of `neb` (yamatsumi ADR 0015): 0 converged and the TS
      check passed (or `verify_ts: false`); 1 error; 2 stopped
      unconverged (`max_steps`, `STOP`, `max_walltime`); 3 converged but
      the TS check failed.  Other commands keep exit code 0 for an
      unconverged run; aligning them is a separate decision.
    - Profile: s is the cumulative 3N-dimensional Cartesian distance;
      F.tau uses the NEB tangent of each intermediate image and the
      one-sided direction at the endpoints; the spline's slope at each
      image is -F.tau (yamatsumi ADR 0018, VTST nebspline.pl).
    - Warnings: an intermediate minimum deeper than
      `intermediate_min_tol`, and an endpoint whose max force component
      exceeds `fmax` (not relaxed as tightly as the path).

### TS verification and rates

17. **`TransitionStateAnalyser.verify()` (Q15, Q18).**
    - The Hessian covers the degrees of freedom that the NEB moves
      (`fix_atoms` excluded), or with `ts_atoms` / `ts_radius` the listed
      atoms plus the free atoms within the radius (minimum image).
    - Verdicts: `verified` (exactly one imaginary mode, full free
      Hessian), `consistent_partial` (exactly one, partial Hessian:
      consistent with, not proof of, a first-order saddle, by Cauchy
      interlacing), `failed` (any other count), `not_checked`.
    - Alignment: |e_min . tau| / |tau| with e_min the lowest eigenvector
      of the Cartesian (not mass-weighted) Hessian and tau the NEB
      tangent restricted to the same degrees of freedom.
    - Before the Hessian, the number of force evaluations is printed
      (2 per displaced degree of freedom, i.e. 6 per fully free atom);
      there is no automatic switch to a partial Hessian (Q23), since
      that would weaken the verdict silently.
18. **Hessian displacement.**  0.01 Ang, the existing `tsa` value.
    yamatsumi's 0.015 Ang is VASP's POTIM default and protects against
    SCF noise, which a classical force field does not have.
19. **Zero modes (Q8, Q22).**  Modes are classified by frequency, as in
    yamatsumi: |nu| <= `zero_mode_tol` is a zero mode, nu < -tol is
    imaginary.  Frequencies are reported in meV and cm^-1.  The old
    eigenvalue threshold (decision 24) is removed.
    - The default of `zero_mode_tol` is measured in S3 on the classical
      test cases.  yamatsumi's 1.0 meV was calibrated on VASP Si7 and is
      only a starting point.
    - With no fixed atom and a zero-mode count other than 3, a warning
      (not a verdict change) says the Hessian may be noisy or the
      tolerance unsuitable, and that 6 is normal for a molecule in a
      box.
20. **IRC** stays in `tsa`, now starting from the verified transition
    vector; `neb` does not run it.
21. **Rates (Q16).**
    - `arrhenius`: k = nu exp(-Ea / kB T) with the user's `attempt_freq`,
      labelled an order-of-magnitude estimate (yamatsumi `kinetics.py`).
    - `htst`: classical harmonic TST (Vineyard, J. Phys. Chem. Solids 3,
      121 (1957)): k = (prod nu_IS / prod' nu_TS) exp(-Ea / kB T), the
      products over the real normal-mode frequencies (Hz, not angular)
      with zero modes left out and, at the TS, the imaginary mode.  The
      initial-state Hessian is computed from the initial endpoint over
      the same degrees of freedom as the TS Hessian; with a partial
      Hessian the rate is labelled partial.  A mode count that does not
      differ by exactly one between IS and TS is an error.
    - `tsa`'s Eyring rate keeps Q_TS/Q_IS = 1; its docstring and printed
      label state that approximation.  Correcting it is a separate item.

### API, durability and verification

22. **Python API (Q18; ADR-0024: the CLI and the API offer the same
    features).**
    - `NEBChain` and `NEBOptimiser` keep their names; every new key is a
      keyword argument.  `NEBChain.images` holds unwrapped coordinates.
    - `NEBChain.from_endpoints(..., interpolation="idpp", perturb=...,
      seed=...)` is added; `linear_interpolation` remains.
    - `TransitionStateAnalyser.verify(tangent=None, atoms=None,
      radius=None, zero_mode_tol=...)` returns the verdict as a dict; the
      CLI calls it.
    - `NEBOptimiser.run()` returns the items of `neb_result.json` in
      addition to its present keys.
23. **Resume (Q19).**  ADR-0031's convention: an existing checkpoint is
    continued; `restart: false` deletes it and starts afresh.
    - Saved: unwrapped image coordinates, the optimiser state (per image
      or global), the climbing-image index, the step number and the RNG
      state.  Unlike `relax`, the optimiser state is restored exactly;
      a test interrupts a run and compares the continued run bitwise
      with an uninterrupted one (yamatsumi ADR 0012).
    - Checked on restart: species and their order, `n_images`, the
      endpoints, the potential hash and `optimizer`; any difference stops
      the run with the reason.
    - A `STOP` file in `output_dir`, or `max_walltime` exceeded, stops at
      a step boundary with exit code 2 and writes the unconverged result.
24. **Breaking changes** (CHANGELOG, each in its stage):
    - spring force k (|R+| - |R-|) instead of k (R+ . tau - R- . tau);
    - `step_size` caps the per-atom norm (0.1 Ang) instead of the
      largest component (0.1 Ang);
    - `fire_global` resets on a climbing-image change;
    - `NEBChain.images` and the written POSCARs are unwrapped;
    - `fix_atoms` is honoured by `neb` (it was ignored);
    - `neb` exits 2 or 3 for unconverged runs and failed TS checks;
    - an unconverged run writes `POSCAR_CI`, not `POSCAR_TS`;
    - `TransitionStateAnalyser.analyse_modes` and
      `is_first_order_saddle` count imaginary modes by `zero_mode_tol`
      (meV) instead of the eigenvalue threshold;
    - `neb.log` columns change (two force columns, dt without "fs").
25. **Verification (Q9, Q20, Q24).**
    - Equivalence with yamatsumi: tests import yamatsumi through
      `pytest.importorskip` (not a dependency) and compare, on the same
      arrays, the tangent, the spring and NEB forces, one step of SD /
      Quick-Min / FIRE, IDPP, the Hermite spline and the `neb.dat` rows,
      to 1e-12.  A Muller-Brown run through both packages with per-image
      FIRE and the same settings must give the same path at every step
      for a fixed number of steps (the convergence criteria differ by
      decision 6, so the comparison is by step count).
    - Muller-Brown (Muller & Brown, Theor. Chim. Acta 53, 75 (1979)) as
      a Python force function on one atom with z fixed: the converged
      climbing image must match the saddle found by Newton iteration on
      the analytic Hessian.  The finite-difference Hessian of `verify()`
      is checked against the analytic one.
    - Si vacancy migration with Tersoff, against ASE's NEB (ASE 3.28 is
      installed) through akitsushima's ASE adapter: barrier within
      1 meV, climbing-image RMSD within 0.01 Ang.  LJ fcc vacancy
      migration as a second periodic case.  If the adapter cannot drive
      ASE's NEB, this is reported at the start of S1.
    - Existing tests whose NEB numbers change are updated; old and new
      values (barrier, step count) are recorded in ADR-0063.
    - The full test suite runs after every edit.

### Stages, versions and documents

26. **Stages (Q10, Q11).**  Each stage gets its own ADR, an alpha bump
    and a worktree branch merged locally; push and tag are asked each
    time.

    | stage | content | ADR / version |
    |---|---|---|
    | S1 | decisions 5-13 and 24 (algorithm core), the reference fix of the Context, equivalence tests for the kernels, Muller-Brown, Si and LJ vacancy | ADR-0063 / 0.4.0a13 |
    | S2 | decisions 14-16 (IDPP, perturbation, profile, `neb.dat`, result files, exit codes, warnings, Arrhenius) | ADR-0064 / 0.4.0a14 |
    | S3 | decisions 17-21 (`verify()`, zero-mode calibration, partial Hessian, alignment, `neb` integration, HTST) | ADR-0065 / 0.4.0a15 |
    | S4 | decision 23 (resume, `STOP`, `max_walltime`) | ADR-0066 / 0.4.0a16 |

27. **Documents (Q25).**
    - README `neb` / `tsa` sections, the `--dump-default neb` and `tsa`
      templates, CHANGELOG, and CONTEXT.md terms (climbing image, TS
      verdict, `fmax_path`) are updated in the stage that changes them.
    - `example/neb/`: Muller-Brown through the Python API (exact
      saddle) and Si vacancy migration through the CLI (against ASE),
      each writing a JSON check in the style of `example/check_*.py`.

## Self-critique

| value | source | confidence |
|---|---|---|
| spring force k (\|R+\| - \|R-\|) belongs to the improved-tangent paper | Henkelman & Jonsson, JCP 113, 9978 (2000), as implemented in yamatsumi and VTST | ~85 %; UNCERTAIN on the equation number, which is therefore not cited; the paper resolves it |
| climbing image = JCP 113, 9901; improved tangent = JCP 113, 9978 | both papers' bibliographic data | ~95 % |
| `step_size` 0.1 Ang | the present component cap of `NEBOptimiser` | convention; yamatsumi's 0.05 Ang is in the table |
| `fire_global` dt 0.05 / 0.5 | present `NEBOptimiser` defaults | convention, kept for reproducibility |
| Hessian displacement 0.01 Ang | present `tsa` default; noise-free classical forces | ~90 %; S3 checks it against the analytic Muller-Brown Hessian |
| `zero_mode_tol` default | not yet known; yamatsumi's 1.0 meV is VASP-calibrated | UNCERTAIN until measured in S3 |
| ASE NEB agreement within 1 meV / 0.01 Ang | the same Tersoff potential and a converged CI-NEB have the same saddle | ~85 %; a looser ASE `fmax` or different image count can shift the climbing image, so both runs use tight, equal settings |
| fractional-rounding unwrap equals the minimum image | yamatsumi and akitsushima both use it | exact for displacements well below half a cell in near-orthogonal cells; in strongly skewed cells it can miss the true minimum image, as in both packages today |

## Consequences

- `neb` and `tsa` gain yamatsumi's matured CI-NEB behaviour, with every
  shared quantity defined against a named yamatsumi counterpart.
- Two definitions knowingly differ (decision 6: `fmax`; decision 5: step
  numbering) and are stated in the outputs.
- yamatsumi itself is not changed by this plan; the swapped references
  in its README are reported to the user, not fixed here.
