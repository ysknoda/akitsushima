---
status: accepted (2026-12-02, 0.4.0a14); S2 of ADR-0062
---

# NEB initial path (IDPP, perturbation), energy profile, result files and exit codes

Stage S2 of ADR-0062 (decisions 14-16 and the Arrhenius part of 21).
Written before the implementation; the result section is added when the
stage is accepted.

## Decisions

1. **Module layout.**  IDPP and the perturbation join the chain in
   `solvers/neb.py` (`NEBChain.from_endpoints`, `idpp_interpolate`,
   `perturb_images`).  The profile, the result record and the rate go to
   a new `solvers/neb_profile.py`, the counterpart of yamatsumi's
   `profile.py`, `kinetics.py` and `results.py`:

   | akitsushima | yamatsumi |
   |---|---|
   | `neb.idpp_interpolate` | `interpolate.idpp_interpolate_images` |
   | `neb.perturb_images` | `interpolate.perturb_images` |
   | `neb_profile.forces_along_path` | `profile.forces_along_path` |
   | `neb_profile.hermite_curve` | `profile.hermite_curve` |
   | `neb_profile.write_neb_dat` | `profile.write_neb_dat` |
   | `neb_profile.arrhenius_rate` | `kinetics.arrhenius_rate` |
   | `neb_profile.build_result`, `write_result_files`, `exit_code` | `phases.common.build_result`, `results.*` |

2. **IDPP settings.**  yamatsumi's: at most 300 steepest-descent steps
   of fixed length 0.01 A per image, stopping when the largest per-atom
   gradient norm is below 1e-3; weights 1/D^4; pair distances by the
   minimum image.  The API takes them as keyword arguments; the CLI uses
   the defaults.
3. **Explicit images.**  With `structure.images`, `interpolation: idpp`
   and `perturb_images` are refused: both act on an interpolated path.
4. **Result record** (`neb_result.json`, format 1).  Keys follow
   yamatsumi's where the quantity exists in both; VASP-only entries
   (energy(sigma->0), smearing entropy) are left out.
   - `ci_index` is the image number in the full chain (0 = initial
     endpoint), as yamatsumi's; the API's `climbing_image_index` counts
     intermediate images from 0, so `ci_index = climbing_image_index + 1`.
   - `convergence` holds `step` (akitsushima counts from 0),
     `max_force_ci`, `max_force_path`, `fmax`, `fmax_path` and
     `force_definition: "max_component"`.
   - `stop_reason`: `converged` or `max_steps` (S4 adds `stop_file` and
     `max_walltime`).
   - `ts_verification`: `not_checked` until S3, with the reason.
   - The text file keeps yamatsumi's labels where they apply.
5. **Spline maximum.**  Reported in the text when it differs from the
   climbing-image barrier by more than 1 meV (yamatsumi
   `SPLINE_REPORT_TOL_EV`); always in the JSON.
6. **Exit codes of `neb`.**  0 converged (TS check passed, skipped, or
   not yet available), 1 error, 2 stopped unconverged.  3 (TS check
   failed) comes with S3.
7. **Warnings.**  Computed after the run, written to the result and
   printed: an intermediate image lower than both neighbours by more
   than `intermediate_min_tol` (meV); an endpoint whose largest force
   component on free components exceeds `fmax` (yamatsumi uses the
   per-atom norm and `--force-tol`).
8. **Rate.**  `rate_estimate: none | arrhenius` with `temperature` (K)
   and `attempt_freq` (Hz), k = nu exp(-Ea / kB T), labelled an
   order-of-magnitude estimate.  kB is the package's `K_B`,
   8.6173332615e-5 eV/K: `EV_PER_JOULE` is stored as 6.241509074e18
   (10 digits; exact 1/1.602176634e-19 = 6.2415090744608e18), which puts
   `K_B` 7e-11 relative below CODATA 2018's 8.617333262e-5 that yamatsumi
   uses.  The rates differ by about 1e-9 relative; the constant is kept
   for consistency with the rest of the package, and the rounding is
   noted as a separate item.  `htst` is accepted only from S3.
9. **Unconverged record.**  When `max_steps` ends the run, the last step
   has moved the images and evaluated them again, so the record (step,
   residuals, energies, geometry) is that of the path as written: `step`
   is `max_steps`, and the residuals are recomputed from the last
   evaluation, not taken from the check before the last move.
   `n_steps` keeps its meaning (moves made).
10. **Plot.**  `neb_profile.png` draws the Hermite spline (slope -F.tau)
    through the images, marks the climbing image "TS" when converged and
    "CI" otherwise, and says NOT CONVERGED in the title.

## Verification

ADR-0062 decision 25, S2 part: IDPP, perturbation, F.tau, Hermite spline,
`neb.dat` rows and the Arrhenius rate against yamatsumi on the same
inputs; result files, exit codes and warnings through the API and CLI.

## Result (2026-12-02, 0.4.0a14)

`tests/test_neb_profile.py`, 12 tests:

- **Against yamatsumi 1.0.0b1** on the same inputs: perturbation (with
  and without frozen components) to 1e-10 A; F.tau and the path
  coordinate to 1e-12; the Hermite spline bit for bit; `neb.dat`
  byte for byte; Arrhenius rate to 1e-9 relative (decision 8).
- **IDPP** agrees with yamatsumi to 2e-12 A for 100 steps on a 6-atom
  skewed cell with a boundary crossing and a swap, with and without
  frozen components.  At yamatsumi's 300 steps images 3 and 4 of that
  case have not reached the 1e-3 gradient tolerance (2.7e-3 and 3.7e-3):
  the fixed-length steepest descent ends in a limit cycle, where the
  round-off of the two implementations (Cartesian steps here, a
  fractional conversion every step there) grows to 2.6e-6 A.  The test
  therefore compares at 100 steps.  This is a property of yamatsumi's
  IDPP, kept as agreed (ADR-0062 decision 14); IDPP is only the initial
  guess.  IDPP keeps the endpoints and lowers the IDPP objective of
  every image below that of the linear path.
- **Results**: a converged Muller-Brown run gives F.tau = 0 at the
  climbing image (< 1e-5), the spline maximum on it (1e-6 eV), the exact
  barrier (1e-8 eV), `POSCAR_TS`, exit code 0; an unconverged one gives
  `POSCAR_CI` (a stale `POSCAR_TS` removed), exit code 2, `step` = 5 and
  the residuals of the path as written.  The two figures were rendered
  and inspected.
- **CLI**: exit codes 2 and 0, `interpolation: idpp` with
  `perturb_images`, the Arrhenius line, and the refusal of both options
  with `structure.images`.

Finding (not changed): on Muller-Brown with **3** intermediate images
and `perturb_images: 0.02, seed: 3`, the highest image alternates
between the first two intermediate images.  `fire` approaches the saddle
slowly (CI within 3e-4 A of it, residual 6e-3 eV/A after 3000 steps,
identical to a yamatsumi-driven run); `quickmin` converges in 63 steps;
`fire_global` does not converge (8 climbing-image changes, residual
1-2 eV/A).  Without the reset of ADR-0062 decision 9 `fire_global`
diverges (residual 7e32 eV/A: the images leave along the surface's
growing Gaussian), so the reset is kept.  With 5 images, or other seeds,
all three converge in 130-220 steps.  The CLI test uses 5 images.

Existing tests changed (all run `neb` for a few steps only, so the path
is not converged): `test_cmd_neb_smoke` (fmax 0.1, 100 steps) expects
exit code 2 and checks `POSCAR_CI` and `neb_result.json`;
`test_template_runs_as_shipped[neb]` (5 steps) expects 2;
`test_neb_and_tsa_run_on_an_mlip` (5 steps) expects 2 and runs `tsa` on
`POSCAR_CI`; `test_neb_runs_on_a_tabular_mlip` (3 steps) expects 2.

Full test suite: 1501 passed, 1 skipped, 3 failed (the last three tests
above, before they were updated; 18 min); the three updated tests then
passed on their own.
