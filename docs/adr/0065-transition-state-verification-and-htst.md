---
status: accepted (2026-12-02, 0.4.0a15); S3 of ADR-0062
---

# Transition-state verification, partial Hessian, alignment and HTST

Stage S3 of ADR-0062 (decisions 17-21 and the TSA part of 24).

## Decisions

1. **One implementation.**  `TransitionStateAnalyser.verify(tangent,
   atoms, radius, zero_mode_tol, delta)` holds the verdict logic; `neb`
   calls it on the converged climbing image (`verify_ts: true`, the
   default) and `tsa` calls it on its structure.  Ported from yamatsumi
   `phonon.py`:

   | akitsushima (`solvers/tsa.py`) | yamatsumi (`phonon.py`) |
   |---|---|
   | `signed_frequencies` | `hessian_frequencies_mev` |
   | `parse_atom_list` | `parse_atom_list` |
   | `TransitionStateAnalyser.select_atoms` | `select_phonon_atoms` |
   | `TransitionStateAnalyser.verify` | `analyse_phonon` + `_hessian_alignment` |
   | `harmonic_prefactor` | (new; yamatsumi has only Arrhenius) |

   The Hessian comes from central differences of the forces (2 force
   calls per displaced degree of freedom) instead of a VASP IBRION = 5
   run; its sign convention is the Hessian's own (yamatsumi negates
   VASP's second-derivative block).
2. **Degrees of freedom.**  The Hessian covers the free components of
   `fix_atoms` (the NEB's), or with `ts_atoms` / `ts_radius` the free
   components of the listed atoms and of the free atoms within the radius
   (minimum image, at the analysed geometry).  A listed atom that is
   fully frozen, or that does not exist, is an error, raised by
   `NEBOptimiser` before the NEB runs.  `compute_hessian(delta, dofs)`
   returns the square matrix over those degrees of freedom; with no
   frozen atom and no subset it is the former (3N, 3N) one.
3. **Verdicts** (yamatsumi ADR 0017): `verified` (one imaginary mode, the
   full free Hessian), `consistent_partial` (one, a partial Hessian),
   `failed` (any other count), `not_checked` (unconverged path or
   `verify_ts: false`).  `neb` exits 3 on `failed` and still writes
   `POSCAR_TS` (the path converged).
4. **Zero modes.**  Frequencies are the signed hbar*omega of
   M^-1/2 H M^-1/2 [meV], with cm^-1 beside them; |nu| <= `zero_mode_tol`
   is a zero mode and nu < -`zero_mode_tol` imaginary.  The default is
   **0.1 meV**, from the measurements below.  `analyse_modes` and
   `is_first_order_saddle` count the same way; their former eigenvalue
   threshold (-1e-3, stated in eV/A^2 but applied to eV/A^2/amu) is gone,
   and `tsa.threshold` in a YAML is refused with a pointer to
   `zero_mode_tol` (Breaking).  With no frozen atom and the full Hessian,
   a zero-mode count other than 3 gives a warning, not a verdict change;
   it says that 6 (5 for a linear molecule) is normal for a molecule in a
   box.
5. **Alignment** (yamatsumi ADR 0014): |e_min . tau| / |tau| with e_min
   the lowest eigenvector of the Cartesian Hessian and tau the NEB
   tangent on the same degrees of freedom; reported only with one
   imaginary mode.
6. **Wrapped force calls.**  `compute_hessian` and `reaction_rate` hand
   the force function wrapped coordinates, since the NEB passes the
   unwrapped climbing image and a user force function may assume
   coordinates in the cell (the engines accept either, ADR-0063
   decision 9).  `run_irc` keeps `fix_atoms` frozen and writes them.
7. **HTST** (`rate_estimate: htst`): nu* = prod nu_IS / prod' nu_TS
   (Vineyard 1957) in ordinary frequencies (Hz) over the real non-zero
   modes, computed as a sum of logarithms; the initial endpoint's
   Hessian uses exactly the saddle's degrees of freedom; k = nu*
   exp(-Ea / kB T) with Ea the climbing-image barrier.  Errors (an
   imaginary mode at the initial state, not exactly one at the saddle,
   mode counts not differing by one) leave the rate out with a warning.
   A partial Hessian is labelled partial.  `htst` requires `verify_ts`.
   With `fmax` above 1e-3 eV/A a warning says the prefactor is sensitive
   to the saddle geometry (measurement below).
8. **Eyring in `tsa`.**  `reaction_rate` keeps Q_TS/Q_IS = 1; its
   docstring and printed label now say so and point to HTST.
9. **Outputs.**  `neb_result.json` `ts_verification` holds yamatsumi's
   keys (`verdict`, `n_imaginary`, `n_zero_modes`, `zero_mode_tol_meV`,
   `frequencies` in meV, `eigenvector_tangent_alignment`,
   `displaced_atoms`, `free_atoms`, `is_transition_state`,
   `verification_skipped`, `skip_reason`) plus `frequencies_cm`,
   `imag_freq_meV` / `_cm`, `partial`, `displaced_atom_numbers`,
   `hessian_delta_A`, `n_force_evaluations` and `warnings`.  The rate
   entry of `htst` has `prefactor_Hz`, `rate_per_s`, `temperature_K`,
   `n_modes_is`, `n_modes_ts`, `partial`.  `ts_modes.csv` and
   `transition_vector.csv` are written to the NEB output directory.

## Calibration of `zero_mode_tol` (2026-12-02)

Full free Hessian of the converged (fmax 1e-4) climbing image, delta 0.01
A; |nu| in meV.

| case | atoms | largest zero mode | lowest real mode | imaginary |
|---|---|---|---|---|
| LJ Ar fcc 3x3x3 vacancy hop | 107 | 1.9e-7 | 2.24 | -2.73 |
| LJ Ar fcc 4x4x4 vacancy hop | 255 | 1.4e-7 | 1.80 | -2.72 |
| SW Si 2x2x2 vacancy hop (ADR-0003 endpoints) | 63 | 3.5e-4 | 10.4 | -22.13 |
| Tersoff Si 2x2x2 vacancy hop | 63 | 7.6e-7 | 1e-4 | -1e-4 |

Delta 0.005 and 0.02 change the LJ numbers by less than 1e-3 meV.  0.1
meV is 280 times the largest zero mode and 18 times below the softest
real mode measured; yamatsumi's 1.0 meV (VASP Si7) would already be
within a factor 2 of LJ Ar's 4x4x4 acoustic mode, which falls as 1/L.
The Tersoff climbing image is not a first-order saddle: its unstable and
softest stable curvatures are both ~1e-4 meV, a flat plateau where the
hopping atom sits 2.96 A from six neighbours at the edge of the 3.0 A
cutoff (ADR-0063).  The check reports it as `failed`, which is the
correct diagnosis.

## Result (2026-12-02, 0.4.0a15)

`tests/test_ts_verify.py`, 16 tests (3 slow):

- **Against yamatsumi**: signed frequencies to 1e-8 relative (the
  remaining ~2e-10 is akitsushima's 9-digit elementary charge in
  `EV_ANG_TO_AMU_ANG_FS2`); atom lists and the partial selection
  identical, including a partly frozen atom and radii across the cell.
- **Hessian against the analytic Muller-Brown Hessian** (CLAUDE.md
  finite-difference rule): within 2e-3 relative at delta 0.01 A and 1e-6
  at 1e-4 A.  At the saddle the verdict is `verified`, the frequencies
  equal those of the analytic Hessian to 1e-6, and the alignment of a
  tangent 0.1 off the unstable mode is 1/sqrt(1.01) to 1e-6; at a
  minimum the verdict is `failed` (no imaginary mode); a second-order
  saddle fails with 2; a curvature of -1e-9 eV/A^2 is a zero mode.
- **LJ Ar vacancy (107 atoms)** through `neb`: `verified`, 3 zero modes,
  alignment > 0.9, `ts_modes.csv`; a partial Hessian (hopping atom and
  neighbours within 4 A) is `consistent_partial` with an imaginary mode
  not below the full one (Cauchy interlacing) and within 10 % of it.
- **A dimer in a box**, at the bond length where the truncated LJ force
  vanishes: 5 zero modes, the warning names molecules.
- **HTST**: synthetic prefactor exact (1 meV -> 2.418e11 Hz), the three
  errors, and no overflow over 3000 modes.  SW Si vacancy hop, 63 atoms:
  on the saddle that `example/neb/check_neb_tsa.py` (ADR-0003) used, the
  new code reproduces its independent Vineyard prefactor 6.892e13 Hz to
  1e-3 and its -178.10 cm^-1 to 0.01 cm^-1.  The prefactor depends on
  how far the saddle is converged:

  | NEB fmax [eV/A] | nu* [1e13 Hz] | imaginary [cm^-1] |
  |---|---|---|
  | 0.01 (0.4.0a15) | 8.116 | -178.82 |
  | 0.01 (0.4.0a12, the ADR-0003 saddle) | 6.892 | -178.10 |
  | 1e-3 | 7.462 | -178.49 |
  | 1e-4 | 7.451 | -178.48 |
  | 1e-5 | 7.440 | -178.48 |

  The converged value is 7.44e13 Hz; ADR-0003's 6.89e13 came from a
  saddle converged only to 0.01 eV/A and is 7 % low.  The test checks
  7.44e13 within 0.5 % at fmax 1e-4.  Hence the warning of decision 7
  above 1e-3.
- **Integration**: exit codes 0 / 3, `verify_ts: false` (`not_checked`,
  on request, exit 0), early refusal of bad `ts_atoms` and of
  `ts_delta <= 0`, the result text block, and the refusal of
  `tsa.threshold`.

Existing tests changed: `test_is_first_order_saddle_uses_passed_threshold`
now passes `zero_mode_tol` (meV) and checks that it is used;
`test_tsa_hessian_and_saddle_check_on_synthetic_double_well` also checks
the 2 flat directions as zero modes; `test_converged_run_writes_result_files`
(ADR-0064) expects `verified`; `test_rate_settings_are_checked` expects
`htst` without `verify_ts` to be refused.

The first full run failed one test,
`test_run_irc_returns_dict_with_energies_and_convergence`: it builds the
analyser without `__init__` (no `fix_atoms`) and stubs
`GeometryOptimiser` without a `fix_atoms` argument.  `run_irc` now passes
`fix_atoms` only when something is frozen, so the call is the former one
otherwise; the test is unchanged.

Full test suite: 1520 passed, 1 skipped (18 min).
