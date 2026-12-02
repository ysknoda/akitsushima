---
status: accepted (2026-12-02, 0.4.0a17)
---

# Exact physical constants, and the Eyring rate with harmonic partition functions

Two follow-ups of the yamatsumi port (ADR-0064 decision 8, ADR-0065
decision 8), done together at the user's request.

## Context

1. `constants.py` held `EV_PER_JOULE = 6.241509074e18` (10 digits) and
   `ELECTRON_CHARGE = 1.60217663e-19` (9 digits), and
   `EV_ANG_TO_AMU_ANG_FS2` wrote e = 1.60217663e-19 again.  `K_E` was
   5.1e-9, `EV_ANG_TO_AMU_ANG_FS2` 2.5e-9 and `K_B` 7.4e-11 relative off
   the exact values; `EV_ANG3_TO_GPA = 160.2176621` was CODATA 2014's e
   (8.1e-9 off).  `thermal_conductivity.py` repeated the 9-digit e; the
   ESM module had its own `14.3996455` for e^2/(4 pi eps0) and four unused
   constants (an outdated Hartree, bohr, e, eps0).  `phonon`, `bte`,
   `elastic`, `dielectric` and `nemd` already used the exact e and
   CODATA 2018.
2. `TransitionStateAnalyser.reaction_rate` set Q_TS/Q_IS = 1:
   k = (kB T / h) exp(-Ea / kB T), because the class held only the saddle.

## Decisions

1. **One source of e.**  `ELECTRON_CHARGE = 1.602176634e-19` (exact, 2019
   SI) and `AMU_KG = 1.66053906660e-27` (CODATA 2018, the value the rest
   of the package uses) are defined once; `EV_PER_JOULE = 1/e`,
   `K_B = k_B/e`, `K_E = k_e e / 1e-10`, `EV_ANG_TO_AMU_ANG_FS2` and
   `EV_ANG3_TO_GPA = e 1e30 / 1e9` derive from them.  `thermal_conductivity`
   uses `ELECTRON_CHARGE`; ESM uses `K_E` (the same constant as Ewald and
   PPPM) and its unused constants are removed.  CODATA 2018 rather than
   2022 is kept for k_e and the atomic mass unit, as everywhere else in
   the package.  Results change by at most ~1e-8 relative (pressures).
2. **Harmonic TST in the Eyring form.**
   k = kappa (kB T / h) (prod' q_TS / prod q_IS) exp(-Ea / kB T) over the
   real non-zero modes (the saddle's imaginary mode and zero modes left
   out, by `zero_mode_tol`), with q = 1 / (2 sinh(h nu / 2 kB T))
   (quantum, zero-point energy included; default) or kB T / h nu
   (classical, `quantum=False`), measured from each well's bottom, and Ea
   the classical barrier.  The classical form is exactly the Vineyard
   rate of `rate_estimate: htst` (ADR-0065).  `harmonic_tst_rate` holds
   the formula (log sums, `expm1` for small h nu / kT); `reaction_rate`
   computes the initial state's Hessian at `initial_positions` over the
   saddle's degrees of freedom and stores the details in `last_rate`
   (quantum and classical rates, prefactor, Vineyard nu*, zero-point
   energies, mode counts, kappa).  The Wigner factor is unchanged.
3. **Breaking.**  `reaction_rate` requires `initial_positions` (an error
   explains why); `tsa` takes the initial state from the lower IRC end,
   or from `tsa.poscar_initial` without IRC, and refuses `tsa.E_init`
   (an energy alone cannot give the partition functions).  New key
   `tsa.quantum` (true).

## Result (2026-12-02, 0.4.0a17)

`tests/test_constants_eyring.py`, 7 tests:

- The exact relations (e, 1/e, kB/e, k_e e, the force and pressure
  conversions) to 1e-15; `K_B` equals CODATA's 8.617333262e-5 to its 10
  digits and `K_E` 14.3996454784; ESM, `thermal_conductivity`, `nemd`,
  `phonon`, `dielectric` and `bte` share the values.
- Against yamatsumi: frequencies now agree to 4.5e-14 (2e-10 before);
  the Arrhenius rate to 3e-10, which is yamatsumi's 10-digit k_B.  The
  tolerances of the S2 and S3 tests were tightened accordingly.
- Rate: the classical form equals the Vineyard rate to 1e-12 at 100,
  300 and 1200 K; a one-mode case equals its closed form
  (kT/h) 2 sinh(a/2kT) exp(-Ea/kT) to 1e-12; the high-T ratio
  quantum/classical is 1 + x^2/24 and the low-T rate is
  (kT/h) exp(-(Ea - a/2)/kT) (zero-point lowering), both to 1e-6.
- Muller-Brown: `reaction_rate(quantum=False)` on the NEB's climbing
  image equals `neb`'s `rate_estimate: htst` to 1e-9; the quantum rate
  differs; Wigner multiplies it by kappa.
- `tsa` CLI: `E_init` refused, the rate from `poscar_initial` printed
  with its classical limit.

Existing tests changed (the full run gave 1530 passed, 1 skipped, 4
failed; all four were then fixed as below and pass):

- `test_nhc_chain.py::test_legacy_checkpoint_continues_like_the_uninterrupted_run`
  (nvt, npt): the reference trajectory was stored by 0.3.0a7; with the
  exact e the force-to-acceleration factor moves by 2.5e-9 and the
  step-300 velocities by 1.5-1.7e-8 relative.  With the former constants
  put back into every loaded module the test passes at its old 1e-9, so
  the constants are the whole cause; the bound is now 1e-7 (a wrong
  restore is off by orders of magnitude more).
- `test_ir_spectrum.py::test_dielectric_spectrum_mgo_lst_and_files`
  compared a `%.10e` column (up to 5e-11 relative of rounding) with the
  JSON value at 1e-12; it passed by the luck of the rounding, and the
  new constants moved the value by 3e-12.  Now 1e-10.
- `test_docstring_examples.py::test_neb_and_tsa_examples` stopped the IRC
  after 20 steps, so its end was not a minimum, which the new rate
  correctly refuses (an imaginary mode at the initial state); the IRC
  now relaxes to fmax 1e-3 (6.7 s).
