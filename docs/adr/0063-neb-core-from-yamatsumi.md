---
status: accepted (2026-12-02, 0.4.0a13); S1 of ADR-0062
---

# NEB core from yamatsumi: unwrapped chain, spring force, optimisers, tolerances, fixed atoms

Stage S1 of ADR-0062 (decisions 5-13 and the S1 part of 24).  Written
before the implementation; the result section is added when the stage is
accepted.

## Decisions

1. **Module layout.**  Everything stays in `solvers/neb.py`.  The pure
   kernels are module-level functions named after their yamatsumi
   counterparts, so the equivalence tests can call both side by side:

   | akitsushima (`solvers/neb.py`) | yamatsumi |
   |---|---|
   | `tangent_vector` | `neb_forces._tangent_kernel` |
   | `neb_image_force` | `neb_forces._neb_force_kernel` |
   | `ImageOptimiserState` | `optimizers.OptimizerState` |
   | `step_sd`, `step_quickmin`, `step_fire` | same names in `optimizers` |
   | `cap_displacement` | `optimizers._cap_displacement` |
   | `unwrap_against` | the final-endpoint shift in `interpolate.interpolate_images` |
   | `check_endpoint_consistency` | `interpolate.check_endpoint_consistency` |

   akitsushima works in Cartesian coordinates and yamatsumi in fractional
   ones; the steppers convert at their boundary, akitsushima's do not, so
   the two agree to round-off, not bit for bit.
2. **Masks.**  akitsushima's `fix_atoms` is True for a frozen degree of
   freedom; yamatsumi's `selective_dynamics` is True for a free one.  The
   chain keeps `free_mask = ~fix_atoms` and every kernel takes the free
   mask, as in yamatsumi.
3. **Climbing image state.**  `NEBChain.evaluate(ci_active)` decides
   whether the highest image climbs.  `climbing_image_index` is always
   the highest intermediate image (it gives the barrier); `ci_active`
   says whether it climbed in the last evaluation.
4. **Order within a step**, as in yamatsumi's `neb_phase`: forces and
   NEB forces of the current path, convergence check, climbing-image
   change check (reset), optimiser update.  `fire_global` keeps its
   velocity-Verlet half kicks: the evaluation after a move serves the
   next step, and its CI change resets the state after the second half
   kick, so the next step starts at rest.
5. **Residuals.**  `max_force_ci` and `max_force_path` are max
   |F_i,alpha| (ADR-0062 decision 6) of the climbing image's NEB force
   and of the other intermediate images' NEB forces.  With the climbing
   image inactive, every intermediate image is held to `fmax`.
6. **Step cap.**  The per-image optimisers cap each image's move by its
   largest per-atom norm (yamatsumi).  `fire_global` scales the move of
   the whole chain by its largest per-atom norm, keeping the direction of
   the concatenated step as before.
7. **Output in S1.**  The files of 0.4.0a12 are kept; `neb.log` gets the
   two residual columns and a dimensionless dt; written POSCARs are
   unwrapped and carry `fix_atoms`.  Result files, `neb.dat` and exit
   codes come in S2.
8. **References.**  The swapped 2000 papers in `solvers/neb.py` are
   corrected (ADR-0062 Context 7).

9. **Engines and unwrapped input.**  An engine called without a
   neighbour list accepts Cartesian coordinates outside the cell and
   gives the same energy as for the wrapped ones (checked on Tersoff Si
   and LJ, difference 0.0), so `tsa`, IRC and the ASE adapter can take
   the unwrapped climbing image as it is.  Only the chain's own
   neighbour lists need the wrapped copy.

## Verification

See ADR-0062 decision 25 (S1 part): kernel and stepper equivalence with
yamatsumi, the Muller-Brown path step by step against a yamatsumi-driven
loop and against the exact saddle, Si (Tersoff) and LJ fcc vacancy
migration against ASE's NEB, and the updated existing tests.

## Result (2026-12-02, 0.4.0a13)

`tests/test_neb_core.py`, 38 tests (2 slow):

- **Kernels and steppers against yamatsumi 1.0.0b1** (`pytest.importorskip`):
  tangent and NEB force for all eight energy orderings (including the
  equal-energy bisection case), and one SD / Quick-Min / FIRE step with
  and without the step cap on a skewed cell with frozen components:
  agreement to 1e-12 in positions, velocity, dt, alpha and the counter.
- **Paths step by step against a yamatsumi-driven loop** (yamatsumi's
  `interpolate_images`, `compute_neb_forces`, `update_all_images` and
  the climbing/reset logic of `neb_phase`, without disk I/O):
  Muller-Brown for 80 steps with `fire` (`ci_start_step` 0 and 5),
  `quickmin` and `sd` (`ci_start_step` 3), and a two-barrier line for
  120 steps with a climbing-image change and reset: positions agree to
  1e-10 A at every step.
- **Exact saddle**: on Muller-Brown / 20 the climbing image converges
  (fmax 1e-6) to the saddle found by Newton iteration on the analytic
  gradient within 1e-4 A, and the barrier within 1e-8 eV, for
  `fire_global`, `fire` and `quickmin`; the frozen z never moves.
- **Against ASE 3.28's NEB** (same potential through the ASE adapter,
  same five starting images, k = 5 eV/A^2, improved tangent, climbing
  image, both converged to 1e-4):

  | case | Ea akitsushima [eV] | Ea ASE [eV] | difference | CI RMSD |
  |---|---|---|---|---|
  | LJ Ar fcc 3x3x3, vacancy hop | 0.064257 | 0.064258 | 0.0007 meV | 4.6e-4 A |
  | Tersoff Si 2x2x2, vacancy hop | 6.502125 | 6.502125 | < 0.0001 meV | 4.2e-6 A |

  The Tersoff barrier is far above the 0.1-0.5 eV usually quoted for
  the Si vacancy: on the straight hop the moving atom sits 2.96 A from
  its six neighbours at the bond centre, inside the R + D = 3.0 A cutoff
  only barely, so it loses nearly all its bonds.  Short cutoff functions
  of this kind are known to overestimate bond-breaking barriers
  (Pastewka et al., PRB 78, 161402 (2008)).  This is a property of the
  potential; both codes agree on it.
- **Two-barrier line**: for all four optimisers the highest image moves
  from the lower to the higher barrier once, the reset is logged, and
  the climbing image ends on the higher maximum within 1e-6 A.
- Equal spacing on a flat surface (spring k (|R+| - |R-|)), unwrapping,
  frozen atoms (a 50 eV/A force on a frozen atom moves nothing and is
  not in the residuals), endpoint errors, `ci_start_step`, the two
  tolerances, refused settings, and the CLI with Selective Dynamics and
  a lattice mismatch.

Old and new values of the existing settings (0.4.0a12 against 0.4.0a13,
default `fire_global`):

| setting | 0.4.0a12 | 0.4.0a13 |
|---|---|---|
| double well, 4 images, fmax 1e-3 | 88 steps, Ea 0.99999995 | 88 steps, Ea 0.99999995 |
| Ar vacancy (docstring example), 7 images, fmax 0.05 | 24 steps, Ea 0.08458658 | 24 steps, Ea 0.08458339 |
| same, fmax 1e-3 | 119 steps, Ea 0.06168443 | 127 steps, Ea 0.06165949 |
| same, fmax 1e-5 | 919 steps, Ea 0.06165474 | 465 steps, Ea 0.06165474 |

The barriers differ only by the convergence tolerance (0.025 meV at
fmax 1e-3) and are equal at 1e-5; the new path needs half the steps
there.  No existing test needed a new expected value; the docstring of
the S20 wrapping test now describes the unwrapped chain.

Full test suite: 1492 passed, 1 skipped (17 min; 0.4.0a12: 1454 passed,
1 skipped, so the 38 new tests and no regression).
