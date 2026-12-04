---
status: accepted (2026-12-04, 0.4.0a25)
---

# Fixed-charge Delta-learned MLIP with ESM (ADR-0010 item 1)

ADR-0008 refuses MLIP + ESM: a model trained on total energies holds the
electrostatics already, sees only its cutoff sphere, and learned them
under the training data's 3D periodic boundary conditions.  ADR-0010
item 1 (Q19-Q21, 2026-09-27) agreed the way out: a fixed-charge,
Delta-learned model -- the MLIP learns only the short-range remainder,
the Coulomb term is explicit and follows each run's boundary conditions.
Grilling 2026-12-04, Q1-Q13.

## Decisions (agreed with the user)

1. **Q1** The model records which charges and boundary conditions were
   subtracted; at run time the point-charge term comes from the existing
   Coulomb paths (ewald | pppm | esm, `coulomb_method`).
2. **Q2** Fixed charges per element given by the user, stored in the
   model.  Environment-dependent charges stay a later ADR (Q19 (b)).
3. **Q3 / Q13** Gaussian charges of width sigma_q: the point-charge term
   plus the pair correction `coulomb_gauss`, phi(r) = -K_E q_i q_j
   erfc(r / 2 sigma_q) / r, switched off between 5 and 6 sigma_q.
   `sigma_q: auto` (default) = r_cut / 6, the largest the descriptor
   cutoff allows.
4. **Q4** Training data: 3D Ewald only (`method: ewald`); QE-ESM slab
   data later.  Training cells must be neutral.
5. **Q5** Atom-centred models only (ELM, QELM, ensemble, NN).
6. **Q6** Gates on synthetic MgO data (below).
7. **Q7** relax, md (NVT) and single points; gcmc and the heat flux
   (site terms) refuse a Coulomb baseline for now.
8. **Q8** ADR-0075, 0.4.0a25; DFT data out of scope.
9. **Q9** Training: `mlip.coulomb_baseline: {charges, sigma_q, method}`.
10. **Q10** Use: `potential: {type: MLIP, model, coulomb_method, esm}`;
    charges come from the model (given ones must match); without
    `coulomb_method` the model uses ewald; a total-energy model with
    coulomb_method / charges / esm is refused (ADR-0010 Q21), the
    message pointing here.  `make_force_fn(model, coulomb_method=, esm=)`
    follows the same rules.
11. **Q11** Synthetic data: MgO Buckingham (tests' parameters, a teacher
    only) + point-charge Ewald, +-2 e.
12. **Q12** sigma_q chosen by the test force error (3 seeds).

## Implementation

- `PairBaseline` (physics.py): term `coulomb_gauss`; an optional
  `coulomb` block {charges, sigma_q, trained_with: ewald, r_cut};
  `subtract` removes the pair terms and the point charges (3D Ewald,
  real-space cutoff = descriptor cutoff); the engine-side `compute` /
  `from_entries` stay pair-only.  `coulomb_baseline(...)` builds it.
- `coulomb_term` (potential_engine.py): the Coulomb dispatch of
  `compute_all_general`, factored out and shared.
- `MLIPForceField(model, coulomb_method, esm, charges)`: adds the point
  charges by the run's method; carries `.coulomb`, `.esm`, `.charges`
  like the classical force functions, so the solvers' ESM rules
  (ADR-0008) apply unchanged; its ESM object is its own (ADR-0069).
- `akitsushima mlip`: `mlip.coulomb_baseline`; refused for tabular
  models.  The YAML bridge passes coulomb_method / esm / charges on.

## Measurements (`example/MgO_delta/`, untracked)

Data (`make_data.py`): 240 structures, test 20 % (48).  Bulk rock salt
3 x 3 x 3 (216 atoms; Q11's 2 x 2 x 2 is thinner than 2 r_cut), rattled
0.05 / 0.1 A, isotropic strain +-4 %, shear 2 %, MD snapshots 300 / 1000
K; (001) slabs 3 x 3, 4 layers (144 atoms; Q11 said 72 by a miscount),
15 A vacuum in a 3D cell, rattled and MD.  ACSF r_cut 6 A, atom-centred
ELM n_hidden 800.

Q12, test RMSE, mean +- spread over seeds 42 / 1 / 2 (`sigma_scan.py`):

| baseline | E [meV/atom] | F [eV/A] | S [GPa] |
|---|---|---|---|
| none (total energy) | 0.67 +- 0.05 | 0.093 +- 0.004 | 0.078 |
| point charges | 0.64 +- 0.04 | 0.061 +- 0.005 | 0.063 |
| sigma_q 0.5 | 0.54 +- 0.03 | 0.051 +- 0.004 | 0.053 |
| sigma_q 0.75 | 0.24 +- 0.02 | 0.022 +- 0.002 | 0.023 |
| **sigma_q 1.0 = r_cut / 6** | **0.062 +- 0.012** | **0.0083 +- 0.0001** | **0.010** |

The larger sigma_q, the smoother the remainder the MLIP has to learn.
This is synthetic point-charge data; real DFT data may differ.

Gates (`verify.py`, `verify_fd.py`; model trained through the CLI,
sigma_q auto = 1.0 A, test E 0.059 meV/atom, F 0.0081 eV/A):

- (i) the Delta model + Ewald reproduces the teacher's test data: the
  test RMSE above.
- (ii) MLIP + ESM against Buckingham + ESM on the 19 test slabs (centred
  at z = 0, auto ESM sigma and grid), limit 2 x test RMSE: bc1, bc2, bc3
  each E 0.089 meV/atom rms (mean +0.008), F 0.012 eV/A rms: pass.
  In-plane relax (FIRE, relax_cell with a_x, b_y only) of the ideal 4 x 4
  slab (256 atoms): a = 4.1071 A against 4.1066 A, 0.012 % (limit
  0.5 %); neither run met fmax 0.01 eV/A within 3000 steps.
- (iii) NVT 1 ps at 300 K, bc1, 4 x 4 slab: stable, shortest distance at
  the end 1.876 A.
- (iv) MLIP + ESM bc1 against central differences: forces 4.9e-8 eV/A,
  in-plane stress 1.8e-8 eV/A^3.

## Verification

- `tests/test_mlip_coulomb_delta.py`: coulomb_gauss equals the Gaussian
  minus the point-charge pair energy (and its derivative); the Delta
  model is conservative and adds the point charges back; save / load,
  make_force_fn, pppm; ESM on a slab; the refusals (mismatching
  charges, site terms, total-energy model, charged training cell,
  6 sigma_q > r_cut); the YAML bridge.
- `tests/test_esm_coulomb.py::test_mlip_takes_no_coulomb_method` now
  refuses a real total-energy model file.

- Full suite: 1606 passed, 1 skipped (2026-12-04, 32 min).

## Consequences

- An atom-centred MLIP trained with `mlip.coulomb_baseline` runs under
  ESM (bc1-3), PPPM or Ewald; total-energy models are refused as before.
- Open: QE-ESM / dipole-corrected slab training data (Q4), gcmc and the
  heat flux with a Coulomb baseline (Q7), environment-dependent charges
  (ADR-0010 Q19 (b)), the real-data check.
