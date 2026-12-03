---
status: accepted (2026-12-03, 0.4.0a18)
---

# ESM checked against Otani & Sugino (2006)

The source paper of the Effective Screening Medium method, M. Otani and
O. Sugino, Phys. Rev. B 73, 115407 (2006), is now in
`references/PhysRevB.73.115407.pdf`.  The user asked whether the ESM
implementation (`engine/coulomb/esm.py`, ADR-0003 T6, ADR-0008, ADR-0043)
needs revising in its light.  Grilling 2026-12-03, Q1-Q12.

## What agrees with the paper (unchanged)

- The Green functions for G|| != 0: bc1 = eq. (11), bc2 (metal | slab |
  metal) = eq. (13), bc3 (vacuum | slab | metal) = eq. (15), with the
  medium at z1 = Lz/2 (checked algebraically:
  [cosh(g(Lz - |dz|)) - cosh(g(z + z'))] / sinh(g Lz) is eq. (13)).
- The bc names (fixed in ADR-0008).
- The point-charge split (ADR-0008 decision 2) is Appendix B's: the image
  of a Gaussian equals the image of its point charge while the Gaussian's
  tail stays off the medium (eq. (B9), footnote 37), so the real-space
  complement is the bare erfc sum.  Atoms within 4 sigma of +/- Lz/2 are
  refused: there erfc(d / sigma) = erfc(4) = 1.5e-8 for the image
  complement and 3e-5 of the Gaussian lies beyond the wall.  (ADR-0008
  decision 2 says "~11 sigma / 2"; the code has always used 4 sigma, and
  4 sigma stays.)
- Forces are analytic derivatives of the energy (paper p. 8).

## What the check found

An exact reference was written from Appendix B, eqs. (B6)-(B10), and
generalised from bc2 to bc1 and bc3 (`tests/test_esm_paper_reference.py`):
no z grid, independent of the Ewald parameter to 1e-14 eV.  Against it,
at n_grid_xy 32, n_grid_z 512 unless stated:

| # | finding | measured before |
|---|---|---|
| B1 | charged bc2 / bc3: the G|| = 0 potential was integrated twice on the grid and its constants fixed at the last grid point, Lz/2 - dz, not at the electrode Lz/2 | one +2 ion, bc3: -68 / -39 / -21 meV at n_grid_z 512 / 1024 / 2048 (first order in dz); forces unaffected, GCMC insertion energies not |
| B2 | the cusp of exp(-G |z - z'|) on the z grid: an O(dz^2) excess, mostly each ion's own term (a constant ~ sum q^2) | MgO(001) slab, 72 ions: +17.5 meV per ion (+4.4 at 1024); energy differences between configurations 0.39 meV in all; forces 0.5-4.7 meV/A |
| B3 | `surface_dipole_correction()` corrected a periodic-image dipole; bc1 has none, and the paper says no correction is needed (p. 4) | -- |
| B4 | bc1 with a net charge only warned; the paper: bc1 holds for neutral systems only, the energy diverges (p. 4) | -- |
| B5 | analysis helpers: bc1 potential in a cell-mean-zero gauge (the paper refers it to the vacuum level); `macroscopic_average` convolved periodically across the non-periodic z, mixing the two vacuum levels; `work_function()` needs a Fermi level that point charges do not have | -- |
| B6 | the module docstring still had bc2 / bc3 the pre-2026-09-26 way round | -- |

Not implemented from the paper: bc(iv) (dielectric medium, eq. (16)),
the MPB electrolyte (Appendix A), the constant-mu mode (Sec. II D), and a
cell boundary z0 apart from the medium at z1.

## Decisions (agreed with the user, 2026-12-03)

1. **Q1 accuracy.** Keep the grid method (the O(Nz) recursions of
   ADR-0043).  G|| = 0 in closed form; the z-grid error of G|| != 0
   removed by a correction on the same grid; Appendix B as a test oracle
   only (not a production path).
2. **Q2.** bc1 refuses a net charge (|Q| > 1e-6 e) at the first
   evaluation.
3. **Q3.** `surface_dipole_correction()` removed.
4. **Q4.** Potentials referred to the vacuum level / electrode;
   `macroscopic_average` pads with edge values; `work_function()` replaced
   by `vacuum_levels()`; the `esm` command writes `vacuum_level.txt`
   (`work_function.txt` before).
5. **Q5.** bc(iv), MPB and constant mu stay future work (ADR-0010 items 4
   and 4b).
6. **Q6.** No z0 / esm_w: the medium is at z1 = Lz/2.
7. **Q7.** 4 sigma stays; the docstring is corrected; ADR-0008 gets a
   pointer here.
8. **Q8-Q12.** This ADR; gates below; n_grid_z default stays 256; old
   example outputs stay as records; 0.4.0a18 on branch
   adr-0068-esm-paper-review, merged and tagged, pushed only on the user's
   word.

## Implementation

- **G|| = 0** (`_v0_at`, `_set_gpar0`).  Each ion is a Gaussian of
  standard deviation sigma; the 1-D Green functions per unit area are
  -2 pi |z - z'| (bc1), 4 pi (z1 - max(z, z')) (bc3) and
  4 pi (z1 - z_>)(z1 + z_<) / (2 z1) (bc2; with (B6)'s smoothing this is
  the paper's G|| = 0 term).  |u| convolved with the Gaussian is
  u erf(u / sqrt(2) sigma) + sigma sqrt(2/pi) exp(-u^2 / 2 sigma^2); the
  linear terms are unchanged.  V(z) is evaluated at the grid points (O(N
  Nz)); the energy (1/2) A dz sum rho V is then a grid sum of a smooth
  product, accurate to spectral precision.  Gauges: bc1 V(-inf) + V(+inf)
  = 0 (vacuum levels -/+ 2 pi K p / A), bc2 / bc3 V = 0 on the
  electrodes.  The applied field keeps its form: -E z (bc2), -E (z - z1)
  (bc3; the reference point moved from Lz/2 - dz to Lz/2).
- **Cusp correction** (`_cusp_coeff`).  The first attempt corrected each
  ion's own term only (its grid excess depends on the lag alone and is a
  constant per |G|): it left 0.76 meV per ion on the MgO slab, because
  pairs in a flat layer add coherently at the layer's reciprocal lattice
  vectors.  The correction kept is local and covers all pairs: on the
  grid, sum_j dz exp(-G |z_i - z_j|) rho_j exceeds the integral by
  C(G) rho_i with C(G) = dz coth(G dz / 2) - 2 / G (Euler-Maclaurin: the
  kernel's slope jumps by -2 G at the cusp, the leading term is
  G dz^2 / 6, and the coth form is exact for a constant density).  bc2's
  kernel has the same total jump (its exp(-G (2 Lz - |u|)) term and
  1 / (1 - exp(-2 G Lz)) cancel there); the image terms are smooth.  So
  V(G, z) -= K (2 pi / G) C(G) rho(G, z) in both the recursion and the
  matrix reference path; as a symmetric quadratic form it keeps the
  existing force formula an exact derivative, and the stress gains
  -K (2 pi / G) dC/dG sum_z |rho|^2 in its kernel-derivative term.  This
  generalises Q1's "subtract the self energy on the same grid" to the
  pair terms; the self-only version is not kept.
- `vacuum_levels()` evaluates the closed form at z = -/+ Lz/2.

## Verification (gates, Q9)

Against Appendix B, n_grid_xy 32, n_grid_z 512 (gate: <= 0.1 meV per ion):

| case | before | after |
|---|---|---|
| +-1 pair along z, bc1 / bc2 / bc3 | +5.09 / +4.99 / +5.09 meV/ion | -0.005 (all) |
| one +1 ion, bc2 / bc3 | -1.9 / -17.0 meV | -0.005 |
| one +2 ion, bc2 / bc3 | -7.7 / -68.0 meV | -0.02 |
| MgO slab 72 ions, bc1 / bc2 / bc3 | +17.47 meV/ion | +0.008 |

The remaining -0.005 to -0.03 meV does not change with n_grid_z (-0.007 at
1024): the in-plane G cut-off.  At the default n_grid_z 256: +0.026 (pair)
and +0.11 (MgO) meV per ion.

- Forces (MgO, bc1) against central differences of the reference:
  2e-7 - 3e-6 eV/A at 512 and 1024 (0.5-4.7 meV/A before).  Error of the
  energy difference between two configurations: +0.002 meV in all (0.39
  before).
- Forces and stress against central differences of the corrected energy:
  the existing tests (`test_esm_force_matches_finite_difference`,
  `test_buckingham_esm_forces_and_stress_are_energy_derivatives`) pass
  unchanged; recursions = matrix path to 1e-10 (ADR-0043 test).
- GCMC insertion (an Mg2+ above the MgO slab, one `ESMCoulomb` reused
  across the change of N): within 0.1 meV of the reference, bc2 and bc3.
- The tolerances of the older image-Ewald references
  (`test_esm_electrostatics.py`, `test_esm_coulomb.py`) tightened from
  8e-3 to 1e-4 eV per ion.

- Full suite (2026-12-03): 1555 passed, 1 skipped, 1 failed --
  `test_ts_verify.py::test_htst_prefactor_matches_independent_sw_si_value`,
  which fails on main as well: it reads the git-ignored
  `example/neb/Si_vac_2x2x2/neb_output/POSCAR_TS`, rewritten on 2026-12-02
  16:51 after the 0.4.0a17 commit; not related to ESM.
- Cost: `ESMCoulomb` alone, energy + forces + stress, MgO slabs,
  bc2 -- 72 ions 32x32x512 74-80 ms (main 80-103), 512 ions 64x64x256
  510-537 ms (main 501-506): within run-to-run noise.

## Consequences

- Absolute ESM energies change (by the former grid offset, ~4.4 meV per
  e^2 per ion at n_grid_z 512); forces change by microvolts per angstrom.
  Energies from 0.4.0a17 and before are not comparable with 0.4.0a18 at
  that level; the outputs under `example/esm/` are left as records.
- **Breaking**: bc1 with a net charge is an error;
  `ESMCalculator.work_function()` and `surface_dipole_correction()` are
  gone (`vacuum_levels()`); `esm` writes `vacuum_level.txt`.
- The z grid now enters at O(dz^4); n_grid_z 256 may suffice where 512
  or 1024 was used.  Changing the default is left for later (Q10): done
  in ADR-0069 (n_grid_xy, n_grid_z = auto).
