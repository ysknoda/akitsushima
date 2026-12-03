---
status: accepted (2026-12-04, 0.4.0a22)
---

# ESM grid side: B-spline charge assignment and FFT

ADR-0071 "Found, not changed" left the ESM grid side as a separate task;
the user asked for it in the same session.  Grilling 2026-12-04, Q1-Q9.

## Context

`ESMCalculator._build_charge_density_2d` formed every ion's in-plane
structure factor exp(-i G.R_I) on the G grid, an (N, Nxy^2) complex
array, and contracted it with the ions' z Gaussians, (N, Nz): O(N Nxy^2)
memory and O(N Nxy^2 Nz) time.  `_compute_forces` did the same in
reverse (arrays W, U, ph of (N, Nxy^2)).  For 10^4 ions (auto sigma
1.5 A, grid 48 x 48 x 200) the grid side took 4.9 s and 1.9 GB.

## Decisions (agreed with the user, 2026-12-04)

1. **Q1 method.** The in-plane structure factor is interpolated from a
   B-spline assignment of the ions to an in-plane grid and a 2-D FFT, as
   in PPPM / smooth PME.  z is unchanged: each ion's Gaussian sampled on
   the whole z grid.  The closed-form G = 0 term (ADR-0068), the cusp
   correction and the O(Nz) recursions (ADR-0043) are untouched.
2. **Q2.** Order p = 8 on a grid twice as fine as the G grid along each
   in-plane axis (`ASSIGN_ORDER`, `ASSIGN_OVERSAMPLE`; constants, not
   settings).  Prototype, against the exact structure factor (MgO(001)
   slab, bc1-3 identical):

   | p / grid | 72 ions, sigma 0.5 (dxy 0.94 sigma): E [meV/ion], F [eV/A] | 288 ions, auto sigma 1.03: E, F |
   |---|---|---|
   | 6 / 1x | 6e-2, 1.3e-2 | 2e-3, 2.4e-3 |
   | 6 / 2x | 5e-3, 1.5e-4 | 8e-5, 3.4e-5 |
   | 8 / 1x | 2e-2, 3.1e-3 | 6e-4, 5.8e-4 |
   | **8 / 2x** | **1.6e-4, 4.4e-6** | **1.6e-6, 9.4e-7** |

   8 / 2x is at or below the existing error against the Appendix B
   reference (0.008 meV/ion, ~3e-6 eV/A; ADR-0068).
3. **Q3 gate.** Against the exact structure factor, MgO 72 ions
   (sigma 0.5) and 288 ions (auto), bc1/2/3: energy <= 1e-3 meV/ion,
   forces <= 1e-5 eV/A, stress <= 1e-6 eV/A^3; the Appendix B tests
   unchanged; forces = central differences of the energy; full suite.
4. **Q4.** The stress formula stays as it is: under an in-plane strain at
   fixed fractional coordinates the assigned grid does not change, and the
   deconvolution D(m) depends on the integers m only, so G enters through
   the Gaussian form factor and the kernel exactly as before.
5. **Q5.** One method for every N (a switch at some N would put a step in
   GCMC insertion and deletion energies).  The exact structure factor is
   kept as `_charge_density_exact` / `_forces_exact`, a reference for the
   tests (as `_solve_poisson_esm_matrix` is for the recursions).
6. **Q6.** scipy.sparse, no numba: the assignment is an (Mx My, N) sparse
   matrix with p^2 entries per ion, applied to the (N, Nz) weighted
   Gaussians; forces apply its transpose (and its x / y derivatives) to
   the real-space potential and contract over z.  The FFTs run over z
   chunks of at most 2^24 fine-grid points, so memory stays bounded on
   fine grids too.
7. **Q7.** A pre-existing defect found while checking the stress is fixed
   in a separate commit (below).
8. **Q8.** The auto sigma cap (1.5 A, ADR-0070) is not changed; see
   "Found, not changed".
9. **Q9.** Times and memory for 10^3, 10^4, 3 x 10^4 ions, old and new;
   this ADR; 0.4.0a22 on branch `adr-0072-esm-bspline-assignment`, merged
   and tagged, pushed only on the user's word.

## Implementation

`_InplaneAssignment` (esm.py).  For an ion at fractional (u, v) of the
Mx x My assignment grid,

    exp(-2 pi i m u / Mx) ~= D(m) sum_k M_p(u - k) exp(-2 pi i m k / Mx),
    D(m) = 1 / sinc^p(pi m / Mx),

for the G grid's |m| <= Nx / 2 (M_p the centred cardinal B-spline, its
weights from de Boor's recursion as in `pppm._bspline_weights_all`, with
dM_p(t)/dt = M_{p-1}(t) - M_{p-1}(t - 1) for the forces).  So

    rho(G, z) = (1 / A) f(G) D(G) DFT2[sum_I q_I w_I(r) g(z - Z_I)](G),

taken with `rfft2` and the G grid's indices read off the fine grid
(negative m_y by conjugate symmetry).  The forces are its exact
derivatives:

    F_I = -q_I dz sum_z grad[w_I(r) g(z - Z_I)] . phi(r, z),
    phi(r, z) = Re sum_G f(G) D(G) V(G, z) exp(+i G.r),

phi from `irfft2` of the Hermitian half spectrum (H(G) + conj H(-G)) / 2.
G = 0 is exact (the weights sum to 1).  `electron_density_difference`
takes the reference's planar average directly (sum_I q_I g(z - Z_I)).

### Translation invariance

Like PPPM, the assignment is translation invariant only up to its
interpolation error: the in-plane net force is no longer exactly zero
(MgO slabs, bc1: 3.3e-6 eV/A for 72 ions on a 32 x 32 x 128 grid,
0.9-3.9e-6 for 72-1152 ions on the auto grid, i.e. 1e-8 to 2e-9 eV/A per
ion; 1e-14 before).  The mean force is not subtracted (that would make
the forces differ from the energy's gradient, which the package's PPPM
does not do either).  z is unchanged (zero net z force for bc1 to
1e-14).

### Q7: |G| rounded to 8 digits (pre-existing)

The recursion path evaluated the kernels at |G| rounded to 8 significant
digits (`_gpar_keys`, kept from the matrix path's grouping in ADR-0043 so
the two paths agreed to 1e-10).  The rounded |G| moves in steps as the
cell is strained, so the energy was a staircase with steps of ~2e-5 eV
(MgO 72 ions) and the stress missed a strain difference with h = 1e-4 by
1.9e-5 eV/A^3 (|S| = 0.13).  The recursions now take the exact |G|; the
matrix reference paths still group by the rounded key but evaluate each
group at its mean |G|.  Stress against central differences: 3.7e-9
eV/A^3 after.

## Verification

- Gate (Q3), all bc identical:

  | case | energy [meV/ion] | forces [eV/A] | stress [eV/A^3] |
  |---|---|---|---|
  | MgO 72, sigma 0.5, grid 27 x 27 x 300 | 1.6e-4 | 4.4e-6 | 1.3e-8 |
  | MgO 288, auto sigma 1.03, 25 x 25 x 146 | 1.6e-6 | 9.4e-7 | 1.3e-10 |

- Forces against central differences of the energy (h = 1e-4): 3e-8
  eV/A, bc1/2/3; stress 3.7e-9 eV/A^3 (1.9e-5 before Q7).
- The Appendix B tests (`test_esm_paper_reference.py`) pass unchanged.
- `tests/test_esm_bspline_assignment.py`: the gate, forces and stress
  against differences, B-spline weights (partition of unity, derivative,
  centring), the density's peak at the ion and its exact planar average,
  z chunking, and 2 x 10^4 ions below 1 GB on the grid side (slow).
- `test_buckingham_esm_forces_and_stress_are_energy_derivatives`: the net
  force bound loosened from 1e-10 to 1e-5 eV/A in-plane (z stays 1e-10).

- Time and memory, one `ESMCoulomb` call (energy, forces, stress), bc1,
  auto sigma and grid, random slab 20 A thick in a 60 A cell, N / 2 ions
  per A^2 (the ADR-0071 benchmark; 10 threads, 24 GB).  "Grid side": the
  call with the real-space term stubbed out; "traced": tracemalloc peak of
  the grid side; RSS: the process peak.

  | ions | sigma, grid | old: total / grid side | old: traced, RSS | new: total / grid side | new: traced, RSS |
  |---|---|---|---|---|---|
  | 10^3 | 0.91, 25 x 25 x 328 | 0.30 / 0.19 s | 0.06, 0.35 GB | 0.27 / 0.16 s | 0.04, 0.37 GB |
  | 10^4 | 1.5, 48 x 48 x 200 | 9.7 / 4.9 s | 1.9, 2.9 GB | 5.1 / 0.76 s | 0.13, 1.7 GB |
  | 3 x 10^4 | 1.5, 84 x 84 x 200 | 110 / 113 s * | 17.1, 12.8 GB | 17.9 / 2.1 s | 0.40, 3.9 GB |

  \* beyond physical memory with the other applications open: swapped,
  so the old 3 x 10^4 times include paging.  The real-space term
  (ADR-0071) is now most of the call: 4.3 s at 10^4, 15 s at 3 x 10^4.
- Same runs, new against old (which also carries the Q7 rounding):
  energy 2.4e-5 / 1.7e-5 / 1.2e-4 meV per ion, forces 7e-6 / 9e-6 /
  1.5e-5 eV/A at most (rms 2-4e-6; these random slabs have overlapping
  ions, forces up to 1.2e4 eV/A, rms 50-120 eV/A), stress <= 1.1e-8
  eV/A^3; in-plane net force 1e-8 to 3e-8 eV/A per ion.

- Full suite: 1591 passed, 1 skipped (2026-12-04, 30 min).

## Consequences

- ESM energies change by <= 2e-4 meV per ion and forces by <= 5e-6 eV/A
  at sigma 0.5 (less at larger sigma); not visible against the existing
  discretisation error.
- The in-plane net force is ~1e-8 eV/A per ion instead of zero.
- Stresses are exact derivatives of the energy (Q7).

## Found, not changed

With the grid side cheap, the real-space term of ADR-0071 dominates large
cells at the auto sigma cap of 1.5 A (r_real 16.5 A): 4.3 of 5.1 s at
10^4 ions.  A smaller sigma trades it for a finer grid; prototype, 10^4
ions, one call: sigma 1.5 5.3 s / 1.7 GB RSS, 1.0 3.3 s / 1.0 GB, 0.75
3.8 s / 1.6 GB, 0.5 7.7 s / 3.3 GB.  The cap was set (ADR-0070) when the
grid side was O(N Nxy^2); lowering it for large N would gain ~1.6x at
10^4 ions.  Left as is (Q8); done in ADR-0073 (cap 1.25 A, 0.4.0a23).
