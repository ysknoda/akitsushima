---
status: accepted (2026-12-03, 0.4.0a21)
---

# ESM real-space complement from a cell list, not all pairs

ADR-0070 Q3 left this as a separate task; the user asked for it in the
same session.

## Context

`ESMCoulomb._real_space` adds K sum_{i<j} q_i q_j erfc(r / 2 sigma) / r
for pairs closer than r_real = 11 sigma.  It built all N (N - 1) / 2 pairs
with `np.triu_indices` and cut afterwards: 5.2 GB and 9.7 s for 10^4 ions,
~47 GB extrapolated for 3 x 10^4, although each ion has a bounded number
of partners within r_real.  The auto sigma of ADR-0070 (up to 1.5 A,
r_real 16.5 A) makes the pairs within reach 27x more numerous than at
sigma 0.5, but not N^2.

## Decision

`_pairs_within` takes the pairs from the package's cell-list
`NeighbourList` (numba), rebuilt for each call with skin 0, and uses its
lateral minimum-image displacements and distances directly.  The
NeighbourList is periodic along all three vectors, and ESM's own c would
let pairs close through z, across the medium (two ions 4 sigma from
either boundary are 8 sigma < 11 sigma apart that way); so it gets a
stand-in cell with the same a, b and c = (0, 0, Zbox), Zbox = the slab's z
extent + 2 r_real + 1, where no pair closes through z.  Forces are
accumulated with `bincount` instead of `np.add.at`.

A first version used `scipy.spatial.cKDTree.query_pairs` with a lateral
box: correct, but 8.6 s for the 7.3 x 10^6 pairs of 10^4 ions at
sigma 1.5 (the cell list: 1.5 s).

## Verification

- Same pairs and results as the all-pairs construction (kept in the test
  as the reference) on a random 200-ion slab, a rotated in-plane cell and
  atoms outside the cell: energy within 1e-10 eV, forces 1e-11 eV/A,
  stress 1e-13 eV/A^3; forces and stress against central differences;
  no pair across the medium (`tests/test_esm_realspace_pairs.py`).
- Real-space term alone, random slab 20 A thick, sigma 0.5 (r_real 5.5 A),
  time and tracemalloc peak:

  | ions | all pairs | cell list |
  |---|---|---|
  | 10^3 | 85 ms, 52 MB | 30 ms, 5 MB |
  | 10^4 | 9.7 s, 5.2 GB | 0.34 s, 48 MB |
  | 3 x 10^4 | (~47 GB, not run) | 1.3 s, 145 MB |

  At sigma 1.5 (r_real 16.5 A, 7.3 x 10^6 pairs), 10^4 ions: 12.4 s and
  5.2 GB before, 4.0 s and 0.95 GB now (cell list 1.5 s, the pair
  arithmetic 1.3 s).
- 2 x 10^4 ions stay below 1 GB (slow test).

- Full suite: 1577 passed, 1 skipped (2026-12-03).

## Found, not changed

The whole `ESMCoulomb` call for 10^4 ions (auto sigma 1.5, grid 48 x 48 x
200) takes 17.8 s with a peak RSS of 2.3 GB, of which the real space is
4.1 s.  The rest is the grid side: `_build_charge_density_2d` and
`_compute_forces` form (N, Nxy^2) structure-factor arrays (phases, W, U),
O(N Nxy^2) in time and memory.  Charge assignment by FFT (as PPPM does)
would make it O(N + Nxy^2 Nz log); a separate task: done in ADR-0072
(B-spline assignment, 0.4.0a22).
