---
status: accepted (2026-12-03, 0.4.0a20)
---

# ESM sigma chosen from the cell, and the exclusion zone in Monte Carlo

ADR-0069 kept sigma = 0.5 A (its Q4).  Grilling 2026-12-03, Q1-Q6.

## Context

For point charges (`ESMCoulomb`, i.e. `coulomb_method: esm`) sigma only
splits the work between the grid and the real-space erfc complement, as
the Ewald parameter does: the energy does not depend on it.  With the auto
grid of ADR-0069 (dz <= 0.20 sigma, dxy <= 1.0 sigma) the grid shrinks as
1/sigma in all three directions, and the error falls with sigma
(MgO(001) slabs, bc1, Lz 30 A, energy + forces + stress):

| ions (width) | sigma | grid | time | error vs App. B |
|---|---|---|---|---|
| 72 (12.6 A) | 0.3 | 44 x 44 x 500 | 118 ms | +0.090 meV/ion |
| | 0.5 | 27 x 27 x 300 | 29 ms | +0.053 |
| 288 (25.3 A) | 0.5 | 54 x 54 x 300 | 229 ms | +0.053 |
| | 0.9 | 30 x 30 x 167 | 71 ms | +0.011 |
| | 1.1 | 24 x 24 x 137 | 54 ms | +0.002 |
| 512 (33.7 A) | 0.5 | 70 x 70 x 300 | 616 ms | -- |
| | 1.4 | 25 x 25 x 108 | 105 ms | -- |

Two limits bound sigma: the real-space complement reaches 11 sigma and
must stay within half the in-plane width (12.6 A: sigma <= 0.57), and
atoms are refused within 4 sigma of the medium (ADR-0068), which eats
into the vacuum.  A fixed larger default would refuse small cells.

The check also found that GCMC drew insertion trials uniformly over the
whole cell, vacuum included; one within 4 sigma of the medium made the
force function raise ValueError, which nothing caught, so the run stopped
(13 % of the trials for sigma 0.5 in a 30 A cell; the short CLI check of
ADR-0008 did not hit one).  CFCMC had the same exposure in its insertion,
displacement and initial placement of the fractional atom.

## Decisions (agreed with the user, 2026-12-03)

1. **Q1** `ESMCoulomb` (YAML `coulomb_method: esm`) takes `sigma: auto` by
   default; a number is used as given.
2. **Q2** `ESMCalculator` and the `esm` command keep 0.5: there sigma is
   the ions' smearing, part of the model, and shapes the potential and
   charge profiles they print.
3. **Q3** the real-space complement builds all N(N-1)/2 pairs before
   cutting at 11 sigma (memory ~N^2, GB beyond ~10^4 atoms): out of
   scope, a separate task.
4. **Q4** sigma = min(0.9 W / 22, gap / 8, 1.5 A): W the smaller in-plane
   width (0.9 leaves 10 % for in-plane relaxation or barostat), gap =
   Lz/2 - max |z| of the first cell (4 sigma uses at most half the vacuum,
   the rest left for moving and inserted atoms), 1.5 A the measured range.
   A warning below 0.25 A (> 0.1 meV/ion possible); no room at all is an
   error.  Fixed for the run with the grid; a new Lz resolves both.  The
   `ESM grid:` line prints it.
5. **Q5** an MC trial inside the exclusion zone is rejected as an infinite
   energy (a hard wall, so detailed balance holds): `ESMBoundaryError`
   (a ValueError) from `_to_esm_frame`, caught in GCMC insertion (cavity
   bias included) and displacement, and in CFCMC insertion, displacement
   and the initial placement of the fractional atom (redrawn).  MD and
   relaxation still stop on it, as before.
6. **Q6** gates below; 0.4.0a20.

## Verification

Gate (i), auto sigma against App. B (bc1, Lz 30 A): 72 ions, sigma 0.517,
grid 25 x 25 x 291: +0.052 meV/ion; 288 ions, sigma 1.033, 25 x 25 x 146:
+0.0036.  Point-charge energies with auto sigma and with 0.5 agree within
1e-4 eV/ion (`tests/test_esm_sigma_auto.py`).

Gate (ii), against sigma 0.5 on the same cells (both with the auto grid):
72 ions 26 ms (31), 288 ions 55 ms (294), 512 ions (sigma 1.378) 114 ms
(629).

GCMC: `_probe_energy` inside the zone returns +inf, and a 2-cycle bc3 run
with 40 attempts per cycle completes; both tests fail on the 0.4.0a19
`gcmc.py`.

Gate (iii): full suite 1572 passed, 1 skipped (2026-12-03).

## Consequences

- Default ESM runs on wide slabs are several times faster; energies change
  by less than the grid error.
- Atoms may not come within 4 sigma of the medium, and auto sigma can
  be up to 1.5 A (6 A of margin): thin vacuum layers get a smaller sigma
  (gap / 8), and an explicit sigma restores the old behaviour.
