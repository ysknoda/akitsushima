---
status: accepted (2026-12-03, 0.4.0a19)
---

# ESM grid chosen from the cell: n_grid_xy, n_grid_z = auto

ADR-0068 left the defaults 64 x 64 x 256 alone (its Q10) and took the
question up separately.  Grilling 2026-12-03, Q1-Q11.

## Context

After ADR-0068 the ESM energy against the closed form of Otani & Sugino
(App. B) depends on the z grid only through dz / sigma (dz = Lz /
n_grid_z): an MgO(001) slab, 72 ions, q = +-2, gave identical errors at
Lz = 30 and 60 A for the same dz / sigma.  The error goes as
(dz / sigma)^4 q^2 / sigma:

| sigma | dz = 0.25 sigma | 0.20 sigma | 0.15 sigma |
|---|---|---|---|
| 0.25 A | +0.247 | +0.092 | +0.018 meV/ion |
| 0.35 A | +0.187 | +0.075 | +0.023 |
| 0.5 A | +0.134 | +0.053 | +0.015 |

(and 1.7 meV/ion at 0.47 sigma, 26 at 0.94).  In the plane the error stays
below 0.01 meV per ion up to dxy / sigma ~ 1 (24 points on 12.6 A: -0.004;
16 points: -56).  So a fixed count was right for one cell size only: 256
gave 0.11 meV/ion at Lz = 30 A, 1.7 at Lz = 60 A and 9.7 at Lz = 60 A with
sigma = 0.35; and 64 in-plane points were 3.7x the cost of the 24 a
12.6 A cell needs, too few beyond ~60 A.  Cost is linear in n_grid_z and
quadratic in n_grid_xy.

## Decisions (agreed with the user, 2026-12-03)

1. **Q1** `n_grid_xy` and `n_grid_z` default to `auto`; an integer is used
   as given.
2. **Q2 / Q11** z target dz <= 0.20 sigma.  Q2 agreed 0.25 sigma on an
   estimate taken at 0.234 sigma; at exactly 0.25 the gate below failed
   (0.13 meV/ion at sigma 0.5, 0.19 at 0.35), and Q11 tightened it: <= 0.1
   meV per ion for q = +-2 and sigma >= 0.25 A.
3. **Q3** in-plane target dxy = max(|a|, |b|) / n_grid_xy <= 1.0 sigma,
   rounded up to an FFT-friendly size (scipy.fft.next_fast_len).
4. **Q4** sigma's default (0.5 A) is unchanged: it also sets the
   real-space reach 11 sigma and the 4 sigma boundary margin.  (Revisited in ADR-0070:
   `sigma: auto` for ESMCoulomb.)
5. **Q5** auto values are resolved from the first cell and kept for the
   run (a grid change mid-run would make the energy jump); a cell that
   stretches an auto in-plane spacing past 1.25 x its target warns once.
6. **Q6** explicit grids warn only when clearly coarse: dz > 0.5 sigma
   (~2 meV per ion) or dxy > 1.5 sigma.
7. **Q7** any grid whose four complex Nxy x Nxy x Nz arrays would exceed
   2 GB warns (with the hint to set the counts explicitly).
8. **Q8** all entry points: `ESMCalculator`, `ESMCoulomb`, the YAML `esm:`
   block, the `esm` command.  The chosen grid is printed (`esm` header,
   `print_summary`, and one `ESM grid:` line when an `ESMCoulomb` resolves
   an auto value); the template and README example use auto.
9. **Q10** one `ESMCoulomb` per force function (`make_force_fn` builds it
   and passes the instance to `compute_all_general`), so "fixed for the
   run" means one force function; the process-wide `_ESM_CACHE` (keyed by
   the settings alone, so two systems with the same settings shared one
   grid) remains only for direct callers passing a settings dict.  A
   change of Lz re-resolves the auto values: Lz never changes within an
   ESM run, so it marks a different system.
10. **Q9** gates below; 0.4.0a19.

## Verification

Gate (i), auto grid against App. B (the 72-ion rows in
`tests/test_esm_grid_auto.py`; the 288-ion cell measured once, ~45 s per reference):

| ions (in-plane) | Lz | sigma | grid | error |
|---|---|---|---|---|
| 72 (12.6 A) | 30 / 60 | 0.5 | 27 x 27 x 300 / 600 | +0.053 meV/ion (bc1, bc3) |
| 72 (12.6 A) | 30 / 60 | 0.35 | 40 x 40 x 429 / 858 | +0.075 |
| 288 (25.3 A) | 30 / 60 | 0.5 | 54 x 54 x 300 / 600 | +0.053 |
| 288 (25.3 A) | 30 / 60 | 0.35 | 75 x 75 x 429 / 858 | +0.073 |

Gate (ii), cost (72 ions, Lz 30 A, sigma 0.5, bc2, energy + forces +
stress): auto 27 x 27 x 300 38 ms against the old default 64 x 64 x 256
152 ms.

Gate (iii): full suite 1566 passed, 1 skipped (2026-12-03).

## Consequences

- Results with default grids change (towards the converged value); inputs
  that set n_grid_xy / n_grid_z explicitly are unaffected, apart from the
  coarse-grid warning.
- For small cells the default is much cheaper; for tall or wide cells it
  is more expensive than before, as accuracy requires.
