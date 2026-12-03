---
status: accepted (2026-12-04, 0.4.0a23)
---

# ESM automatic sigma: cap 1.25 A

ADR-0072 "Found, not changed": with the B-spline grid side, the
real-space term (ADR-0071) is most of a large ESM call at the auto sigma
cap of 1.5 A (ADR-0070).  Grilling 2026-12-04, Q1-Q9.

## Context

For point charges (`ESMCoulomb`) the result does not depend on sigma; it
only sets the split between the real-space complement, cost ~ N n (11
sigma)^3, and the grid side, ~ A Lz / sigma^3 with the auto grid.  At
fixed density both scale with N, so the fastest sigma depends on the
geometry (density, slab thickness t, Lz), not on N; roughly sigma_opt ~
(Lz / (n^2 t))^(1/6).

## Decisions (agreed with the user, 2026-12-04)

1. **Q1** Only `ESMCoulomb`'s `sigma: auto` changes; an explicit sigma,
   `ESMCalculator` and the `esm` command (sigma 0.5, ADR-0070 Q2) do not.
2. **Q2** Only sigma; the real-space cut at 11 sigma (ADR-0071) stays.
3. **Q3** Reference systems: 10^2 to 3 x 10^4 ions, the two measured
   geometries below.
4. **Q4** Minimise time without exceeding the old rule's memory (RSS).
5. **Q5** Energies move within the grid error; release note only.
6. **Q6** Gates: (i) Appendix B errors as in ADR-0070 (72 / 288 ions);
   (ii) point-charge energies with auto sigma and 0.5 within 1e-4 eV/ion
   (existing test); (iii) speed, see Q9; (iv) <= 10^3 ions not slower;
   (v) full suite.
7. **Q7** ADR-0073, 0.4.0a23, branch `adr-0073-esm-sigma-cap`, merged and
   tagged, pushed only on the user's word.
8. **Q8** Lower the cap `AUTO_SIGMA_MAX` from 1.5 to 1.25 A.  Rejected:
   1.0 A (fastest on the thick slab, 1.85x at 10^4 ions, but +25 % RSS
   with a wide vacuum, against Q4); a geometry formula c (Lz A^2 t /
   N^2)^(1/6) (closest to the optimum, but c is the machine's real-space
   to grid cost ratio and depends on threads; at most another 1.3x, on
   dense thick slabs only).
9. **Q9** Gate (iii): >= 1.3x at 10^4 ions on the 20 / 60 A slab; the
   wide-vacuum slab not slower; <= 10^3 ions unchanged.

## Measurements

One `ESMCoulomb` call (bc1, energy, forces, stress, auto grid), random
slab of density 0.1 / A^3 (the ADR-0071/0072 benchmark generator), 10
threads; time / peak RSS.  Slab 20 A in Lz 60 A:

| N | sigma 0.5 | 0.75 | 1.0 | 1.25 | 1.5 |
|---|---|---|---|---|---|
| 3 x 10^3 | 1.27 s / 1.18 GB | 0.74 / 0.67 | 0.79 / 0.58 | 0.88 / 0.61 | 1.13 / 0.75 |
| 10^4 | 5.13 / 2.34 | 2.57 / 1.31 | 2.58 / 0.97 | 3.41 / 1.19 | 4.76 / 1.64 |
| 3 x 10^4 | - | 8.66 / 2.37 | 8.66 / 2.33 | 12.1 / 2.88 | 18.4 / 3.17 |

Slab 10 A in Lz 80 A (wide vacuum):

| N | sigma 0.5 | 0.75 | 1.0 | 1.25 | 1.5 |
|---|---|---|---|---|---|
| 3 x 10^3 | 3.64 / 1.77 | 1.34 / 1.04 | 0.86 / 0.65 | 0.87 / 0.60 | 0.96 / 0.61 |
| 10^4 | 11.2 / 3.52 | 4.43 / 1.99 | 2.93 / 1.50 | 2.90 / 1.13 | 3.24 / 1.20 |
| 3 x 10^4 | - | 16.5 / 3.35 | 10.0 / 2.68 | 9.76 / 2.53 | 12.2 / 2.73 |

At <= 10^3 ions the width limit (0.9 W / 22) sets sigma below 1.25 in
the 20 / 60 A slab; energies per ion agree within 2e-5 eV over sigma
0.5-1.5.  The fastest sigma is 0.75-1.0 A on the thick slab and 1.0-1.25
A with the wide vacuum (ratio ~1.25; the estimate (Lz / t)^(1/6) gives
1.18).

## Verification

- Gate (i): the Appendix B cases take auto sigma 0.517 and 1.033 A,
  below the cap: unchanged (`test_esm_paper_reference.py`,
  `test_esm_sigma_auto.py` pass).
- Gate (iii), auto sigma, new against old:

  | case | old (sigma 1.5) | new (1.25) |
  |---|---|---|
  | 10^4, 20 / 60 A (3 runs) | 5.06 s, 1.49-1.64 GB | 3.55 s (1.42x), 1.19 GB |
  | 3 x 10^4, 20 / 60 A | 18.4 s, 3.17 GB | 12.7 s, 2.55 GB |
  | 10^4, 10 / 80 A | 3.24-3.41 s, 1.20 GB | 3.04 s, 1.14 GB |
  | 3 x 10^4, 10 / 80 A | 12.2 s, 2.73 GB | 10.9 s, 2.33 GB |

- <= 10^3 ions: the 20 / 60 A slab (sigma 0.50, 0.915) and 300 ions of
  the 10 / 80 A slab (0.709) are width-limited and unchanged.  10^3 ions
  of the 10 / 80 A slab had sigma 1.294 (width limit above 1.25) and now
  1.25: 0.29 s both (3 runs each, 0.28-0.31 s), energy equal to 1e-6 eV
  per ion.  So "<= 10^3 unchanged" holds for time, not for sigma itself
  in every geometry.
- Energies, new against old: <= 5e-6 eV per ion (10^4, 20 / 60 A).

- Gate (v): full suite 1591 passed, 1 skipped (2026-12-04, 28 min).

## Consequences

- Large ESM calls are 1.1-1.45x faster and use less memory; small cells
  (width-limited sigma) are unchanged.
- The fastest sigma is still geometry-dependent: dense thick slabs would
  gain another ~1.3x at 1.0 A (an explicit `sigma: 1.0` gives it).
