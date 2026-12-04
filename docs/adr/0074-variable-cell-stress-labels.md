---
status: accepted (2026-12-04, 0.4.0a24)
---

# Stress labels of variable-cell VASP frames

ADR-0010 A6 (checked 2026-12-04): a VASP ISIF 3 relaxation keeps the
plane-wave basis of its first cell, so the stress of a later frame
carries a Pulay offset.  On the GeSn data (PBEsol, ENCUT 500 eV = 2.9 x
ENMAX of Ge) it is isotropic and ~ +5 GPa x (V - V_first) / V_first
(same-cell rattled single points, 40 pairs: +4.7 +- 0.9 GPa); late
frames of strongly expanding runs are off by up to ~1 GPa.  Energies and
forces are not affected beyond 0.32 meV/atom and 0.008 eV/A RMS
(same-geometry recomputations).  Grilling 2026-12-04, Q1-Q8.

## Decisions (agreed with the user)

1. **Q1** Only the S rows change; E and F rows stay.
2. **Q2 / Q8 (b)** Drop the S rows of frames whose volume moved by more
   than a limit from their run's first frame.  Considered: dropping every
   frame outside the first cell (agreed first, then measured worse, see
   below), down-weighting, correcting with the measured slope (its 20 %
   uncertainty would go into the labels), recomputing with DFT (cost).
3. **Q3** In the package: `dataset.stress_frames`.
4. **Q4 / Q8 (b)** `stress_frames: 0.02` by default -- the largest |V -
   V_first| / V_first whose stress is kept -- or `first_cell` (any changed
   cell) or `all` (before this ADR).  0.02 bounds the offset at ~0.1 GPa
   on GeSn, half the models' test S RMSE; for other systems and cutoffs
   the slope differs (UNCERTAIN).  The dataset log prints the variable-
   cell runs and the dropped frames.  Not applied to extxyz (a file's
   frames need not come from one run).
5. **Q5** The same rule on the test runs.
6. **Q6** GeSn models retrained with the A1 settings (`ac_elm_iso_r2`);
   the tutorial is rebuilt only if relaxed volumes move by > 1 %.
7. **Q7** ADR-0074, 0.4.0a24, branch `adr-0074-variable-cell-stress`.

## Found while implementing

The atom-centred models assumed every structure has its S rows: the ELM
family (ELM, QELM, ensemble) stopped in scoring (`_scores` did not mask
absent rows; the design matrix did), the NN refused to fit.  Fixed: the
scores use the rows present; the NN pads absent rows with weight 0 and
leaves them out of its scores.  The tabular models already handled it.

## Measurements (GeSn, `example/GeSn/a6_stress/`)

Training data of `ac_elm_iso_r2` (563 structures) with the S rows of
frames above a limit removed; A1 settings, seeds 42 / 1 / 2; scored on the
test runs' S rows of first frames only (the labels without offset; 10
structures, 60 values).  Mean +- spread over seeds:

| limit | frames without S | E [meV/atom] | F [eV/A] | S [GPa] |
|---|---|---|---|---|
| none (`all`) | 0 | 1.07 +- 0.05 | 0.0777 | 0.257 +- 0.004 |
| 0.10 | 35 | 1.10 +- 0.05 | 0.0776 | 0.258 +- 0.004 |
| **0.02** | 145 | 1.12 +- 0.02 | 0.0771 | 0.262 +- 0.003 |
| `first_cell` | 283 | 1.32 +- 0.02 | 0.0761 | 0.324 +- 0.006 |

`first_cell` loses the S rows of the late, nearly converged frames
(|dV/V| < 0.02: 138 frames), which carry most of the near-equilibrium
stress information: S 26 % and E 23 % worse.  Up to 0.02 the errors stay
within the seed spread.  The test set cannot show a gain from removing
the offsets (its offset-free labels are first frames); the gate was no
loss.

A1 relax (FIRE, relax_cell), V / V_ref on the 10 test cells, seed 42:
`all` 0.964-1.010, 0.02 0.964-1.006, `first_cell` 0.963-1.006; largest
shift 0.44 % (test00010, 1.0101 -> 1.0057, towards the re-relaxed DFT
volume): below 1 %, the tutorial is not rebuilt.  beta-Sn bulk (not in
the data, not judged): 0.995 -> 1.015.

## Verification

- `tests/test_vasp_dataset.py`: the S rows follow the volume change
  (default 0.02, a number, `first_cell`, `all`; a fixed-cell run keeps
  all), E / F rows untouched, the CLI report and refusal of bad values.
- `tests/test_mlip_atom_centred.py`: ELM, QELM, ensemble and NN fit and
  score a set where half the structures have no S rows.

- Full suite: 1600 passed, 1 skipped (2026-12-04, 31 min).

## Consequences

- New training sets from ISIF 3 runs have fewer S rows by default; a
  dataset built before 0.4.0a24 differs from a rebuilt one.
  `stress_frames: all` restores the old rows.
- Existing GeSn models and the tutorials are unchanged (built from the old
  sets; the volume shift is below the rebuild threshold).
