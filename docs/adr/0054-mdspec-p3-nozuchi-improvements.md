---
status: accepted (2026-11-30, 0.4.0a5)
---

# mdspec P3: nozuchi 0.3.0a1 improvements B1-B8 and D5

Third stage of the nozuchi port (ADR-0050 decision 2, stage P3).  It does
the improvements that nozuchi's ADR-0011 planned for its 0.3.0a1 but never
implemented (nozuchi is frozen at 0.2.0a2; checked 2026-11-30: no commit
after the migration note 3ea1897, locally or on GitHub).  The item
decisions are nozuchi's (ADR-0011 decision 4, grilling of 2026-11-15).  B4
and B8 are rebuilt around akitsushima's MD output (ADR-0050 decision 2).
The details below are this stage's.

Version: 0.4.0a3 and 0.4.0a4 went to ADR-0053 and ADR-0048 (other
sessions), so P3 is 0.4.0a5.  The later stages shift by two (ADR-0050
table).

## Decisions

1. **B5: guard of the force estimator** (forces.py).
   - A component whose D_eff (fitted in that component's mode subspace)
     has a non-positive eigenvalue gives `eps_static_force` = null for
     that component, with a warning.  D_eff^-1 has no meaning along an
     unstable or unsampled direction.
   - A condition number above 1e6 is warned only (`COND_WARN`).  The
     eigenvalues are omega_m^2, so 1e6 means a frequency ratio of 1000
     inside one subspace: a rigid, acoustic or drifting direction, not a
     lattice mode.
   - The block estimates are silent, so a run warns once.
2. **B2: effective basis** (`modes.basis: effective`, default `harmonic`;
   needs forces).
   - One D_eff over all kept modes, pooled over the runs (per-run means
     removed, covariances summed), diagonalised as D_eff = U Lambda U^T.
   - It is used for the decomposition and the report only: the mode
     table, the mode spectra and `_modes.dat`.  The estimator total is
     unchanged, because p K p^T = p' K' p'^T.  Degenerate sets keep their
     harmonic-basis mask; it is applied in the frequency domain.
   - The s_m scaling goes into the weights, p' = p S^1/2 U, and the
     unscaled coordinates are rotated, Q' = U^T Q.  A harmonic crystal's
     true normal coordinates are uncorrelated whatever their energies.
     U^T S^1/2 Q is not uncorrelated when the s_m differ: the first
     version did that and left a cross share of 0.27 on the
     rotated-mode test.
   - The table rows then carry `freq_force` (sqrt Lambda) and the
     dominant harmonic mode (`harmonic_index`, `harmonic_overlap`).
   - The total with the s_m normalisation done in the effective basis is
     reported as `eps_static_mode_effective_norm`, for measurement only.
3. **B1: Parzen window** (`spectrum.window: parzen`; the default stays
   `hann`).
   - With the Parzen lag window the unbiased correlation is turned into
     the biased one, c (n - tau) / n, n being the length of its own
     series (run, block or mode coordinate).
   - The biased estimate is positive semi-definite and the Parzen
     spectral window is non-negative (Priestley 1981, sec. 6.2.3).  So
     eps'' of every diagonal component of the raw and fsum estimators
     is >= 0.
   - For the mode estimator the dropped degenerate cross terms make this
     approximate.
   - C(0), hence every static value, is unchanged.
4. **B3: errors.**
   - Every static value and spectrum carries a pooled block error (all
     blocks of all runs) and, with several runs, a run-to-run error.
     The headline `*_err` is:
     - the block error for one run;
     - the larger of the two below 5 runs (the run-to-run error of n runs
       is itself uncertain by ~1/sqrt(2(n-1)): 71 % at 2 runs, 41 % at
       4);
     - the run-to-run error from 5 runs on.
   - JSON: `eps_static_err_block`, `eps_static_err_runs`,
     `eps_static_force_err_block` / `_runs`, `n_runs`.
   - Mode table:
     - `d_eps_err`: run-to-run with several runs; with one run the block
       error of the lag-0 split values (`modespec.split_static`).
     - `freq_peak_err`: run-to-run, or with one run the line-fit
       (Whittle curvature) error.
   - Optics: `to_peaks_err` and `lo_peaks_err` are run-to-run errors.
     They are null for one run, or when the runs do not all show the
     same number of peaks.
5. **B6: outputs.**
   - `_eps.dat` is unchanged.
   - New `<prefix>_eps_tensor.dat`: the six independent components xx,
     yy, zz, yz, xz, xy, each with eps', eps'' and their errors.
   - New `<prefix>_modes.png`, per diagonal component: the total and the
     8 modes with the largest |Delta eps| (split decomposition).
6. **B7: fits.**
   - `fit.terms: auto`, additive: one Lorentz term per mode that
     carries at least 1 % of the component's Delta eps.
     - Starting values come from the mode table: peak frequency,
       linewidth when resolved (else 5 % of f0), and Delta eps.
     - Starts closer than their larger width are merged.  A fit cannot
       separate them, and degenerate partners land there.
     - Without the mode estimator, the eps'' peaks are used, with the
       width from the half-height crossings.
   - `fit.terms: auto`, gervais_piriou: f_TO from the eps'' peaks and
     f_LO from the loss-function peaks.  Different counts are an error.
   - `use_component: all` fits xx, yy, zz and iso separately.  The JSON
     `fit` is then keyed by component, and the files are
     `<prefix>_fit_<comp>.dat`.
   - Parameters at a bound get a null error and are listed in
     `at_bound`.  "At a bound" means within 1e-5 (relative) or within
     one standard error of it.  The trust-region solver stays strictly
     inside: a Debye curve fitted with Cole-Cole ends at
     alpha = 1 - 1.1e-6.
   - Hand-written `terms` work as before.
7. **B8: masses** (`mdspec.masses_source`).
   - Order of precedence: YAML `masses` > `masses_source` > POMASS of the
     temperature_source OUTCARs > standard atomic weights.
   - `masses_source` is the akitsushima md input YAML (its `md.masses`).
     Species not listed there take the standard weights, the same table
     the MD used.
   - It may instead be a VASP OUTCAR: POMASS, with the species from its
     VRHFIN lines.
   - akitsushima's md checkpoint does not store the masses.  Adding them
     would break restarts of existing checkpoints, so the md input is
     the source.
8. **B4: `--check` around akitsushima's MD.**
   - Settings of the MD that wrote each trajectory file:
     - an akitsushima `md_checkpoint.npz` next to the trajectory (md
       writes both into its output_dir by default; settings `timestep`,
       `traj_every`, `ensemble`, `temperature`);
     - else a VASP OUTCAR: the temperature_source entry of the same
       index, or one next to the trajectory.  POTIM, NBLOCK, TEBEG,
       SMASS, MDALGO, ANDERSEN_PROB, ISIF and LANGEVIN_GAMMA are read
       from the header, before the first "Iteration".  TEBEG falls back
       to the INCAR.
   - Items:
     - time step and frame interval against `trajectory.timestep_fs` /
       `frame_every` (WARN).  `run` warns about these too.
     - ensemble of the production run:
       - NVE: OK.
       - Nose-Hoover (chain), CSVR, akitsushima nvt / csvr: INFO.
       - Langevin, Andersen, SMASS = -1 rescaling: WARN.
       - ISIF >= 3 or akitsushima npt: INFO "NPT is experimental".
       - The VASP mapping follows the MDALGO / SMASS conventions of the
         VASP wiki (from memory, ~85 %).  The SiC NVE production
         (MDALGO 1, ANDERSEN_PROB 0) is read as NVE.
     - mean T against the target (TEBEG; akitsushima `temperature`
       except for nve, where it is the initial Maxwell-Boltzmann draw).
     - the highest IR mode against the Nyquist frequency of the frames
       (WARN above 0.6; see measurement 1).
   - Figure `<prefix>_check.png`: T(t), E(t), the mode kinetic ratios
     against frequency (with the 0.6 x Nyquist line), and the dipole
     ACF.
9. **D5: example.**
   - `docs/examples/mdspec/harmonic_crystal.py` is a standalone
     generator (numpy / scipy).  It writes a synthetic harmonic crystal
     (XDATCAR, exact forces, Gamma modes, unit cell, exact Delta eps;
     `--rotate` writes wrong modes).
   - `mdspec.yaml` uses the P3 options: effective basis, Parzen, fit
     auto / all.
   - No trajectory data in git.  `example/` stays git-ignored, so the
     tracked example lives under docs/.

## Measurements

1. **Nyquist threshold (B4).**  Analytic damped oscillator, exact C(t)
   sampled at the frame interval, compared with a 0.1 fs reference
   (Hann 4 ps and no window 40 ps give the same numbers).
   - At FWHM / f0 = 0.1, the integrated eps'' line error is 0.15 % at
     f0 / f_N = 0.5, 0.56 % at 0.6, 1.8 % at 0.7 and 3.8 % at 0.8.  It
     crosses 1 % near 0.64.  The peak height crosses 1 % near 0.83.
   - At FWHM / f0 = 0.03 the line error reaches 0.5 % at 0.8, and at
     0.01 it is below 0.6 % up to 0.9.
   - `NYQUIST_FRACTION` = 0.6.
2. **B1 on SiC s11** (VASP AIMD, 10 ps, DFPT equiv mesh), Hann against
   Parzen:

   | quantity | hann | parzen |
   |---|---|---|
   | min eps'' / max (xx, yy, zz) | -0.021, -0.027, -0.022 | 0, 0, 0 |
   | TO peak | 23.19 THz | 23.19 THz |
   | TO FWHM (xx) | 0.507 THz | 0.662 THz (+31 %) |
   | LO peak (iso) | 27.50 THz | 27.56 THz |
   | LST ratio xx / zz / iso | 0.996 / 0.988 / 0.985 | 0.996 / 0.992 / 0.990 |
   | eps_s (iso) | 13.6345 | 13.6345 |

   - Parzen removes the negative lobes, at the cost of a 31 % wider
     line.  Its main lobe is wider than Hann's at the same max_lag.
   - The default stays `hann`.  Parzen is the choice when a
     non-negative eps'' matters (loss function, R near sharp lines); a
     longer max_lag then recovers the width.
3. **B2 on urea (S4) and ice XI (S3)**, 4 seeds each, 10 ps, DFPT equiv
   modes, forces from the AIMD OUTCAR:

   | | urea harmonic | urea effective | ice harmonic | ice effective |
   |---|---|---|---|---|
   | cross share, seed mean (xx, yy, zz) | +0.065, +0.048, +0.045 | -0.052, +0.001, -0.079 | +0.003, -0.024, -0.006 | +0.019, +0.001, -0.054 |
   | cross share, seed std | 0.018, 0.026, 0.013 | 0.109, 0.042, 0.137 | 0.007, 0.028, 0.017 | 0.078, 0.021, 0.091 |
   | most negative mode Delta eps | -0.0114 | -0.0023 | ~0 | -0.0006 |
   | total change | -- | 0 (bit for bit) | -- | 0 (bit for bit) |

   - The nozuchi criterion is not met per run: cross share < 1 % and no
     negative mode.  The totals are unchanged, as designed.
   - Diagnosis (example/mdspec/diag_b2.py): the remaining cross terms
     come from pairs of effective modes that one 10-ps run cannot
     separate.
     - ice s32: two modes at 8.23 and 8.31 THz, Delta f = 0.084 THz,
       which is below 1 / T = 0.1 THz.  Their sample correlation is
       0.25 and carries +0.13 (xx) and -0.19 (zz).
     - urea: pairs 0.3-1.1 THz apart with sample correlations
       0.2-0.37.  That is the size expected for two independent broad
       lines over T = 10 ps, ~ 1 / sqrt(pi gamma T).
   - In the effective basis the cross share has a seed mean within 1.2
     standard errors of zero in every component (largest: urea zz and
     ice zz, 1.2 sigma), and a scatter of 2-14 % per run.  The harmonic
     basis has a systematic urea cross share of +4.5-6.5 %: xx is 7
     standard errors from zero.  The DFPT eigenvectors are rotated
     against the AIMD surface.
   - So the effective basis removes the systematic part.  The rest is
     finite-run noise, which only more or longer runs reduce.
   - The effective-normalisation total against the force reference has
     a seed-mean bias of -3.7 % to +4.0 % and a std of 2-12 %.  The
     harmonic mode estimator does better: |bias| <= 2 %.  The
     effective normalisation is therefore not adopted as an estimator.
     It stays a reported number.
   - Exception: on the synthetic crystal with wrong (rotated) modes it
     is exact (1 %), where the mode estimator is off by > 5 % (D5 test).
4. **Regression of the defaults.**  All 58 units of the P1 / P2 gate
   were rerun with P3 and compared with the stored P2 outputs (which
   equal nozuchi 0.2.0a2 bit for bit; example/mdspec/regress_p3.py,
   ledger regress_p3.jsonl).  See "Regression result" below.  Every
   unit is a single run, so the B3 headline errors are the block errors
   as before.

## Regression result

- 58 / 58 units agree with the stored P2 outputs (hence with nozuchi
  0.2.0a2) to 0.0 relative difference, in every JSON number and npz
  array.  No new warnings.
- Added keys: `d_eps_err`, `freq_peak_err` (mode table);
  `eps_static_err_block` / `_runs`, `eps_static_force_err_block` /
  `_runs`, `eps_static_mode_effective_norm`, `mode_basis`, `n_runs`
  (results); `to_peaks_err` / `lo_peaks_err` (optics).
- Full suite: 1414 passed, 1 skipped (16 min); mdspec 182 passed after
  the last check-figure edit.

## Self-critique

| value | source | confidence |
|---|---|---|
| COND_WARN = 1e6 | frequency ratio 1000 in one subspace; no validation run reaches it | ~70 %, UNCERTAIN: a guide; tune on a real ill-conditioned case |
| NYQUIST_FRACTION = 0.6 | damped-oscillator measurement above (FWHM 0.1 f0) | ~85 %: narrower lines tolerate more, broader less |
| 5 runs for the run-to-run headline | chi-square scatter of a standard deviation, 1/sqrt(2(n-1)) | ~80 %, a convention |
| VASP ensemble classes | VASP wiki MDALGO / SMASS / ANDERSEN_PROB / LANGEVIN_GAMMA (from memory) | ~85 %, UNCERTAIN: MDALGO 11 / 21 (metadynamics) are only "INFO"; the wiki page resolves it |
| Parzen non-negativity | biased ACF p.s.d. x non-negative spectral window | exact for raw / fsum; approximate for mode (dropped degenerate cross terms) |
| 1 % share and 5 % width starts for fit auto | nozuchi ADR-0011 decision 4 B7 | as decided; a start only |
| BOUND_TOL = 1e-5 | trf iterate 1.1e-6 from the bound on a clean case | ~80 % |

## Consequences

- Default outputs are unchanged.  Numbers, files and warnings are the
  same, except for added JSON keys (B3 errors, `n_runs`, `mode_basis`,
  `at_bound`, optics `*_peaks_err`), the new `_eps_tensor.dat` and
  `_modes.png`, and `fit` errors that become null at a bound.
- With 2-4 independent runs the headline errors can grow, because the
  pooled block error now counts too.
- Open:
  - whether to keep the effective basis as a report option.
    Recommended: keep it, opt-in, for the systematic part.
  - grouping of unresolved effective modes (Delta f < 1/T) into sets in
    the table: not done; it would remove the ice-type cross terms from
    the cross share.
