---
status: accepted (2026-11-30, 0.4.0a8)
---

# mdspec P5: Raman-active modes against temperature

Fifth stage of the nozuchi port (ADR-0050 decision 15, stage P5).
`akitsushima mdspec` now follows the Raman-active Gamma modes of a crystal
with temperature.  Peak positions and widths come from the MD without a
polarisability (ADR-0050 decision 6); the Raman intensities wait for P6.
ADR-0056 took 0.4.0a7, so P5 is 0.4.0a8 and P6 0.4.0a9 (ADR-0050 table).

The user chose two points on 2026-11-30.  Several temperatures are
analysed one run each and collected afterwards (rather than all in one
YAML).  The temperature fits are classical polynomials (rather than a
table only, or the quantum Balkanski form as well).

## Decisions

1. **One temperature per mdspec run** (`mdspec.raman:`, mdspec/raman_md.py).
   - The velocities, the same stream as the VDOS (ADR-0055: trajectory or
     forward differences, centre of mass removed), are projected on the
     mass-weighted Gamma eigenvectors of the unit cell tiled onto the MD
     cell: Qdot_m = sum_k sqrt(m_k) e_m(b_k) . v_k / sqrt(N_c), so
     <Qdot_m^2> = kT at equipartition.
   - Each degenerate set (0.1 cm^-1, ADR-0049) gets the Welch density sum
     PSD(Qdot_m) / kT.  This is in modes per frequency, its area is the
     degeneracy, and kT comes from the VDOS.  So `raman:` implies `vdos:`.
   - The sites come from the positions, as for the SED (ADR-0055
     decision 5).
   - The peak of each optical set is fitted within +-25 % of its harmonic
     frequency with the window-aware damped line of ADR-0055 decision 6.
     This gives f0, FWHM, tau and the area, each with an error.
2. **Gamma modes and activity.**
   - With a `potential:` block the unit cell is relaxed at fixed cell, at
     the cell implied by the MD mean lattice (inv(S) L_MD).  Its Gamma
     modes are computed with the same potential (prepare.gamma_modes,
     ADR-0052).  They are written as `<prefix>_raman_modes.npz` and
     `<prefix>_raman_unit.vasp`.  `raman.modes_file` takes a given .npz
     instead.
   - Activity: the characters of the eigenvectors under the unit cell's
     space group, `solvers.raman.activities` (ADR-0049 decision 4), with
     spglib.  A conventional cell's folded zone-boundary modes come out
     inactive: the pure translations cancel them.
   - `activity: auto` (the default) fits every optical set when spglib is
     missing and reports the activity as unknown.  `true` requires spglib;
     `false` skips the activity.
   - Every optical set is fitted and reported; the collection uses the
     active ones.
3. **No Raman tensor.**  The densities are not intensity-weighted
   (`raman_weighted: false` throughout).  Selecting the Raman-active sets
   is the only Raman content until P6.
4. **Alloys: the q = 0 SED proxy** (ADR-0050 decision 15).
   - When the atoms are not of the unit cell's species (a reference
     lattice), eigenvectors are not defined.  The q = 0 SED (the per-site
     sums of sqrt(m) v) stands in instead.
   - Its peaks are fitted together, as in the SED, and the result is
     labelled `proxy: true`, not Raman-weighted.
   - prepare skips the Gamma modes there.
5. **Collection: `akitsushima mdspec --raman-shift A.json B.json ...`**
   (mdspec/raman_shift.py; `--out`, `--prefix`).
   - It reads the `raman` entries and takes each run's temperature from
     its spectrum (the VDOS kT), not from the input.
   - The runs are sorted by T.  Perfect crystal: the sets must be the same
     (same unit cell), and a harmonic frequency that moves by more than
     1 % between runs is warned (another lattice).  Proxy: peaks are
     matched to the lowest-T run within 10 %.  Mixing proxy and
     eigenvector results is refused.
   - Outputs: `<prefix>.dat` (T, f0, FWHM in THz and cm^-1), `.json` (data
     and fits) and `.png`.
6. **Temperature fits: classical polynomials** (the user's choice).
   - The model is f0(T) = f(0) + a T + b T^2 and FWHM(T) = c T + d T^2.
     These are the classical limits of the cubic and quartic anharmonic
     terms (Balkanski, Wallis and Haro, PRB 28, 1928 (1983), with n ->
     kT / hbar omega), which is what a classical MD samples.  No quantum
     correction is applied.
   - The proxy FWHM keeps a constant G0 (disorder broadening).
   - The fit is weighted by 1 / err^2, and the coefficient errors are
     scaled by sqrt(reduced chi2) when it exceeds 1.
   - The T^2 terms are fitted only with a degree of freedom left (f0: 4
     temperatures; crystal FWHM: 3).  With fewer temperatures the
     polynomial order drops.
   - For a crystal, f(0) is compared with the harmonic frequency
     (`f0_at_0K_rel_dev_from_harmonic`): a check of the whole chain.
7. **CLI.**  `mdspec` keeps one input YAML per run; its positional
   argument becomes optional only for `--raman-shift`, and giving both is
   refused.  `sed.fit_peaks` gains a `band` argument (search and fit
   within a frequency range); its SED use is unchanged.

## Measurements

**Synthetic harmonic Si** (ADR-0055 example, 64 atoms, 300 K, 8-atom
conventional unit cell, Fd-3m with 192 operations):
- Four optical sets.  Only the 3-fold F2g at 16.0688 THz is Raman active
  (n_IR = 0).  The folded sets at 6.90, 12.19 and 14.89 THz (6-fold
  each) are inactive.
- Every fitted f0 equals the harmonic frequency (relative 1e-5 or
  better), and every area equals the degeneracy (6, 6, 6, 3 within 1e-6).

**Tersoff Si MD** (Si(C) / T3, 64 atoms, NVE after 3 ps of rescaled
equilibration (ADR-0056), 20 ps production, frames 5 fs apart, segments
5 ps):

| T (from the spectrum) | f0 (THz) | FWHM (THz) |
|---|---|---|
| 103.7 K | 16.0530 +- 0.0044 | 0.0030 +- 0.0015 |
| 204.2 K | 16.0323 +- 0.0033 | 0.0058 +- 0.0015 |
| 282.9 K | 16.0024 +- 0.0102 | 0.0111 +- 0.0026 |
| 448.0 K | 15.9857 +- 0.0096 | 0.0103 +- 0.0026 |

- Fits: f(0) = 16.080 +- 0.016 THz, against the harmonic 16.0688 THz:
  +0.07 %, within its error.
- a = -2.6e-4 +- 1.4e-4 THz/K (-0.0088 cm^-1/K); b = (1.1 +- 2.7)e-7
  THz/K^2; reduced chi2 1.6.
- FWHM: c = (3.6 +- 1.1)e-5 THz/K, d = (-2.5 +- 3.2)e-8 THz/K^2.
- The run temperatures are not the targets (100-400 K) because of the
  in-phase start of a small cell (ADR-0056).  The collection uses the
  measured ones.
- The automatic test uses 3 temperatures and 5 ps runs.  It checks that
  the mode softens and broadens and that |f(0) / harmonic - 1| < 0.3 %.

Experiment (information only, not a target): the Si Raman line moves by
about -0.02 cm^-1/K near room temperature.  The Tersoff value here is
smaller, from a classical MD with an empirical potential.

## Self-critique

| value | source | confidence |
|---|---|---|
| classical polynomial model | Balkanski et al., PRB 28, 1928 (1983), classical limit; recalled, not re-read | ~85 % for the form; the quantum form is not used, by the user's choice |
| +-25 % search band | chosen; the anharmonic shifts here are below 1 % | ~85 %; a strongly anharmonic soft mode may need more |
| activity from characters | ADR-0049 decision 4 (tested there) | ~95 % |
| q = 0 SED proxy for alloys | ADR-0050 decision 15 | the proxy is not Raman-weighted, as stated; its peak list is an approximation |
| Si experimental slope -0.02 cm^-1/K | recalled from the Raman literature (Balkanski 1983 fig. data) | UNCERTAIN (~70 %): only quoted as context |

## Consequences

- Positions and widths of the Raman-active modes against T, from any
  potential, without a polarisability.
- P6 (MD Raman, 0.4.0a9) will weigh the spectra by alpha(t) from the BPM.
