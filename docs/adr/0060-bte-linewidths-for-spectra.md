---
status: accepted (2026-12-01, 0.4.0a11)
---

# BTE linewidths for the Raman and IR spectra (ADR-0046 S4)

Stage S4 of the spectroscopy plan (ADR-0046 decisions 1, 8 and 10).  The
harmonic `raman` (ADR-0049) and `dielectric.spectrum` (ADR-0059) broaden
every mode with one constant FWHM.  `bte` (ADR-0042) already computes the
three-phonon linewidth gamma of every band on its Gamma-centred mesh,
Gamma included.  This stage lets both spectra take their widths from a
`bte` run of the same cell.

The user settled two open points on 2026-12-01:
- the width is the BTE width alone; `fwhm_cm` is used only for modes
  without a BTE width (rather than added as an instrument width);
- a temperature between the run's temperatures is linearly interpolated;
  one outside them is refused (rather than requiring an exact match).

## Decisions

1. **Width.**  FWHM = 2 (gamma_3ph(T) + gamma_isotope) of the band at
   Gamma.
   - gamma is phono3py's half width in THz (ADR-0042), so the FWHM is
     2 gamma.
   - The mass-disorder (Tamura) term is included when the bte run had
     one: isotopes, or an alloy as a virtual crystal.
   - The boundary term is left out: it is v / L, and the group velocity
     of an optical mode at Gamma is zero.
   - bte already averages gamma over degenerate bands.  `raman` averages
     again over each of its degenerate sets, which only matters when the
     two runs split a set differently.
2. **Temperature.**
   - gamma_3ph is linear in T between the bte temperatures (at high T,
     gamma ~ T).  gamma_isotope does not depend on T.
   - The temperature is `raman.temperature`, or
     `dielectric.spectrum.temperature` (default 300 K; given only with
     `load_bte`).
   - A temperature outside the run is refused, with a message to add it
     to `bte.temperatures`.
   - The occupation (quantum or classical) is the bte run's and is
     reported.
3. **Matching.**
   - `bte_results.json` now records the input hash (POSCAR + potential;
     `_input_hash`, as `load_ifc` and `load_elastic`).  `load_bte`
     refuses another structure or potential, and a run written before
     0.4.0a11, which has no hash.
   - Modes are matched by index: both commands sort the Gamma modes of
     the same cell by frequency.  A different mode count is refused.
   - The largest frequency difference is reported.  Above 0.05 THz it is
     warned about: a pre-relaxation, other masses (an alloy's virtual
     crystal) or other force constants.
4. **Modes without a width.**  A band with gamma = 0 has no decay channel
   on the mesh within sigma, or is acoustic.  It takes `fwhm_cm`, and
   the number of such modes is reported and warned about.
5. **Scope.**
   - `raman.load_bte` takes one structure.  An alloy supercell has no bte
     run of its own; its widths come from MD (ADR-0055, ADR-0057).
   - `dielectric.spectrum.load_bte`: with it, `fwhm_cm` must be one
     number (the fallback).
6. **Outputs.**
   - The Raman modes table gains a `fwhm_cm` column.
   - `raman_results.json` (per structure) and the `spectrum` entry of
     `dielectric_results.json` gain `linewidth`: source, dir, T,
     interpolated, bte temperatures, occupation, mesh, sigma, the
     fallback count and the largest frequency difference.
   - The spectrum headers and figure titles say "BTE linewidths".
   - The default grid step is the smallest width / 6.

## Measurements

**Si, Tersoff of the `bte` template** (8-atom cell, supercell 2, mesh 11^3,
sigma 0.1 THz, quantum occupation; bte 11 s), then `raman` with
`load_bte` and `pre_relax: false`:
- The Gamma frequencies of the two runs agree to 4e-7 THz.  The three
  acoustic modes take the fallback width.
- F2g at 536.0 cm^-1.  FWHM 0.49 / 0.85 / 1.32 cm^-1 at 100 / 300 /
  500 K, so 2 gamma = 0.0255 THz at 300 K.
- Experiment, for information only: Si about 520 cm^-1, with a FWHM of
  a few cm^-1 at 300 K (Balkanski, Wallis and Haro, PRB 28, 1928
  (1983); value recalled, UNCERTAIN).  Tersoff's third derivatives give
  a narrower line.  The mesh and sigma are the template's, not
  converged for the linewidth.

## Tests (tests/test_bte_linewidths.py)

- **Fabricated bte directory.**
  - FWHM = 2 (gamma_3ph + gamma_iso), interpolated at the midpoint.
  - The fallback of zero widths.
  - Refusal of a different mode count, another input hash, a run without
    a hash, and T outside the run.
- **Si, real bte run** (slow).
  - `bte` with the 8-atom cell, a 4^3 mesh, 200 and 400 K; then `raman`
    at 300 K with `load_bte`.
  - The F2g set width is the mean of the two temperatures' 2 gamma.
  - The frequencies agree with the bte run's.
  - The spectrum's half-maximum width equals it.
  - 450 K is refused.
- **MgO `dielectric.spectrum`** (slow): with a bte directory of this run's
  hash, every optical mode gets its width; one fallback; the eps'' peak
  has the polar mode's width; `temperature` without `load_bte` is
  refused.

## Self-critique

| value | source | confidence |
|---|---|---|
| FWHM = 2 gamma | phono3py convention, ADR-0042 (gamma = imaginary part of the self energy, a half width) | > 95 % |
| boundary term left out at Gamma | v = 0 for optical modes at Gamma | > 95 % |
| linear interpolation in T | gamma_3ph ~ (2n + 1) ~ T at high T; between close temperatures | ~85 %; at low T it is curved, so a dense temperature list is safer |
| 0.05 THz frequency-difference warning | chosen (about 1.7 cm^-1, below the default 3 cm^-1 width) | convention |
| a Lorentzian per mode | the RTA self energy taken at the mode frequency; the real line can be asymmetric (frequency-dependent self energy) | ~80 %, stated |
