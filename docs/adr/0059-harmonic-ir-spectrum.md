---
status: accepted (2026-12-01, 0.4.0a10)
---

# Harmonic infrared permittivity eps(omega) in `dielectric` (ADR-0046 S3)

Stage S3 of the spectroscopy plan (ADR-0046 decision 10).  `dielectric`
(ADR-0019) already gave eps_0, the per-mode oscillator strengths, the IR
intensities and the LO frequencies; ADR-0019 decision 5 deferred
eps(omega).  This stage adds it, with the optics of the nozuchi port
(ADR-0050 P1), so the harmonic and the MD spectra share one file format.

The user settled the one open point on 2026-12-01: the default width is
a constant FWHM of 3 cm^-1, the default of `raman`, rather than a
fraction of each frequency.

## Decisions

1. **Model.**
   eps_ab(f) = eps_inf,ab + sum_m Delta eps_m,ab f_m^2 / (f_m^2 - f^2 + i G_m f)
   - This is decision 10's (4 pi K_E / V) S_m / (w_m^2 - w^2 + i g_m w),
     written with the mode contributions Delta eps_m =
     (4 pi K_E / V) S_m / w_m^2 that `dielectric_response` already
     returns.  So eps(0) is eps_0 exactly (it is the same sum), and no
     unit conversion of S_m is needed.
   - Only the analytic (TO) Gamma modes enter; the LO modes appear as the
     zeros of eps' and the peaks of the loss function, as in a real
     crystal.
   - G_m is the FWHM of the eps'' peak of mode m.
   - The sign is nozuchi's: eps = eps' - i eps'', eps'' > 0 absorbs, so
     the denominator has + i.
   - The full tensor is kept (off-diagonal components included).
2. **Input** (`dielectric.spectrum`, `true` or a mapping).
   - `freq_unit`: THz (default), cm-1 or meV, as in `mdspec`.
   - `fwhm_cm`: one FWHM in cm^-1 (default 3.0, the user's choice), or a
     list with one value per optical mode in ascending frequency.  The
     unit is cm^-1 in both `raman` and here, whatever `freq_unit` is.
   - `grid: {max, step}` in `freq_unit`.  The defaults are 1.5 times the
     highest TO or NAC LO frequency, and the smallest FWHM / 6 (the rule
     of `raman`).  More than 200000 points is refused.
   - Unknown keys and a list of the wrong length are refused.
3. **Optics.**  `mdspec.optics.analyse` (ported from nozuchi) gives n,
   kappa, R, absorption and the loss function per xx, yy, zz and the
   isotropic average.  It also gives the TO peaks of eps'', the LO peaks
   of the loss function and the Lyddane-Sachs-Teller ratio when their
   counts agree.  Its lab-frame diagonal convention and its warning for
   large off-diagonal Delta eps are kept.
4. **Outputs** (in `output_dir`).
   - `dielectric_eps.dat`, `dielectric_eps_tensor.dat` and
     `dielectric_optics.dat`, written by the `mdspec` writers.  The
     columns are those of `mdspec`, so the files overlay directly.  The
     error columns are zero: the harmonic model has no statistical error.
   - `dielectric_spectrum.png`: eps'' (log), eps', R and the loss
     function, with the NAC LO frequencies as dotted lines.
   - `dielectric_results.json` gains `spectrum`: the grid, the FWHM per
     mode, |eps(0) - eps_0|, the optics summary, and the LO frequencies
     of the NAC per direction.  Only the frequencies that the q -> 0
     limit adds are listed: the analytic modes are removed as a
     multiset, within 1e-3 THz.  In a conventional cell the folded,
     non-polar modes would otherwise appear as "LO" too.
5. **Linewidths from BTE** come in S4 (ADR-0046 decision 15).

## Measurements

**Rocksalt MgO** (the `dielectric` template: Buckingham of Lewis and
Catlow with formal charges, eps_inf 2.95, 8-atom cell, 3x3x3 supercell,
`spectrum: true`):
- 2408 points to 36.09 THz, step 0.0150 THz.
- |eps(0) - eps_0| = 0 (eps_0 = 9.3767).
- TO peak 12.396 THz (mode 12.4015).  Loss peak 22.110 THz, the same as
  the NAC LO 22.110 THz.
- LST: prod(w_LO^2 / w_TO^2) / (eps_0 / eps_inf) = 1.0008, the grid
  step on the TO peak.  The exact frequencies give 1 to 2e-4
  (tests/test_dielectric.py).
- R_max 0.987 in the reststrahlen band.
- Experiment (information only): TO 401 cm^-1 = 12.0 THz and LO
  718 cm^-1 = 21.5 THz (Jasperse et al., Phys. Rev. 146, 526 (1966)).

## Tests (tests/test_ir_spectrum.py)

- **Analytic.**
  - eps(0) = eps_inf + sum Delta eps bit for bit, and eps'' > 0.
  - The eps'' peak sits at f0 with FWHM G to 2 %.
  - The off-diagonal component follows its own oscillator.
- **Kramers-Kronig.** eps' - eps_inf rebuilt from eps'' by the `mdspec`
  routine agrees within 0.5 % of the range below 20 THz.
- **MgO CLI** (slow).
  - eps(0), the TO and LO peaks and LST as above.
  - The file headers and error columns.
  - Refusal of a wrong-length `fwhm_cm` list and of unknown keys.

## Self-critique

| value | source | confidence |
|---|---|---|
| Lorentz oscillator per TO mode, Delta eps_m f_m^2 / (f_m^2 - f^2 + i G f) | standard harmonic dielectric function (e.g. Gonze and Lee, PRB 55, 10355 (1997) for S_m; Born and Huang) | > 95 % |
| FWHM of eps'' = G | Lorentzian limit G << f0; checked to 2 % at G / f0 = 0.6 % | > 95 % for narrow lines; broad lines are asymmetric (stated) |
| default FWHM 3 cm^-1 | the `raman` default (ADR-0046 decision 8, itself UNCERTAIN ~70 %); the user's choice | display default; S4 replaces it with BTE |
| grid step FWHM / 6 | the `raman` rule; LST from grid peaks within 1e-3 | ~90 % |
| MgO experiment TO 401 / LO 718 cm^-1 | Jasperse, Kahan, Plendl and Mitra, Phys. Rev. 146, 526 (1966) (recalled) | ~85 %; information only, not a gate |

## Consequences

- ADR-0019 decision 5 (eps(omega) deferred) is closed.
- S4 replaces the constant width by the BTE linewidths, for Raman and IR.
