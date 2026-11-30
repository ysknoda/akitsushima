---
status: accepted (2026-11-30, 0.4.0a9)
---

# mdspec P6: MD Raman spectrum from the bond polarisability model

Last stage of the nozuchi port (ADR-0050 decision 6, stage P6).
`akitsushima mdspec` now gives the Raman spectrum of an MD trajectory from
alpha(t), with the bond polarisability model (BPM) of the harmonic `raman`
command (ADR-0049).  This completes ADR-0050.

The user chose two points on 2026-11-30: the bonds are fixed at the mean
structure (rather than searched in every frame with a smooth cutoff), and
the quantum correction is the harmonic one (rather than none).

## Decisions

1. **Input.**
   - The BPM is the top-level `polarizability:` block, as for `raman`
     (`source: bpm`, `bonds` or `params_file`).  yaml_io copies it into
     the internal `raman_spectrum.polarizability`.  Given without
     `mdspec.raman_spectrum` it is ignored, with a warning.
   - `raman_spectrum: {geometries, laser_nm, anti_stokes,
     quantum_correction, segment_ps, window, map_frames, prominence}`.
   - It implies `vdos:`, whose spectrum gives the temperature of the
     correction.
2. **Fixed bond list** (the user's choice).
   - The bonded pairs and their periodic images are found once, with the
     BPM's r_cut, at the mean positions of the first `map_frames`
     frames.  Each unordered bond is kept once.  Bonds of an atom with
     its own image are constant and left out.
   - Every frame then recomputes those bond vectors from the unwrapped
     positions.  Each is brought back to the image of its reference
     vector, so runs unwrapped from different first frames agree.
   - alpha(t) therefore has no jumps.  The harmonic BPM's sharp r_cut
     would make a bond enter or leave between frames.
   - The cost is that bonds must not break.  A bond longer than 1.1 times
     its r_cut is warned (`max_bond_stretch` in the JSON).  Liquids and
     diffusion are outside the method.
3. **Spectra.**  These are Welch densities (ADR-0055) of the components
   of alpha, each segment's mean subtracted (`Welch(detrend=True)`; alpha
   has a large constant):
   - S_a of a = tr(alpha) / 3, and S_g = 3/2 sum_ab S(beta_ab) of the
     traceless part;
   - I_par = 45 S_a + 4 S_g, I_perp = 3 S_g, powder = I_par + I_perp (the
     invariants of ADR-0049 decision 5);
   - per geometry, S(e_s . alpha . e_i), with Cartesian or lattice
     vectors.
4. **Harmonic quantum correction** (the user's choice).
   - The factor is x (n + 1), x = h f / kT.  A harmonic mode's classical
     density R^2 kT / omega^2 becomes R^2 h (n + 1) / omega, the Stokes
     intensity of `raman`.
   - Anti-Stokes uses x n.  `laser_nm` multiplies by ((f_L -+ f) /
     f_L)^4.  `none` keeps the classical density.
   - T is the spectrum temperature of the VDOS.
5. **Peaks and intensities.**
   - Frequencies and widths come from the window-aware damped-line fit
     (ADR-0055 decision 6) of the classical powder density.
   - Each column's intensities come from a non-negative least-squares
     fit (NNLS) with those line shapes fixed.  Each area is multiplied
     by the correction at its line's centre.
   - The first version integrated each column over f0 +- max(3 bins, 2
     FWHM).  On wurtzite AlN, peaks 0.3 THz apart leaked into each other
     there: relative intensity 0.64 against 0.72, rho 0.613 against
     0.546.  The NNLS areas fix this (decision 7's numbers).
   - Reported per peak: f0, FWHM, tau, the intensity of every column,
     `powder_relative` and rho = I_perp / I_par.
   - `<prefix>_raman_md.dat` is normalised as `raman`: the powder
     columns by the powder maximum, the geometries by the largest
     geometry maximum.
6. **No new BPM physics.**  The BPM is the one of ADR-0049, unchanged.
   Its parameters still come from the user: VASP finite differences and
   the BPM fit (ADR-0046 S2) remain deprioritised.  At finite T its
   nonlinearity in the bond vectors adds second-order (two-phonon)
   Raman, which the method keeps.

## Measurements

**Synthetic harmonic wurtzite AlN** (docs/examples/mdspec/harmonic_raman.py).
- Set-up: the Tersoff AlN of the tests, with u and c/a off the ideal
  tetrahedron as in tests/test_raman.py.  The cell is 2x2x2 (32 atoms)
  and moves in its Gamma optical modes only, each with kT at 10 K;
  degenerate partners are a quarter period apart.  4000 frames of 5 fs,
  segments of 10 ps (0.1 THz).
- The harmonic reference is `solvers.raman.raman_modes` with the same
  BPM, at the spectrum temperature.

| harmonic set | MD f0 | MD powder (rel.) | harmonic | MD rho | harmonic rho |
|---|---|---|---|---|---|
| A1 22.7180 THz | 22.7180 | 1.0000 | 1.0000 | 0.5463 | 0.5463 |
| E2 23.0125 THz | 23.0125 | 0.7228 | 0.7227 | 0.7500 | 0.7500 |
| E1 23.5688 THz | 23.5688 | 0.0732 | 0.0732 | 0.7500 | 0.7500 |

- Selection rules: A1 shows in z(xx)-z and x(zz)-x, not in z(xy)-z.  E2
  shows in xx and xy, not zz.  E1 (xz, yz tensor) is absent from all
  three backscattering geometries.
- The weak low E2 at 6.49 THz (1e-3 of A1 in the harmonic intensities)
  is below the 2 % peak prominence.

**Synthetic harmonic Si** (ADR-0055 example; Si-Si BPM of tests/test_raman.py):
one F2g peak at 16.0688 THz, rho = 0.750, absent in z(xx)-z.

**Tersoff Si MD at 283 K** (the P5 run: 64 atoms, 20 ps, segments 5 ps):
- F2g at 16.001 THz, FWHM 0.011 THz, rho 0.7501, absent in z(xx)-z.
- Two second-order peaks are kept:
  - 9.16 THz, 0.13 of F2g, rho 0.054 (strongly polarised).  This is 2 x
    4.58 THz, the overtone of the zone-boundary TA of this cell, which is
    where Si shows its 2TA band.
  - 14.85 THz, 0.06.
- The largest bond stretch was 0.92 r_cut.

## Self-critique

| value | source | confidence |
|---|---|---|
| BPM form | Umari, Pasquarello and Dal Corso, PRB 63, 094305 (2001), as in ADR-0049 | as ADR-0049 |
| harmonic correction x (n + 1) | derived above; reproduces `raman` (table) | ~95 % as a definition; real anharmonic intensities have no exact correction |
| 1.1 r_cut stretch warning | chosen | convention |
| 2 % prominence | chosen; drops the 1e-3 E2 of AlN | ~80 %; lower it for weak modes |
| Si second-order assignment (2TA overtone at 9.16 THz) | frequency match with 2 x 4.58 THz in this cell | UNCERTAIN (~70 %); a per-mode decomposition would confirm it |

## Consequences

- akitsushima gives Raman spectra from MD without external DFT, as far as
  BPM parameters are known.
- ADR-0050 is complete.  Left for later, as recorded there: the
  polarisability from VASP finite differences and the BPM fit (S2), and
  the ML charge model (tier C).
