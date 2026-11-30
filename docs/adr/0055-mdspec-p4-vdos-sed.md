---
status: accepted (2026-11-30, 0.4.0a6)
---

# mdspec P4: VDOS and SED

Fourth stage of the nozuchi port (ADR-0050 decisions 12-14 and 17, stage
P4).  `akitsushima mdspec` now gives the vibrational density of states
(VDOS) and the spectral energy density (SED) of an MD trajectory, with a
harmonic reference from the same potential.  The decisions of ADR-0050
are kept; the details below are this stage's, and four of them revise
ADR-0050 (marked *revises*).

## Decisions

1. **One estimator for VDOS, SED and `compute_vacf_dos`** (mdspec/vdos.py).
   - The Welch average (Welch 1967) of |FFT x|^2 over segments of L
     frames overlapping by half, each tapered by a window (periodic Hann
     by default, or boxcar).  This is the Wiener-Khinchin form of
     ADR-0050 decision 12 (|FFT v|^2, equal to going through the VACF),
     without truncating the lag.
   - `segment_ps` sets the resolution 1 / (L dt).  `auto` gives about 8
     segments over the shortest run.  Segments never cross the end of a
     run (`trajectory.mode: independent`).
   - The error per bin is the segment scatter / sqrt(n_seg), a lower
     bound because half-overlapping segments are mildly correlated.
2. **Mass-weighted VDOS, 3N - 3 modes** (*revises* "normalised to 3N").
   - The centre-of-mass velocity is removed from every frame.  It is not
     a vibration, and a Langevin run moves it.  The integral over
     0..f_N is normalised to 3N - 3.
   - Mass weighting gives every mode the same weight kT in classical
     equipartition, so the VDOS of a harmonic crystal is its DOS.
   - Partials per species and, with `sed:`, per unit-cell site.  Each
     kind sums to the total.
   - No quantum correction (ADR-0050).
3. **Velocities: forward differences** (*revises* "central differences").
   - `vdos.velocities: auto` takes the trajectory's velocities (extxyz
     `velocities`, LAMMPS `vx vy vz`) when every file has them.  Otherwise
     it uses forward differences of the unwrapped positions, v(t + dt/2)
     = (r(t + dt) - r(t)) / dt.
   - The forward difference is a linear filter with power response
     sinc^2(pi f dt), and this response is divided out.  It is finite
     over the whole band: (2/pi)^2 at f_N.  The central difference has
     the response sinc^2(2 pi f dt), which is zero at f_N, so its
     correction would diverge there.  The half-frame shift does not
     change a power spectrum.
   - Weight above 0.6 f_N (the ADR-0054 B4 fraction) of more than 1 % is
     warned as aliasing, whatever the velocity source.
4. **SED** (mdspec/sed.py).  This is Thomas et al., PRB 81, 081411(R)
   (2010), Phi without eigenvectors, with the mass inside the cell sum:

       Phi(q, f) = 1 / (N_c kT) sum_{b, a} |FT_t sum_l sqrt(m_lb) v_a(l, b; t) exp(2 pi i q . n_l)|^2

   - For a perfect crystal this equals Thomas's form.  For an alloy on a
     reference lattice it weighs each atom by its own mass.
   - kT is the mean kinetic energy per degree of freedom of the same
     (filter-corrected) velocities, taken from the VDOS.  So `sed:`
     implies `vdos:`.
   - The sum over the N_c commensurate q of int Phi df is 3N - 3.  Phi is
     in modes per frequency at each q, and a peak's area is about its
     degeneracy.
   - The phase convention (cell origin or atom position) does not
     matter, because the site sum is outside the modulus.
5. **q-points and reference lattice.**
   - Only q with S q integer (S the supercell matrix) are used.  On a
     `q_path` every such point of each segment is found exactly, from
     a + t b integer.  Explicit `q_points` must be commensurate.
   - The atoms are mapped onto the `sed.unit_cell` sites by position
     only: akitsushima's `map_to_unit_cell` with the species blanked,
     then the rigid shift removed.  So an alloy is analysed on its
     virtual-crystal sites (ADR-0050 decision 14), and the JSON says
     `reference_lattice: true` when species differ from the unit cell's.
6. **Peak fits: the expected periodogram of a damped line.**
   - A line of area A, centre f0 and FWHM G has C(tau) = A cos(2 pi f0
     tau) exp(-pi G |tau|).  Its expected Welch estimate at the bins is
     fold x dt sum_tau C(tau) u(tau) exp(-2 pi i f tau), with u the
     window's lag product.  This is exact for the discrete segment,
     leakage and aliasing included, and costs one FFT.
   - Fitting this model instead of a bare Lorentzian keeps the segment's
     own broadening out of the width.  Lines narrower than the
     resolution come out with G ~ 0, flagged `resolution_limited`, with
     no lifetime.
   - The peaks at each q are found with a prominence above 5 % of the
     largest (`sed.prominence`).  At most 3 n_b are fitted together by
     weighted least squares, with the segment scatter as the error.
   - Reported per peak: f0, FWHM, tau = 1 / (2 pi FWHM) and the area,
     each with an error.
   - With a harmonic reference, each peak also gets the nearest harmonic
     frequency and the number of distinct harmonic frequencies under it
     (within one bin plus half the width).  More than one makes it
     `unresolved`: its width is not a linewidth.  It is left out of
     `harmonic_max_abs_rel_dev`.
7. **Harmonic reference** (`vdos.harmonic` / `sed.harmonic: auto | off`,
   with a `potential:` block; written as `<prefix>_harmonic.npz`).
   - With `sed:` (and the atoms of the unit cell's species), the force
     constants of the unit cell are taken on the MD supercell itself.
     The unit cell is relaxed at fixed cell at the MD mean lattice.
   - The frequencies at the commensurate q are then exactly the Gamma
     frequencies of the MD cell, which is what the MD can show.  A
     non-diagonal S falls back to `auto_supercell`, with a note.
   - The VDOS overlay uses every commensurate q.  Without a unit cell it
     uses the MD cell's own Gamma modes (up to 1000 atoms, ADR-0050
     decision 10).
   - The overlay is the harmonic DOS seen through the same segment:
     undamped lines of area 1, by the model of decision 6.
     `harmonic_overlap` = 1 - (1/2) int |VDOS - overlay| / (3N - 3).
8. **`dielectric: false`.**  VDOS / SED runs need no charges and no
   temperature, so the permittivity can be switched off (default true).
   Then `dipole`, `modes`, `forces`, `fit` and `epsilon_inf` are refused,
   and `--check`, which diagnoses the permittivity run, stops with that
   reason.
9. **A separate streaming pass** (*revises* "reads the trajectory once").
   - VDOS / SED read the trajectory in their own pass (mdspec/vibration.py).
     With the permittivity on as well, the files are read twice, or once
     on a dipole-cache hit.
   - Folding the vibration consumers into the dipole stream would tie them
     to the dipole cache, which skips reading altogether.  A second pass
     costs seconds against an MD run of minutes to hours.
   - The Welch buffer holds one segment of all velocities.  Above 2 GB an
     `auto` segment is shortened (and logged); a given one is refused.
10. **`DiffusionAnalyzer.compute_vacf_dos`** (ADR-0050 decision 13) keeps
    its API.  Its `dos` is now the common estimator: mass-weighted Welch
    with segments of `max_lag` frames (the same frequency grid as
    before), in modes per THz, integrating to 3N (the in-memory series is
    taken as it is; the centre of mass is not removed there).  It
    used to be the clipped cosine transform of the max_lag-point VACF,
    in arbitrary units.  `tau`, `vacf` and `D_green_kubo` are unchanged.
11. **Outputs.**
    - `<prefix>_vdos.dat` and `<prefix>_vdos.png`.
    - `<prefix>_sed.dat`: one column per q, the q list in the header.
    - `<prefix>_sed_peaks.dat` and `<prefix>_sed.png` (log map, fitted
      peaks, harmonic bars).
    - `vdos` and `sed` entries in `<prefix>_results.json`.
    - The figures stop at `spectrum.freq_max`, or at 1.2 times the
      frequency holding 99.9 % of the VDOS.

## Measurements

**Synthetic harmonic Si** (docs/examples/mdspec/harmonic_si.py: Tersoff
Si(C) / T3, 64 atoms, each of the 189 modes with energy kT and a random
phase, 2000 frames of 10 fs).  Every commensurate q of the 2x2x2 cell is
its own inverse, so the modes are standing waves of one q.
- VDOS: T from the spectrum 300.0000 K; `harmonic_overlap` 1 - 7e-9.  The
  mass-weighted sum makes the cross terms of different modes vanish
  exactly (orthonormal eigenvectors).
- SED: int Phi df = 21, 24, 24, 21, 24 at G, X, M, G, R to 1e-6.  Peak
  areas equal the degeneracies (G: 6, 6, 6, 3).  Resolved peaks lie on
  the harmonic frequencies within 1e-5.
- An earlier version of the generator used the Gamma eigenvectors of the
  64-atom cell.  Their degenerate sets mix symmetry-equivalent q, and
  with fixed phases this moved weight between q-points: areas 0.55 to
  11.6 for degeneracies 2 to 8.  The generator now diagonalises D(q) at
  each commensurate q.
- Forward-difference velocities (XDATCAR) against the exact ones: VDOS
  L1 difference 0.06 % of 3N - 3, maximum 0.05 % of the peak, peaks
  equal within 1e-5.  The uncorrected filter gives T = 286.6 K; the
  corrected one gives 300.0 K.

**Low-temperature Tersoff Si MD** (ADR-0050 decision 17; 64 atoms, NVE
at about 10 K):
- 40 ps run: every resolved SED peak within 0.12 % of the harmonic
  dispersion.
- 6 ps run (the automatic test): within 0.13 % at segment 3 ps.  The
  1 % criterion holds.
- At 10 K the mode energies do not equilibrate (nearly harmonic, little
  exchange), so the peak areas differ from the degeneracies.  For the
  same reason `harmonic_overlap` is 0.88 and a small X peak (2 modes,
  6.90 THz) falls below the 5 % prominence.

**300 K Si linewidths against `bte`** (information only; example/mdspec/
measure_p4.py, ledger measure_p4.jsonl).
- Set-up: 512 atoms (4x4x4 conventional), NVE from 600 K (see
  Consequences), mean 298.6 K.  80 ps of production after 5 ps; frames
  10 fs apart; SED segments of 10 ps (14 segments, 0.1 THz bins); 9 q
  on G-X-M-G-R.  The `bte` reference is the same potential, mesh 12
  (it contains every commensurate q), sigma 0.1 THz.  MD 149 s, bte
  131 s, one thread.
- Peak positions: 60 peaks, 6 of them unresolved (several branches).
  The resolved ones sit -0.58 % (median; -2.05 to +1.04 %) from the
  harmonic frequencies: the anharmonic shift at 300 K.  The VDOS
  `harmonic_overlap` drops to 0.72 for the same reason.
- Widths: 50 resolved peaks matched a bte band of the same q; 40 have a
  width above 2 sigma.  Every bte 2 gamma is 0.001-0.03 THz, all below
  the 0.1 THz bin.  SED FWHM / bte 2 gamma:

  | bte occupation | median (all 50) | median (40 resolved) | IQR (resolved) | within x2 (resolved) |
  |---|---|---|---|---|
  | classical | 1.29 | 1.39 | 1.15-1.70 | 32 / 40 |
  | quantum | 1.44 | 1.47 | 1.20-1.81 | 32 / 40 |

- Reading:
  - The window-aware fit measures widths 3 to 100 times below one bin,
    because the 10 ps segments see the decay exp(-pi G tau).  The first
    version flagged every peak narrower than one bin as
    `resolution_limited`, which hid all 54 widths here.  The flag now
    asks whether the width is distinguishable from zero (FWHM > 2
    sigma).
  - The SED widths are about 1.4 times the classical bte ones.  This is
    information only (ADR-0050 decision 17): the MD has all orders of
    anharmonicity and only the commensurate q of a 4x4x4 cell, while
    bte has three-phonon RTA on a 12^3 mesh with Gaussian smearing.
    The classical occupation is the closer one, as expected for a
    classical MD.
  - Several large ratios (3-5x: X 15.47 THz, (1/2, 1/4, 0) 7.77 THz)
    are peaks near another branch.  Matched by the harmonic frequency,
    their unresolved partner moves by the anharmonic shift, so
    `n_harmonic` can miss it.

**Regression.**  example/mdspec/regress_p4.py runs the 58 validation units
against the P3 outputs: 58 / 58 bit for bit (maximum relative
difference 0.0 in the JSON and the npz), no new warnings.  Full suite:
1428 passed, 1 skipped.

## Self-critique

| value | source | confidence |
|---|---|---|
| Thomas Phi without eigenvectors | Thomas et al., PRB 81, 081411(R) (2010), recalled, not re-read | ~85 %: the form (site sum outside the modulus) is reproduced exactly by the harmonic test, but the paper's normalisation constant is not used here (ours is modes per frequency) |
| SED linewidths as lifetimes | Larkin et al., J. Comput. Theor. Nanosci. 11, 249 (2014), recalled: Phi without eigenvectors is not rigorously a sum of single-mode Lorentzians, and overlapping branches bias it | UNCERTAIN (~70 %) for widths of peaks with several branches nearby; resolved, isolated peaks are reliable.  Re-reading Larkin 2014 would settle how large the bias is |
| prominence 5 % | chosen; the 10 K run loses one 2-mode peak at X | ~80 % as a default; lower it for weak branches |
| 2 GB Welch buffer cap | chosen to stay below typical workstation memory | convention |
| 0.6 f_N aliasing threshold | ADR-0054 B4 (damped-oscillator measurement) | ~85 %, carried over |
| 3N - 3 normalisation | centre of mass removed per frame | exact for the estimator; an NVE run with zero momentum has exactly 3N - 3 degrees of freedom |

## Consequences

- `mdspec` covers ADR-0050's VDOS and SED.  Peak positions and widths
  come without alpha (ADR-0050 decision 6), so P5 (Raman temperature
  shift) can build on the SED fits.
- `compute_vacf_dos` users get modes per THz instead of arbitrary units.
- Found in passing: `md` with `ensemble: nve` ignored
  `velocity_rescale_steps`.  `equil_steps` then rescaled nothing, so a
  run started at T relaxed to about T/2.  The 300 K measurement started
  at 600 K for this reason.  This is fixed by ADR-0056 (0.4.0a7).
