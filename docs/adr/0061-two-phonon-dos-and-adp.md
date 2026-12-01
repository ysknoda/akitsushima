---
status: accepted (2026-12-01, 0.4.0a12)
---

# Two-phonon DOS and atomic displacement parameters in `phonon` (ADR-0046 S5)

Stage S5 of the spectroscopy plan (ADR-0046 decision 11), the last stage
besides S2, which waits.  Two `phonon` options, both sums over a
Gamma-centred q-mesh of the harmonic modes.

The user settled the one open point on 2026-12-01.  A mesh that is not
converged is detected by comparing with the half mesh, and a change of
U_iso above 2 % is warned about (rather than leaving it to the
documentation).

## Decisions

1. **Two-phonon DOS** (`phonon.two_phonon_dos`,
   `PhononCalculator.two_phonon_dos`).
   - Formula:
     g2(w) = (1 / N_q) sum_q sum_{nu <= nu'} (n + 1)(n' + 1) delta(w - w_q,nu - w_q,nu')
     in states / cm^-1 / cell, with w_-q = w_q.  Only (q, -q) pairs
     enter, since the photon momentum is about zero; it is not
     phono3py's general joint DOS.
   - Columns: overtones (nu = nu'), combinations (nu < nu', each
     unordered pair once) and their total.
   - `difference: true` adds |w_nu' - w_nu| with n_low (n_high + 1):
     absorb the lower mode, emit the higher.
   - Weights at `temperature` (300 K by default); 0 K gives unit
     weights, so the total then integrates to the number of pairs.
   - Gaussian of standard deviation `smearing` in cm^-1 (5.0), the
     meaning `dos` already gives it.
   - Modes at or below 1e-3 THz (the Gamma acoustic modes) and imaginary
     modes are left out; the imaginary ones are counted.
   - The output says that there are no intensities and no selection
     rules.
   - Files: `two_phonon_dos.dat` and `.png`, plus an entry in
     phonon_results.json.
2. **ADPs** (`phonon.adp`, `PhononCalculator.thermal_displacements`).
   - Formula: U_k = hbar / (2 N_q M_k) sum_q,nu (2 n + 1) / w Re[e_k e_k^+]
     in A^2, Cartesian.  Also U_iso = tr U / 3 and B = 8 pi^2 U_iso.
   - The same cutoff as the two-phonon DOS, which is phonopy's
     `freq_min`.
   - `temperatures` defaults to 0, 100, ..., 500 K.
   - Files: `adp.dat` (U11 U22 U33 U23 U13 U12 U_iso B per T and atom)
     and phonon_results.json.
3. **Mesh check** (the user's choice).
   - U is also computed on the half mesh (max(1, n // 2) per axis, 1/8
     of the points).
   - Leaving out the Gamma cell makes U converge as about 1/n, so
     U(n) - U(n/2) is about the error of U(n) itself.
   - The largest relative change of U_iso is recorded
     (`half_mesh_rel_change`).  Above 2 % it is warned about
     (`mesh_warning`).
   - `check_mesh: false` turns the check off.
4. **The mesh.**  Both quantities use their own Gamma-centred mesh
   (q_frac = i / n), the one of `thermal`.  `dos` keeps its own mesh.
   Eigenvectors are used per q point and not stored, so large cells do
   not need memory of order N_q (3N)^2.

## Measurements

Si, Tersoff of the `qha` template, 2-atom primitive cell, supercell 4.

**ADP** at 300 K:

| mesh | U_iso (A^2) | half-mesh change |
|---|---|---|
| 6^3 | 0.004519 | 11.9 % |
| 12^3 | 0.004844 | 6.7 % |
| 16^3 | 0.004928 | 5.1 % |
| 20^3 | 0.004979 | 4.1 % |

- U(n) = U_inf - c / n through 16^3 and 20^3 gives U_inf = 0.00518 A^2,
  so U(20^3) is 3.9 % low.  The half-mesh change estimates this well.
- U_iso is 0.00211 A^2 at 0 K (12^3), the zero-point motion.
- The default mesh is warned about for Si.  The warning is correct, but
  converging U to 2 % needs about 40^3.  A Richardson estimate
  2 U(n) - U(n/2) would come nearly free from the same two meshes; it
  is not reported (not agreed), and is a possible follow-up.
- phonopy 4.1.0 (same force function, supercell and displacement,
  Gamma-centred 6^3 and 12^3, no mesh symmetry, freq_min 1e-3 THz):
  largest relative difference of U 3.6e-5 and 3.7e-5.
- Experiment, information only: B about 0.46 A^2 for Si at room
  temperature (recalled, UNCERTAIN).  The extrapolated Tersoff value is
  B = 0.41 A^2.

**Two-phonon DOS** at 300 K (20^3, sigma 5 cm^-1, 4 s):
- Overtone band of 2TA at 316-338 cm^-1, and 2TO at 1032 cm^-1 (twice the
  536 cm^-1 F2g; the largest one-phonon frequency is 536.0 cm^-1).
- Combination maxima at 617 and 673 cm^-1.
- Peaks below about 100 cm^-1 come from the discrete acoustic sampling
  of the mesh with the thermal weights; they shrink with the mesh.
- Experiment, information only: second-order Raman of Si shows 2TA near
  300 cm^-1 and 2TO near 960-980 cm^-1.  Tersoff's optical branch is
  about 3 % high (536 against 520 cm^-1).

## Tests (tests/test_two_phonon_adp.py)

- **Two-phonon DOS.**
  - The overtone, combination and difference columns equal a brute-force
    sum over (q, nu, nu') with the same weights (rel 1e-4).
  - At 0 K the total integrates to the number of pairs per q point
    (rel 1e-3).
- **ADP.**
  - Diamond U is isotropic and equal on both sites.
  - It is linear in T at high T, with U(0) > 0, and B = 8 pi^2 U_iso.
- **phonopy oracle.**  U within rel 2e-4 (measured 3.6e-5).
- **CLI.**
  - Both files and the JSON entries.
  - The half-mesh warning on a 2^3 mesh.
  - Unknown keys are refused.

## Self-critique

| value | source | confidence |
|---|---|---|
| U formula, (2n + 1) / w with Re[e e^+] | standard harmonic result; phonopy's thermal displacement matrices agree to 4e-5 | > 95 % |
| (q, -q) pairs only | photon momentum << zone size (ADR-0046) | > 95 % |
| weights (n + 1)(n' + 1) (sum), n (n' + 1) (difference) | Stokes second-order processes, emission of both / absorption of one | ~90 % |
| 1/n convergence of U | the Gamma cell left out, where kT / (M w^2) ~ 1 / q^2 is integrable; seen in the table | ~90 % |
| 2 % warning threshold | the user's choice | convention |
| Si B 0.46 A^2, 2TA ~300 / 2TO ~970 cm^-1 | recalled textbook / Temple and Hathaway, PRB 7, 3685 (1973) | UNCERTAIN (~75 %); information only |

## Consequences

- ADR-0046 is done except S2 (VASP finite differences and the BPM fit),
  which the user lowered (ADR-0050).
- Possible follow-ups:
  - a Richardson-extrapolated U;
  - intensities of second-order Raman.  The MD Raman of ADR-0058 already
    contains them for a given BPM.
