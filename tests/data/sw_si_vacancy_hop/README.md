# SW Si vacancy hop, 63 atoms (ADR-0003 T5, ADR-0065)

Copied on 2026-12-03 from the run of `example/neb/check_neb_tsa.py` of
2026-12-02 16:51 (the ADR-0067 check; `example/` is not tracked by git,
and its outputs are rewritten whenever the script runs again).

| file | origin |
|---|---|
| `POSCAR_IS` | `relax_IS/POSCAR_relaxed`: fixed-cell relaxed initial state |
| `POSCAR_FS` | `relax_FS/POSCAR_relaxed`: fixed-cell relaxed final state |
| `POSCAR_TS_check` | `neb_output/POSCAR_TS`: CI-NEB saddle, 7 images, fmax 1e-3 eV/A |

Stillinger-Weber Si (PRB 31, 5262 (1985)): epsilon 2.1682 eV, sigma 2.0951 A,
a 1.8, lambda 21.0, gamma 1.2, A 7.049556, B 0.6022246, p 4, q 0,
cos(theta0) -1/3.

The script's independent Hessians (its own finite differences, Si mass
28.0855) gave for `POSCAR_TS_check` against `POSCAR_IS`: Vineyard
prefactor 7.5535365e13 Hz, imaginary frequency -178.553 cm^-1
(`check_neb_tsa.json`).  Its earlier run (saddle at fmax 0.01, before
2026-12-02) gave 6.892e13 Hz and -178.10 cm^-1.
