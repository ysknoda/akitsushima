"""Synthetic harmonic crystal for `akitsushima mdspec` (ADR-0054 D5).

Writes, into the output directory, a trajectory whose answer is known
exactly, so that every mdspec estimator and option can be tried without
running MD:

  XDATCAR        pure Gamma-point motion of a 2x1x1 rock-salt-like supercell
                 (Mg2O4 cell of the unit Mg O O), the optical modes with
                 frequencies FREQ and energies ENERGY (in kT, deliberately
                 far from equipartition)
  forces.npy     the exact harmonic forces at every frame (eV/A)
  modes.npz      the Gamma frequencies and mass-weighted eigenvectors;
                 --rotate mixes pairs of them, so the given "harmonic" modes
                 differ from the true ones (try modes.basis: effective)
  POSCAR_unit    the unit cell the modes belong to
  exact.json     the exact static Delta eps of each diagonal component

Usage:
    python harmonic_crystal.py [--out DIR] [--frames N] [--rotate]
    akitsushima mdspec mdspec.yaml          (mdspec.yaml next to the files)

No trajectory data is kept in git: run the script.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import constants as sc

AMU, ANGSTROM, KB, E = sc.atomic_mass, 1e-10, sc.k, sc.e
UNIT = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5]])  # Mg, O, O
SPECIES, CHARGES = ["Mg", "O", "O"], np.array([2.0, -1.0, -1.0])
MASS = {"Mg": 24.305, "O": 15.999}  # standard atomic weights (akitsushima's table)
FREQ = np.array([4.0, 5.5, 7.0, 8.5, 10.0, 12.0])  # optical modes, THz
ENERGY = np.array([0.3, 2.5, 1.0, 0.5, 1.8, 0.7])  # mode energies in kT


def write_xdatcar(path, frac, lattice, comment="akitsushima synthetic"):
    """VASP 5 XDATCAR of a fixed cell, species Mg O with counts 2 4."""
    with open(path, "w") as fh:
        fh.write(f"{comment}\n1.0\n")
        fh.writelines(" ".join(f"{x:.10f}" for x in row) + "\n" for row in lattice)
        fh.write("Mg O\n2 4\n")
        for i, fr in enumerate(frac, start=1):
            fh.write(f"Direct configuration= {i:7d}\n")
            fh.writelines(" ".join(f"{x:.10f}" for x in r) + "\n" for r in fr)


def build(
    out: Path, n_frames=40000, dt_fs=1.0, a=4.0, temperature=300.0, seed=4, rotate=False
):
    """Write the files; return the exact static Delta eps (xx, yy, zz)."""
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    m = np.array([MASS[s] for s in SPECIES])
    sq = np.repeat(np.sqrt(m), 3)
    acoustic = np.array(
        [
            [sq[3 * s + i] * (i == b) for s in range(3) for i in range(3)]
            for b in range(3)
        ]
    )
    acoustic /= np.linalg.norm(acoustic, axis=1)[:, None]
    basis, _ = np.linalg.qr(np.vstack([acoustic, rng.normal(size=(6, 9))]).T)
    e = basis.T.reshape(9, 3, 3)  # the first three are translations
    nc = 2
    t = np.arange(1, n_frames + 1) * dt_fs * 1e-15
    w = 2 * np.pi * FREQ * 1e12
    amp = np.sqrt(2 * ENERGY * KB * temperature) / w / (np.sqrt(AMU) * ANGSTROM)
    q = amp[None] * np.cos(w[None] * t[:, None] + rng.uniform(0, 2 * np.pi, 6)[None])
    u_unit = (
        np.einsum("tm,msi->tsi", q, e[3:]) / np.sqrt(m)[None, :, None] / np.sqrt(nc)
    )
    lattice = np.diag([2 * a, a, a])
    cells = [np.zeros(3), np.array([1.0, 0, 0])]
    sites = np.array([(UNIT[s] + c) * a for c in cells for s in range(3)])
    order = [0, 3, 1, 2, 4, 5]  # Mg, Mg, O, O, O, O
    disp = np.concatenate([u_unit, u_unit], axis=1)
    f_unit = (
        -np.einsum("tm,msi->tsi", q * w[None] ** 2, e[3:]) * np.sqrt(m)[None, :, None]
    )
    f_unit *= AMU * ANGSTROM**2 / E / np.sqrt(nc)
    np.save(out / "forces.npy", np.concatenate([f_unit, f_unit], axis=1)[:, order])
    pos = (sites[None] + disp)[:, order]
    write_xdatcar(out / "XDATCAR", (pos @ np.linalg.inv(lattice)) % 1.0, lattice)
    (out / "POSCAR_unit").write_text(
        f"unit\n1.0\n{a} 0 0\n0 {a} 0\n0 0 {a}\nMg O\n1 2\nDirect\n"
        + "".join(f"{x} {y} {z}\n" for x, y, z in UNIT)
    )
    e_out = e.copy()
    if rotate:  # mix pairs of optical modes by 0.5 rad
        c, s = np.cos(0.5), np.sin(0.5)
        for i, j in ((3, 4), (5, 6), (7, 8)):
            x, y = e[i].copy(), e[j].copy()
            e_out[i], e_out[j] = c * x + s * y, -s * x + c * y
    np.savez(
        out / "modes.npz",
        frequencies_THz=np.concatenate([[0.0, 0.0, 0.0], FREQ]),
        eigenvectors=e_out,
    )
    p = np.sqrt(nc) * np.einsum("s,msa->am", CHARGES, e[3:] / np.sqrt(m)[None, :, None])
    vol = abs(np.linalg.det(lattice)) * ANGSTROM**3
    d_eps = (p**2 / (w**2 * AMU)[None]).sum(axis=1) * E**2 / (sc.epsilon_0 * vol)
    (out / "exact.json").write_text(
        json.dumps({"d_eps_static_diag": d_eps.tolist()}, indent=1)
    )
    return d_eps


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=".", help="output directory (default: here)")
    ap.add_argument(
        "--frames", type=int, default=40000, help="frames of 1 fs (default 40000)"
    )
    ap.add_argument("--rotate", action="store_true", help="write rotated (wrong) modes")
    args = ap.parse_args()
    d = build(Path(args.out), n_frames=args.frames, rotate=args.rotate)
    print(
        f"wrote {args.out}: exact Delta eps_s (xx, yy, zz) = {np.round(d, 4).tolist()}"
    )


if __name__ == "__main__":
    main()
