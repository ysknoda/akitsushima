"""Synthetic harmonic Si for the `akitsushima mdspec` VDOS and SED (ADR-0055).

Writes, into the output directory, a trajectory whose answer is known
exactly: the 64-atom 2x2x2 cell of diamond Si moving in the harmonic modes
of the Tersoff potential (Si(C) / T3, Tersoff, PRB 38, 9902 (1988),
lambda3 = 0: the parameters of akitsushima's qha template), every mode with
the energy kT and a random phase.

  traj.extxyz    positions and the exact velocities (A/fs)
  XDATCAR        the same positions only (velocities by forward differences)
  POSCAR_unit    the 8-atom conventional cell (sed.unit_cell)
  exact.npz      the harmonic frequencies [THz] at the eight commensurate q

Every commensurate q-point of the 2x2x2 cell is its own inverse, so the
dynamical matrix there is real and its modes are standing waves of one q:
the SED at each q holds exactly the modes of that q, and the area of every
peak is its degeneracy.

Usage:
    python harmonic_si.py [--out DIR] [--frames N] [--dt FS]
    akitsushima mdspec vdos_sed.yaml          (vdos_sed.yaml next to the files)

No trajectory data is kept in git: run the script.
"""

from __future__ import annotations

import argparse
import contextlib
import io
from pathlib import Path

import numpy as np
from scipy import constants as sc

TERSOFF_SI = {
    "A": 1830.8,
    "B": 471.18,
    "lambda1": 2.4799,
    "lambda2": 1.7322,
    "lambda3": 0.0,
    "beta": 1.1e-6,
    "n": 0.78734,
    "c": 100390.0,
    "d": 16.217,
    "h": -0.59825,
    "R": 2.85,
    "D": 0.15,
}
POTENTIAL = {"type": "Tersoff", "species": ["Si"], "params": TERSOFF_SI}
A0 = 5.432  # Angstrom, conventional cubic cell
MASS = 28.086  # amu, akitsushima's standard atomic weight
DIAMOND = np.array(
    [
        [0, 0, 0],
        [0, 0.5, 0.5],
        [0.5, 0, 0.5],
        [0.5, 0.5, 0],
        [0.25, 0.25, 0.25],
        [0.25, 0.75, 0.75],
        [0.75, 0.25, 0.75],
        [0.75, 0.75, 0.25],
    ]
)
# eV -> amu A^2 / fs^2
EV_TO_AMU_A2_FS2 = sc.e / (sc.atomic_mass * 1e-20 / 1e-30)
KB_EV = sc.k / sc.e


def build(out, n_frames=2000, dt_fs=10.0, temperature=300.0, seed=3):
    """Write the files; return the harmonic frequencies (8, 24) [THz] per commensurate q."""
    from akitsushima.cli.common import _cli_force_fn
    from akitsushima.io.poscar import write_poscar
    from akitsushima.solvers.phonon import _THZ_TO_CM, PhononCalculator

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lat_u = np.eye(3) * A0
    write_poscar(str(out / "POSCAR_unit"), lat_u, DIAMOND @ lat_u, ["Si"] * 8)
    cells = np.array([[i, j, k] for i in range(2) for j in range(2) for k in range(2)])
    lat = lat_u * 2.0
    site = np.tile(np.arange(8), 8)
    cell = np.repeat(cells, 8, axis=0)
    cart0 = (DIAMOND[site] + cell) @ lat_u
    n = len(cart0)
    force_fn, _ = _cli_force_fn(POTENTIAL, "harmonic_si")
    pc = PhononCalculator(
        lat_u,
        DIAMOND @ lat_u,
        ["Si"] * 8,
        force_fn,
        supercell=[2, 2, 2],
        masses=np.full(8, MASS),
    )
    with contextlib.redirect_stdout(io.StringIO()):
        pc.compute_ifc(verbose=False)
    rec = 2.0 * np.pi * np.linalg.inv(lat_u).T
    rng = np.random.default_rng(seed)
    kt = KB_EV * temperature * EV_TO_AMU_A2_FS2
    t = np.arange(n_frames) * dt_fs
    u = np.zeros((n_frames, n, 3))
    v = np.zeros((n_frames, n, 3))
    freqs = []
    for q in cells / 2.0:
        d = pc.build_dynamical_matrix(q @ rec).real
        lam, e = np.linalg.eigh(0.5 * (d + d.T))
        fq = pc._eig_to_freq(lam) / _THZ_TO_CM
        freqs.append(fq)
        wave = np.cos(2.0 * np.pi * cell @ q)  # +-1: a standing wave of this q
        for k in np.flatnonzero(fq > 0.5):  # the translations carry no energy
            w = 2.0 * np.pi * fq[k] * 1e-3  # rad / fs
            amp = np.sqrt(2.0 * kt) / w  # sqrt(amu) A, energy kT
            ek = (
                e[:, k].reshape(8, 3)[site] * wave[:, None] / np.sqrt(MASS * len(cells))
            )
            ph = rng.uniform(0.0, 2.0 * np.pi)
            u += amp * np.cos(w * t + ph)[:, None, None] * ek[None]
            v -= amp * w * np.sin(w * t + ph)[:, None, None] * ek[None]
    pos = cart0[None] + u
    flat = " ".join(f"{x:.8f}" for x in lat.ravel())
    with open(out / "traj.extxyz", "w") as fh:
        for i in range(n_frames):
            fh.write(
                f'{n}\nLattice="{flat}" Properties=species:S:1:pos:R:3:velocities:R:3 '
                'pbc="T T T"\n'
            )
            np.savetxt(
                fh,
                np.column_stack([pos[i], v[i]]),
                fmt="Si %.8f %.8f %.8f %.10e %.10e %.10e",
            )
    frac = pos @ np.linalg.inv(lat)
    frac -= np.floor(frac)
    with open(out / "XDATCAR", "w") as fh:
        fh.write("akitsushima synthetic harmonic Si\n1.0\n")
        fh.writelines(" ".join(f"{x:.10f}" for x in row) + "\n" for row in lat)
        fh.write(f"Si\n{n}\n")
        for i in range(n_frames):
            fh.write(f"Direct configuration= {i + 1:7d}\n")
            np.savetxt(fh, frac[i], fmt="%.10f")
    freqs = np.array(freqs)
    np.savez(out / "exact.npz", q=cells / 2.0, freq_thz=freqs)
    return freqs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=".", help="output directory (default: here)")
    ap.add_argument("--frames", type=int, default=2000, help="frames (default 2000)")
    ap.add_argument(
        "--dt", type=float, default=10.0, help="time between frames, fs (default 10)"
    )
    args = ap.parse_args()
    f = build(Path(args.out), n_frames=args.frames, dt_fs=args.dt)
    print(f"wrote {args.out}: harmonic frequencies up to {f.max():.3f} THz")


if __name__ == "__main__":
    main()
