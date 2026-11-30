"""Synthetic harmonic wurtzite AlN for the `akitsushima mdspec` MD Raman
spectrum (ADR-0058).

Writes, into the output directory, a trajectory whose Raman spectrum is
known from the harmonic `raman` command (ADR-0049): the 4-atom wurtzite
cell of the AlN Tersoff potential of akitsushima's tests (u and c/a moved
off the ideal tetrahedron, as in tests/test_raman.py, so that A1 and E1
separate), replicated 2x2x2, moving in its Gamma optical modes only.  Every
mode has the energy kT; the two partners of a degenerate pair are a
quarter period apart, so their cross terms vanish over whole periods.

  traj.extxyz    positions and exact velocities (A/fs)
  harmonic.json  frequencies, activity, I_par, I_perp and rho of every
                 optical Gamma set from solvers.raman.raman_modes with the
                 same BPM (BONDS below)

Usage:
    python harmonic_raman.py [--out DIR] [--frames N] [--dt FS] [--temperature K]
    akitsushima mdspec raman_md.yaml          (raman_md.yaml next to the files)
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
from scipy import constants as sc

# AlN Tersoff: the example/AlN parameter set of akitsushima's tests
# (tests/test_phonon_regressions._ALN), copied so the example stands alone
_COMMON = {"A": 1258.567263, "B": 453.228512, "lambda1": 2.434869,
           "lambda2": 1.717680, "R": 2.55, "D": 0.15}
POTENTIAL = {
    "type": "Tersoff",
    "species": ["Al", "N"],
    "params": [
        dict(i="Al", j="N", k="N", beta=2.133047e-6, n=0.598233, lambda3=1.186759,
             c=19110.741778, d=10.882090, h=-0.972662, **_COMMON),
        dict(i="N", j="Al", k="Al", beta=2.496023e-6, n=1.220882, lambda3=1.100709,
             c=27568.039128, d=8.292436, h=-0.816226, **_COMMON),
    ],
}
BONDS = {
    "Al-N": {
        "r_cut": 2.3,
        "r0": 1.9,
        "alpha_diff": 1.0,
        "d_alpha_l": 2.0,
        "d_alpha_p": 0.6,
    }
}
A, C, U = 3.381244, 5.45, 0.382
FRAC = np.array(
    [[1 / 3, 2 / 3, 0], [2 / 3, 1 / 3, 0.5], [1 / 3, 2 / 3, U], [2 / 3, 1 / 3, 0.5 + U]]
)
TYPES = ["Al", "Al", "N", "N"]
EV_TO_AMU_A2_FS2 = sc.e / (sc.atomic_mass * 1e-20 / 1e-30)
KB_EV = sc.k / sc.e
THZ_PER_CM = 1.0 / 33.35640951981521


def build(out, n_frames=4000, dt_fs=5.0, temperature=10.0, seed=2):
    """Write the files; return the harmonic sets (list of dicts)."""
    from akitsushima.cli.common import _cli_force_fn
    from akitsushima.solvers.phonon import PhononCalculator
    from akitsushima.solvers.raman import raman_modes
    from akitsushima.solvers.response import BondPolarizabilityModel
    from akitsushima.solvers.symmetry import spglib_operations

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lat = np.array([[A, 0, 0], [-A / 2, A * np.sqrt(3) / 2, 0], [0, 0, C]])
    pos = FRAC @ lat
    force_fn, _ = _cli_force_fn(POTENTIAL, "harmonic_raman")
    pc = PhononCalculator(lat, pos, TYPES, force_fn, supercell=[4, 4, 3])
    with contextlib.redirect_stdout(io.StringIO()):
        pc.compute_ifc(verbose=False)
    D = pc.build_dynamical_matrix(np.zeros(3))
    m = np.asarray(pc.masses, float)
    bpm = BondPolarizabilityModel(BONDS)
    ops = spglib_operations(lat, pos, TYPES, m)
    res = raman_modes(
        D,
        m,
        bpm.polarizability_derivative(lat, pos, TYPES),
        ops,
        temperature=temperature,
    )
    E, f_cm = res["eigenvectors"], res["frequencies_cm"]
    # MD cell: 2x2x2, cell-major order then grouped by species (Al block, N block)
    cells = np.array([[i, j, k] for i in range(2) for j in range(2) for k in range(2)])
    site = np.tile(np.arange(4), len(cells))
    order = np.argsort([0 if TYPES[s] == "Al" else 1 for s in site], kind="stable")
    site, cell = site[order], np.repeat(cells, 4, axis=0)[order]
    lat_sc = lat * 2.0
    cart0 = (FRAC[site] + cell) @ lat
    rng = np.random.default_rng(seed)
    kt = KB_EV * temperature * EV_TO_AMU_A2_FS2
    t = np.arange(n_frames) * dt_fs
    u = np.zeros((n_frames, len(site), 3))
    v = np.zeros_like(u)
    sets_out = []
    for s in res["sets"]:
        if s["acoustic"]:
            continue
        ph0 = rng.uniform(0, 2 * np.pi)
        for k, mode in enumerate(s["modes"]):
            w = 2 * np.pi * f_cm[mode] * THZ_PER_CM * 1e-3  # rad / fs
            amp = np.sqrt(2 * kt) / w
            ek = (
                E[:, mode].reshape(4, 3)[site]
                / np.sqrt(m[site])[:, None]
                / np.sqrt(len(cells))
            )
            ph = ph0 + 0.5 * np.pi * k  # partners a quarter period apart
            u += amp * np.cos(w * t + ph)[:, None, None] * ek[None]
            v -= amp * w * np.sin(w * t + ph)[:, None, None] * ek[None]
        sets_out.append(
            {
                "freq_THz": s["frequency_cm"] * THZ_PER_CM,
                "degeneracy": s["degeneracy"],
                "raman_active": s["raman_active"],
                "I_par": s["I_par"],
                "I_perp": s["I_perp"],
                "rho": s["rho"],
            }
        )
    p = cart0[None] + u
    flat = " ".join(f"{x:.8f}" for x in lat_sc.ravel())
    sym = [TYPES[s] for s in site]
    with open(out / "traj.extxyz", "w") as fh:
        for i in range(n_frames):
            fh.write(
                f'{len(sym)}\nLattice="{flat}" '
                'Properties=species:S:1:pos:R:3:velocities:R:3 pbc="T T T"\n'
            )
            fh.writelines(f"{sp} {a[0]:.8f} {a[1]:.8f} {a[2]:.8f} "
                    f"{b[0]:.10e} {b[1]:.10e} {b[2]:.10e}\n" for sp, a, b in zip(sym, p[i], v[i]))
    (out / "harmonic.json").write_text(
        json.dumps({"sets": sets_out, "bonds": BONDS}, indent=1)
    )
    return sets_out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=".")
    ap.add_argument("--frames", type=int, default=4000)
    ap.add_argument("--dt", type=float, default=5.0)
    ap.add_argument("--temperature", type=float, default=10.0)
    a = ap.parse_args()
    s = build(Path(a.out), a.frames, a.dt, a.temperature)
    print(f"wrote {a.out}: {sum(x['raman_active'] for x in s)} Raman-active sets")


if __name__ == "__main__":
    main()
