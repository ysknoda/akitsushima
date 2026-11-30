"""Force-based static Delta eps (ADR-0003 item 14, ADR-0009).

Atomic forces F_k are projected on the same Gamma modes as the positions,
    G_m = sum_k e_m,s(k) . F_k / sqrt(m_k N_c)           [eV / (A sqrt(amu))],
the generalised force conjugate to Q_m.  Per pair of Cartesian components
an effective harmonic matrix is fitted in the subspace of the modes that
carry M_a or M_b,
    D_eff = -<dG dQ^T> <dQ dQ^T>^-1   (symmetrised),
and Delta eps_ab = p_a D_eff^-1 p_b^T / (eps0 V).  It uses positions and
forces only: exact for a harmonic crystal whatever the mode energies,
includes the anharmonic renormalisation (TDEP-like, q = 0 only), and
needs no temperature.  Validated as the Tier 2a / 3a reference (ADR-0006).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .constants import AMU, ANGSTROM, E_CHARGE, EPS0

HEAD = "TOTAL-FORCE (eV/Angst)"


def iter_outcar_forces(path: str | Path, n_atoms: int):
    """Positions [A] and forces [eV/A] of every ionic step of a VASP OUTCAR, streamed."""
    with open(path, errors="replace") as fh:
        for ln in fh:
            if HEAD in ln:
                next(fh)
                a = np.array([next(fh).split()[:6] for _ in range(n_atoms)], dtype=float)
                yield a[:, :3], a[:, 3:]


def weights(w: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Force projection weights e_m,s(k) / sqrt(m_k N_c) = W / m_k, shape (n_atoms, 3, n_ir)."""
    return w / np.asarray(masses, float)[:, None, None]


def project_outcar(path, n_atoms: int, wg: np.ndarray, every: int, chunk: int = 2000):
    """Generalised forces (n_kept, n_ir) at steps every, 2 every, ... and the first kept positions."""
    out, buf, first, step = [], [], None, 0
    for pos, f in iter_outcar_forces(path, n_atoms):
        step += 1
        if step % every:
            continue
        if first is None:
            first = pos
        buf.append(f)
        if len(buf) == chunk:
            out.append(np.einsum("tki,kim->tm", np.array(buf), wg))
            buf = []
    if buf:
        out.append(np.einsum("tki,kim->tm", np.array(buf), wg))
    if not out:
        raise ValueError(f"{path}: no '{HEAD}' blocks")
    return np.concatenate(out), first


def project_npy(path, n_atoms: int, wg: np.ndarray, chunk: int = 2000) -> np.ndarray:
    """Generalised forces (n, n_ir) from an .npy of shape (n_frames, n_atoms, 3) in eV/A."""
    f = np.load(path, mmap_mode="r")
    if f.ndim != 3 or f.shape[1:] != (n_atoms, 3):
        raise ValueError(f"{path}: forces must have shape (n_frames, {n_atoms}, 3), got {f.shape}")
    return np.concatenate(
        [
            np.einsum("tki,kim->tm", np.asarray(f[i : i + chunk]), wg)
            for i in range(0, len(f), chunk)
        ]
    )


def check_alignment(path, pos_outcar: np.ndarray, cart_xdatcar: np.ndarray, lattice: np.ndarray):
    """Refuse forces whose first kept step does not hold the first trajectory frame."""
    d = (pos_outcar - cart_xdatcar) @ np.linalg.inv(lattice)
    d -= np.round(d)
    dev = float(np.abs(d @ lattice).max())
    if dev > 1e-3:
        raise ValueError(
            f"{path}: positions of the first kept force step differ from the first trajectory "
            f"frame by {dev:.3f} A (trajectory.frame_every = NBLOCK? same run?)"
        )


def d_eff(q: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Symmetrised effective force-constant matrix -<dG dQ^T> <dQ dQ^T>^-1 [eV / (amu A^2)]."""
    dq, dg = q - q.mean(axis=0), g - g.mean(axis=0)
    dm = -(dg.T @ dq) @ np.linalg.inv(dq.T @ dq)
    return 0.5 * (dm + dm.T)


def subspaces(p: np.ndarray, share: float = 1e-4) -> list[np.ndarray]:
    """Modes that carry M_a (|p_am|^2 above `share` of the component total), per component."""
    return [np.flatnonzero(p[a] ** 2 > share * max((p[a] ** 2).sum(), 1e-300)) for a in range(3)]


# A condition number of D_eff above this is warned (ADR-0054 B5): the
# eigenvalues are omega_m^2 of the modes in the fit, so 1e6 means a frequency
# ratio of 1000 inside one component's subspace -- a near-zero (rigid, acoustic
# or drifting) direction, not a lattice mode.
COND_WARN = 1.0e6


def static_tensor(
    q: np.ndarray, g: np.ndarray, p: np.ndarray, volume_a3: float, warn: bool = False
) -> np.ndarray:
    """Delta eps_ab = p_a D_eff^-1 p_b^T / (eps0 V), D_eff fitted on the modes of M_a and M_b.

    Restricting the fit per component keeps IR-silent near-degenerate modes out
    (SiC: folded X modes 0.15 THz from the TO, beat period longer than the run,
    biased an all-optical fit by 2 %; ADR-0006).

    Guard (ADR-0054 B5): a component whose D_eff has a non-positive eigenvalue
    (an unstable or unsampled direction: D_eff^-1 is meaningless there) is NaN,
    written as null; a condition number above COND_WARN is only warned.
    ``warn`` is False for the block estimates, so a run warns once.
    """
    import warnings

    pref = E_CHARGE * ANGSTROM**2 / (EPS0 * volume_a3 * ANGSTROM**3)  # e^2 A^2 / eV -> 1
    sub = subspaces(p)
    out = np.zeros((3, 3))
    lab = ("x", "y", "z")
    for a in range(3):
        for b in range(a, 3):
            modes = np.union1d(sub[a], sub[b])
            if len(modes) == 0:
                continue
            dm = d_eff(q[:, modes], g[:, modes])
            ev = np.linalg.eigvalsh(dm)
            comp = lab[a] + lab[b]
            if not ev[0] > 0:
                out[a, b] = out[b, a] = np.nan
                if warn:
                    warnings.warn(
                        f"force estimator, component {comp}: D_eff has a non-positive "
                        f"eigenvalue ({ev[0]:.3g} eV/(amu A^2), {len(modes)} modes); "
                        "eps_static_force of this component is null (ADR-0054 B5)",
                        stacklevel=2,
                    )
                continue
            if warn and ev[-1] / ev[0] > COND_WARN:
                warnings.warn(
                    f"force estimator, component {comp}: D_eff condition number "
                    f"{ev[-1] / ev[0]:.2g} > {COND_WARN:.0e} (a near-zero direction in the "
                    "fit; check rigid drift and the mode set, ADR-0054 B5)",
                    stacklevel=2,
                )
            out[a, b] = out[b, a] = p[a, modes] @ np.linalg.solve(dm, p[b, modes]) * pref
    return out


def d_eff_pooled(pairs) -> np.ndarray:
    """D_eff of several runs pooled: per-run means removed, covariances summed (ADR-0054 B2)."""
    a = b = 0.0
    for q, g in pairs:
        dq, dg = q - q.mean(axis=0), g - g.mean(axis=0)
        a = a + dg.T @ dq
        b = b + dq.T @ dq
    dm = -a @ np.linalg.inv(b)
    return 0.5 * (dm + dm.T)


def to_thz(d2: np.ndarray) -> np.ndarray:
    """Signed frequencies [THz] of D_eff eigenvalues [eV / (amu A^2)] (negative: unstable)."""
    d2 = np.asarray(d2, float) * E_CHARGE / (AMU * ANGSTROM**2)  # s^-2
    return np.sign(d2) * np.sqrt(np.abs(d2)) / (2 * np.pi * 1e12)


def frequencies(q: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Effective frequencies sqrt(D_eff,mm) [THz] over all given modes (negative: unstable)."""
    d2 = np.diag(d_eff(q, g)) * E_CHARGE / (AMU * ANGSTROM**2)  # s^-2
    return np.sign(d2) * np.sqrt(np.abs(d2)) / (2 * np.pi * 1e12)
