"""Raman-active Gamma modes from MD velocities (ADR-0050 decision 15,
ADR-0057): the power spectrum of every Gamma normal-coordinate velocity,
summed over each degenerate set, and a damped-line fit of its peak.

Perfect crystal: with the mass-weighted Gamma eigenvectors e_m of the unit
cell tiled onto the MD cell (site of every atom by position),

    Qdot_m(t) = sum_k sqrt(m_k) e_m(b_k) . v_k(t) / sqrt(N_c),

so that <Qdot_m^2> = kT at equipartition.  The density of a set s,
S_s(f) = sum_{m in s} PSD(Qdot_m) / kT, integrates to its degeneracy, and
its peak gives the frequency and width of those modes at the temperature
of the run.  Which sets are Raman active comes from the characters of the
eigenvectors under the unit cell's space group (ADR-0049 decision 4), so a
conventional cell's folded zone-boundary modes come out inactive.  Every
optical set is fitted; the Raman-active ones are marked.  No Raman tensor
weighs the spectra (that is P6, MD Raman).

Alloy (the atoms are not of the unit cell's species): eigenvectors of the
virtual crystal are not defined, so the q = 0 SED (sed.py) stands in for
the spectrum, labelled ``raman_weighted: false`` and ``proxy: true``; its
peaks are fitted together.
"""

from __future__ import annotations

import warnings

import numpy as np

from . import charges as ch
from . import modes as md
from . import sed as sd

THZ_TO_CM = 33.35640951981521  # cm^-1 per THz (1e12 / c)
DEGENERACY_THZ = 0.1 / THZ_TO_CM  # ADR-0049: 0.1 cm^-1
# each set's peak is searched within this fraction of its harmonic frequency
BAND = 0.25


def _activity(rc, lat_u, sym_u, frac_u, cell_m, e, sets, log):
    """n_raman / n_ir per set from the characters, or None (no spglib / off)."""
    if rc["activity"] is False:
        return None
    try:
        from ..solvers.raman import activities
        from ..solvers.symmetry import spglib_operations

        ops = spglib_operations(
            lat_u, frac_u @ lat_u, list(sym_u), cell_m, rc["symprec"]
        )
    except ImportError:
        if rc["activity"] is True:
            raise ValueError(
                "raman.activity: true needs spglib (pip install akitsushima[symmetry])"
            ) from None
        log(
            "[raman] spglib not installed: every optical set is fitted, activity unknown"
        )
        return None
    E = e.reshape(len(e), -1).T  # columns = mode vectors (3n,)
    act = activities(ops, E, sets)
    if act["max_deviation"] > 0.1:
        warnings.warn(
            f"raman activity: a multiplicity deviates from an integer by "
            f"{act['max_deviation']:.2f} (split degenerate set, or a cell that is not "
            "symmetric to symprec)",
            stacklevel=3,
        )
    log(f"[raman] activity from {ops.symbol} ({ops.number}), {ops.n_ops} operations")
    return act


def setup(rc: dict, symbols, masses, frac_mean, lattice, log=print) -> dict:
    """Projection of the MD cell onto the unit cell's Gamma modes (or the proxy)."""
    lat_u0, sym_u, frac_u = ch.read_poscar(rc["unit_cell"])
    S = sd._smatrix(rc["supercell"])
    site, _ = sd.map_cells(
        frac_mean, lattice, frac_u, lat_u0, S, rc["map_tolerance"]
    )
    n_sites = len(frac_u)
    n_cells = len(symbols) // n_sites
    proxy = any(symbols[i] != sym_u[site[i]] for i in range(len(symbols)))
    m = np.asarray(masses, float)
    if proxy:
        log(
            "[raman] the atoms are not of the unit cell's species (alloy on a reference "
            "lattice): the q = 0 SED stands in, not Raman-weighted"
        )
        return {
            "proxy": True,
            "site": site,
            "n_sites": n_sites,
            "n_cells": n_cells,
            "sqm": np.sqrt(m),
        }
    if rc["modes_file"] is None:
        raise ValueError(
            "raman needs the Gamma eigenvectors of the unit cell: give a potential: block "
            "(computed with it) or raman.modes_file (.npz: frequencies_THz, eigenvectors)"
        )
    f, e = md.read_modes_file(rc["modes_file"])
    if e.shape[1] != n_sites:
        raise ValueError(
            f"raman.modes_file: {e.shape[1]} sites in the eigenvectors, {n_sites} in "
            f"the unit cell {rc['unit_cell']}"
        )
    sets = [np.sort(g) for g in _sets(f)]
    acoustic = set(np.argsort(np.abs(f))[:3].tolist())
    mass_of = {s: mm for s, mm in zip(symbols, m)}
    cell_m = np.array([mass_of[s] for s in sym_u])
    lat_u = np.linalg.inv(S) @ lattice
    act = _activity(rc, lat_u, sym_u, frac_u, cell_m, e, sets, log)
    rows, cols = [], []
    for k, idx in enumerate(sets):
        if acoustic & set(idx.tolist()):
            continue
        row = {
            "set": k + 1,
            "modes": (idx + 1).tolist(),
            "degeneracy": len(idx),
            "harmonic_THz": float(np.mean(f[idx])),
        }
        if act is not None:
            row["n_raman"] = float(act["n_raman"][k])
            row["n_ir"] = float(act["n_ir"][k])
            row["raman_active"] = bool(round(row["n_raman"]) > 0)
            row["ir_active"] = bool(round(row["n_ir"]) > 0)
        else:
            row["raman_active"] = None
        rows.append(row)
        cols.append(idx)
    # Qdot = v . W, W (N, 3, n_modes)
    W = np.transpose(e[:, site, :] * np.sqrt(m)[None, :, None], (1, 2, 0)) / np.sqrt(
        n_cells
    )
    R = np.zeros((len(f), len(rows)))
    for j, idx in enumerate(cols):
        R[idx, j] = 1.0
    n_act = sum(1 for r in rows if r["raman_active"])
    log(
        f"[raman] {len(rows)} optical Gamma set(s) of {rc['unit_cell']}"
        + (f", {n_act} Raman active" if act is not None else "")
    )
    return {"proxy": False, "W": W, "R": R, "rows": rows}


def _sets(f):
    order = np.argsort(f)
    out, cur = [], [order[0]]
    for i in order[1:]:
        if f[i] - f[cur[-1]] <= DEGENERACY_THZ:
            cur.append(i)
        else:
            out.append(np.array(cur))
            cur = [i]
    out.append(np.array(cur))
    return out


def channels(ctx: dict, v: np.ndarray) -> np.ndarray:
    """Per-frame channels for the Welch estimator: Qdot (k, n_modes), or the
    per-site sums sqrt(m) v of the q = 0 SED (k, n_sites, 3)."""
    if ctx["proxy"]:
        vw = v * ctx["sqm"][None, :, None]
        out = np.zeros((len(v), ctx["n_sites"], 3))
        for b in range(ctx["n_sites"]):
            out[:, b] = vw[:, ctx["site"] == b].sum(axis=1)
        return out
    return np.einsum("kna,nam->km", v, ctx["W"])


def reducer(ctx: dict):
    if ctx["proxy"]:
        return lambda p: p.sum(axis=(1, 2))[:, None]
    return lambda p: p @ ctx["R"]


def results(ctx, f, d, e, kt, dt_fs, n_seg, window, prominence):
    """Densities (modes per THz) and fits; returns (summary, density, error)."""
    if ctx["proxy"]:
        scale = 1.0 / (ctx["n_cells"] * kt)
        y, ye = d[:, 0] * scale, e[:, 0] * scale
        peaks = sd.fit_peaks(
            f, y, ye, dt_fs, n_seg, window, 3 * ctx["n_sites"], prominence
        )
        sets = [
            {
                "set": j + 1,
                "harmonic_THz": None,
                "degeneracy": None,
                "raman_active": None,
                **p,
            }
            for j, p in enumerate(peaks)
        ]
        return (
            {"proxy": True, "raman_weighted": False, "sets": sets},
            y[:, None],
            ye[:, None],
        )
    y, ye = d / kt, e / kt
    out = []
    for j, row in enumerate(ctx["rows"]):
        h = row["harmonic_THz"]
        pk = sd.fit_peaks(
            f,
            y[:, j],
            ye[:, j],
            dt_fs,
            n_seg,
            window,
            1,
            prominence,
            band=(h * (1 - BAND), h * (1 + BAND)),
        )
        fit = dict(pk[0]) if pk else {"f0": None}
        if fit["f0"] is not None:
            fit["shift_rel"] = fit["f0"] / h - 1.0
        out.append({**row, **fit})
    return {"proxy": False, "raman_weighted": False, "sets": out}, y, ye
