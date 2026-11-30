"""MD Raman spectrum from the bond polarisability model (ADR-0050 decisions
6 and 15, ADR-0058).

alpha(t) of every frame is the BPM sum (solvers.response.BondPolarizabilityModel,
Umari, Pasquarello and Dal Corso, PRB 63, 094305 (2001)) over a FIXED bond
list: the bonded pairs (with their periodic image) are found once, at the
mean positions of the first frames, with the model's r_cut; afterwards each
frame only recomputes their bond vectors from the unwrapped positions.  A
bond therefore never appears or disappears, so alpha(t) is continuous (the
sharp r_cut of the harmonic BPM would make it jump); the price is that a
system whose bonds break (liquid, diffusion) is outside the method, and a
bond stretched past r_cut by more than BOND_STRETCH_WARN is warned.

Spectra (one-sided Welch densities of the segment-detrended components):

    S_a(f)     of a = tr(alpha) / 3,
    S_g(f)     = 3/2 sum_ab S(beta_ab), beta = alpha - a I   (anisotropy),
    I_par      = 45 S_a + 4 S_g,   I_perp = 3 S_g,   powder = I_par + I_perp,
    I_geometry = S(e_s . alpha . e_i)

(the powder invariants of ADR-0049 decision 5, now as spectra).

Quantum correction ("harmonic", the user's choice of 2026-11-30): the
classical density of a mode with Raman tensor R is R^2 kT / omega^2 per
unit normal coordinate; multiplying by x (n + 1), x = h f / kT, gives
R^2 (n + 1) h / omega, i.e. the Stokes intensity (n + 1) / omega of the
harmonic `raman` command (ADR-0049), up to a constant.  Anti-Stokes uses
x n; `laser_nm` adds (f_L -+ f)^4.  `quantum_correction: none` keeps the
classical density.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy import constants as sc

from ..solvers.response import BondPolarizabilityModel, polarizability_from_config
from . import vdos as vd

BOND_STRETCH_WARN = 1.10  # bond longer than this times its r_cut: topology suspect
H_OVER_KB_K_PER_THZ = sc.h * 1e12 / sc.k  # 0.04799 K per THz


def setup(rs: dict, symbols, cart_mean, lattice, log=print) -> dict:
    """Fixed bond list (i, j, image shift, parameters) from the mean positions."""
    model = polarizability_from_config(rs["polarizability"])
    i, j, R, p = model._bonds(lattice, cart_mean, list(symbols))
    keep = i < j  # each unordered bond once; i == j (own image) is constant
    i, j, R, p = i[keep], j[keep], R[keep], p[keep]
    if not len(i):
        raise ValueError("raman_spectrum: no bonds within r_cut at the mean positions")
    shift = R - (cart_mean[j] - cart_mean[i])
    rcut = np.array(
        [
            model.bonds[tuple(sorted((symbols[a], symbols[b])))].r_cut
            for a, b in zip(i, j)
        ]
    )
    missing = sorted({s for s in symbols} - {s for k in model.bonds for s in k})
    if missing:
        warnings.warn(
            f"raman_spectrum: species {missing} are in no BPM bond pair (they add nothing "
            "to alpha)",
            stacklevel=3,
        )
    log(
        f"[raman_spectrum] {len(i)} bonds fixed at the mean positions (BPM, "
        f"{len(model.bonds)} pair type(s))"
    )
    h = np.asarray(lattice, float)
    return {"i": i, "j": j, "shift": shift, "p": p, "rcut": rcut, "max_stretch": 0.0,
            "R_ref": R, "h": h, "hinv": np.linalg.inv(h)}


def alpha(ctx: dict, cart: np.ndarray) -> np.ndarray:
    """alpha (k, 3, 3) [A^3] of frames of unwrapped Cartesian positions (k, N, 3)."""
    R = cart[:, ctx["j"]] - cart[:, ctx["i"]] + ctx["shift"][None]
    # each run is unwrapped from its own first frame: bring every bond back to
    # the image of its reference vector (bonds move far less than half a cell)
    d = (R - ctx["R_ref"][None]) @ ctx["hinv"]
    R = R - np.round(d) @ ctx["h"]
    r, n, abar, _, D, _ = BondPolarizabilityModel._bond_terms(
        R.reshape(-1, 3), np.tile(ctx["p"], (len(cart), 1))
    )
    k, nb = R.shape[:2]
    ctx["max_stretch"] = max(
        ctx["max_stretch"], float((r.reshape(k, nb) / ctx["rcut"]).max())
    )
    nn = np.einsum("ba,bc->bac", n, n).reshape(k, nb, 3, 3)
    I = np.eye(3)
    a = abar.reshape(k, nb)[:, :, None, None] * I + D.reshape(k, nb)[
        :, :, None, None
    ] * (nn - I / 3.0)
    return a.sum(axis=1)


def channels(alpha_t: np.ndarray, geometries) -> np.ndarray:
    """(k, 7 + n_geo): a, beta xx yy zz xy xz yz, then e_s . alpha . e_i per geometry."""
    a = np.trace(alpha_t, axis1=1, axis2=2) / 3.0
    b = alpha_t - a[:, None, None] * np.eye(3)
    cols = [a, b[:, 0, 0], b[:, 1, 1], b[:, 2, 2], b[:, 0, 1], b[:, 0, 2], b[:, 1, 2]]
    for g in geometries:
        cols.append(np.einsum("a,kab,b->k", g["scattered"], alpha_t, g["incident"]))
    return np.column_stack(cols)


def reduce(p: np.ndarray) -> np.ndarray:
    """Per-channel densities -> (n_bins, 3 + n_geo): par, perp, powder, geometries."""
    s_a = p[:, 0]
    s_g = 1.5 * (p[:, 1] + p[:, 2] + p[:, 3] + 2.0 * (p[:, 4] + p[:, 5] + p[:, 6]))
    par, perp = 45.0 * s_a + 4.0 * s_g, 3.0 * s_g
    return np.column_stack([par, perp, par + perp, p[:, 7:]])


def correction(f_thz, temperature, kind="harmonic", laser_nm=None, anti_stokes=False):
    """Factor turning the classical density into the Stokes (anti-Stokes) intensity."""
    f = np.asarray(f_thz, float)
    if kind == "none":
        c = np.ones_like(f)
    else:
        x = H_OVER_KB_K_PER_THZ * f / temperature
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            n = 1.0 / np.expm1(x)
            c = np.where(x > 0, x * (n if anti_stokes else n + 1.0), 1.0)
    if laser_nm:
        fl = sc.c / (float(laser_nm) * 1e-9) / 1e12  # THz
        c = c * (fl + f if anti_stokes else fl - f) ** 4 / fl**4
    return c


def unit_vector(v, name):
    v = np.asarray(v, float)
    nv = np.linalg.norm(v)
    if v.shape != (3,) or nv == 0:
        raise ValueError(
            f"raman_spectrum.geometries[{name}]: a non-zero 3-vector is needed"
        )
    return v / nv


def geometries(rs: dict, lattice) -> list:
    out = []
    for g in rs["geometries"] or []:
        vi, vs = np.asarray(g["incident"], float), np.asarray(g["scattered"], float)
        if str(g.get("basis", "cartesian")).lower() == "lattice":
            vi, vs = vi @ lattice, vs @ lattice
        out.append(
            {
                "name": str(g["name"]),
                "incident": unit_vector(vi, g["name"]),
                "scattered": unit_vector(vs, g["name"]),
            }
        )
    return out


def peaks(f, cls, temperature, rsc, err_cls, dt_fs, n_seg, names):
    """Peaks of the MD Raman spectrum.

    Positions and widths: damped-line fits (sed.fit_peaks) of the classical
    powder density.  Intensities: with those line shapes fixed, every
    column (par, perp, powder, geometries) is a non-negative sum of the lines,
    solved by NNLS, so that overlapping peaks do not leak into each other;
    the classical area of each line times the correction at its centre is
    its intensity.  rho = I_perp / I_par per peak.
    """
    from scipy.optimize import nnls

    from . import sed as sd

    cls = np.asarray(cls, float)
    pk = sd.fit_peaks(f, cls[:, 2], err_cls, dt_fs, n_seg, rsc["window"], 50,
                      rsc["prominence"])
    if not pk:
        return []
    u = vd.lag_product(vd.taper(rsc["window"], n_seg))
    L = np.column_stack([vd.lines_density(p["f0"], p["fwhm"], 1.0, dt_fs, u) for p in pk])
    sel = np.arange(len(f)) >= sd.LOW_BINS
    c0 = correction([p["f0"] for p in pk], temperature, rsc["quantum_correction"],
                    rsc["laser_nm"], rsc["anti_stokes"])
    areas = np.array([nnls(L[sel], cls[sel, k])[0] for k in range(cls.shape[1])]).T
    out = []
    for j, p in enumerate(pk):
        row = {k: p[k] for k in ("f0", "f0_err", "fwhm", "fwhm_err", "tau_ps",
                                 "resolution_limited")}
        row["intensity"] = {nm: float(areas[j, k] * c0[j]) for k, nm in enumerate(names)}
        par, perp = row["intensity"]["powder_par"], row["intensity"]["powder_perp"]
        row["rho"] = float(perp / par) if par > 0 else None
        out.append(row)
    top = max(r["intensity"]["powder"] for r in out)
    for r in out:
        r["powder_relative"] = r["intensity"]["powder"] / top if top > 0 else None
    return out
