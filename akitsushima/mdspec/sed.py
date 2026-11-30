"""Spectral energy density without eigenvectors (ADR-0050 decision 14,
ADR-0055): q-points commensurate with the MD supercell, the cell / site
index of every atom, and Lorentzian (damped-line) fits of the peaks.

SED (Thomas, Turney, Iutzi, Amon, McGaughey, PRB 81, 081411(R) (2010),
their Phi without eigenvectors), with the mass inside the cell sum so that
an alloy on a reference lattice is covered:

    Phi(q, f) = 1 / (N_c kT) sum_{b, a} | FT_t sum_l sqrt(m_lb) v_a(l, b; t) exp(2 pi i q . n_l) |^2

q in reduced coordinates of the unit-cell reciprocal lattice, n_l the
integer cell index, b the unit-cell site and a the Cartesian component.
kT is the mean kinetic energy per degree of freedom of the same velocities,
so that the sum of int Phi df over the N_c commensurate q is the number of
degrees of freedom (3N - 3, the centre-of-mass motion removed): Phi is a
density of modes per frequency at each q, integrating to about 3 n_b, and
the area of a peak is about its degeneracy.  The phase convention (cell
origin or atom position) does not matter, because the site sum is outside
the modulus.
"""

from __future__ import annotations

import warnings

import numpy as np

from ..io.outcar_dielectric import map_to_unit_cell, rigid_shift
from . import vdos as vd

COMMENSURATE_TOL = 1e-6
# peaks smaller than this fraction of the largest at the same q are not fitted
DEFAULT_PROMINENCE = 0.05
# bins at the bottom of the band left out of the peak search and the fits
LOW_BINS = 2


def _smatrix(supercell) -> np.ndarray:
    s = np.asarray(supercell, float)
    return np.diag(s) if s.ndim == 1 else s


def is_commensurate(q, supercell) -> bool:
    """True when q (reduced, unit-cell reciprocal) is a q-point of the supercell: S q integer."""
    x = _smatrix(supercell) @ np.asarray(q, float)
    return bool(np.all(np.abs(x - np.round(x)) < COMMENSURATE_TOL))


def segment_points(qs, qe, supercell) -> list[tuple[float, np.ndarray]]:
    """(t, q) of the commensurate q-points on the segment qs -> qe (0 <= t <= 1)."""
    S = _smatrix(supercell)
    qs, qe = np.asarray(qs, float), np.asarray(qe, float)
    a, b = S @ qs, S @ (qe - qs)
    j = int(np.argmax(np.abs(b)))
    if abs(b[j]) < COMMENSURATE_TOL:
        return [(0.0, qs)] if is_commensurate(qs, S) else []
    lo, hi = sorted((a[j], a[j] + b[j]))
    out = []
    for k in range(
        int(np.ceil(lo - COMMENSURATE_TOL)), int(np.floor(hi + COMMENSURATE_TOL)) + 1
    ):
        t = (k - a[j]) / b[j]
        if -COMMENSURATE_TOL <= t <= 1 + COMMENSURATE_TOL:
            q = qs + t * (qe - qs)
            if is_commensurate(q, S):
                out.append((min(max(t, 0.0), 1.0), q))
    return sorted(out, key=lambda x: x[0])


def resolve_qpoints(q_path, q_points, supercell, lattice_u):
    """q-points (n_q, 3) reduced, their path distance [1/A], labels [(index, label)]
    and the indices where a path segment starts.

    q_path: [[label, q], ...] (as `phonon` band_structure.q_path) -- every
    commensurate point on each segment; q_points: explicit points, each of
    which must be commensurate.
    """
    rec = 2.0 * np.pi * np.linalg.inv(np.asarray(lattice_u, float)).T
    qs, labels = [], []
    if q_path:
        pts = [
            (str(e[0]), np.asarray(e[1], float))
            if isinstance(e, (list, tuple))
            else (str(e["label"]), np.asarray(e["q"], float))
            for e in q_path
        ]
        for i in range(len(pts) - 1):
            (la, qa), (lb, qb) = pts[i], pts[i + 1]
            seg = segment_points(qa, qb, supercell)
            if not seg:
                warnings.warn(
                    f"sed.q_path: no commensurate q-point on {la}-{lb}", stacklevel=2
                )
                continue
            for t, q in seg:
                if qs and np.allclose(q, qs[-1], atol=COMMENSURATE_TOL):
                    continue
                qs.append(q)
                if abs(t) < COMMENSURATE_TOL and (not labels or labels[-1][1] != la):
                    labels.append((len(qs) - 1, la))
                if abs(t - 1) < COMMENSURATE_TOL:
                    labels.append((len(qs) - 1, lb))
    for e in q_points or []:
        q = np.asarray(
            e[1]
            if isinstance(e, (list, tuple)) and len(e) == 2 and isinstance(e[0], str)
            else e,
            float,
        )
        if not is_commensurate(q, supercell):
            raise ValueError(
                f"sed.q_points: q = {q.tolist()} is not commensurate with the supercell "
                f"{np.asarray(supercell).tolist()} (S q must be integer)"
            )
        if isinstance(e, (list, tuple)) and len(e) == 2 and isinstance(e[0], str):
            labels.append((len(qs), e[0]))
        qs.append(q)
    if not qs:
        raise ValueError("sed: no q-points (give q_path or q_points)")
    q = np.array(qs)
    qc = q @ rec
    dist = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(qc, axis=0), axis=1))]
    )
    return q, dist, labels


def map_cells(frac_sc, lattice_sc, frac_u, lattice_u, supercell, tol=0.6):
    """Site b and integer cell index n_l (unit-cell coordinates) of every atom,
    matched by position only (the unit cell is a reference lattice: in an alloy
    its species need not be those of the atoms)."""
    n_u = len(frac_u)
    dummy_sc, dummy_u = ["X"] * len(frac_sc), ["X"] * n_u
    site = map_to_unit_cell(
        frac_sc, lattice_sc, dummy_sc, lattice_u, dummy_u, frac_u, supercell, tol
    )
    S = _smatrix(supercell)
    lat_u_sc = np.linalg.inv(S) @ np.asarray(lattice_sc, float)
    g = (np.asarray(frac_sc, float) @ lattice_sc) @ np.linalg.inv(lat_u_sc)
    g = g - rigid_shift(
        g, np.array(dummy_sc), np.asarray(frac_u, float), np.array(dummy_u), lat_u_sc
    )
    cell = np.round(g - np.asarray(frac_u, float)[site]).astype(int)
    return site, cell


def phases(q, cell) -> np.ndarray:
    """exp(2 pi i q . n_l), shape (n_q, n_atoms)."""
    return np.exp(2j * np.pi * (np.asarray(q, float) @ np.asarray(cell, float).T))


def fit_peaks(
    f, y, err, dt_fs, n_frames, window, n_max, prominence=DEFAULT_PROMINENCE, band=None
):
    """Damped-line fits of the peaks of one spectrum (see vdos.lines_density).

    f, y, err: bin frequencies 0..f_N [THz], density and its error.  At most
    n_max peaks (the largest prominences) are fitted together.  Returns a
    list of dicts sorted by frequency: f0, f0_err, fwhm, fwhm_err, area,
    area_err (THz, THz, modes), tau_ps = 1 / (2 pi fwhm) and the flag
    resolution_limited (the width is not distinguishable from zero, fwhm <
    2 fwhm_err: no lifetime is given).  Because the model holds the segment's
    own broadening, widths well below one bin are measurable when the run is
    long enough (ADR-0055: 300 K Tersoff Si, 0.002-0.04 THz at 0.1 THz bins).
    """
    from scipy.optimize import least_squares
    from scipy.signal import find_peaks, peak_widths

    u = vd.lag_product(vd.taper(window, n_frames))
    df = f[1] - f[0]
    # band (lo, hi) [THz]: search and fit only there (ADR-0057: one Raman set)
    inband = np.arange(len(f)) >= LOW_BINS
    if band is not None:
        inband &= (f >= band[0]) & (f <= band[1])
    ymax = float(np.max(y[inband])) if inband.any() else 0.0
    if ymax <= 0:
        return []
    idx, props = find_peaks(y, prominence=prominence * ymax)
    keep = inband[idx]
    idx, prom = idx[keep], props["prominences"][keep]
    if not len(idx):
        return []
    order = np.argsort(prom)[::-1][:n_max]
    idx = np.sort(idx[order])
    widths = peak_widths(y, idx, rel_height=0.5)[0] * df
    main_lobe = 1.44 * df if window == "hann" else 0.89 * df
    g0 = np.maximum(widths - main_lobe, 0.2 * df)
    a0 = np.maximum(y[idx] * (np.pi / 2) * np.maximum(widths, df), 1e-12)
    span = np.maximum(2.0 * df, widths)
    x0 = np.concatenate([f[idx], g0, a0])
    lo = np.concatenate([f[idx] - span, np.zeros(len(idx)), np.zeros(len(idx))])
    hi = np.concatenate(
        [f[idx] + span, np.full(len(idx), 0.5 * f[-1]), np.full(len(idx), np.inf)]
    )
    x0 = np.clip(x0, lo + 1e-12, np.where(np.isfinite(hi), hi - 1e-12, x0 * 10 + 1))
    sel = np.flatnonzero(inband)
    floor = 1e-3 * ymax
    e = np.where(np.isfinite(err), err, y)
    k = len(idx)

    def model(x):
        return vd.lines_density(x[:k], x[k : 2 * k], x[2 * k :], dt_fs, u)

    sig = np.sqrt(e[sel] ** 2 + floor**2)
    res = least_squares(lambda x: (model(x)[sel] - y[sel]) / sig, x0, bounds=(lo, hi))
    dof = max(1, len(sel) - 3 * k)
    chi2 = float(np.sum(res.fun**2) / dof)
    try:
        cov = np.linalg.inv(res.jac.T @ res.jac) * max(chi2, 1.0)
        perr = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        perr = np.full(3 * k, np.nan)
    out = []
    for j in range(k):
        g = float(res.x[k + j])
        ge = float(perr[k + j]) if np.isfinite(perr[k + j]) else np.inf
        out.append(
            {
                "f0": float(res.x[j]),
                "f0_err": float(perr[j]),
                "fwhm": g,
                "fwhm_err": float(perr[k + j]),
                # lifetime of the energy, 1 / (2 pi FWHM); none when the width is not resolved
                "tau_ps": float(1.0 / (2.0 * np.pi * g)) if g > 2.0 * ge else None,
                "area": float(res.x[2 * k + j]),
                "area_err": float(perr[2 * k + j]),
                "resolution_limited": not bool(g > 2.0 * ge),
                "reduced_chi2": chi2,
            }
        )
    return sorted(out, key=lambda d: d["f0"])


def match_harmonic(peaks, f_harm, df):
    """Attach to every fitted peak the nearest harmonic frequency, the relative
    deviation and the number of distinct harmonic frequencies under the peak
    (within one bin plus half the fitted width); a peak with more than one is
    'unresolved' (branches closer than the resolution), and its width is not a
    linewidth.  f_harm: harmonic frequencies at this q [THz]."""
    h = np.asarray(f_harm, float)
    h = np.unique(np.round(h[h > LOW_BINS * df], 4))
    for p in peaks:
        if not len(h):
            p.update(harmonic_THz=None, harmonic_rel_dev=None, n_harmonic=0, unresolved=False)
            continue
        j = int(np.argmin(np.abs(h - p["f0"])))
        n = int(np.sum(np.abs(h - p["f0"]) <= df + 0.5 * p["fwhm"]))
        p.update(
            harmonic_THz=float(h[j]),
            harmonic_rel_dev=float(p["f0"] / h[j] - 1.0),
            n_harmonic=n,
            unresolved=n > 1,
        )
    return peaks
