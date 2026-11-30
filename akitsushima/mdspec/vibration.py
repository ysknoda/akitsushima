"""VDOS and SED from an MD trajectory (ADR-0050 decisions 12 and 14,
ADR-0055): one streaming pass over the trajectory files feeds both.

Velocities come from the trajectory (extxyz ``velocities``, LAMMPS dump
``vx vy vz``) or, for an XDATCAR, from forward differences of the unwrapped
positions, v(t + dt/2) = (r(t + dt) - r(t)) / dt.  The forward difference
is a linear filter with the power response sinc^2(pi f dt), which is
divided out; unlike the central difference (response zero at the Nyquist
frequency) it stays finite over the whole band ((2/pi)^2 at f_N).  The
time shift of half a frame does not change a power spectrum.

The centre-of-mass velocity is removed from every frame, so the spectra
hold 3N - 3 degrees of freedom; the VDOS is mass-weighted (classical
equipartition gives every mode the same weight) and normalised to
integrate to 3N - 3 over 0..f_N.  No quantum correction is applied.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np

from . import charges as ch
from . import sed as sd
from . import vdos as vd
from .dipole import Unwrapper, mean_positions
from .spectrum import UNIT_SCALE
from .trajectory import _text_chunks, count_frames, iter_chunks, read_header

# Fraction of the Nyquist frequency above which weight means aliasing (ADR-0054 B4).
NYQUIST_FRACTION = 0.6
NYQUIST_WEIGHT_WARN = 0.01
# Welch buffers of one segment (frames, the FFT and |X|^2) above this are refused.
MEMORY_CAP_MB = 2048.0


def _blocks(files, species, chunk_bytes, skip, stride):
    """Unwrapped Cartesian positions (k, N, 3) [A] and velocities (k, N, 3)
    [A/fs] or None, of the kept frames of one run (skip_frames, stride)."""
    uw, idx = Unwrapper(), 0
    for f in files:
        h = read_header(f, species)
        if h.fmt == "xdatcar":
            it = ((c, None) for c in iter_chunks(f, h, chunk_bytes=chunk_bytes))
        else:
            it = _text_chunks(f, h, chunk_bytes, None, want_extra=True)
        for chunk, blk in it:
            u = uw(chunk.frac)
            cart = np.einsum("kni,kij->knj", u, chunk.lattice)
            vel = blk.get("velocities") if blk else None
            gi = idx + np.arange(len(cart))
            idx += len(cart)
            keep = (gi >= skip) & ((gi - skip) % stride == 0)
            if keep.any():
                yield cart[keep], (None if vel is None else np.asarray(vel)[keep])


def _has_velocities(path, species) -> bool:
    h = read_header(path, species)
    if h.fmt == "xdatcar":
        return False
    for _, blk in _text_chunks(path, h, 2**20, 1, want_extra=True):
        return "velocities" in blk
    return False


def _groups(symbols, species, site=None, n_sites=0):
    """Reduction matrix (N, G): total, every species, every unit-cell site."""
    n = len(symbols)
    cols, names = [np.ones(n)], ["total"]
    sym = np.array(symbols)
    for s in species:
        cols.append((sym == s).astype(float))
        names.append(s)
    if site is not None:
        for b in range(n_sites):
            cols.append((site == b).astype(float))
            names.append(f"site{b + 1}")
    return np.column_stack(cols), names


def _harmonic_overlay(freqs_thz, dt_fs, n_seg, window, n_dof, log):
    """Harmonic DOS seen through the same Welch segment (undamped lines of area 1)."""
    f = np.sort(np.asarray(freqs_thz, float).ravel())
    bad = f[3:][f[3:] < -0.05]
    if len(bad):
        warnings.warn(
            f"harmonic reference: {len(bad)} imaginary mode(s) (lowest {bad.min():.3f} THz) "
            "left out of the overlay",
            stacklevel=3,
        )
    f = f[3:][
        f[3:] >= -0.05
    ]  # the three translations at Gamma carry no weight (COM removed)
    if len(f) != n_dof:
        log(f"[vdos] harmonic reference: {len(f)} modes for {n_dof} degrees of freedom")
    u = vd.lag_product(vd.taper(window, n_seg))
    return vd.lines_density(np.abs(f), np.zeros(len(f)), np.ones(len(f)), dt_fs, u)


def run(cfg: dict, prefix: Path, log=print) -> dict:
    """VDOS (and SED) of the configured trajectory; writes the output files
    and returns the summary entries {'vdos': ..., 'sed': ...}."""
    tr, vc, sc = cfg["trajectory"], cfg["vdos"], cfg["sed"]
    rc = cfg.get("raman")
    rsc = cfg.get("raman_spectrum")
    files, species = tr["files"], tr["species"]
    header = read_header(files[0], species)
    symbols, n_atoms = header.symbols, header.n_atoms
    masses, msrc, _ = ch.run_masses(cfg, header)
    skip, stride = int(tr["skip_frames"]), int(tr["stride"])
    dt = float(tr["timestep_fs"]) * int(tr["frame_every"]) * stride
    chunk_bytes = int(float(cfg["performance"]["chunk_mb"]) * 2**20)
    groups = [files] if tr["mode"] == "concatenate" else [[f] for f in files]

    src = vc["velocities"]
    if src == "auto":
        src = (
            "trajectory"
            if all(_has_velocities(f, species) for f in files)
            else "positions"
        )
    if src == "trajectory" and not all(_has_velocities(f, species) for f in files):
        raise ValueError(
            "vdos.velocities: trajectory, but a trajectory file holds no velocities "
            "(extxyz velocities:R:3 or LAMMPS vx vy vz; md traj_velocities: true)"
        )
    fd = src == "positions"
    counts = []
    for grp in groups:
        n = sum(count_frames(f, read_header(f, species)) for f in grp)
        n = max(0, (n - skip + stride - 1) // stride)
        counts.append(n - 1 if fd else n)
    n_min = min(counts)
    unit = cfg["spectrum"]["freq_unit"]
    per_thz = UNIT_SCALE[unit] / 1e12  # one unit in THz
    log(
        f"[vdos] velocities from {'forward differences of the positions' if fd else 'the trajectory'}"
        f"; {len(groups)} run(s), {sum(counts)} velocity frames, dt = {dt:g} fs"
    )

    # site mapping (SED, per-site partial VDOS)
    site = cell = None
    n_sites = 0
    sed_setup = None
    if sc is not None:
        lat_u0, sym_u, frac_u = ch.read_poscar(sc["unit_cell"])
        frac_mean, lattice = mean_positions(cfg, header, int(sc["map_frames"]))
        S = sd._smatrix(sc["supercell"])
        site, cell = sd.map_cells(
            frac_mean, lattice, frac_u, lat_u0, S, sc["map_tolerance"]
        )
        n_sites = len(frac_u)
        lat_u = np.linalg.inv(S) @ lattice
        q, dist, labels = sd.resolve_qpoints(sc["q_path"], sc["q_points"], S, lat_u)
        virtual = any(symbols[i] != sym_u[site[i]] for i in range(n_atoms))
        n_cells = n_atoms // n_sites
        sed_setup = {
            "q": q,
            "dist": dist,
            "labels": labels,
            "P": sd.phases(q, cell),
            "virtual": virtual,
            "n_cells": n_cells,
        }
        log(
            f"[sed] {len(q)} commensurate q-point(s), {n_cells} cells x {n_sites} sites"
            + (
                " (reference lattice: species differ from the unit cell)"
                if virtual
                else ""
            )
        )

    R, gnames = _groups(symbols, header.species, site, n_sites)
    n_v = vd.segment_length(n_min, dt, vc["segment_ps"])
    mem = 3 * n_v * n_atoms * 3 * 8 / 2**20
    if mem > MEMORY_CAP_MB:
        if vc["segment_ps"] != "auto":
            raise ValueError(
                f"vdos.segment_ps needs about {mem:.0f} MB per segment (cap {MEMORY_CAP_MB:.0f} MB): "
                "give a shorter segment"
            )
        n_v = max(vd.MIN_SEGMENT, int(n_v * MEMORY_CAP_MB / mem))
        log(
            f"[vdos] segment shortened to {n_v} frames (memory cap {MEMORY_CAP_MB:.0f} MB)"
        )
    m = np.asarray(masses, float)
    corr_v = vd.fd_response(n_v, dt) if fd else None
    welch_v = vd.Welch(
        n_v, lambda p: np.einsum("fna,n->fn", p, m) @ R, vc["window"], corr_v
    )
    welch_s = None
    if sed_setup is not None:
        n_s = vd.segment_length(n_min, dt, sc["segment_ps"])
        corr_s = vd.fd_response(n_s, dt) if fd else None
        welch_s = vd.Welch(n_s, lambda p: p.sum(axis=(2, 3)), sc["window"], corr_s)
        sqm = np.sqrt(m)
        P = sed_setup["P"]
        site_idx = [np.flatnonzero(site == b) for b in range(n_sites)]

    welch_r = rctx = None
    if rc is not None:  # Raman-active Gamma modes (ADR-0057)
        from . import raman_md as rm

        fm, lat_m = mean_positions(cfg, header, int(rc["map_frames"]))
        rctx = rm.setup(rc, symbols, m, fm, lat_m, log)
        n_r = vd.segment_length(n_min, dt, rc["segment_ps"])
        corr_r = vd.fd_response(n_r, dt) if fd else None
        welch_r = vd.Welch(n_r, rm.reducer(rctx), rc["window"], corr_r)

    welch_a = actx = geos = None
    if rsc is not None:  # MD Raman spectrum from the BPM (ADR-0058)
        from . import raman_spectrum as rsp

        fa, lat_a = mean_positions(cfg, header, int(rsc["map_frames"]))
        actx = rsp.setup(rsc, symbols, fa @ lat_a, lat_a, log)
        geos = rsp.geometries(rsc, lat_a)
        n_a = vd.segment_length(n_min, dt, rsc["segment_ps"])
        welch_a = vd.Welch(n_a, rsp.reduce, rsc["window"], detrend=True)

    msum = m.sum()
    ke_sum, ke_n = 0.0, 0
    for grp in groups:
        prev = None
        for cart, vel in _blocks(grp, species, chunk_bytes, skip, stride):
            if welch_a is not None:
                welch_a.push(rsp.channels(rsp.alpha(actx, cart), geos))
            if fd:
                seq = cart if prev is None else np.concatenate([prev[None], cart])
                prev = cart[-1]
                v = np.diff(seq, axis=0) / dt
            else:
                v = vel
            if not len(v):
                continue
            v = v - (np.einsum("n,kna->ka", m, v) / msum)[:, None, :]
            ke_sum += float(np.einsum("n,kna->", m, v * v))
            ke_n += len(v)
            welch_v.push(v)
            if welch_s is not None:
                vw = v * sqm[None, :, None]
                a = np.stack(
                    [np.einsum("qn,kna->kqa", P[:, ix], vw[:, ix]) for ix in site_idx],
                    axis=2,
                )
                welch_s.push(a)
            if welch_r is not None:
                welch_r.push(rm.channels(rctx, v))
        welch_v.end_run()
        if welch_s is not None:
            welch_s.end_run()
        if welch_r is not None:
            welch_r.end_run()
        if welch_a is not None:
            welch_a.end_run()

    n_dof = 3 * n_atoms - 3
    f, d, e = welch_v.result(dt)
    df = f[1] - f[0]
    total = d[:, 0]
    integ = float(total.sum() * df)
    kt = integ / n_dof  # amu A^2 / fs^2 per degree of freedom (filter-corrected)
    t_spec = kt * vd.AMU_A2_FS2_EV / vd.KB_EV
    t_raw = ke_sum / ke_n / n_dof * vd.AMU_A2_FS2_EV / vd.KB_EV
    norm = n_dof / integ
    dos, err = d * norm, e * norm
    hi = f > NYQUIST_FRACTION * f[-1]
    w_hi = float(total[hi].sum() / total.sum())
    if w_hi > NYQUIST_WEIGHT_WARN:
        warnings.warn(
            f"VDOS: {w_hi:.1%} of the weight lies above {NYQUIST_FRACTION} f_Nyquist "
            f"({NYQUIST_FRACTION * f[-1]:.2f} THz): frames may be too sparse (aliasing); "
            "write frames more often",
            stacklevel=2,
        )
    harm = None
    if vc.get("harmonic_file"):
        hd = np.load(vc["harmonic_file"])
        harm = _harmonic_overlay(hd["mesh_freq_thz"], dt, n_v, vc["window"], n_dof, log)
    overlap = None
    if harm is not None:
        overlap = float(1.0 - 0.5 * np.sum(np.abs(dos[:, 0] - harm)) * df / n_dof)

    fu = f / per_thz
    cols = [fu, dos[:, 0] * per_thz, err[:, 0] * per_thz]
    names = [f"freq_{unit}", "vdos", "vdos_err"]
    for j, nm in enumerate(gnames[1:], start=1):
        cols.append(dos[:, j] * per_thz)
        names.append(f"vdos_{nm}")
    if harm is not None:
        cols.append(harm * per_thz)
        names.append("vdos_harmonic")
    np.savetxt(
        f"{prefix}_vdos.dat",
        np.column_stack(cols),
        header=" ".join(names) + f"  (modes per {unit}; integral = {n_dof} = 3N - 3)",
        fmt="%.10e",
    )
    vres = {
        "velocities": src,
        "n_dof": n_dof,
        "segment_frames": n_v,
        "segment_ps": n_v * dt * 1e-3,
        "n_segments": welch_v.n_seg,
        "window": vc["window"],
        "resolution": df / per_thz,
        "freq_unit": unit,
        "temperature_spectrum_K": t_spec,
        "temperature_velocities_K": t_raw,
        "weight_above_nyquist_fraction": w_hi,
        "partials": gnames[1:],
        "masses_source": msrc,
        "harmonic_overlap": overlap,
    }
    log(
        f"[vdos] {welch_v.n_seg} segments of {n_v * dt * 1e-3:.3g} ps, resolution "
        f"{df / per_thz:.4g} {unit}; T from the spectrum {t_spec:.1f} K"
        + (f" (raw velocities {t_raw:.1f} K)" if fd else "")
        + (
            f"; overlap with the harmonic DOS {overlap:.3f}"
            if overlap is not None
            else ""
        )
    )
    out = {"vdos": vres}
    plot_data = {
        "vdos": (fu, dos * per_thz, gnames, None if harm is None else harm * per_thz)
    }

    if welch_s is not None:
        fs, ds, es = welch_s.result(dt)
        dfs = fs[1] - fs[0]
        scale = 1.0 / (sed_setup["n_cells"] * kt)
        sed, sed_err = ds * scale, es * scale
        q, dist, labels = sed_setup["q"], sed_setup["dist"], sed_setup["labels"]
        hq = None
        if sc.get("harmonic_file"):
            hd = np.load(sc["harmonic_file"])
            if hd["sed_q"].shape == q.shape and np.allclose(hd["sed_q"], q):
                hq = np.asarray(hd["sed_freq_thz"])
            else:
                warnings.warn(
                    "sed: the harmonic reference was made for other q-points; not used",
                    stacklevel=2,
                )
        peaks = []
        if sc["fit"]:
            for iq in range(len(q)):
                pk = sd.fit_peaks(
                    fs,
                    sed[:, iq],
                    sed_err[:, iq],
                    dt,
                    welch_s.n,
                    sc["window"],
                    3 * n_sites,
                    sc["prominence"],
                )
                if hq is not None:
                    sd.match_harmonic(pk, hq[iq], dfs)
                for p in pk:
                    p["q_index"] = iq
                peaks.append(pk)
        np.savetxt(
            f"{prefix}_sed.dat",
            np.column_stack([fs / per_thz, sed * per_thz]),
            header=(
                f"freq_{unit} then SED at each q (modes per {unit}); q (reduced, unit-cell "
                "reciprocal):\n"
                + "\n".join(
                    f"q{i + 1} {x[0]:.6f} {x[1]:.6f} {x[2]:.6f} dist {dd:.6f}"
                    for i, (x, dd) in enumerate(zip(q, dist))
                )
            ),
            fmt="%.10e",
        )
        if sc["fit"]:
            rows = []
            for iq, pk in enumerate(peaks):
                for p in pk:
                    rows.append(
                        [
                            iq + 1,
                            *q[iq],
                            dist[iq],
                            p["f0"] / per_thz,
                            p["f0_err"] / per_thz,
                            p["fwhm"] / per_thz,
                            p["fwhm_err"] / per_thz,
                            p["tau_ps"] if p["tau_ps"] else np.nan,
                            p["area"],
                            (p.get("harmonic_THz") or np.nan) / per_thz,
                            float(p["resolution_limited"]),
                            float(p.get("unresolved", False)),
                        ]
                    )
            np.savetxt(
                f"{prefix}_sed_peaks.dat",
                np.array(rows) if rows else np.zeros((0, 14)),
                header=(
                    f"iq q1 q2 q3 dist f0_{unit} f0_err fwhm_{unit} fwhm_err tau_ps area "
                    f"harmonic_{unit} resolution_limited unresolved  (resolution_limited: fwhm "
                    "< 2 fwhm_err; unresolved: more than one harmonic branch under the peak)"
                ),
                fmt="%.8g",
            )
        devs = [  # resolved peaks only: one harmonic branch under the peak
            p["harmonic_rel_dev"]
            for pk in peaks
            for p in pk
            if p.get("harmonic_rel_dev") is not None and not p.get("unresolved")
        ]
        sres = {
            "q_points": q.tolist(),
            "path_distance": dist.tolist(),
            "labels": [[int(i), s] for i, s in labels],
            "segment_frames": welch_s.n,
            "segment_ps": welch_s.n * dt * 1e-3,
            "n_segments": welch_s.n_seg,
            "window": sc["window"],
            "resolution": dfs / per_thz,
            "freq_unit": unit,
            "reference_lattice": bool(sed_setup["virtual"]),
            "peaks": peaks if sc["fit"] else None,
            "harmonic_max_abs_rel_dev": float(np.max(np.abs(devs))) if devs else None,
        }
        log(
            f"[sed] {welch_s.n_seg} segments of {welch_s.n * dt * 1e-3:.3g} ps, resolution "
            f"{dfs / per_thz:.4g} {unit}"
            + (f"; {sum(len(p) for p in peaks)} peaks fitted" if sc["fit"] else "")
            + (
                f"; largest deviation from the harmonic {sres['harmonic_max_abs_rel_dev']:.2%}"
                if devs
                else ""
            )
        )
        out["sed"] = sres
        plot_data["sed"] = (
            fs / per_thz,
            sed * per_thz,
            dist,
            labels,
            [(p["q_index"], p["f0"] / per_thz) for pk in peaks for p in pk],
            None if hq is None else hq / per_thz,
        )

    if welch_r is not None:
        fr_, dr, er = welch_r.result(dt)
        rres, ry, _ = rm.results(rctx, fr_, dr, er, kt, dt, welch_r.n, rc["window"],
                                   rc["prominence"])
        rres.update(
            temperature_K=t_spec,
            segment_ps=welch_r.n * dt * 1e-3,
            n_segments=welch_r.n_seg,
            resolution=(fr_[1] - fr_[0]) / per_thz,
            freq_unit=unit,
        )
        names = ["proxy_q0_sed"] if rres["proxy"] else [f"set{r['set']}" for r in rres["sets"]]
        np.savetxt(
            f"{prefix}_raman_modes.dat",
            np.column_stack([fr_ / per_thz, ry * per_thz]),
            header=f"freq_{unit} " + " ".join(names)
            + f"  (modes per {unit}; Gamma-set densities, area = degeneracy"
            + ("; q = 0 SED proxy, not Raman-weighted)" if rres["proxy"] else ")"),
            fmt="%.10e",
        )
        rows = [
            [r["set"], r.get("harmonic_THz") or np.nan, r.get("degeneracy") or np.nan,
             {True: 1.0, False: 0.0, None: np.nan}[r.get("raman_active")],
             *(np.nan if r.get(k) is None else r[k] for k in
               ("f0", "f0_err", "fwhm", "fwhm_err", "tau_ps", "area")),
             float(bool(r.get("resolution_limited")))]
            for r in rres["sets"]
        ]
        np.savetxt(
            f"{prefix}_raman_peaks.dat",
            np.array(rows) if rows else np.zeros((0, 11)),
            header="set harmonic_THz degeneracy raman_active f0_THz f0_err fwhm_THz fwhm_err "
            f"tau_ps area resolution_limited  (T = {t_spec:.1f} K"
            + ("; q = 0 SED proxy" if rres["proxy"] else "") + ")",
            fmt="%.8g",
        )
        act = [r for r in rres["sets"] if r.get("raman_active") and r.get("f0") is not None]
        log(
            f"[raman] {rres['n_segments']} segments of {rres['segment_ps']:.3g} ps; "
            + ("q = 0 SED proxy, " if rres["proxy"] else "")
            + ", ".join(f"{r['f0'] / per_thz:.4g} {unit} (FWHM {r['fwhm'] / per_thz:.3g})"
                        for r in (act or [r for r in rres["sets"] if r.get("f0") is not None]))
        )
        out["raman"] = rres
        plot_data["raman"] = (fr_ / per_thz, ry * per_thz, rres)

    if welch_a is not None:
        fa_, da, ea = welch_a.result(dt)
        names = ["powder_par", "powder_perp", "powder"] + [g["name"] for g in geos]
        corr = rsp.correction(fa_, t_spec, rsc["quantum_correction"], rsc["laser_nm"],
                              rsc["anti_stokes"])
        dens = da * corr[:, None]
        pk = rsp.peaks(fa_, da, t_spec, rsc, ea[:, 2], dt, welch_a.n, names)
        # normalisation as the harmonic `raman` (ADR-0049): powder columns by the powder
        # maximum, geometry columns by the largest geometry maximum
        sel = fa_ > 2 * (fa_[1] - fa_[0])
        norm = dens.copy()
        pmax = dens[sel, 2].max() if sel.any() else 1.0
        norm[:, :3] /= pmax if pmax > 0 else 1.0
        if geos:
            gmax = dens[sel, 3:].max()
            norm[:, 3:] /= gmax if gmax > 0 else 1.0
        cm = fa_ * 33.35640951981521
        np.savetxt(
            f"{prefix}_raman_md.dat",
            np.column_stack([fa_ / per_thz, cm, norm]),
            header=f"freq_{unit} freq_cm-1 " + " ".join(names)
            + f"  (MD Raman, BPM, {rsc['quantum_correction']} correction at "
            f"{t_spec:.1f} K; {'anti-Stokes' if rsc['anti_stokes'] else 'Stokes'})",
            fmt="%.8e",
        )
        if actx["max_stretch"] > rsp.BOND_STRETCH_WARN:
            warnings.warn(
                f"raman_spectrum: a fixed bond reached {actx['max_stretch']:.2f} x its r_cut "
                "(bonds breaking or atoms diffusing? the fixed bond list assumes a solid)",
                stacklevel=2,
            )
        ares = {
            "method": "bond polarisability model, fixed bonds",
            "n_bonds": len(actx["i"]),
            "quantum_correction": rsc["quantum_correction"],
            "temperature_K": t_spec,
            "laser_nm": rsc["laser_nm"],
            "anti_stokes": rsc["anti_stokes"],
            "segment_ps": welch_a.n * dt * 1e-3,
            "n_segments": welch_a.n_seg,
            "resolution": (fa_[1] - fa_[0]) / per_thz,
            "freq_unit": unit,
            "max_bond_stretch": actx["max_stretch"],
            "peaks": pk,
        }
        log(
            f"[raman_spectrum] {welch_a.n_seg} segments of {ares['segment_ps']:.3g} ps; "
            + ", ".join(f"{p['f0'] / per_thz:.4g} {unit} ({p['powder_relative']:.3g}"
                        + (f", rho {p['rho']:.3f})" if p["rho"] is not None else ")")
                        for p in pk[:8])
        )
        out["raman_spectrum"] = ares
        plot_data["raman_spectrum"] = (fa_ / per_thz, norm, names, pk)

    from ..utils.optional_matplotlib import have_matplotlib

    if cfg["output"]["plot"] and have_matplotlib():
        from .output import plot_sed, plot_vdos

        # frequency axis: spectrum.freq_max, else 1.2 x where the VDOS reaches 99.9 % of its weight
        fmax = cfg["spectrum"]["freq_max"]
        if not fmax:
            cum = np.cumsum(total) / total.sum()
            fmax = min(f[-1], 1.2 * f[int(np.searchsorted(cum, 0.999))]) / per_thz
        plot_vdos(Path(f"{prefix}_vdos.png"), *plot_data["vdos"], unit, fmax)
        if "sed" in plot_data:
            plot_sed(Path(f"{prefix}_sed.png"), *plot_data["sed"], unit, fmax)
        if "raman" in plot_data:
            from .output import plot_raman

            plot_raman(Path(f"{prefix}_raman.png"), *plot_data["raman"], unit, per_thz)
        if "raman_spectrum" in plot_data:
            from .output import plot_raman_md

            plot_raman_md(Path(f"{prefix}_raman_md.png"), *plot_data["raman_spectrum"], unit,
                          per_thz, fmax)
    return out
