"""Output files (ADR-0007): text tables, JSON summary, npz and figure."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

COMP = (("xx", 0, 0), ("yy", 1, 1), ("zz", 2, 2))


def _iso(t):
    return np.trace(t, axis1=-2, axis2=-1) / 3.0


def write_eps(path: Path, freq, unit: str, res: dict) -> None:
    cols, names = [freq], [f"freq_{unit}"]
    for lab, i, j in COMP:
        cols += [res["eps_re"][:, i, j], res["eps_im"][:, i, j]]
        names += [f"eps_re_{lab}", f"eps_im_{lab}"]
    cols += [
        _iso(res["eps_re"]),
        _iso(res["eps_im"]),
        _iso(res["eps_re_err"]),
        _iso(res["eps_im_err"]),
    ]
    names += ["eps_re_iso", "eps_im_iso", "err_re_iso", "err_im_iso"]
    np.savetxt(path, np.column_stack(cols), header=" ".join(names), fmt="%.10e")


TENSOR = (("xx", 0, 0), ("yy", 1, 1), ("zz", 2, 2), ("yz", 1, 2), ("xz", 0, 2), ("xy", 0, 1))


def write_eps_tensor(path: Path, freq, unit: str, res: dict) -> None:
    """All six independent components with their errors (ADR-0054 B6); _eps.dat is unchanged."""
    cols, names = [freq], [f"freq_{unit}"]
    for lab, i, j in TENSOR:
        cols += [
            res["eps_re"][:, i, j],
            res["eps_im"][:, i, j],
            res["eps_re_err"][:, i, j],
            res["eps_im_err"][:, i, j],
        ]
        names += [f"eps_re_{lab}", f"eps_im_{lab}", f"err_re_{lab}", f"err_im_{lab}"]
    np.savetxt(path, np.column_stack(cols), header=" ".join(names), fmt="%.10e")


N_MODES_PLOT = 8  # modes per component in <prefix>_modes.png (ADR-0054 B6)


def plot_modes(path: Path, freq, unit: str, res: dict, freq_max=None) -> None:
    """eps'' per diagonal component: the total and the N_MODES_PLOT modes with the largest
    Delta eps (split decomposition, which sums to the total)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = res["mode_table"]
    sel = freq <= (freq_max if freq_max else freq[-1])
    fig, ax = plt.subplots(3, 1, figsize=(9, 10), sharex=True, constrained_layout=True)
    tag = "e" if res.get("mode_basis") == "effective" else "m"
    for a, lab in enumerate(("xx", "yy", "zz")):
        d = np.array([r["d_eps"][a] for r in rows])
        top = np.argsort(-np.abs(d))[:N_MODES_PLOT]
        ax[a].plot(freq[sel], res["eps_im"][sel, a, a], color="k", lw=1.4, label="total")
        for k in top:
            if d[k] == 0:
                continue
            fp = rows[k]["freq_peak"] or rows[k]["freq_effective"]
            ax[a].plot(
                freq[sel],
                res["mode_eps_im"][sel, k, a],
                lw=0.9,
                label=f"{tag}{rows[k]['index']} ({fp:.2f} THz, {d[k]:.3g})",
            )
        ax[a].axhline(0, color="0.6", lw=0.6)
        ax[a].set(ylabel=f"eps''_{lab}")
        ax[a].legend(fontsize=7, ncol=2)
        ax[a].grid(ls=":", lw=0.5)
    ax[-1].set(xlabel=f"frequency ({unit})")
    basis = res.get("mode_basis", "harmonic")
    ax[0].set_title(f"mode-resolved eps'' ({basis} basis; legend: peak, Delta eps)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_modes(path: Path, freq, unit: str, res: dict) -> None:
    """eps''_m,aa(omega) of every kept Gamma mode (ADR-0010 F2): split (cross terms halved,
    sums to the total) and diagonal-only columns per mode and component."""
    cols, names = [freq], [f"freq_{unit}"]
    for key, tag in (("mode_eps_im", ""), ("mode_eps_im_diag", "_diag")):
        for k, row in enumerate(res["mode_table"]):
            for a, lab in enumerate(("xx", "yy", "zz")):
                cols.append(res[key][:, k, a])
                names.append(f"m{row['index']}_{lab}{tag}")
    np.savetxt(path, np.column_stack(cols), header=" ".join(names), fmt="%.8e")


def write_acf(path: Path, res: dict) -> None:
    c = res["acf"]
    lag_ps = np.arange(len(c)) * res["dt_s"] * 1e12
    cols = [lag_ps] + [c[:, i, j] for _, i, j in COMP] + [_iso(c)]
    np.savetxt(
        path,
        np.column_stack(cols),
        header="lag_ps C_xx C_yy C_zz C_iso  [(e*Angstrom)^2]",
        fmt="%.10e",
    )


def write_dipole(path: Path, run) -> None:
    t_ps = np.arange(len(run.dipole)) * run.dt_fs * 1e-3
    np.savetxt(
        path,
        np.column_stack([t_ps, run.dipole]),
        header="time_ps Mx My Mz [e*Angstrom]",
        fmt="%.10e",
    )


def to_jsonable(x):
    """Plain Python types for json; NaN and infinities become null (strict JSON, ADR-0011 A4)."""
    if isinstance(x, dict):
        return {k: to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return to_jsonable(x.tolist())
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def write_json(path: Path, summary: dict) -> None:
    path.write_text(json.dumps(to_jsonable(summary), indent=1, allow_nan=False))


def plot(
    path: Path,
    run,
    freq,
    unit,
    res,
    fit_res=None,
    fit_comp="iso",
    freq_max=None,
    optics=None,
    n_runs: int = 1,
) -> None:
    """Overview figure; panel (a) shows the first run, (c) / (d) the iso error band (ADR-0011 A3)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = 2 if optics is None else 3
    fig, ax = plt.subplots(rows, 2, figsize=(12, 4.25 * rows), constrained_layout=True)
    t_ps = np.arange(len(run.dipole)) * run.dt_fs * 1e-3
    step = max(1, len(t_ps) // 20000)
    for k, lab in enumerate("xyz"):
        ax[0, 0].plot(
            t_ps[::step], run.dipole[::step, k] - run.dipole[:, k].mean(), lw=0.6, label=f"M{lab}"
        )
    title_a = "(a) total dipole" + (f" (run 1 of {n_runs})" if n_runs > 1 else "")
    ax[0, 0].set(xlabel="time (ps)", ylabel="M - <M> (e Angstrom)", title=title_a)
    ax[0, 0].legend(loc="upper right")
    c = _iso(res["acf"])
    ax[0, 1].plot(np.arange(len(c)) * res["dt_s"] * 1e12, c / c[0], color="k", lw=1)
    ax[0, 1].axhline(0, color="0.6", lw=0.8)
    ax[0, 1].set(xlabel="lag (ps)", ylabel="C(t) / C(0)", title="(b) dipole autocorrelation (iso)")
    sel = freq <= (freq_max if freq_max else freq[-1])
    colors = {"xx": "C0", "yy": "C1", "zz": "C2", "iso": "k"}
    for lab, i, j in COMP:
        ax[1, 0].plot(freq[sel], res["eps_im"][sel, i, j], lw=0.8, color=colors[lab], label=lab)
        ax[1, 1].plot(freq[sel], res["eps_re"][sel, i, j], lw=0.8, color=colors[lab], label=lab)
    for a, key in ((ax[1, 0], "eps_im"), (ax[1, 1], "eps_re")):
        y, e = _iso(res[key])[sel], _iso(res[f"{key}_err"])[sel]
        a.plot(freq[sel], y, lw=1.4, color="k", label="iso")
        if np.isfinite(e).all():  # same error as the err_*_iso columns of _eps.dat
            a.fill_between(freq[sel], y - e, y + e, color="k", alpha=0.2, lw=0, label="iso error")
    if "kk_iso" in res:
        ax[1, 1].plot(freq[sel], res["kk_iso"][sel], "--", color="0.5", lw=1, label="KK(iso)")
    if fit_res is not None:
        ff = fit_res["freq"]
        ax[1, 0].plot(ff, fit_res["fit_im"], "r--", lw=1.2, label=f"fit ({fit_comp})")
        ax[1, 1].plot(ff, fit_res["fit_re"], "r--", lw=1.2, label=f"fit ({fit_comp})")
    ax[1, 0].set(xlabel=f"frequency ({unit})", ylabel="eps''", title="(c) imaginary part")
    ax[1, 1].set(xlabel=f"frequency ({unit})", ylabel="eps'", title="(d) real part")
    if optics is not None:  # ADR-0010 F1
        for k, lab in enumerate(("xx", "yy", "zz", "iso")):
            kw = {"lw": 1.4 if lab == "iso" else 0.8, "color": colors[lab], "label": lab}
            ax[2, 0].plot(freq[sel], optics["R"][sel, k], **kw)
            ax[2, 1].plot(freq[sel], optics["loss"][sel, k], **kw)
        ax[2, 0].set(
            xlabel=f"frequency ({unit})", ylabel="R", title="(e) reflectivity", ylim=(0, 1)
        )
        ax[2, 1].set(
            xlabel=f"frequency ({unit})", ylabel="-Im(1/eps)", title="(f) loss function (LO)"
        )
    for a in ax[1:].ravel():
        a.legend(fontsize=8)
        a.grid(ls=":", lw=0.5)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_vdos(path: Path, freq, dos, names, harmonic, unit: str, freq_max=None) -> None:
    """VDOS (ADR-0055): (a) total with its error band and the harmonic overlay,
    (b) the partials per species (and per unit-cell site when mapped)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 1, figsize=(9, 8), sharex=True, constrained_layout=True)
    ax[0].plot(freq, dos[:, 0], color="k", lw=1.2, label="MD (mass-weighted)")
    if harmonic is not None:
        ax[0].plot(freq, harmonic, color="C3", lw=1.0, ls="--",
                   label="harmonic (same potential, same segment)")
    ax[0].set(ylabel=f"modes per {unit}", title="(a) vibrational density of states")
    for j, nm in enumerate(names[1:], start=1):
        ax[1].plot(freq, dos[:, j], lw=0.9, ls="-" if not nm.startswith("site") else ":",
                   label=nm)
    ax[1].set(xlabel=f"frequency ({unit})", ylabel=f"modes per {unit}",
              title="(b) partial VDOS (they sum to the total per group kind)")
    for a in ax:
        a.legend(fontsize=8)
        a.grid(ls=":", lw=0.5)
        a.set_xlim(0, freq_max or freq[-1])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_sed(
    path: Path, freq, sed, dist, labels, peaks, harmonic, unit: str, freq_max=None
) -> None:
    """SED along the q-path (ADR-0055): log colour map, fitted peaks (white)
    and the harmonic frequencies (red) at every commensurate q."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dist = np.asarray(dist, float)
    if len(dist) > 1:
        mid = 0.5 * (dist[1:] + dist[:-1])
        edges = np.concatenate([[dist[0] - (mid[0] - dist[0])], mid,
                                [dist[-1] + (dist[-1] - mid[-1])]])
    else:
        edges = np.array([-0.5, 0.5])
    fe = np.concatenate([freq - 0.5 * (freq[1] - freq[0]), [freq[-1] + 0.5 * (freq[1] - freq[0])]])
    z = np.log10(np.maximum(sed, sed.max() * 1e-5))
    fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
    mesh = ax.pcolormesh(edges, fe, z, cmap="viridis", shading="flat")
    fig.colorbar(mesh, ax=ax, label=f"log10 SED (modes per {unit})")
    if harmonic is not None:
        for d, h in zip(dist, harmonic):
            ax.plot(np.full(len(h), d), h, "_", color="C3", ms=10, mew=1.5)
    for iq, f0 in peaks or []:  # (q index, peak frequency in `unit`)
        ax.plot(dist[iq], f0, "o", mfc="none", mec="w", ms=4)
    ax.set_xticks([dist[i] for i, _ in labels])
    ax.set_xticklabels([s for _, s in labels])
    ax.set(ylabel=f"frequency ({unit})", xlim=(edges[0], edges[-1]), ylim=(0, freq_max or fe[-1]),
           title="SED (circles: fitted peaks; red bars: harmonic)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_raman(path: Path, freq, dens, res: dict, unit: str, per_thz: float) -> None:
    """Gamma-set densities of the Raman-active sets (all optical sets when the
    activity is unknown; the q = 0 SED for the proxy), fitted f0 dashed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sets = res["sets"]
    if res["proxy"]:
        show = [(0, "q = 0 SED (proxy, not Raman-weighted)")]
        marks = [r["f0"] / per_thz for r in sets if r.get("f0") is not None]
    else:
        act = [j for j, r in enumerate(sets) if r.get("raman_active")]
        pick = act if act else [j for j, r in enumerate(sets) if r.get("raman_active") is None]
        show = [
            (j, (f"set {sets[j]['set']} (x{sets[j]['degeneracy']}, harmonic "
                 f"{sets[j]['harmonic_THz'] / per_thz:.4g})"))
            for j in pick
        ]
        marks = [sets[j]["f0"] / per_thz for j in pick if sets[j].get("f0") is not None]
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for j, lab in show:
        ax.plot(freq, dens[:, j], lw=1.2, label=lab)
    for x in marks:
        ax.axvline(x, color="0.4", ls="--", lw=0.8)
    if marks:
        lo, hi = min(marks), max(marks)
        ax.set_xlim(max(0.0, lo * 0.7), hi * 1.3)
    ax.set(xlabel=f"frequency ({unit})", ylabel=f"modes per {unit}",
           title=f"Raman-active Gamma modes at {res['temperature_K']:.0f} K "
                 "(dashed: fitted f0; no Raman tensor weighting)")
    ax.legend(fontsize=8)
    ax.grid(ls=":", lw=0.5)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_raman_md(path: Path, freq, norm, names, peaks, unit: str, per_thz, freq_max=None):
    """MD Raman spectrum (ADR-0058): (a) powder, parallel and perpendicular,
    (b) the polarisation geometries; fitted peaks marked."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_geo = len(names) - 3
    fig, ax = plt.subplots(2 if n_geo else 1, 1, figsize=(9, 8 if n_geo else 4.5),
                           sharex=True, constrained_layout=True, squeeze=False)
    ax = ax[:, 0]
    for k, lab in ((2, "powder"), (0, "parallel"), (1, "perpendicular")):
        ax[0].plot(freq, norm[:, k], lw=1.4 if k == 2 else 0.9, label=lab)
    for p in peaks:
        ax[0].axvline(p["f0"] / per_thz, color="0.6", ls=":", lw=0.8)
    ax[0].set(ylabel="intensity (powder max = 1)",
              title="(a) MD Raman, bond polarisability model, harmonic quantum correction")
    if n_geo:
        for k in range(n_geo):
            ax[1].plot(freq, norm[:, 3 + k], lw=1.0, label=names[3 + k])
        ax[1].set(ylabel="intensity (largest geometry = 1)", title="(b) geometries")
    ax[-1].set(xlabel=f"frequency ({unit})")
    for a in ax:
        a.legend(fontsize=8)
        a.grid(ls=":", lw=0.5)
        a.set_xlim(0, freq_max or freq[-1])
    fig.savefig(path, dpi=150)
    plt.close(fig)
