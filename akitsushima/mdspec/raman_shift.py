"""Temperature dependence of the Raman-active Gamma modes (ADR-0050
decision 15, ADR-0057): ``akitsushima mdspec --raman-shift a.json b.json ...``
collects the ``raman`` entries of several mdspec results (one MD
temperature each) and fits, per Raman-active set,

    f0(T)   = f(0) + a T + b T^2
    FWHM(T) = c T + d T^2            (perfect crystal)
    FWHM(T) = G0 + c T + d T^2       (q = 0 SED proxy of an alloy: disorder broadening)

by weighted least squares (weights 1 / err^2).  These are the classical
limits of the cubic (three-phonon: linear in T) and quartic (four-phonon:
T^2) anharmonic terms (Balkanski, Wallis and Haro, PRB 28, 1928 (1983),
with n(omega) -> kT / (hbar omega)), which is what a classical MD
samples; no quantum correction is applied.  With fewer temperatures the
order drops (two: linear; one: no fit).  For a perfect crystal f(0) is
compared with the harmonic frequency of the same potential.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

from .output import write_json

THZ_TO_CM = 33.35640951981521
PROXY_MATCH = 0.10  # proxy peaks are matched across T within 10 % of frequency


def _load(paths):
    runs = []
    for p in paths:
        d = json.loads(Path(p).read_text())
        r = d.get("raman")
        if not r:
            raise ValueError(f"{p}: no 'raman' entry (run mdspec with a raman: block)")
        runs.append((float(r["temperature_K"]), r, str(p)))
    runs.sort(key=lambda x: x[0])
    proxies = {r["proxy"] for _, r, _ in runs}
    if len(proxies) > 1:
        raise ValueError(
            "--raman-shift: some results are the q = 0 SED proxy, some are not"
        )
    return runs, proxies.pop()


def _series(runs, proxy):
    """{key: {'harmonic_THz', 'degeneracy', 'rows': [(T, f0, f0_err, fwhm, fwhm_err)]}}."""
    ref = runs[0][1]["sets"]
    out = {}
    if not proxy:
        keys = [s["set"] for s in ref]
        for T, r, p in runs:
            if [s["set"] for s in r["sets"]] != keys:
                raise ValueError(
                    f"{p}: other Gamma sets than {runs[0][2]} (same unit cell?)"
                )
        active = [s for s in ref if s.get("raman_active")]
        pick = active if active else [s for s in ref if s.get("raman_active") is None]
        for s in pick:
            out[s["set"]] = {
                "harmonic_THz": s["harmonic_THz"],
                "degeneracy": s["degeneracy"],
                "rows": [],
            }
        for T, r, _ in runs:
            for s in r["sets"]:
                if s["set"] in out and s.get("f0") is not None:
                    h0 = out[s["set"]]["harmonic_THz"]
                    if abs(s["harmonic_THz"] / h0 - 1) > 0.01:
                        warnings.warn(
                            f"raman shift: set {s['set']}: the harmonic frequency differs by "
                            f"{s['harmonic_THz'] / h0 - 1:.1%} between runs (another lattice?)",
                            stacklevel=3,
                        )
                    out[s["set"]]["rows"].append(
                        (T, s["f0"], s["f0_err"], s["fwhm"], s["fwhm_err"])
                    )
        return out
    for j, s in enumerate(ref):
        out[j + 1] = {"harmonic_THz": None, "degeneracy": None, "rows": []}
    f_ref = np.array([s["f0"] for s in ref])
    for T, r, _ in runs:
        for s in r["sets"]:
            j = int(np.argmin(np.abs(f_ref - s["f0"])))
            if abs(s["f0"] / f_ref[j] - 1) <= PROXY_MATCH:
                out[j + 1]["rows"].append(
                    (T, s["f0"], s["f0_err"], s["fwhm"], s["fwhm_err"])
                )
    return out


def _powers(n: int, proxy: bool):
    """Powers of T fitted to f0 and FWHM with n temperatures: the T^2 term
    only with a degree of freedom left (f0: n >= 4; crystal FWHM: n >= 3)."""
    fp = [0, 1, 2] if n >= 4 else [0, 1] if n >= 2 else []
    if proxy:
        wp = [0, 1, 2] if n >= 4 else [0, 1] if n >= 2 else []
    else:
        wp = [1, 2] if n >= 3 else [1]
    return fp, wp


def fit(T, y, err, powers):
    """Weighted least squares of y = sum_p c_p T^p; returns (coef, err, reduced chi2).

    With all errors known the coefficient errors are scaled by sqrt(reduced
    chi2) when it exceeds 1; unweighted, they come from the residual scatter."""
    T, y, err = (np.asarray(x, float) for x in (T, y, err))
    A = np.column_stack([T**p for p in powers])
    ok = np.isfinite(err) & (err > 0)
    # all errors known: weights 1 / err^2; otherwise unweighted (and the
    # coefficient errors from the scatter)
    w = 1.0 / np.where(ok, err, 1.0) ** 2 if ok.all() else np.ones_like(y)
    Aw = A * np.sqrt(w)[:, None]
    coef, *_ = np.linalg.lstsq(Aw, y * np.sqrt(w), rcond=None)
    dof = len(y) - len(powers)
    chi2 = float(np.sum(w * (y - A @ coef) ** 2) / dof) if dof > 0 else float("nan")
    if dof <= 0:
        scale = 1.0 if ok.all() else float("nan")
    else:  # unweighted: the residual variance is the error scale
        scale = max(chi2, 1.0) if ok.all() else chi2
    cov = np.linalg.pinv(Aw.T @ Aw) * scale
    return coef, np.sqrt(np.clip(np.diag(cov), 0, None)), chi2


def run(
    paths, out_dir="raman_shift", prefix="raman_shift", log=print, plot=True
) -> dict:
    runs, proxy = _load(paths)
    series = _series(runs, proxy)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    temps = [T for T, _, _ in runs]
    log(
        f"[raman-shift] {len(runs)} runs at {', '.join(f'{t:.1f}' for t in temps)} K"
        + (" (q = 0 SED proxy, not Raman-weighted)" if proxy else "")
    )
    res, rows = {}, []
    for key, s in series.items():
        a = np.array(s["rows"], float)
        if not len(a):
            continue
        T, f0, f0e, w, we = a.T
        n = len(T)
        fp, wp = _powers(n, proxy)
        entry = {
            "set": key,
            "harmonic_THz": s["harmonic_THz"],
            "degeneracy": s["degeneracy"],
            "temperatures_K": T.tolist(),
            "f0_THz": f0.tolist(),
            "f0_err": f0e.tolist(),
            "fwhm_THz": w.tolist(),
            "fwhm_err": we.tolist(),
        }
        if fp:
            c, ce, chi = fit(T, f0, f0e, fp)
            entry["f0_fit"] = {
                "powers": fp,
                "coef": c.tolist(),
                "coef_err": ce.tolist(),
                "reduced_chi2": chi,
            }
            if s["harmonic_THz"]:
                entry["f0_at_0K_rel_dev_from_harmonic"] = float(
                    c[0] / s["harmonic_THz"] - 1
                )
        if wp:
            c, ce, chi = fit(T, w, we, wp)
            entry["fwhm_fit"] = {
                "powers": wp,
                "coef": c.tolist(),
                "coef_err": ce.tolist(),
                "reduced_chi2": chi,
            }
        res[str(key)] = entry
        for i in range(n):
            rows.append(
                [
                    key,
                    s["harmonic_THz"] or np.nan,
                    T[i],
                    f0[i],
                    f0e[i],
                    w[i],
                    we[i],
                    f0[i] * THZ_TO_CM,
                    w[i] * THZ_TO_CM,
                ]
            )
        msg = f"[raman-shift] set {key}"
        if s["harmonic_THz"]:
            msg += f" (harmonic {s['harmonic_THz']:.4f} THz, x{s['degeneracy']})"
        if "f0_fit" in entry:
            c, ce = entry["f0_fit"]["coef"], entry["f0_fit"]["coef_err"]
            msg += f": f(0) = {c[0]:.4f} +/- {ce[0]:.4f} THz"
            if len(c) > 1:
                msg += (
                    f", df/dT = {c[1] * THZ_TO_CM:.4g} +/- {ce[1] * THZ_TO_CM:.2g} "
                    "cm^-1/K at 0 K"
                )
            if "f0_at_0K_rel_dev_from_harmonic" in entry:
                msg += f" (f(0) vs harmonic {entry['f0_at_0K_rel_dev_from_harmonic']:+.3%})"
        log(msg)
    np.savetxt(
        out_dir / f"{prefix}.dat",
        np.array(rows) if rows else np.zeros((0, 9)),
        header="set harmonic_THz T_K f0_THz f0_err fwhm_THz fwhm_err f0_cm-1 fwhm_cm-1",
        fmt="%.8g",
    )
    summary = {
        "proxy": proxy,
        "raman_weighted": False,
        "model": "f0 = sum coef_p T^p, fwhm = sum coef_p T^p (classical MD: no quantum "
        "correction)",
        "inputs": [p for _, _, p in runs],
        "temperatures_K": temps,
        "sets": res,
    }
    write_json(out_dir / f"{prefix}.json", summary)
    from ..utils.optional_matplotlib import have_matplotlib

    if plot and have_matplotlib() and res:
        _plot(out_dir / f"{prefix}.png", res, proxy)
    log(f"[raman-shift] wrote {out_dir / prefix}.dat / .json")
    return summary


def _plot(path, res, proxy):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    for k, e in res.items():
        T = np.array(e["temperatures_K"])
        tt = np.linspace(0, T.max() * 1.05, 100)
        lab = f"set {k}" + (
            f" ({e['harmonic_THz']:.3f} THz)" if e["harmonic_THz"] else ""
        )
        line = ax[0].errorbar(T, e["f0_THz"], yerr=e["f0_err"], fmt="o", label=lab)
        col = line[0].get_color()
        if "f0_fit" in e:
            ff = e["f0_fit"]
            ax[0].plot(
                tt, sum(c * tt**p for c, p in zip(ff["coef"], ff["powers"])), color=col
            )
        if e["harmonic_THz"]:
            ax[0].plot([0], [e["harmonic_THz"]], "*", color=col, ms=10)
        ax[1].errorbar(
            T, e["fwhm_THz"], yerr=e["fwhm_err"], fmt="o", color=col, label=lab
        )
        if "fwhm_fit" in e:
            wf = e["fwhm_fit"]
            ax[1].plot(
                tt, sum(c * tt**p for c, p in zip(wf["coef"], wf["powers"])), color=col
            )
    ax[0].set(
        xlabel="T (K)",
        ylabel="f0 (THz)",
        title="peak frequency (star: harmonic)"
        + (" -- q = 0 SED proxy" if proxy else ""),
    )
    ax[1].set(xlabel="T (K)", ylabel="FWHM (THz)", title="linewidth (classical MD)")
    for a in ax:
        a.grid(ls=":", lw=0.5)
        a.legend(fontsize=8)
    fig.savefig(path, dpi=150)
    plt.close(fig)
