"""akitsushima.mdspec: spectra from MD trajectories -- complex permittivity
via the fluctuation-dissipation theorem (ADR-0050).

Ported from nozuchi 0.2.0a2 (commit 84dec4c of
/Users/yusuke/Claude_Code/dielectric_analysis) without behaviour changes
(ADR-0051): ``run`` takes the nozuchi-format configuration; the akitsushima
YAML (``born:`` + ``mdspec:``) is translated by ``mdspec.yaml_io``.
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np

from .. import __version__  # noqa: E402  (akitsushima's own version)

NOZUCHI_BASE = "0.2.0a2"  # the nozuchi release this port follows

from . import charges as ch
from . import config as _config
from . import fitting, optics, output, spectrum
from .dipole import compute_runs


def _eps_inf(value) -> np.ndarray:
    if isinstance(value, dict):
        return ch.read_outcar_eps_inf(value["outcar"])
    return ch._tensor(value)


def _source_temperatures(src: str, n_frames: int, n_skip: int, every: int) -> np.ndarray:
    """Instantaneous temperatures of one source over the kept frames of its trajectory file.

    n_frames frames were read from the file and its first n_skip are skipped.
    OUTCAR: one value per MD step, frame j (0-based) at step (j + 1) * every.
    thermo.log: aligned to the end of the log (the analysed frames are the last ones).
    """
    if ch.is_thermo_log(src):
        steps, tt = ch.read_thermo_log(src)
        return tt[steps > steps[-1] - (n_frames - n_skip) * every]
    return ch.read_outcar_temperatures(src)[n_skip * every : n_frames * every]


def _run_temperatures(cfg: dict, runs, log) -> list[float]:
    """Temperature of every analysed run [K] (ADR-0011 A2).

    A number in the YAML applies to all runs.  With `auto` and one
    temperature_source per trajectory file (same order), each run averages
    the sources of its own files over its kept frames; otherwise one mean
    over all sources is used for every run (warned for independent runs).
    """
    t = cfg["temperature"]
    if t != "auto":
        return [float(t)] * len(runs)
    tr, srcs = cfg["trajectory"], cfg["temperature_source"]
    every, skip = int(tr["frame_every"]), int(tr["skip_frames"])
    if len(srcs) == len(tr["files"]) and all("file_frames" in r.info for r in runs):
        out, k = [], 0
        for i, r in enumerate(runs):
            vals, left = [], skip
            for n in r.info["file_frames"]:
                drop = min(left, n)
                left -= drop
                vals.append(_source_temperatures(srcs[k], n, drop, every))
                k += 1
            allt = np.concatenate(vals)
            if not len(allt):
                raise ValueError(f"temperature: auto found no temperatures for run {i + 1}")
            out.append(float(allt.mean()))
            log(
                f"[temperature] auto, run {i + 1}: {allt.mean():.2f} K from {len(allt)} values "
                f"(std {allt.std():.1f} K)"
            )
        return out
    if len(runs) > 1:
        warnings.warn(
            f"temperature: auto with {len(srcs)} temperature_source entries for "
            f"{len(tr['files'])} trajectory files: one mean temperature is used for every run "
            "(give one source per file for per-run temperatures, ADR-0011)",
            stacklevel=2,
        )
    return [_temperature(cfg, len(runs[0].dipole), log)] * len(runs)


def _temperature(cfg: dict, n_frames: int, log) -> float:
    """One mean temperature over all sources (0.2.0a1 behaviour, used as the fallback)."""
    tr = cfg["trajectory"]
    every, skip, stride = int(tr["frame_every"]), int(tr["skip_frames"]), int(tr["stride"])
    temps = []
    for src in cfg["temperature_source"]:
        if ch.is_thermo_log(src):
            steps, tt = ch.read_thermo_log(src)
            # align to the end of the run: the analysed frames are the last ones
            first_step = steps[-1] - n_frames * every * stride
            temps.append(tt[steps > first_step])
        else:
            temps.append(ch.read_outcar_temperatures(src))
    if not any(len(x) for x in temps):
        raise ValueError("temperature: auto found no temperatures in temperature_source")
    if not ch.is_thermo_log(cfg["temperature_source"][0]):
        allt = np.concatenate(temps)[skip * every :]
    else:
        allt = np.concatenate(temps)
    log(f"[temperature] auto: {allt.mean():.2f} K from {len(allt)} values (std {allt.std():.1f} K)")
    return float(allt.mean())


_COMP = {"xx": 0, "yy": 1, "zz": 2, "iso": None}


def _fit(cfg, res, freq, unit, eps_inf, prefix, comp, log, file_tag=""):
    """Fit one component (ADR-0005; terms: auto and per-component fits, ADR-0054 B7)."""
    fc = cfg["fit"]
    ij = _COMP[comp]

    def pick(t):
        return spectrum.iso(t) if ij is None else t[:, ij, ij]

    f_thz = freq * spectrum.UNIT_SCALE[unit] / 1e12
    lo, hi = fc["freq_range"] or (freq[1], freq[-1])
    sel = (freq >= lo) & (freq <= hi)
    einf = float(spectrum.iso(eps_inf)) if ij is None else float(eps_inf[ij, ij])
    fcc = fc
    if fc["terms"] == "auto":
        terms = fitting.auto_terms(
            fc["model"],
            ij,
            f_thz[sel],
            pick(res["eps_re"])[sel],
            pick(res["eps_im"])[sel],
            res.get("mode_table"),
            optics.peaks,
        )
        f_sel = f_thz[sel]
        if fc["model"] == "additive":
            terms = [t for t in terms if f_sel[0] <= t["f0"] <= f_sel[-1]]
        fcc = dict(fc, terms=terms, candidates=None)
        log(f"[fit] {comp}: terms auto -> {len(terms)} term(s) ({fc['model']})")
    best, fit_all = fitting.fit_with_candidates(
        f_thz[sel],
        pick(res["eps_re"])[sel],
        pick(res["eps_im"])[sel],
        einf,
        fcc,
        pick(res["eps_re_err"])[sel],
        pick(res["eps_im_err"])[sel],
    )
    fit_plot = {"freq": freq[sel], "fit_re": best["fit_re"], "fit_im": best["fit_im"]}
    fit_out = {k: v for k, v in best.items() if k not in ("fit_re", "fit_im")}
    np.savetxt(
        f"{prefix}_fit{file_tag}.dat",
        np.column_stack([freq[sel], best["fit_re"], best["fit_im"]]),
        header=f"freq_{unit} eps_re_fit eps_im_fit  ({comp}, {best['model']})",
        fmt="%.10e",
    )
    log(f"[fit] {comp}: BIC {best['bic']:.2f}, reduced chi2 {best['reduced_chi2']:.3f}")
    for nm, v, e in zip(best["names"], best["params"], best["errors"]):
        tag = " (at bound)" if nm in best["at_bound"] else ""
        log(f"      {nm:28s} {v:12.6g} +/- {e:.3g}{tag}")
    return fit_out, fit_plot, fit_all


def _optics_errors(opt_sum, res, freq, unit, eps_inf):
    """Run-to-run errors of the TO / LO peaks (ADR-0054 B3); null for one run or when
    the runs do not all show the same number of peaks."""
    n_runs = res["n_runs"]
    per = []
    if n_runs > 1:
        for re_r, im_r in zip(res["per_run_re"], res["per_run_im"]):
            _, s_r = optics.analyse(
                freq,
                freq * spectrum.UNIT_SCALE[unit],
                eps_inf[None] + re_r,
                im_r,
                res[f"static_{res['estimator']}"],
                eps_inf,
            )
            per.append(s_r)
    for lab, entry in opt_sum.items():
        for key in ("to_peaks", "lo_peaks"):
            e = None
            if per and all(len(s[lab][key]) == len(entry[key]) for s in per) and entry[key]:
                v = np.array([s[lab][key] for s in per], float)
                e = (v.std(axis=0, ddof=1) / np.sqrt(len(v))).tolist()
            entry[f"{key}_err"] = e


def _dielectric(cfg: dict, prefix: Path, log) -> tuple[dict, list[str]]:
    """The permittivity analysis (ADR-0050..0054): writes its files and returns
    the summary entries and the result lines logged after the warnings."""
    runs, z, header = compute_runs(cfg, log)
    from .check import settings_warnings  # ADR-0054 B4: POTIM / NBLOCK vs the YAML

    settings_warnings(cfg)
    temps = _run_temperatures(cfg, runs, log)
    temperature = float(np.mean(temps))
    masses, msrc = None, None
    if cfg["dipole"]["model"] != "external":
        masses, msrc, outcars = ch.run_masses(cfg, header)
        if (
            not outcars
            and not cfg["masses"]
            and not cfg.get("masses_source")
            and not header.comment.lower().startswith("akitsushima")
        ):
            warnings.warn(
                "no OUTCAR or masses given: standard atomic weights used for the f-sum "
                "normalisation (VASP POMASS may differ, ADR-0002)",
                stacklevel=2,
            )
    eps_inf = _eps_inf(cfg["epsilon_inf"])
    res = spectrum.analyse(runs, z, masses, temps, eps_inf, cfg["spectrum"], log)

    unit = cfg["spectrum"]["freq_unit"]
    freq = res["freq_hz"] / spectrum.UNIT_SCALE[unit]
    fmax = cfg["spectrum"]["freq_max"]
    keep = freq <= float(fmax) if fmax else np.ones(len(freq), bool)
    for k in (
        "eps_re",
        "eps_im",
        "eps_re_err",
        "eps_im_err",
        "kk_iso",
        "mode_eps_im",
        "mode_eps_im_diag",
    ):
        if k in res:
            res[k] = res[k][keep]
    for k in ("per_run_re", "per_run_im"):
        if res.get(k) is not None:
            res[k] = res[k][:, keep]
    freq = freq[keep]

    fit_out, fit_plot, fit_all = None, None, None
    if cfg["fit"] is not None:
        comp = cfg["fit"]["use_component"]
        if comp == "all":  # every component separately, keyed by component (ADR-0054 B7)
            fit_out, fit_all = {}, None
            for c in ("xx", "yy", "zz", "iso"):
                o, pl, _ = _fit(cfg, res, freq, unit, eps_inf, prefix, c, log, f"_{c}")
                fit_out[c] = o
                if c == "iso":
                    fit_plot = pl
        else:
            fit_out, fit_plot, fit_all = _fit(cfg, res, freq, unit, eps_inf, prefix, comp, log)

    est = res["estimator"]
    opt_q, opt_sum = optics.analyse(
        freq,
        freq * spectrum.UNIT_SCALE[unit],
        res["eps_re"],
        res["eps_im"],
        res[f"static_{est}"],
        eps_inf,
    )
    _optics_errors(opt_sum, res, freq, unit, eps_inf)
    optics.write(Path(f"{prefix}_optics.dat"), freq, unit, opt_q)
    output.write_eps(Path(f"{prefix}_eps.dat"), freq, unit, res)
    output.write_eps_tensor(Path(f"{prefix}_eps_tensor.dat"), freq, unit, res)
    if "mode_eps_im" in res:
        output.write_modes(Path(f"{prefix}_modes.dat"), freq, unit, res)
    output.write_acf(Path(f"{prefix}_acf.dat"), res)
    # one dipole file per run when there are several (ADR-0011 A3)
    if len(runs) == 1:
        output.write_dipole(Path(f"{prefix}_dipole.dat"), runs[0])
    else:
        for i, r in enumerate(runs, start=1):
            output.write_dipole(Path(f"{prefix}_dipole_run{i}.dat"), r)
    np.savez(
        f"{prefix}.npz",
        freq=freq,
        eps_re=res["eps_re"],
        eps_im=res["eps_im"],
        eps_re_err=res["eps_re_err"],
        eps_im_err=res["eps_im_err"],
        acf=res["acf"],
        dipole=runs[0].dipole,  # run 1, kept for compatibility
        n_runs=len(runs),
        **{f"dipole_run{i}": r.dipole for i, r in enumerate(runs, start=1)},
    )
    # akitsushima's optional-matplotlib convention: without it the
    # figure is skipped with one warning (ADR-0051), not an ImportError.
    from ..utils.optional_matplotlib import have_matplotlib

    if cfg["output"]["plot"] and have_matplotlib():
        output.plot(
            Path(f"{prefix}_dielectric.png"),
            runs[0],
            freq,
            unit,
            res,
            fit_plot,
            (
                "iso"
                if not cfg["fit"] or cfg["fit"]["use_component"] == "all"
                else cfg["fit"]["use_component"]
            ),
            optics=opt_q,
            n_runs=len(runs),
        )
        if "mode_eps_im" in res:  # ADR-0054 B6
            output.plot_modes(Path(f"{prefix}_modes.png"), freq, unit, res)

    est = res["estimator"]
    static = res[f"static_{est}"]
    static_err = res[f"static_{est}_err"]
    part = {
        "estimator": est,
        "eps_static": static,
        "eps_static_err": static_err,
        "eps_static_iso": float(spectrum.iso(static)),
        "eps_static_iso_err": float(np.sqrt(np.sum(np.diag(static_err) ** 2)) / 3),
        "eps_static_raw": res["static_raw"],
        "eps_static_raw_err": res["static_raw_err"],
        # pooled block and run-to-run errors; the headline *_err is the larger of the two
        # below 5 runs, the run-to-run error from 5 runs on (ADR-0054 B3)
        "eps_static_err_block": res[f"static_{est}_err_block"],
        "eps_static_err_runs": res[f"static_{est}_err_runs"],
        "eps_static_fsum": res["static_fsum"],
        "eps_static_fsum_err": res["static_fsum_err"],
        "eps_static_mode": res["static_mode"],
        "eps_static_mode_err": res["static_mode_err"],
        "modes": res["modes"],
        "eps_static_force": res["static_force"],
        "eps_static_force_err": res["static_force_err"],
        "eps_static_force_err_block": res["static_force_err_block"],
        "eps_static_force_err_runs": res["static_force_err_runs"],
        "n_runs": res["n_runs"],
        "mode_basis": res.get("mode_basis"),
        "eps_static_mode_effective_norm": res.get("static_mode_effective_norm"),
        "force_modes": res["force_modes"],
        "optics": opt_sum,
        "mode_table": res.get("mode_table"),
        "mode_residual": res.get("mode_residual"),
        "fsum_ratio_md_over_exact": res["fsum_ratio"],
        "eps_inf": eps_inf,
        "temperature_K": temperature,
        "temperature_K_per_run": temps,
        "volume_A3": res["volume_A3"],
        "n_frames": res["n_frames"],
        "dt_fs": runs[0].dt_fs,
        "max_lag_ps": res["max_lag"] * res["dt_s"] * 1e12,
        "freq_resolution": 1.0 / (res["nfft"] * res["dt_s"]) / spectrum.UNIT_SCALE[unit],
        "freq_unit": unit,
        "drift_ratio": res["drift_ratio"],
        "acf_tail_ratio": res["acf_tail_ratio"],
        "kk_rms_dev_rel": res.get("kk_rms_dev_rel"),
        "masses_source": msrc,
        "fit": fit_out,
        "fit_candidates_bic": [r["bic"] for r in fit_all] if fit_all else None,
    }
    lines = []
    iso_s, iso_e = part["eps_static_iso"], part["eps_static_iso_err"]
    lines.append(
        f"[result] eps_s (iso, {est}) = {iso_s:.4f} +/- {iso_e:.4f}; diag "
        f"{np.round(np.diag(static), 4).tolist()}"
    )
    if res["static_force"] is not None:
        lines.append(
            f"[result] force-based eps_s diag = {np.round(np.diag(res['static_force']), 4).tolist()}"
            f" +/- {np.round(np.diag(res['static_force_err']), 4).tolist()} (reported, ADR-0009)"
        )
    if res["fsum_ratio"][0] is not None:
        lines.append(
            f"[result] f-sum ratio <Mdot^2>_MD / exact = {np.round(res['fsum_ratio'][0], 3).tolist()}"
        )
    return part, lines


def run(cfg: dict | str | Path, log=print) -> dict:
    """Run the full analysis for a validated config (or a YAML path); return the summary."""
    if not isinstance(cfg, dict):
        cfg = _config.load(cfg)
    t0 = time.perf_counter()
    out_dir = Path(cfg["output"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = out_dir / cfg["output"]["prefix"]
    part, lines, vib = {}, [], {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if cfg.get("dielectric", True):
            part, lines = _dielectric(cfg, prefix, log)
        if cfg.get("vdos") is not None:  # VDOS / SED (ADR-0055)
            from . import vibration

            vib = vibration.run(cfg, prefix, log)
    summary = {
        "akitsushima_version": __version__,
        "nozuchi_base": NOZUCHI_BASE,
        **part,
        **vib,
        "warnings": [str(w.message) for w in caught],
        "config": cfg,
        "wall_time_s": time.perf_counter() - t0,
    }
    for w in caught:
        log(f"[warning] {w.message}")
    output.write_json(Path(f"{prefix}_results.json"), summary)
    for ln in lines:
        log(ln)
    log(f"[done] outputs in {out_dir} ({summary['wall_time_s']:.1f} s)")
    return summary
