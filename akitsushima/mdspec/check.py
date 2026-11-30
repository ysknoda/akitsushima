"""`nozuchi check`: quality diagnostics of the input runs (ADR-0010, F3).

Reads the same configuration as `mdspec.run` and reports, per item, OK / WARN / INFO
with the measured value and the threshold (justified in ADR-0010), without
writing permittivity files:

  temperature   instantaneous T: mean vs the INCAR TEBEG (VASP), std vs the
                canonical kinetic std T sqrt(2 / 3N), change over the run
  energy        conserved-energy drift (OSZICAR "E=" or akitsushima
                thermo.log E_tot) relative to 3 kB T per atom over the run
  rigid drift   centre-of-mass motion during the run, and the rigid offset
                removed by the site mapping
  equipartition mean kinetic energy of the IR Gamma modes, <Qdot_m^2> / kB T
                (INFO on the spread: a canonical draw spreads like Exp(1))
  relaxation    dipole ACF tail and diffusive M(t) drift
  statistics    relative error of eps_s per component and the run length /
                number of runs needed for a target relative error
  md settings   (ADR-0054 B4) time step and frame interval of the MD against
                the YAML, ensemble of the production run, the highest IR
                mode against the Nyquist frequency of the frames; read from
                a VASP OUTCAR header or an akitsushima md_checkpoint.npz
                next to the trajectory
  figure        <prefix>_check.png: T(t), E(t), mode kinetic ratios, ACF
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np

from . import charges as ch
from . import spectrum
from .constants import EV, KB
from .dipole import RunStream, compute_runs, remove_reference
from .trajectory import iter_chunks, read_header

# thresholds (ADR-0010; values measured on the validation runs, ADR-0006)
T_STD_RATIO = (0.4, 1.5)  # NVE harmonic ~0.71; Nose-Hoover SMASS = 0 NVT ~2.5
T_CHANGE = 0.05  # |T_end - T_start| / T over the run (urea 18 %, ZnO 8 %)
E_DRIFT = 0.05  # energy drift over the run / (3 kB T per atom)
COM_DRIFT_A = 0.1  # centre-of-mass motion during the run
KIN_MEAN_SIGMA = 3.0  # |mean(<Qdot^2> / kT) - 1| sqrt(n_modes)
T_TARGET_SIGMA = 3.0  # |<T> / TEBEG - 1| in units of the canonical 1 / sqrt(3N)
ACF_TAIL = 0.1
DRIFT_RATIO = 2.5
# Highest IR mode / Nyquist frequency of the frames (ADR-0054 B4): for an analytic
# damped oscillator (FWHM 0.1 f0) the integrated eps'' line error is 0.56 % at 0.6
# and passes 1 % near 0.64; the peak height passes 1 % near 0.83.
NYQUIST_FRACTION = 0.6
# VASP header keys read before the first ionic step
_VASP_KEYS = ("POTIM", "NBLOCK", "TEBEG", "SMASS", "MDALGO", "ANDERSEN_PROB", "ISIF")


def _item(name, status, value, threshold, note=""):
    return {
        "item": name,
        "status": status,
        "value": value,
        "threshold": threshold,
        "note": note,
    }


def _temperatures(cfg):
    out = []
    for src in cfg["temperature_source"] or []:
        if ch.is_thermo_log(src):
            _, t = ch.read_thermo_log(src)
            out.append((src, t))
        else:
            out.append((src, ch.read_outcar_temperatures(src)))
    return out


def vasp_header(outcar, max_lines: int = 200000) -> dict:
    """POTIM, NBLOCK, TEBEG, SMASS, MDALGO, ANDERSEN_PROB, ISIF and LANGEVIN_GAMMA from the
    header of a VASP OUTCAR (before the first ionic step); absent keys are left out."""
    out, rx = {}, {k: re.compile(rf"^\s*{k}\s*=\s*([-+.\dEe]+)") for k in _VASP_KEYS}
    lg = re.compile(r"^\s*LANGEVIN_GAMMA\s*=\s*(.*)")
    with open(outcar, errors="replace") as fh:
        for i, ln in enumerate(fh):
            if "Iteration" in ln or i > max_lines:
                break
            for k, r in rx.items():
                if k not in out:
                    m = r.match(ln)
                    if m:
                        out[k] = float(m.group(1).rstrip(";"))
            if "LANGEVIN_GAMMA" not in out:
                m = lg.match(ln)
                if m:
                    vals = re.findall(r"[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?", m.group(1))
                    out["LANGEVIN_GAMMA"] = [float(v) for v in vals]
    return out


def _tebeg(src) -> float | None:
    """TEBEG of a VASP temperature source: OUTCAR header, else the INCAR next to it."""
    if ch.is_thermo_log(src):
        return None
    t = vasp_header(src).get("TEBEG")
    if t is None:
        inc = Path(src).with_name("INCAR")
        if inc.exists():
            m = re.search(r"^\s*TEBEG\s*=\s*([\d.]+)", inc.read_text(), re.MULTILINE)
            t = float(m.group(1)) if m else None
    return t


def _vasp_ensemble(h: dict) -> tuple[str, str]:
    """(ensemble, status) of a VASP MD run from its header (VASP wiki MDALGO, SMASS):
    NVE OK; Nose-Hoover (chain) and CSVR INFO; Langevin, Andersen and velocity scaling WARN
    (they perturb the trajectory and broaden or distort the correlations)."""
    mdalgo, smass = int(h.get("MDALGO", 0)), h.get("SMASS", 0.0)
    if mdalgo == 0:
        if smass == -3:
            return "NVE", "OK"
        if smass == -1:
            return "velocity scaling (SMASS = -1)", "WARN"
        if smass >= 0:
            return "Nose-Hoover (SMASS >= 0)", "INFO"
        return f"MDALGO 0, SMASS {smass:g}", "INFO"
    if mdalgo == 1:
        return (
            ("Andersen", "WARN") if h.get("ANDERSEN_PROB", 0.0) > 0 else ("NVE", "OK")
        )
    if mdalgo == 2:
        return "Nose-Hoover", "INFO"
    if mdalgo == 3:
        g = h.get("LANGEVIN_GAMMA", [])
        return (
            ("Langevin", "WARN")
            if any(x != 0 for x in g)
            else ("NVE (MDALGO 3, gamma 0)", "OK")
        )
    if mdalgo == 4:
        return "Nose-Hoover chain", "INFO"
    if mdalgo == 5:
        return "CSVR", "INFO"
    return f"MDALGO {mdalgo}", "INFO"


_AKI_ENSEMBLE = {
    "nve": ("NVE", "OK"),
    "nvt": ("Nose-Hoover chain (akitsushima nvt)", "INFO"),
    "csvr": ("CSVR (akitsushima)", "INFO"),
    "langevin": ("Langevin (akitsushima)", "WARN"),
    "npt": ("NPT, Nose-Hoover chain (akitsushima)", "INFO"),
}


def md_settings(cfg) -> list[dict]:
    """Settings of the MD that wrote each trajectory file (ADR-0054 B4).

    Sources: an akitsushima ``md_checkpoint.npz`` next to the trajectory (md
    writes it into its output_dir by default), else a VASP OUTCAR -- the
    temperature_source entry of the same index, or one next to the trajectory.
    Files without either are skipped.
    """
    files = cfg["trajectory"]["files"]
    srcs = cfg["temperature_source"] or []
    out, seen = [], set()
    for i, f in enumerate(files):
        ck = Path(f).with_name("md_checkpoint.npz")
        if ck.exists():
            if str(ck) in seen:
                continue
            seen.add(str(ck))
            try:
                from ..solvers._checkpoint import load_checkpoint

                st = load_checkpoint(str(ck))[0]["settings"]
            except (OSError, ValueError, KeyError):
                continue
            ens, status = _AKI_ENSEMBLE.get(
                st.get("ensemble", ""), (st.get("ensemble"), "INFO")
            )
            out.append(
                {
                    "source": str(ck),
                    "timestep_fs": float(st["timestep"]),
                    "frame_every": int(st["traj_every"]),
                    "ensemble": ens,
                    "ensemble_status": status,
                    # nve: md.temperature is the initial Maxwell-Boltzmann draw, not a target
                    "target_T": st.get("temperature")
                    if st.get("ensemble") != "nve"
                    else None,
                    "variable_cell": st.get("ensemble") == "npt",
                }
            )
            continue
        cand = [srcs[i]] if i < len(srcs) and not ch.is_thermo_log(srcs[i]) else []
        cand.append(str(Path(f).with_name("OUTCAR")))
        oc = next((c for c in cand if Path(c).exists()), None)
        if oc is None or oc in seen:
            continue
        seen.add(oc)
        h = vasp_header(oc)
        if "POTIM" not in h:
            continue
        ens, status = _vasp_ensemble(h)
        tebeg = h.get("TEBEG") or _tebeg(oc)
        out.append(
            {
                "source": oc,
                "timestep_fs": h["POTIM"],
                "frame_every": int(h.get("NBLOCK", 1)),
                "ensemble": ens,
                "ensemble_status": status,
                "target_T": tebeg,
                "variable_cell": h.get("ISIF", 0) >= 3,
            }
        )
    return out


def settings_items(cfg, settings=None) -> list[dict]:
    """Check items: time step and frame interval against the YAML, ensemble, NPT."""
    tr = cfg["trajectory"]
    items = []
    for st in md_settings(cfg) if settings is None else settings:
        where = f"{Path(st['source']).parent.name}/{Path(st['source']).name}"
        dt_ok = abs(st["timestep_fs"] / float(tr["timestep_fs"]) - 1) < 1e-6
        items.append(
            _item(
                f"MD time step vs trajectory.timestep_fs ({where})",
                "OK" if dt_ok else "WARN",
                st["timestep_fs"],
                float(tr["timestep_fs"]),
                ""
                if dt_ok
                else "the frequency axis and all rates scale with the time step",
            )
        )
        fe_ok = st["frame_every"] == int(tr["frame_every"])
        items.append(
            _item(
                f"MD frame interval (NBLOCK / traj_every) vs trajectory.frame_every ({where})",
                "OK" if fe_ok else "WARN",
                st["frame_every"],
                int(tr["frame_every"]),
                "" if fe_ok else "the time between frames sets the frequency axis",
            )
        )
        items.append(
            _item(
                f"ensemble of the production run ({where})",
                st["ensemble_status"],
                st["ensemble"],
                "NVE",
                {
                    "OK": "",
                    "INFO": "deterministic thermostat: weak effect on the correlations",
                    "WARN": "stochastic or rescaling thermostat: it damps and broadens the "
                    "lines; use an NVE production run",
                }[st["ensemble_status"]],
            )
        )
        if st["variable_cell"]:
            items.append(
                _item(
                    f"variable cell ({where})",
                    "INFO",
                    True,
                    None,
                    "NPT is experimental (ADR-0011 A1): displacement-form dipole, no forces",
                )
            )
    return items


def settings_warnings(cfg) -> None:
    """`run` warns about a time step or frame interval that differs from the MD's."""
    try:
        items = settings_items(cfg)
    except (OSError, ValueError):
        return
    for it in items:
        if it["status"] == "WARN" and it["item"].startswith("MD "):
            warnings.warn(
                f"{it['item']}: {it['value']} in the MD, {it['threshold']} in the YAML "
                "(ADR-0054 B4)",
                stacklevel=3,
            )


def read_energy(path) -> np.ndarray:
    """Conserved energy per MD step [eV]: OSZICAR 'E=' or thermo.log E_tot (every logged step)."""
    path = Path(path)
    if ch.is_thermo_log(path):
        with open(path) as fh:
            head = fh.readline().split()
        col = next((i for i, h in enumerate(head) if h.startswith("E_tot")), None)
        if col is None:
            raise ValueError(f"{path}: no E_tot column")
        return np.loadtxt(path, skiprows=1, ndmin=2)[:, col]
    rx = re.compile(r"\sE=\s*([-+.\dEe]+)")
    vals = []
    with open(path) as fh:
        for ln in fh:
            if " T=" in ln:
                m = rx.search(ln)
                if m:
                    vals.append(float(m.group(1)))
    return np.array(vals)


def _energy_files(cfg, given):
    if given:
        return list(given)
    found = []
    for src in cfg["temperature_source"] or []:
        p = Path(src)
        cand = p if ch.is_thermo_log(p) else p.with_name("OSZICAR")
        if cand.exists():
            found.append(str(cand))
    return found


def _com_motion(cfg, header, masses) -> float:
    """Largest centre-of-mass displacement [A] during a run (worst run).

    Displacement form as for M (ADR-0011 A1): with a variable cell the
    absolute centre of mass would follow the cell fluctuations.
    """
    m = np.asarray(masses, float)
    files = cfg["trajectory"]["files"]
    groups = (
        [files] if cfg["trajectory"]["mode"] == "concatenate" else [[f] for f in files]
    )
    worst = 0.0
    for grp in groups:
        stream, com = RunStream(), []
        for f in grp:
            for chunk in iter_chunks(f, read_header(f, cfg["trajectory"]["species"])):
                rel = stream(chunk.frac, chunk.lattice)
                com.append(np.einsum("k,tkb,tbc->tc", m, rel, chunk.lattice))
        com = remove_reference(
            np.concatenate(com), stream.lattice, stream.offset, m, "mass"
        )
        com /= m.sum()
        worst = max(worst, float(np.linalg.norm(com - com[0], axis=1).max()))
    return worst


def check(cfg: dict, log=print, energy_files=None, target: float = 0.02) -> dict:
    """Run the diagnostics; return {'items': [...], 'n_warn': int}."""
    from . import _eps_inf, _run_temperatures

    if not cfg.get("dielectric", True):
        raise ValueError(
            "mdspec --check diagnoses the permittivity run (dipole, temperature, f-sum); "
            "with dielectric: false the VDOS / SED run reports its own Nyquist check"
        )
    items = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        runs, z, header = compute_runs(cfg, log=lambda *a: None)
        n_atoms = header.n_atoms
        temps = _run_temperatures(cfg, runs, lambda *a: None)
        temperature = float(np.mean(temps))
        masses = None
        if cfg["dipole"]["model"] != "external":
            masses, _, _ = ch.run_masses(cfg, header)
        res = spectrum.analyse(
            runs, z, masses, temps, _eps_inf(cfg["epsilon_inf"]), cfg["spectrum"], log
        )
    dt_ps = runs[0].dt_fs * 1e-3
    settings = md_settings(cfg)
    items.extend(settings_items(cfg, settings))
    t_run_ps = float(np.mean([len(r.dipole) for r in runs]) * dt_ps)

    # temperature
    for src, t in _temperatures(cfg):
        if len(t) < 4:
            continue
        sig_can = t.mean() * np.sqrt(2.0 / (3.0 * n_atoms))
        ratio = float(t.std() / sig_can)
        ok = T_STD_RATIO[0] <= ratio <= T_STD_RATIO[1]
        items.append(
            _item(
                f"temperature std / canonical ({Path(src).parent.name}/{Path(src).name})",
                "OK" if ok else "WARN",
                round(ratio, 3),
                list(T_STD_RATIO),
                f"T = {t.mean():.1f} +/- {t.std():.1f} K; NVE of a harmonic solid gives ~0.71",
            )
        )
        tebeg = next(
            (
                st["target_T"]
                for st in settings
                if st["target_T"] and Path(st["source"]).parent == Path(src).parent
            ),
            None,
        ) or _tebeg(src)
        if tebeg:
            sig = 1.0 / np.sqrt(
                3.0 * n_atoms
            )  # canonical relative std of E (harmonic solid)
            rel_t = float(t.mean() / tebeg - 1.0)
            items.append(
                _item(
                    f"mean T vs the target (TEBEG / md.temperature) ({Path(src).parent.name})",
                    "OK" if abs(rel_t) <= T_TARGET_SIGMA * sig else "WARN",
                    round(rel_t, 4),
                    round(T_TARGET_SIGMA * sig, 4),
                    f"<T> {t.mean():.1f} K vs {tebeg:.1f} K; an NVE start drawn from the canonical "
                    f"ensemble scatters by {sig:.1%} (1 sigma); a larger offset means a poor "
                    "equilibration (e.g. Nose-Hoover SMASS = 0)",
                )
            )
        q = max(1, len(t) // 10)
        change = float((t[-q:].mean() - t[:q].mean()) / t.mean())
        items.append(
            _item(
                f"temperature change over the run ({Path(src).name})",
                "OK" if abs(change) <= T_CHANGE else "WARN",
                round(change, 4),
                T_CHANGE,
                f"{t[:q].mean():.1f} K -> {t[-q:].mean():.1f} K (first / last 10 %)",
            )
        )

    # energy drift
    for ef in _energy_files(cfg, energy_files):
        e = read_energy(ef)
        if len(e) < 4:
            continue
        step_ps = float(cfg["trajectory"]["timestep_fs"]) * 1e-3
        if ch.is_thermo_log(ef):
            steps, _ = ch.read_thermo_log(ef)
            tt = steps * step_ps
        else:
            tt = np.arange(len(e)) * step_ps
        slope = float(np.polyfit(tt, e, 1)[0])  # eV / ps
        per_atom = slope / n_atoms * 1e3  # meV / atom / ps
        rel = abs(slope * (tt[-1] - tt[0]) / n_atoms) / (3 * KB * temperature / EV)
        items.append(
            _item(
                f"energy drift ({Path(ef).parent.name}/{Path(ef).name})",
                "OK" if rel <= E_DRIFT else "WARN",
                round(float(rel), 4),
                E_DRIFT,
                f"{per_atom:+.3f} meV/atom/ps over {tt[-1] - tt[0]:.1f} ps (relative to 3 kT/atom)",
            )
        )

    # rigid drift
    if masses is not None:
        com = _com_motion(cfg, header, masses)
        items.append(
            _item(
                "centre-of-mass motion during the run (A)",
                "OK" if com <= COM_DRIFT_A else "WARN",
                round(com, 4),
                COM_DRIFT_A,
                "VASP removes the drift at the NVE start; motion here is a thermostat or input issue",
            )
        )
    for msg in dict.fromkeys(str(w.message) for w in caught):
        if "rigid translation" in msg:
            items.append(
                _item(
                    "rigid offset removed by the site mapping", "INFO", None, None, msg
                )
            )

    # equipartition per Gamma mode.  A single NVE run of a weakly anharmonic crystal keeps the
    # mode energies it started with, and those are a canonical draw: each E_m ~ kT Exp(1), so
    # <Qdot_m^2> / kT spreads widely (0.27-1.5 for SiC after a Langevin NVT) even for a perfect
    # start.  Only the mean over the modes, 1 +/- 1 / sqrt(n) canonically, is tested (ADR-0010).
    if res.get("modes"):
        kr = np.concatenate([np.asarray(m["kinetic_ratio"]) for m in res["modes"]])
        dev = abs(kr.mean() - 1.0) * np.sqrt(len(kr))
        items.append(
            _item(
                "Gamma-mode kinetic energy <Qdot^2> / kT: mean over IR modes",
                "OK" if dev <= KIN_MEAN_SIGMA else "WARN",
                round(float(kr.mean()), 3),
                f"1 +/- {KIN_MEAN_SIGMA:g}/sqrt({len(kr)})",
                f"range {kr.min():.2f}-{kr.max():.2f}: a canonical draw spreads like Exp(1); fsum "
                "is biased by the spread, mode and force estimators are not; average over seeds",
            )
        )

    # relaxation
    tail = np.abs(np.asarray(res["acf_tail_ratio"])).max()
    items.append(
        _item(
            "dipole ACF tail C/C(0)",
            "OK" if tail <= ACF_TAIL else "WARN",
            round(float(tail), 4),
            ACF_TAIL,
        )
    )
    dr = max(res["drift_ratio"])
    items.append(
        _item(
            "M(t) diffusive drift ratio",
            "OK" if dr <= DRIFT_RATIO else "WARN",
            round(float(dr), 3),
            DRIFT_RATIO,
        )
    )

    # statistics and the run length needed for `target`
    est = res["estimator"]
    d_eps = np.diag(np.asarray(res[f"static_{est}"]) - res["eps_inf"])
    err = np.diag(np.asarray(res[f"static_{est}_err"]))
    rel = np.abs(err / np.where(d_eps != 0, d_eps, np.nan))
    worst = float(np.nanmax(rel)) if np.isfinite(rel).any() else float("nan")
    n_runs = len(runs)
    factor = (worst / target) ** 2 if np.isfinite(worst) else float("nan")
    if factor <= 1:
        need = "met by the present data"
        if n_runs == 1:
            need += (
                " (block error only; use 3 or more independent runs for seed scatter)"
            )
    elif n_runs > 1:
        need = f"about {int(np.ceil(n_runs * factor))} runs of {t_run_ps:.1f} ps (run-to-run error)"
    else:
        need = (
            f"about {t_run_ps * factor:.0f} ps in one run (block error); seed-to-seed scatter is "
            "not included -- use 3 or more independent runs"
        )
    items.append(
        _item(
            f"relative error of Delta eps_s ({est}, worst component)",
            "OK" if worst <= target else "WARN",
            round(worst, 4),
            target,
            f"per component {np.round(rel, 4).tolist()}; for {target:.0%}: {need}",
        )
    )
    # highest IR mode against the Nyquist frequency of the frames (ADR-0054 B4)
    f_nyq = 1.0 / (2.0 * runs[0].dt_fs * 1e-3)  # THz
    if res.get("modes"):
        f_top = float(np.max(np.abs(res["modes"][0]["freq_harmonic"])))
        ratio = f_top / f_nyq
        items.append(
            _item(
                "highest IR mode / Nyquist frequency of the frames",
                "OK" if ratio <= NYQUIST_FRACTION else "WARN",
                round(ratio, 3),
                NYQUIST_FRACTION,
                f"{f_top:.2f} THz vs {f_nyq:.2f} THz; above {NYQUIST_FRACTION} the eps'' line "
                "of a broad mode is distorted by > 0.5 % (write frames more often)",
            )
        )
    else:
        items.append(
            _item(
                "highest IR mode / Nyquist frequency of the frames",
                "INFO",
                None,
                NYQUIST_FRACTION,
                f"no Gamma modes: Nyquist frequency {f_nyq:.2f} THz, compare with the spectrum",
            )
        )

    from ..utils.optional_matplotlib import have_matplotlib

    fig_path = None
    if cfg["output"]["plot"] and have_matplotlib():
        out = Path(cfg["output"]["dir"])
        out.mkdir(parents=True, exist_ok=True)
        fig_path = out / f"{cfg['output']['prefix']}_check.png"
        _figure(fig_path, cfg, res, energy_files, f_nyq)

    n_warn = sum(1 for x in items if x["status"] == "WARN")
    for x in items:
        log(
            f"[{x['status']:4s}] {x['item']}: {x['value']} (threshold {x['threshold']}) {x['note']}"
        )
    log(
        f"[check] {n_warn} warning(s); {n_runs} run(s) of {t_run_ps:.1f} ps, estimator {est}"
    )
    return {
        "items": items,
        "n_warn": n_warn,
        "estimator": est,
        "n_runs": n_runs,
        "run_length_ps": t_run_ps,
        "temperature_K": temperature,
        "md_settings": settings,
        "figure": str(fig_path) if fig_path else None,
        "warnings": [str(w.message) for w in caught],
    }


def _figure(path, cfg, res, energy_files, f_nyq) -> None:
    """<prefix>_check.png (ADR-0054 B4): T(t), E(t), mode kinetic ratios, dipole ACF."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    step_ps = float(cfg["trajectory"]["timestep_fs"]) * 1e-3
    for src, t in _temperatures(cfg):
        if ch.is_thermo_log(src):
            steps, _ = ch.read_thermo_log(src)
            tt = steps * step_ps
        else:
            tt = np.arange(len(t)) * step_ps
        ax[0, 0].plot(tt, t, lw=0.6, label=f"{Path(src).parent.name}/{Path(src).name}")
    ax[0, 0].set(
        xlabel="time (ps)", ylabel="T (K)", title="(a) instantaneous temperature"
    )
    if not ax[0, 0].lines:
        ax[0, 0].text(
            0.5, 0.5, "no temperature_source", ha="center", transform=ax[0, 0].transAxes
        )
    for ef in _energy_files(cfg, energy_files):
        e = read_energy(ef)
        if ch.is_thermo_log(ef):
            steps, _ = ch.read_thermo_log(ef)
            tt = steps * step_ps
        else:
            tt = np.arange(len(e)) * step_ps
        ax[0, 1].plot(
            tt, e - e[0], lw=0.6, label=f"{Path(ef).parent.name}/{Path(ef).name}"
        )
    ax[0, 1].set(
        xlabel="time (ps)", ylabel="E - E(0) (eV)", title="(b) conserved energy"
    )
    if not ax[0, 1].lines:
        ax[0, 1].text(0.5, 0.5, "no OSZICAR / thermo.log (or --energy)", ha="center",
                      transform=ax[0, 1].transAxes)  # fmt: skip
    xlab = "mode frequency (THz)"
    if res.get("modes"):
        for i, m in enumerate(res["modes"]):
            ax[1, 0].plot(
                np.abs(m["freq_harmonic"]),
                m["kinetic_ratio"],
                "o",
                ms=4,
                label=f"run {i + 1}",
            )
        ax[1, 0].axhline(1.0, color="k", lw=0.8)
        f_top = max(float(np.max(np.abs(m["freq_harmonic"]))) for m in res["modes"])
        lim = NYQUIST_FRACTION * f_nyq
        if lim <= 1.5 * f_top:  # the limit is near the modes: draw it
            ax[1, 0].axvline(
                lim, color="r", ls="--", lw=0.8, label=f"{NYQUIST_FRACTION} x Nyquist"
            )
        else:
            ax[1, 0].set_xlim(0, 1.1 * f_top)
            xlab += f"; {NYQUIST_FRACTION} x Nyquist = {lim:.0f} THz (off scale)"
    ax[1, 0].set(
        xlabel=xlab,
        ylabel="<Qdot^2> / kT",
        title="(c) Gamma-mode kinetic ratio (canonical draw: Exp(1) spread)",
    )
    c = np.trace(res["acf"], axis1=1, axis2=2) / 3
    ax[1, 1].plot(np.arange(len(c)) * res["dt_s"] * 1e12, c / c[0], color="k", lw=1)
    ax[1, 1].axhline(0, color="0.6", lw=0.8)
    ax[1, 1].set(xlabel="lag (ps)", ylabel="C(t) / C(0)", title="(d) dipole ACF (iso)")
    for a in ax.ravel():
        if a.get_legend_handles_labels()[0]:
            a.legend(fontsize=7)
        a.grid(ls=":", lw=0.5)
    fig.savefig(path, dpi=130)
    plt.close(fig)
