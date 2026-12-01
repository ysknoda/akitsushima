"""``akitsushima dielectric`` -- static dielectric tensor, LO-TO splitting
and infrared mode analysis from Born charges (ADR-0019); with a
``spectrum:`` block also the harmonic infrared permittivity eps(omega) and
the optical quantities derived from it (ADR-0046 decision 10, ADR-0059).
"""
import json
import os
import time as _time

import numpy as np

from ..solvers import PhononCalculator
from ..solvers.dielectric import dielectric_response, ir_permittivity
from ..solvers.phonon import _THZ_TO_CM
from ..solvers.qha import phonons_at
from .cmd_qha import _volume_setup
from .common import _print_output_files, _print_results_header, _print_timing_summary

__all__ = ["cmd_dielectric"]

_SPECTRUM_KEYS = {"freq_unit", "fwhm_cm", "grid", "load_bte", "temperature"}
_CM_PER_THZ = 33.35640951981521
_MAX_POINTS = 200000


def _freqs(pc, q, qd=None):
    return np.sort(PhononCalculator._eig_to_freq(
        np.linalg.eigvalsh(pc.build_dynamical_matrix(q, qd))) / _THZ_TO_CM)


def _load_phonon(sec, st):
    """phonon output reused when ``load_ifc`` names a directory whose
    phonon_results.json has this run's input hash (POSCAR + potential)."""
    d = sec["load_ifc"]
    meta = json.load(open(os.path.join(d, "phonon_results.json")))
    if meta.get("input_hash") != st["input_hash"]:
        raise ValueError(f"dielectric.load_ifc: {d} was computed for another "
                         "structure or potential (input hash differs).")
    return PhononCalculator.load_ifc(os.path.join(d, "ifc.npz"),
                                     force_fn=st["force_fn"],
                                     supercell=meta["supercell"],
                                     delta=meta["delta_A"])


def cmd_dielectric(args) -> int:
    """Dielectric tensor and IR modes from YAML input."""
    st = _volume_setup(args, "dielectric", "Dielectric tensor (dielectric)")
    if st is None:
        return 1
    sec, born, is_root, out_dir = st["sec"], st["born"], st["is_root"], st["out_dir"]
    t0 = _time.perf_counter()
    if sec.get("load_ifc"):
        pc = _load_phonon(sec, st)
        pc.set_nac(born["Z"], born["epsilon_inf"])
    else:
        pc = phonons_at(st["lattice"], st["positions"], st["types"], st["force_fn"],
                        st["supercell"], delta=sec.get("delta", 0.01),
                        masses=st["masses"], n_jobs=sec.get("n_jobs", 1), born=born)
    st["t_sections"].append(("Force constants", _time.perf_counter() - t0))
    vol = abs(float(np.linalg.det(pc.lattice_prim)))
    D0 = pc.build_dynamical_matrix(np.zeros(3))          # analytic (TO)
    res = dielectric_response(D0, pc.masses, born["Z"], born["epsilon_inf"], vol)
    dirs = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}
    lo = {k: _freqs(pc, np.zeros(3), np.array(v, float)).tolist()
          for k, v in dirs.items()}
    to = _freqs(pc, np.zeros(3)).tolist()
    spec = _spectrum_config(sec.get("spectrum"))
    if spec is not None and spec["load_bte"]:
        spec["bte"] = _bte_widths(spec, res, st["input_hash"])
    if not is_root:
        return 0
    out = {"command": "dielectric", "input_hash": st["input_hash"],
           "natoms_cell": pc.N_basis, "volume_A3": vol,
           "born_charges_e": born["Z"].tolist(),
           "born_sources": born["sources"],
           "sum_rule_correction_e": born["sum_rule_correction"],
           "rigid_ion_default": born["rigid_ion_default"],
           "epsilon_inf": res["epsilon_inf"].tolist(),
           "epsilon_0": res["epsilon_0"].tolist(),
           "gamma_TO_THz": to, "gamma_LO_THz": lo,
           "modes": [{k: (v.tolist() if isinstance(v, np.ndarray) else v)
                      for k, v in m.items()} for m in res["modes"]]}
    if spec is not None:
        out["spectrum"] = _spectrum(spec, res, lo, out_dir)
    with open(os.path.join(out_dir, "dielectric_results.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    with open(os.path.join(out_dir, "ir_modes.dat"), "w") as fh:
        fh.write("# Gamma modes: frequency_THz IR_intensity_e2_amu "
                 "Zm_x Zm_y Zm_z d_eps_xx d_eps_yy d_eps_zz\n")
        for m in res["modes"]:
            fh.write(f"{m['frequency_THz']:12.5f} {m['ir_intensity_e2_amu']:12.6f} "
                     + " ".join(f"{v:9.4f}" for v in m["mode_effective_charge_e"]) + " "
                     + " ".join(f"{v:10.5f}" for v in np.diag(m["delta_epsilon"])) + "\n")

    _print_results_header("dielectric")
    print("\n[eps_inf]")
    print("\n".join("  " + " ".join(f"{v:9.4f}" for v in r) for r in res["epsilon_inf"]))
    print("\n[eps_0 (relaxed-ion, static)]")
    print("\n".join("  " + " ".join(f"{v:9.4f}" for v in r) for r in res["epsilon_0"]))
    print("\n[Gamma modes]   f (THz)   IR intensity (e^2/amu)   d_eps (xx yy zz)")
    for m in res["modes"]:
        tag = "acoustic" if m["acoustic"] else ""
        print(f"  {m['frequency_THz']:10.4f}  {m['ir_intensity_e2_amu']:12.5f}   "
              + " ".join(f"{v:8.4f}" for v in np.diag(m["delta_epsilon"])) + f"  {tag}")
    print("\n[LO frequencies at Gamma by direction of approach (THz)]")
    for k, f in lo.items():
        print(f"  q || {k} : " + " ".join(f"{v:.3f}" for v in f[3:]))
    if spec is not None:
        _print_spectrum(out["spectrum"])
    _print_output_files(out_dir)
    _print_timing_summary(st["t_sections"], sum(t for _, t in st["t_sections"]))
    return 0


# ---------------------------------------------------------------------------
#  harmonic IR spectrum (ADR-0059)
# ---------------------------------------------------------------------------


def _spectrum_config(spec):
    """Validated ``dielectric.spectrum`` (None when absent or false)."""
    if spec is None or spec is False:
        return None
    if spec is True:
        spec = {}
    if not isinstance(spec, dict):
        raise ValueError("dielectric.spectrum: give true or a mapping")
    unknown = set(spec) - _SPECTRUM_KEYS
    if unknown:
        raise ValueError(f"dielectric.spectrum: unknown keys {sorted(unknown)}")
    from ..mdspec.spectrum import UNIT_SCALE
    unit = spec.get("freq_unit", "THz")
    if unit not in UNIT_SCALE:
        raise ValueError(f"dielectric.spectrum.freq_unit must be one of "
                         f"{sorted(UNIT_SCALE)}, got {unit!r}")
    fwhm = np.asarray(spec.get("fwhm_cm", 3.0), dtype=float)
    if fwhm.ndim > 1 or np.any(fwhm <= 0):
        raise ValueError("dielectric.spectrum.fwhm_cm: a positive number or a "
                         "list of positive numbers (one per optical mode)")
    grid = spec.get("grid") or {}
    if set(grid) - {"max", "step"}:
        raise ValueError("dielectric.spectrum.grid takes max and step only")
    if spec.get("load_bte") and fwhm.ndim:
        raise ValueError("dielectric.spectrum: with load_bte, fwhm_cm is one "
                         "number (the width of modes without a bte width)")
    if "temperature" in spec and not spec.get("load_bte"):
        raise ValueError("dielectric.spectrum.temperature is the temperature "
                         "of the load_bte linewidths; give load_bte too")
    return {"unit": unit, "fwhm_cm": fwhm, "grid": grid,
            "load_bte": spec.get("load_bte"),
            "temperature": float(spec.get("temperature", 300.0))}


def _spectrum(spec, res, lo, out_dir) -> dict:
    """eps(omega), optics, files; returns the JSON summary."""
    from ..mdspec import optics, output
    from ..mdspec.spectrum import UNIT_SCALE

    unit = spec["unit"]
    per_thz = UNIT_SCALE["THz"] / UNIT_SCALE[unit]          # unit per THz
    opt = [m for m in res["modes"] if not m["acoustic"]]
    fw = spec["fwhm_cm"]
    if fw.ndim == 1 and len(fw) != len(opt):
        raise ValueError(f"dielectric.spectrum.fwhm_cm: {len(fw)} values for "
                         f"{len(opt)} optical modes (give one per optical mode, "
                         "in ascending frequency, or a single number)")
    if spec.get("bte"):
        fw = spec["bte"]["fwhm_cm"]
    fwhm_thz = fw / _CM_PER_THZ
    f_top = max([m["frequency_THz"] for m in opt]
                + [x for v in lo.values() for x in v] + [1e-3])
    hi = float(spec["grid"].get("max", 1.5 * f_top * per_thz))
    step = float(spec["grid"].get("step", float(np.min(fwhm_thz)) / 6.0 * per_thz))
    if hi <= 0 or step <= 0:
        raise ValueError("dielectric.spectrum.grid: max and step must be positive")
    n = int(np.floor(hi / step + 1e-9)) + 1
    if n > _MAX_POINTS:
        raise ValueError(f"dielectric.spectrum.grid: {n} points (> {_MAX_POINTS}); "
                         "raise grid.step or lower grid.max")
    freq = np.arange(n) * step                              # in unit, from 0
    eps = ir_permittivity(res["modes"], res["epsilon_inf"], freq / per_thz,
                          fwhm_thz)
    r = {"eps_re": eps.real, "eps_im": -eps.imag,           # eps = eps' - i eps''
         "eps_re_err": np.zeros_like(eps.real),
         "eps_im_err": np.zeros_like(eps.real)}
    q, summary = optics.analyse(freq, freq * UNIT_SCALE[unit], r["eps_re"],
                                r["eps_im"], res["epsilon_0"], res["epsilon_inf"])
    output.write_eps(os.path.join(out_dir, "dielectric_eps.dat"), freq, unit, r)
    output.write_eps_tensor(os.path.join(out_dir, "dielectric_eps_tensor.dat"),
                            freq, unit, r)
    optics.write(os.path.join(out_dir, "dielectric_optics.dat"), freq, unit, q)
    _plot_spectrum(os.path.join(out_dir, "dielectric_spectrum.png"), freq, unit,
                   r, q, _lo_only(lo, opt), per_thz)
    fw_modes = np.broadcast_to(fw, (len(opt),))
    return {
        "freq_unit": unit, "grid_max": hi, "grid_step": step, "n_points": n,
        "fwhm_cm": [float(x) for x in fw_modes],
        "mode_frequencies_THz": [m["frequency_THz"] for m in opt],
        "eps_at_zero_minus_eps_0": float(np.max(np.abs(eps[0] - res["epsilon_0"]))),
        "optics": summary,
        "lo_nac": {k: [x * per_thz for x in v] for k, v in _lo_only(lo, opt).items()},
        "linewidth": ({k: v for k, v in spec["bte"].items() if k != "fwhm_cm"}
                      if spec.get("bte") else {"source": "constant"}),
        "note": "harmonic Lorentz oscillators of the analytic (TO) Gamma modes; "
                "error columns of the .dat files are zero (no statistical error)",
    }


def _bte_widths(spec, res, input_hash) -> dict:
    """FWHM (cm^-1) of every optical mode from a bte run (ADR-0060)."""
    from ..solvers.bte import gamma_linewidths, widths_for_modes

    bw = gamma_linewidths(spec["load_bte"], input_hash, spec["temperature"])
    f = np.array([m["frequency_THz"] for m in res["modes"]])
    w, n_fb, dmax = widths_for_modes(bw, f, float(spec["fwhm_cm"]) / _CM_PER_THZ)
    opt = np.array([not m["acoustic"] for m in res["modes"]])
    n_fb_opt = int(np.sum(~(bw["fwhm_THz"] > 0) & opt))
    out = {k: v for k, v in bw.items() if k not in ("frequencies_THz", "fwhm_THz")}
    out.update(source="bte", fwhm_cm=w[opt] * _CM_PER_THZ, n_fallback=n_fb_opt,
               max_freq_diff_THz=dmax)
    return out


def _lo_only(lo, opt, tol=1e-3) -> dict:
    """Per direction, the NAC frequencies (THz) that no analytic mode has:
    the LO modes (multiset difference, tolerance ``tol`` THz)."""
    out = {}
    for k, v in lo.items():
        free = sorted(m["frequency_THz"] for m in opt)
        new = []
        for x in v[3:]:
            j = int(np.argmin(np.abs(np.asarray(free) - x))) if free else -1
            if j >= 0 and abs(free[j] - x) <= tol:
                free.pop(j)
            else:
                new.append(float(x))
        out[k] = new
    return out


def _plot_spectrum(path, freq, unit, r, q, lo, per_thz) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    colors = {"xx": "C0", "yy": "C1", "zz": "C2", "iso": "k"}
    for k, lab in enumerate(("xx", "yy", "zz", "iso")):
        kw = {"lw": 1.4 if lab == "iso" else 0.8, "color": colors[lab], "label": lab}
        if lab == "iso":
            im = np.trace(r["eps_im"], axis1=1, axis2=2) / 3
            re = np.trace(r["eps_re"], axis1=1, axis2=2) / 3
        else:
            im, re = r["eps_im"][:, k, k], r["eps_re"][:, k, k]
        ax[0, 0].plot(freq, im, **kw)
        ax[0, 1].plot(freq, re, **kw)
        ax[1, 0].plot(freq, q["R"][:, k], **kw)
        ax[1, 1].plot(freq, q["loss"][:, k], **kw)
    for lab, v in lo.items():
        for x in v:
            ax[1, 1].axvline(x * per_thz, color=colors[lab + lab], ls=":", lw=0.6)
    ax[0, 0].set(xlabel=f"frequency ({unit})", ylabel="eps''", title="(a) imaginary part",
                 yscale="log", ylim=(max(1e-4, 1e-6 * np.nanmax(r["eps_im"])), None))
    ax[0, 1].set(xlabel=f"frequency ({unit})", ylabel="eps'", title="(b) real part")
    ax[1, 0].set(xlabel=f"frequency ({unit})", ylabel="R", title="(c) reflectivity",
                 ylim=(0, 1))
    ax[1, 1].set(xlabel=f"frequency ({unit})", ylabel="-Im(1/eps)",
                 title="(d) loss function (dotted: NAC LO along x, y, z)")
    for a in ax.ravel():
        a.legend(fontsize=8)
        a.grid(ls=":", lw=0.5)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _print_spectrum(s) -> None:
    u = s["freq_unit"]
    print(f"\n[IR spectrum]  {s['n_points']} points to {s['grid_max']:.4g} {u}, "
          f"FWHM {min(s['fwhm_cm']):g}-{max(s['fwhm_cm']):g} cm^-1")
    print(f"  |eps(0) - eps_0| = {s['eps_at_zero_minus_eps_0']:.2e}")
    lw = s["linewidth"]
    if lw["source"] == "bte":
        print(f"  linewidths: bte {lw['dir']} at {lw['temperature_K']:g} K"
              + (" (interpolated)" if lw["interpolated"] else "")
              + f", |f - f_bte| <= {lw['max_freq_diff_THz']:.4f} THz")
        if lw["n_fallback"]:
            print(f"  WARNING: {lw['n_fallback']} optical mode(s) without a bte "
                  "width use fwhm_cm")
        if lw["max_freq_diff_THz"] > 0.05:
            print("  WARNING: the Gamma frequencies differ from the bte run's by "
                  f"up to {lw['max_freq_diff_THz']:.3f} THz")
    for k, v in s["lo_nac"].items():
        print(f"  LO (NAC, q || {k}) : " + " ".join(f"{x:.3f}" for x in v) + f" {u}")
    for lab in ("xx", "yy", "zz"):
        o = s["optics"][lab]
        lst = o["lst"]
        print(f"  {lab}: TO " + " ".join(f"{x:.3f}" for x in o["to_peaks"])
              + "   LO (loss) " + " ".join(f"{x:.3f}" for x in o["lo_peaks"])
              + f"   R_max {o['R_max']:.3f}"
              + (f"   LST ratio {lst['ratio']:.4f}" if lst else ""))
