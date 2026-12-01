"""``akitsushima phonon`` -- phonon dispersion/DOS/Debye-temperature/free-
energy calculation from a YAML config; also the two-phonon DOS and the
atomic displacement parameters U_ij (ADR-0061).
"""
import json
import os
import time as _time

import numpy as np

from ..solvers import PhononCalculator
from ..solvers.config_bridge import _build_force_fn_from_yaml
from .common import (
    _check_structure,
    _structure_file,
    _born_setup,
    _check_yaml,
    _input_hash,
    _print_header,
    _print_output_files,
    _print_results_header,
    _print_timing_summary,
    _resolve_masses,
    _symmetry_kw,
    _symmetry_line,
)

__all__ = ["cmd_phonon"]


def cmd_phonon(args) -> int:
    """Phonon calculation from YAML input (IFC, band structure, DOS, Debye T, free energy)."""
    cfg = _check_yaml(args.yaml)
    if cfg is None:
        return 1

    struct_cfg = cfg.get("structure", {})
    pot_cfg    = cfg.get("potential", {})
    ph_cfg     = cfg.get("phonon",    {})
    verbose    = ph_cfg.get("verbose", True) and not getattr(args, "quiet", False)

    poscar = _structure_file(struct_cfg, "POSCAR")
    pos_data = _check_structure(struct_cfg, "POSCAR")
    if pos_data is None:
        return 1

    force_fn, r_cut, _, _ = _build_force_fn_from_yaml(pot_cfg)
    supercell = ph_cfg.get("supercell", 2)

    _print_header("Phonon Calculation", cfg, poscar, pot_cfg)
    print(f"\n[Settings]")
    print(f"  Supercell : {supercell}")
    print(f"  Delta     : {ph_cfg.get('delta',0.01)} A")
    print(f"  n_jobs    : {ph_cfg.get('n_jobs',1)}")
    sym_kw = _symmetry_kw(ph_cfg)
    if sym_kw["symmetry"]:
        print(f"  Symmetry  : on (symprec {sym_kw['symprec']} A)")

    output_dir = ph_cfg.get("output_dir", "./phonon_output")
    os.makedirs(output_dir, exist_ok=True)
    t_sections = []

    ifc_path = ph_cfg.get("load_ifc")
    if ifc_path and os.path.isfile(ifc_path):
        print(f"\nLoading IFC from {ifc_path}")
        t0 = _time.perf_counter()
        calc = PhononCalculator.load_ifc(ifc_path, force_fn=force_fn,
                                          supercell=supercell,
                                          delta=ph_cfg.get("delta",0.01))
        t_sections.append(("Load IFC", _time.perf_counter()-t0))
    else:
        calc = PhononCalculator(
            lattice=pos_data["lattice"], positions=pos_data["positions"],
            atom_types=pos_data["atom_types"], force_fn=force_fn,
            supercell=supercell, delta=ph_cfg.get("delta",0.01),
            masses=_resolve_masses(ph_cfg,pos_data["atom_types"])
                   if ph_cfg.get("masses") else None, **sym_kw)
        t0 = _time.perf_counter()
        calc.compute_ifc(n_jobs=ph_cfg.get("n_jobs",1), verbose=verbose)
        t_sections.append(("Compute IFC", _time.perf_counter()-t0))

    born = _born_setup(cfg, calc.atom_types, pot_cfg,
                       lattice=calc.lattice_prim, positions=calc.positions)
    if born is not None:
        calc.set_nac(born["Z"], born["epsilon_inf"])
        print(f"  NAC        : Gonze-Lee, {calc._nac['n_G']} G-vectors")

    bs_cfg = ph_cfg.get("band_structure", {})
    if bs_cfg and bs_cfg.get("q_path"):
        q_path = [(e[0],e[1]) if isinstance(e,(list,tuple)) else (e["label"],e["q"])
                  for e in bs_cfg["q_path"]]
        t0 = _time.perf_counter()
        calc.compute_band_structure(q_path=q_path,
            n_points=bs_cfg.get("n_points",50),
            coordinates=bs_cfg.get("coordinates","reduced"), verbose=verbose)
        t_sections.append(("Band structure", _time.perf_counter()-t0))

    dos_cfg = ph_cfg.get("dos", {})
    if dos_cfg:
        t0 = _time.perf_counter()
        calc.compute_dos(q_mesh=dos_cfg.get("q_mesh",10),
                         n_dos=dos_cfg.get("n_dos",200),
                         smearing=dos_cfg.get("smearing",5.0), verbose=verbose)
        t_sections.append(("DOS", _time.perf_counter()-t0))

    T_D = None
    if ph_cfg.get("debye_temperature", False):
        t0 = _time.perf_counter()
        T_D = calc.debye_temperature_from_vsound(
            n_q=ph_cfg.get("debye_n_q",20), verbose=verbose)
        t_sections.append(("Debye temperature", _time.perf_counter()-t0))

    F_phonon = {}
    fe_cfg = ph_cfg.get("free_energy")
    if fe_cfg:
        T_list = fe_cfg if isinstance(fe_cfg,list) else [fe_cfg.get("T",300.0)]
        t0 = _time.perf_counter()
        for T_val in T_list:
            F_phonon[float(T_val)] = calc.phonon_free_energy(
                T=float(T_val), n_q=ph_cfg.get("free_energy_n_q",20),
                verbose=verbose)
        t_sections.append(("Phonon free energy", _time.perf_counter()-t0))

    thermal = None
    th_cfg = ph_cfg.get("thermal")
    if th_cfg:
        th_cfg = th_cfg if isinstance(th_cfg, dict) else {}
        temps = np.arange(float(th_cfg.get("t_min", 0.0)),
                          float(th_cfg.get("t_max", 1000.0)) + 1e-9,
                          float(th_cfg.get("t_step", 10.0)))
        t0 = _time.perf_counter()
        thermal = calc.thermal_properties(
            temps, q_mesh=th_cfg.get("q_mesh", 20),
            cutoff_THz=float(th_cfg.get("cutoff_THz", 1e-3)), verbose=verbose)
        t_sections.append(("Thermal properties", _time.perf_counter()-t0))

    extra = {}
    tp_cfg = ph_cfg.get("two_phonon_dos")
    if tp_cfg:
        t0 = _time.perf_counter()
        extra["two_phonon_dos"] = _two_phonon(calc, tp_cfg, output_dir)
        t_sections.append(("Two-phonon DOS", _time.perf_counter() - t0))
    adp_cfg = ph_cfg.get("adp")
    if adp_cfg:
        t0 = _time.perf_counter()
        extra["adp"] = _adp(calc, adp_cfg, output_dir)
        t_sections.append(("ADP U_ij", _time.perf_counter() - t0))

    t0 = _time.perf_counter()
    calc.save_results(output_dir=output_dir, verbose=verbose)
    if thermal is not None:
        _write_thermal_dat(os.path.join(output_dir, "thermal_properties.dat"),
                           thermal, calc.N_basis)
    _write_phonon_json(os.path.join(output_dir, "phonon_results.json"), calc,
                       pot_cfg, supercell, ph_cfg, T_D, F_phonon, thermal, extra)
    t_sections.append(("Save results", _time.perf_counter()-t0))

    _print_results_header("phonon")
    print(f"\n[IFC]")
    print(f"  Supercell : {supercell}  Delta : {ph_cfg.get('delta',0.01)} A")
    if calc.symmetry_info:
        print(f"  Symmetry  : {_symmetry_line(calc.symmetry_info)}")
    if bs_cfg and bs_cfg.get("q_path"):
        print(f"\n[Band structure]")
        print(f"  q-points  : {len(bs_cfg.get('q_path',[]))} special points")
        print(f"  n_points  : {bs_cfg.get('n_points',50)}")
    if dos_cfg:
        print(f"\n[DOS]")
        print(f"  q_mesh    : {dos_cfg.get('q_mesh',10)}")
        print(f"  n_dos     : {dos_cfg.get('n_dos',200)}")
    if T_D is not None:
        print(f"\n[Debye temperature]")
        print(f"  T_Debye   : {T_D:.1f} K")
    if F_phonon:
        print(f"\n[Phonon free energy]")
        for T_val, F in F_phonon.items():
            print(f"  F({T_val:.0f} K)  : {F:.6f} eV")
    if thermal is not None:
        n = calc.N_basis
        print(f"\n[Thermal properties]  q_mesh {thermal['q_mesh']}, "
              f"per atom ({n} atoms / cell)")
        if thermal["n_imaginary"]:
            print(f"  WARNING: {thermal['n_imaginary']} imaginary modes left out "
                  f"(lowest {thermal['min_frequency_THz']:.3f} THz)")
        print(f"  ZPE        : {thermal['ZPE_eV'] / n * 1e3:.3f} meV/atom")
        print(f"  {'T (K)':>8} {'F (meV)':>11} {'S (kB)':>9} {'Cv (kB)':>9} "
              f"{'Theta_D (K)':>12}")
        T = thermal["temperatures"]
        for k in sorted(set(np.searchsorted(T, [0.0, 100.0, 300.0, T[-1]]).clip(0, len(T)-1))):
            print(f"  {T[k]:8.1f} {thermal['F_eV_per_atom'][k]*1e3:11.3f} "
                  f"{thermal['S_kB_per_atom'][k]:9.4f} "
                  f"{thermal['Cv_kB_per_atom'][k]:9.4f} {thermal['theta_D_K'][k]:12.1f}")

    if "two_phonon_dos" in extra:
        tp = extra["two_phonon_dos"]
        print(f"\n[Two-phonon DOS]  q_mesh {tp['q_mesh']}, T {tp['temperature_K']:g} K, "
              f"smearing {tp['smearing_cm']:g} cm^-1")
        print(f"  (q, -q) pairs up to {tp['max_frequency_cm']:.1f} cm^-1; "
              "no intensities, no selection rules")
    if "adp" in extra:
        a = extra["adp"]
        print(f"\n[ADP]  q_mesh {a['q_mesh']}  (U_iso in A^2; B = 8 pi^2 U_iso)")
        for it, T in enumerate(a["temperatures_K"]):
            print(f"  T = {T:7.1f} K : " + " ".join(
                f"{t}{k + 1} {u:.5f}" for k, (t, u) in
                enumerate(zip(calc.atom_types, a["U_iso_A2"][it]))))
        if "half_mesh_rel_change" in a:
            print(f"  half mesh {a['half_mesh']}: largest relative change of U_iso "
                  f"{a['half_mesh_rel_change']:.2%}")
            if a["half_mesh_rel_change"] > ADP_MESH_WARN:
                print(f"  WARNING: U_iso changes by more than {ADP_MESH_WARN:.0%} "
                      "from the half mesh; increase adp.q_mesh")
        if a["n_imaginary"]:
            print(f"  WARNING: {a['n_imaginary']} imaginary modes on the mesh left out")

    _print_output_files(output_dir)
    _print_timing_summary(t_sections, sum(t for _,t in t_sections))
    return 0


ADP_MESH_WARN = 0.02     # relative change of U_iso from the half mesh (ADR-0061)
_TP_KEYS = {"q_mesh", "temperature", "smearing", "freq_max", "n_points", "difference"}
_ADP_KEYS = {"q_mesh", "temperatures", "check_mesh", "cutoff_THz"}


def _section(cfg, keys, name) -> dict:
    cfg = {} if cfg is True else cfg
    if not isinstance(cfg, dict):
        raise ValueError(f"phonon.{name}: give true or a mapping")
    unknown = set(cfg) - keys
    if unknown:
        raise ValueError(f"phonon.{name}: unknown keys {sorted(unknown)}")
    return cfg


def _two_phonon(calc, cfg, out_dir) -> dict:
    """two_phonon_dos.dat (+ png); returns the JSON entry (ADR-0061)."""
    cfg = _section(cfg, _TP_KEYS, "two_phonon_dos")
    r = calc.two_phonon_dos(q_mesh=cfg.get("q_mesh", 20),
                            temperature=float(cfg.get("temperature", 300.0)),
                            smearing=float(cfg.get("smearing", 5.0)),
                            freq_max=cfg.get("freq_max"),
                            n_points=int(cfg.get("n_points", 1000)),
                            difference=bool(cfg.get("difference", False)))
    cols = ["total", "overtone", "combination"] + (
        ["difference"] if "difference" in r else [])
    hdr = (f"(q, -q) two-phonon DOS, states / cm^-1 / cell, q-mesh {r['q_mesh']} "
           f"(Gamma-centred), T = {r['temperature_K']:g} K weights (n + 1)(n' + 1)"
           + (" [difference: n (n' + 1)]" if "difference" in r else "")
           + f", Gaussian sigma {r['smearing_cm']:g} cm^-1; {r['note']}\n"
           "freq_cm " + " ".join(cols))
    np.savetxt(os.path.join(out_dir, "two_phonon_dos.dat"),
               np.column_stack([r["frequencies_cm"]] + [r[c] for c in cols]),
               header=hdr, fmt="%.8e")
    _plot_two_phonon(os.path.join(out_dir, "two_phonon_dos.png"), r, cols)
    w = r["frequencies_cm"][r["total"] > 1e-6 * r["total"].max()]
    return {k: r[k] for k in ("q_mesh", "n_q", "temperature_K", "smearing_cm",
                              "n_imaginary", "n_pairs_per_q", "note")} | {
        "max_frequency_cm": float(w.max()) if len(w) else 0.0,
        "columns": cols}


def _plot_two_phonon(path, r, cols) -> None:
    from ..utils.optional_matplotlib import have_matplotlib, plt

    if not have_matplotlib():
        return
    fig, ax = plt.subplots(figsize=(7, 4))
    for c in cols:
        ax.plot(r["frequencies_cm"], r[c], lw=1.4 if c == "total" else 0.9, label=c)
    ax.set_xlabel("frequency (cm$^{-1}$)")
    ax.set_ylabel("two-phonon DOS (states / cm$^{-1}$ / cell)")
    ax.set_title(f"(q, -q) pairs, T = {r['temperature_K']:g} K (no intensities)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _adp(calc, cfg, out_dir) -> dict:
    """adp.dat; returns the JSON entry (ADR-0061)."""
    cfg = _section(cfg, _ADP_KEYS, "adp")
    T = cfg.get("temperatures", [0.0, 100.0, 200.0, 300.0, 400.0, 500.0])
    r = calc.thermal_displacements(np.atleast_1d(np.asarray(T, float)),
                                   q_mesh=cfg.get("q_mesh", 20),
                                   cutoff_THz=float(cfg.get("cutoff_THz", 1e-3)),
                                   check_mesh=bool(cfg.get("check_mesh", True)))
    rows = []
    for it, t in enumerate(r["temperatures_K"]):
        for k, sp in enumerate(calc.atom_types):
            u = r["U_A2"][it, k]
            rows.append(f"{t:10.3f} {k + 1:5d} {sp:>3} " + " ".join(
                f"{v:.8e}" for v in (u[0, 0], u[1, 1], u[2, 2], u[1, 2], u[0, 2],
                                     u[0, 1], r["U_iso_A2"][it, k], r["B_A2"][it, k]))
                        + "\n")
    with open(os.path.join(out_dir, "adp.dat"), "w") as fh:
        fh.write(f"# Atomic displacement parameters (harmonic), A^2, Cartesian; "
                 f"q-mesh {r['q_mesh']} Gamma-centred, modes <= {r['cutoff_THz']} THz "
                 "left out\n# T_K atom species U11 U22 U33 U23 U13 U12 U_iso B\n")
        fh.writelines(rows)
    out = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()}
    out["mesh_warning"] = bool(r.get("half_mesh_rel_change", 0.0) > ADP_MESH_WARN)
    return out


def _write_thermal_dat(path, th, n_atoms) -> None:
    """Thermal properties table (ADR-0018): per primitive cell and per atom."""
    cols = np.column_stack([
        th["temperatures"], th["F_eV"], th["U_eV"], th["S_kB"], th["Cv_kB"],
        th["F_kJ_mol"], th["S_J_K_mol"], th["Cv_J_K_mol"],
        th["F_eV_per_atom"], th["S_kB_per_atom"], th["Cv_kB_per_atom"],
        th["theta_D_K"]])
    header = (f"Harmonic thermal properties, q-mesh {th['q_mesh']} (Gamma-centred "
              f"mode sum), {n_atoms} atoms per cell, modes <= {th['cutoff_THz']} THz "
              f"left out ({th['n_imaginary']} imaginary)\n"
              "T_K F_eV_cell U_eV_cell S_kB_cell Cv_kB_cell F_kJ_mol S_J_K_mol "
              "Cv_J_K_mol F_eV_atom S_kB_atom Cv_kB_atom theta_D_K")
    np.savetxt(path, cols, header=header, fmt="%.10g")


def _write_phonon_json(path, calc, pot_cfg, supercell, ph_cfg, T_D,
                       F_phonon, thermal, extra=None) -> None:
    """phonon_results.json (ADR-0018, Q25): settings, input hash and the
    scalar / tabulated results.  Rank 0 only."""
    from ..utils.mpi import _mpi_rank
    if _mpi_rank != 0:
        return
    out = {
        "command": "phonon",
        "input_hash": _input_hash(calc.lattice_prim, calc.positions,
                                  calc.atom_types, pot_cfg),
        "nac": calc._nac is not None,
        "natoms_cell": calc.N_basis,
        "supercell": list(calc.supercell),
        "delta_A": calc.delta,
        "masses_amu": calc.masses.tolist(),
        "debye_temperature_vsound_K": T_D,
        "free_energy_eV_cell": {str(k): v for k, v in F_phonon.items()},
        "symmetry": calc.symmetry_info,
    }
    if thermal is not None:
        out["thermal"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                          for k, v in thermal.items()}
    out.update(extra or {})
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
