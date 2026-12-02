"""``akitsushima tsa`` -- transition-state analysis (Hessian/normal-mode,
IRC, Eyring TST rate) from a YAML config.
"""
import os
import time as _time

from ..solvers import TransitionStateAnalyser
from ..solvers.config_bridge import _build_force_fn_from_yaml
from .common import (
    _check_poscar,
    _check_structure,
    _structure_file,
    _check_yaml,
    _print_header,
    _print_output_files,
    _print_results_header,
    _print_timing_summary,
    _resolve_masses,
)

__all__ = ["cmd_tsa"]


def cmd_tsa(args) -> int:
    """Transition State Analysis from YAML input."""
    cfg = _check_yaml(args.yaml)
    if cfg is None:
        return 1

    struct_cfg = cfg.get("structure",{})
    pot_cfg    = cfg.get("potential",{})
    tsa_cfg    = cfg.get("tsa",      {})
    verbose    = tsa_cfg.get("verbose",True) and not getattr(args,"quiet",False)

    poscar = _structure_file(struct_cfg, "POSCAR_saddle")
    pos_data = _check_structure(struct_cfg, "POSCAR_saddle")
    if pos_data is None:
        return 1

    force_fn, r_cut, _, _ = _build_force_fn_from_yaml(pot_cfg)
    _print_header("Transition State Analysis (TSA)", cfg, poscar, pot_cfg)
    delta = tsa_cfg.get("delta",0.01)
    T     = tsa_cfg.get("temperature",300.0)
    print(f"\n[Settings]")
    print(f"  delta         : {delta} A")
    print(f"  mass_weighted : {tsa_cfg.get('mass_weighted',True)}")
    print(f"  run_irc       : {tsa_cfg.get('run_irc',True)}")
    print(f"  temperature   : {T} K  (for TST rate)")
    print(f"  wigner        : {tsa_cfg.get('wigner',False)}")
    if "E_init" in tsa_cfg and tsa_cfg.get("E_init") is not None:
        print("ERROR: tsa.E_init is not enough for the rate since ADR-0067 (the "
              "partition functions need the initial state's frequencies); give "
              "tsa.poscar_initial, a relaxed initial structure, instead.")
        return 1
    if "threshold" in tsa_cfg:
        print("ERROR: tsa.threshold (an eigenvalue cutoff) was replaced by "
              "tsa.zero_mode_tol in meV (ADR-0065).")
        return 1
    zero_mode_tol = tsa_cfg.get("zero_mode_tol", None)

    output_dir = tsa_cfg.get("output_dir","./tsa_output")
    os.makedirs(output_dir, exist_ok=True)
    masses = _resolve_masses(tsa_cfg, pos_data["atom_types"]) \
             if tsa_cfg.get("masses") else None
    t_sections = []

    fix = pos_data.get("fix_atoms")
    tsa = TransitionStateAnalyser(
        lattice=pos_data["lattice"], positions=pos_data["positions"],
        atom_types=pos_data["atom_types"], force_fn=force_fn, masses=masses,
        fix_atoms=fix if fix is not None and fix.any() else None)

    # Verdict (ADR-0065): Hessian over the free degrees of freedom, or the
    # ts_atoms / ts_radius subset; imaginary modes counted by zero_mode_tol.
    t0 = _time.perf_counter()
    try:
        verdict = tsa.verify(atoms=tsa_cfg.get("ts_atoms"),
                             radius=tsa_cfg.get("ts_radius"),
                             zero_mode_tol=zero_mode_tol, delta=delta)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1
    mode_result = tsa._modes
    if not tsa_cfg.get("mass_weighted", True):
        # same Hessian, unit masses (transition vector for the IRC)
        mode_result = tsa.analyse_modes(delta=delta, mass_weighted=False,
                                        zero_mode_tol=zero_mode_tol)
    t_sections.append(("Hessian + mode analysis", _time.perf_counter()-t0))
    is_saddle = verdict["n_imaginary"] == 1

    irc_result = None
    if tsa_cfg.get("run_irc",True):
        t0 = _time.perf_counter()
        irc_result = tsa.run_irc(
            irc_delta=tsa_cfg.get("irc_delta",0.1),
            fmax=tsa_cfg.get("irc_fmax",0.05),
            max_steps=tsa_cfg.get("irc_max_steps",500),
            output_dir=output_dir, verbose=verbose)
        t_sections.append(("IRC path", _time.perf_counter()-t0))

    # Bug-fix note (S22, newly found during the port): reaction_rate()
    # requires either Ea= or E_init= (there is no way for it to compute
    # an activation energy on its own -- it only ever evaluates the
    # saddle-point structure's own energy), but the original call passed
    # neither, so this line raised ValueError unconditionally, on every
    # single cmd_tsa run. The natural E_init here is the lower-energy
    # side of the two IRC-relaxed minima (the "reactant" by definition);
    # when run_irc is disabled, fall back to an explicit tsa.E_init
    # config value, or skip the rate calculation entirely with a clear
    # message rather than crash.
    # ADR-0067: the rate needs the initial state's frequencies, so its
    # structure: the lower IRC end, or tsa.poscar_initial (relaxed).
    E_init = None
    pos_init = None
    if irc_result is not None:
        side = ("forward" if irc_result["e_forward"] <= irc_result["e_backward"]
                else "backward")
        E_init = irc_result[f"e_{side}"]
        pos_init = irc_result[f"pos_{side}"]
    elif tsa_cfg.get("poscar_initial"):
        d_init = _check_poscar(str(tsa_cfg["poscar_initial"]))
        if d_init is None:
            return 1
        pos_init = d_init["positions"]

    k = None
    if pos_init is not None:
        t0 = _time.perf_counter()
        try:
            k = tsa.reaction_rate(T=T, E_init=E_init, delta_hess=delta,
                                  wigner=tsa_cfg.get("wigner",False),
                                  initial_positions=pos_init,
                                  zero_mode_tol=zero_mode_tol,
                                  quantum=tsa_cfg.get("quantum", True))
        except ValueError as exc:
            print(f"\n  Skipping the TST rate: {exc}")
        t_sections.append(("Reaction rate (TST)", _time.perf_counter()-t0))
    else:
        print("\n  Skipping TST rate: no initial state "
              "(enable tsa.run_irc, or set tsa.poscar_initial).")

    tsa.report(output_dir=output_dir, delta=delta)

    _print_results_header("tsa")
    print(f"\n[Saddle-point analysis]")
    print(f"  TS verdict         : {verdict['verdict']}"
          + (f"  (partial: {verdict['displaced_atoms']} of {verdict['free_atoms']} "
             "free atoms)" if verdict["partial"] else ""))
    print(f"  First-order saddle : {is_saddle}")
    print(f"  Zero modes         : {verdict['n_zero_modes']}  "
          f"(|nu| <= {verdict['zero_mode_tol_meV']:g} meV)")
    for w in verdict["warnings"]:
        print(f"  WARNING: {w}")
    # Bug-fix note (S7): the original checked mode_result for
    # "imaginary_freq_cm"/"n_imag", but analyse_modes() actually returns
    # "imag_freq_cm"/"n_negative" -- so these two lines never printed.
    print(f"  Imag. frequency    : {mode_result['imag_freq_cm']:.2f} cm^-1")
    print(f"  # imaginary modes  : {mode_result['n_negative']}")
    if k is not None:
        print(f"\n[Reaction rate  (T={T:.0f} K)]")
        r = tsa.last_rate
        print(f"  k (harmonic TST)   : {k:.4e} s^-1  "
              f"({'quantum' if r['quantum'] else 'classical'} oscillators"
              + (f", kappa_Wigner {r['kappa_wigner']:.4f}" if r['kappa_wigner'] != 1.0
                 else "") + ")")
        print(f"  prefactor          : {r['prefactor_Hz']:.4e} Hz  "
              f"(k exp(Ea/kT) without kappa; Ea = {r['Ea_eV']:.4f} eV)")
        print(f"  classical limit    : k = {r['classical_rate_per_s']:.4e} s^-1, "
              f"Vineyard nu* = {r['vineyard_prefactor_Hz']:.4e} Hz")
        print(f"  zero-point energy  : IS {r['zpe_is_eV']:.4f} eV, TS {r['zpe_ts_eV']:.4f} eV "
              f"({r['n_modes_is']} / {r['n_modes_ts']} modes)")
    if irc_result is not None:
        # Bug-fix note (S6/S7): run_irc() (fixed in S6 to return a proper
        # dict instead of a bare tuple) returns e_forward/e_backward/
        # converged_forward/converged_backward -- not E_ts/E_min1/E_min2,
        # which this summary used to read (always NaN). E_ts is the
        # saddle-point structure's own energy, obtained with one extra
        # force_fn call (matching the plan's fix for this command).
        E_ts, _, _ = force_fn(pos_data["lattice"], pos_data["positions"],
                              pos_data["atom_types"])
        E_min1 = irc_result["e_forward"]
        E_min2 = irc_result["e_backward"]
        print(f"\n[IRC path]")
        print(f"  E_TS    : {float(E_ts):.4f} eV")
        print(f"  E_min1  : {E_min1:.4f} eV  (forward side, "
              f"converged={irc_result['converged_forward']})")
        print(f"  E_min2  : {E_min2:.4f} eV  (backward side, "
              f"converged={irc_result['converged_backward']})")
        print(f"  Ea_fwd  : {float(E_ts)-E_min1:.4f} eV")
        print(f"  Ea_rev  : {float(E_ts)-E_min2:.4f} eV")

    _print_output_files(output_dir)
    _print_timing_summary(t_sections, sum(t for _,t in t_sections))
    return 0
