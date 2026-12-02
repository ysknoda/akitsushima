"""``akitsushima neb`` -- Climbing-Image NEB reaction-path search from a
YAML config.

Keys of the ``neb:`` section and their yamatsumi counterparts are listed
in ADR-0062 decision 5.
"""

import os
import time as _time

from ..solvers import NEBChain, NEBOptimiser
from ..solvers.config_bridge import _build_force_fn_from_yaml
from ..solvers.neb import check_endpoint_consistency
from .common import (
    _check_poscar,
    _check_yaml,
    _checkpoint_setup,
    _print_header,
    _print_output_files,
    _print_results_header,
    _print_timing_summary,
    _resolve_masses,
)

__all__ = ["cmd_neb"]

# neb: keys passed straight to NEBOptimiser (ADR-0062 decision 5).
_OPTIMISER_KEYS = (
    "fmax_path",
    "optimizer",
    "step_size",
    "ci_start_step",
    "sd_alpha",
    "quickmin_dt",
    "fire_dt0",
    "fire_dt_max",
    "fire_n_min",
    "fire_f_inc",
    "fire_f_dec",
    "fire_alpha0",
    "fire_f_alpha",
    "intermediate_min_tol",
    "rate_estimate",
    "temperature",
    "attempt_freq",
    "verify_ts",
    "ts_atoms",
    "ts_radius",
    "ts_delta",
    "zero_mode_tol",
    "max_walltime",
)


def cmd_neb(args) -> int:
    """Climbing-Image NEB from YAML input."""
    cfg = _check_yaml(args.yaml)
    if cfg is None:
        return 1

    struct_cfg = cfg.get("structure", {})
    pot_cfg = cfg.get("potential", {})
    neb_cfg = cfg.get("neb", {})
    verbose = neb_cfg.get("verbose", True) and not getattr(args, "quiet", False)

    force_fn, r_cut, _, _ = _build_force_fn_from_yaml(pot_cfg)
    _print_header("Climbing-Image NEB", cfg, pot_cfg=pot_cfg)

    output_dir = neb_cfg.get("output_dir", "./neb_output")
    os.makedirs(output_dir, exist_ok=True)

    k_spring = neb_cfg.get("k_spring", 5.0)
    climbing = neb_cfg.get("climbing", True)
    skin_width = neb_cfg.get("skin_width", 0.5)
    fmax = neb_cfg.get("fmax", 0.05)
    opt_kwargs = {k: neb_cfg[k] for k in _OPTIMISER_KEYS if k in neb_cfg}

    print("\n[Settings]")
    print(f"  n_images      : {neb_cfg.get('n_images', 5)}")
    print(f"  k_spring      : {k_spring} eV/A^2  (F_s = k (|R+| - |R-|) tau)")
    print(
        f"  climbing      : {climbing}  (from step {neb_cfg.get('ci_start_step', 0)})"
    )
    print(f"  optimizer     : {neb_cfg.get('optimizer', 'fire_global')}")
    print(f"  fmax          : {fmax} eV/A  (climbing image; max |F_alpha| component)")
    print(f"  fmax_path     : {neb_cfg.get('fmax_path', fmax)} eV/A  (other images)")
    print(f"  step_size     : {neb_cfg.get('step_size', 0.1)} A  (per-atom norm)")

    interpolation = str(neb_cfg.get("interpolation", "linear"))
    perturb = float(neb_cfg.get("perturb_images", 0.0))
    seed = int(neb_cfg.get("seed", 0))
    explicit_images = struct_cfg.get("images", None)
    try:
        if explicit_images:
            if interpolation.strip().lower() != "linear" or perturb != 0.0:
                raise ValueError(
                    "neb: interpolation / perturb_images act on an interpolated path "
                    "and cannot be used with structure.images (ADR-0064)."
                )
            structs = []
            for p in explicit_images:
                d = _check_poscar(p)
                if d is None:
                    return 1
                structs.append(d)
            check_endpoint_consistency(structs, labels=list(explicit_images))
            chain = NEBChain(
                images_pos=[d["positions"] for d in structs],
                lattice=structs[0]["lattice"],
                atom_types=structs[0]["atom_types"],
                force_fn=force_fn,
                k_spring=k_spring,
                climbing=climbing,
                r_cut=r_cut,
                skin_width=skin_width,
                fix_atoms=structs[0].get("fix_atoms"),
            )
        else:
            path_is = struct_cfg.get("poscar_initial", "POSCAR_initial")
            path_fs = struct_cfg.get("poscar_final", "POSCAR_final")
            d_is = _check_poscar(path_is)
            d_fs = _check_poscar(path_fs)
            if d_is is None or d_fs is None:
                return 1
            check_endpoint_consistency([d_is, d_fs], labels=[path_is, path_fs])
            n_img = int(neb_cfg.get("n_images", 5))
            chain = NEBChain.from_endpoints(
                d_is["positions"],
                d_fs["positions"],
                d_is["lattice"],
                d_is["atom_types"],
                force_fn,
                n_images=n_img,
                interpolation=interpolation,
                perturb=perturb,
                seed=seed,
                k_spring=k_spring,
                climbing=climbing,
                r_cut=r_cut,
                skin_width=skin_width,
                fix_atoms=d_is.get("fix_atoms"),
            )
            print("\n[Images]")
            print(f"  IS      : {path_is}")
            print(f"  FS      : {path_fs}")
            print(
                f"  n_images: {n_img} ({interpolation} interpolation"
                + (f", perturbed {perturb:g} A, seed {seed})" if perturb else ")")
            )

        n_frozen = int(chain.fix_atoms.sum())
        if n_frozen:
            print(f"  frozen  : {n_frozen} Cartesian components (Selective Dynamics)")

        opt = NEBOptimiser(
            chain=chain,
            fmax=fmax,
            max_steps=neb_cfg.get("max_steps", 500),
            output_dir=output_dir,
            verbose=verbose,
            timing=True,
            masses=(
                _resolve_masses(neb_cfg, chain.atom_types)
                if neb_cfg.get("masses")
                else None
            ),
            **opt_kwargs,
        )
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1

    t0 = _time.perf_counter()
    # Checkpoint and restart (ADR-0031, ADR-0066): an existing checkpoint is
    # continued unless `restart: false`; a STOP file or max_walltime stops
    # the run at a step boundary.
    ck_path, ck_every, ck_meta = _checkpoint_setup(
        neb_cfg.get("checkpoint", os.path.join(output_dir, "neb_checkpoint.npz")),
        neb_cfg.get("checkpoint_every", 10),
        neb_cfg.get("restart", True),
        pot_cfg,
        verbose,
    )
    try:
        result = opt.run(
            checkpoint=ck_path, checkpoint_every=ck_every, checkpoint_meta=ck_meta
        )
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1
    t_run = _time.perf_counter() - t0

    _print_results_header("neb")
    chain_result = result.get("chain")
    energies = list(chain_result.energies) if chain_result is not None else []
    ci_idx = result.get("climbing_image_index", -1)  # 0-indexed among intermediates
    if energies:
        print(f"\n[NEB pathway  ({len(energies)} images)]")
        for i, e in enumerate(energies):
            tag = " <- TS" if (i - 1) == ci_idx else ""
            print(f"  Image {i:2d}: E = {e:.6f} eV{tag}")
        print("\n[Barrier]")
        print(f"  E_IS    : {energies[0]:.6f} eV")
        print(f"  E_TS    : {energies[ci_idx + 1]:.6f} eV")
        print(f"  E_FS    : {energies[-1]:.6f} eV")
        print(f"  Ea_fwd  : {result['activation_energy']:.4f} eV")
        print(f"  Ea_rev  : {result['reverse_barrier']:.4f} eV")
    print(f"\n  Converged : {result.get('converged', '?')}")
    print(f"  Steps     : {result.get('n_steps', '?')}")
    f_ci, f_path = result.get("max_force_ci"), result.get("max_force_path")
    if f_ci is not None:
        print(
            f"  Fmax_CI   : {f_ci:.4e} eV/A"
            + (f"   Fmax_path : {f_path:.4e} eV/A" if f_path is not None else "")
        )

    ts = result.get("ts_verification", {})
    print("\n[TS verification]")
    print(
        f"  verdict   : {ts.get('verdict')}"
        + (f"  ({ts.get('skip_reason')})" if ts.get("verification_skipped") else "")
    )
    if not ts.get("verification_skipped"):
        print(
            f"  imaginary : {ts['n_imaginary']}   zero modes: {ts['n_zero_modes']} "
            f"(|nu| <= {ts['zero_mode_tol_meV']:g} meV)"
        )
        print(
            f"  lowest nu : {ts['imag_freq_meV']:.4f} meV ({ts['imag_freq_cm']:.2f} cm^-1)"
        )
        if ts.get("eigenvector_tangent_alignment") is not None:
            print(
                f"  alignment : {ts['eigenvector_tangent_alignment']:.4f} "
                "(lowest mode . NEB tangent)"
            )
        if ts.get("partial"):
            print(
                f"  partial Hessian: {ts['displaced_atoms']} of {ts['free_atoms']} "
                "free atoms displaced"
            )
    r = result.get("rate")
    if r and r["model"] == "arrhenius":
        print(
            f"  k_Arrh    : {r['rate_per_s']:.4e} 1/s  (T={r['temperature_K']:g} K, "
            f"nu={r['attempt_freq_Hz']:.2e} Hz; order of magnitude only)"
        )
    elif r and r["model"] == "htst":
        print(
            f"  k_HTST    : {r['rate_per_s']:.4e} 1/s  (T={r['temperature_K']:g} K, "
            f"nu*={r['prefactor_Hz']:.4e} Hz, Vineyard"
            + (", partial Hessian)" if r.get("partial") else ")")
        )
    for w in result.get("warnings", []):
        print(f"  WARNING: {w}")

    _print_output_files(output_dir)
    _print_timing_summary(
        [(f"NEB optimisation ({result.get('n_steps', '?')} steps)", t_run)], t_run
    )
    # 0 converged (TS check passed or off), 2 stopped unconverged,
    # 3 converged but the TS check failed (yamatsumi ADR 0015).
    return int(result["exit_code"])
