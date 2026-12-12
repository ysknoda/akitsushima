"""``akitsushima dataset`` -- build a ``fit`` / ``mlip`` training set from
VASP runs (ADR-0021).  The work is done by
:func:`akitsushima.io.build_training_set` (ADR-0024); this module reads
the YAML and prints.
"""

import os
import time as _time

from ..io.dataset import (
    _ENERGY_KEYS,
    _READERS,
    _find_source_runs,
    _source_specs,
    build_training_set,
)
from .common import _check_yaml, _print_header, _print_results_header

__all__ = ["cmd_dataset"]


def cmd_dataset(args) -> int:
    """Build a training set from VASP runs."""
    cfg = _check_yaml(args.yaml)
    if cfg is None:
        return 1
    sec = cfg.get("dataset", {}) or {}
    verbose = sec.get("verbose", True) and not getattr(args, "quiet", False)
    _print_header("Training set from VASP runs (dataset)", cfg)
    t0 = _time.perf_counter()

    reader = str(sec.get("reader", "vasprun")).lower()
    if reader not in _READERS:
        print(f"ERROR: dataset.reader must be vasprun | outcar | extxyz, got '{reader}'.")
        return 1
    energy = str(sec.get("energy", "wo_entropy")).lower()
    if energy not in _ENERGY_KEYS:
        print(
            f"ERROR: dataset.energy must be one of {list(_ENERGY_KEYS)}, "
            f"got '{energy}'."
        )
        return 1
    sources = sec.get("sources")
    if not sources:
        print("ERROR: dataset.sources is required (VASP run directories).")
        return 1
    sources = [sources] if isinstance(sources, (str, dict)) else list(sources)
    cross = bool(sec.get("cross_check", True)) and reader != "extxyz"
    # a number (eV) or the path of the isolated-atom VASP run (ADR-0026)
    e_atom = {
        str(k): (v if isinstance(v, str) else float(v))
        for k, v in (sec.get("isolated_atom_energy") or {}).items()
    }
    split = sec.get("split", {}) or {}
    out_dir = sec.get("output_dir", "./training_set")
    r_cut = sec.get("r_cut_check")

    fname, _ = _READERS[reader]
    try:
        specs = _source_specs(sources, sec.get("frames", "all"))
        runs, _ = _find_source_runs(specs, fname)
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}")
        return 1

    print("\n[Input]")
    print(
        f"  Runs        : {len(runs)}  (reader {reader if reader == 'extxyz' else fname}"
        f"{', cross-checked with ' + ('OUTCAR' if reader == 'vasprun' else 'vasprun.xml') if cross else ''})"
    )
    print(
        f"  Energy      : {'extxyz label' if reader == 'extxyz' else _ENERGY_KEYS[energy]}"
        f"{'  minus isolated atoms ' + str(e_atom) if e_atom else '  (raw DFT, eV/atom)'}"
    )
    print(f"  Frames      : {sec.get('frames', 'all')}")
    for sp in specs:  # per-source frames / skip (ADR-0081)
        if sp["frames"] != sec.get("frames", "all") or sp["skip"]:
            print(f"    {sp['path']}: frames {sp['frames']}, skip {sp['skip']}")
    print(f"  Stress      : stress_frames {sec.get('stress_frames', 0.02)}")

    try:
        res = build_training_set(
            sources, output_dir=out_dir, reader=reader, energy=energy,
            frames=sec.get("frames", "all"), isolated_atom_energy=e_atom,
            test_fraction=float(split.get("test_fraction", 0.0)),
            stratify=str(split.get("stratify", "composition")).lower(),
            seed=int(split.get("seed", 0)), cross_check=cross,
            extxyz_keys=sec.get("extxyz_keys"),
            stress_frames=sec.get("stress_frames", 0.02))
    except (ValueError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}")
        return 1
    if any(isinstance(v, str) for v in e_atom.values()):
        print("  Isolated atoms : "
              + ", ".join(f"{sp} {e:.8f} eV" for sp, e in res["isolated_atom_energy"].items()))

    _print_results_header("dataset")
    is_test = res["is_test"]
    n_tr_runs = is_test.count(False)
    print(f"  Species          : {res['species']}")
    print(f"  Train            : {n_tr_runs} runs, {res['n_train']} structures")
    print(f"  Test             : {len(runs) - n_tr_runs} runs, {res['n_test']} structures")
    print(f"  Target E/N       : {res['target_min']:.6f} .. {res['target_max']:.6f} eV/atom")
    if res["n_variable_cell_runs"]:
        print(
            f"  Variable cell    : {res['n_variable_cell_runs']} runs change the cell; "
            + (
                f"S rows dropped for {res['n_stress_dropped']} frames "
                f"(fixed-basis Pulay stress, ADR-0074; stress_frames: all keeps them)"
                if str(sec.get("stress_frames", 0.02)).lower() != "all"
                else "their S rows are kept (stress_frames: all)"
            )
        )
    print(f"  Min half width   : {res['min_half_width']:.4f} A")
    if r_cut is not None and res["min_half_width"] <= float(r_cut):
        print(
            f"  WARNING: r_cut_check {r_cut} A >= half the smallest cell "
            f"width {res['min_half_width']:.4f} A -- the minimum-image check of the "
            f"many-body engines will refuse these cells."
        )
    if verbose and res["n_test"]:
        print(
            "  Test runs        : "
            + ", ".join(
                os.path.basename(os.path.normpath(r))
                for r, t in zip(runs, is_test)
                if t
            )
        )
    print(
        f"\n  Output           : {out_dir}/{{train,test}}/structures.csv, "
        f"<k>/POSCAR, manifest.csv"
    )
    print(f"  Wall time        : {_time.perf_counter() - t0:.1f} s")
    return 0
