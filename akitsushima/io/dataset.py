"""Training sets from VASP runs (ADR-0021; a library function since
ADR-0024, Q24 -- it was the private body of ``akitsushima dataset``).

Every ionic step of every run becomes one structure of the fit layout
(``structures.csv`` + ``<k>/POSCAR``).  Runs are split into train and test
as a whole -- the steps of one relaxation are strongly correlated, so
splitting by frame would leak a trajectory into both sides -- optionally
stratified by composition.  Energies can be shifted to the isolated-atom
reference: target E/N = (E - sum_s n_s E_atom,s) / N.

An isolated-atom energy is a number or the path of the VASP run of that
atom (ADR-0026); which atom is the right reference is the user's call.
"""

import csv
import os

import numpy as np

from ..constants import VASP_KB_TO_EV_ANG3
from .poscar import write_poscar
from .vasp import read_outcar, read_vasprun

__all__ = ["build_training_set"]

_READERS = {
    "vasprun": ("vasprun.xml", read_vasprun),
    "outcar": ("OUTCAR", read_outcar),
    # ADR-0034: one extxyz file is one run (*.xyz / *.extxyz in a directory)
    "extxyz": ("*.extxyz", None),
}
_EXTXYZ_SUFFIXES = (".xyz", ".extxyz")
_ENERGY_KEYS = {
    "free": "energy_free",
    "wo_entropy": "energy_wo_entropy",
    "sigma0": "energy_sigma0",
}
# vasprun.xml vs OUTCAR agreement, set by OUTCAR's printed precision
# (forces 6 decimals, positions 5, stress 5 in kB, energies 8).
_CROSS_TOL = {
    "energy": 1e-6,
    "lattice": 1e-6,
    "positions": 2e-5,
    "forces": 2e-6,
    "stress_kB": 2e-5,
}


def _resolve_isolated_atoms(isolated_atom_energy, energy: str):
    """{species: number | path} -> {species: eV}.

    A path is a run directory holding OUTCAR, or the OUTCAR itself; its
    energy is the last ionic step's, with the dataset's own energy key.
    """
    e_atom = {}
    for sp, v in (isolated_atom_energy or {}).items():
        sp = str(sp)
        if isinstance(v, (str, os.PathLike)):
            p = os.path.join(v, "OUTCAR") if os.path.isdir(v) else str(v)
            if not os.path.isfile(p):
                raise FileNotFoundError(f"isolated_atom_energy.{sp}: no OUTCAR at '{v}'.")
            fr = read_outcar(p)[-1]
            if fr["atom_types"] != [sp]:
                raise ValueError(
                    f"isolated_atom_energy.{sp}: {p} holds {fr['atom_types']}, "
                    f"not one {sp} atom.")
            e_atom[sp] = fr[_ENERGY_KEYS[energy]]
        else:
            e_atom[sp] = float(v)
    return e_atom


def _find_extxyz_runs(sources: list[str]) -> list[str]:
    """An extxyz source file is one run; a directory gives each of its
    ``*.xyz`` / ``*.extxyz`` files (sorted by name)."""
    runs = []
    for src in sources:
        if os.path.isfile(src):
            runs.append(src)
            continue
        if not os.path.isdir(src):
            raise FileNotFoundError(f"dataset: source not found: '{src}'")
        files = sorted(f for f in os.listdir(src) if f.lower().endswith(_EXTXYZ_SUFFIXES))
        if not files:
            raise FileNotFoundError(f"dataset: no *.xyz / *.extxyz file in '{src}'.")
        runs.extend(os.path.join(src, f) for f in files)
    return runs


def _read_extxyz_run(path: str, keys: dict | None) -> list:
    """Frames of one extxyz run with ``energy`` and ``forces`` labels
    (``stress`` optional), keys as in :func:`read_extxyz`."""
    from .structure import read_extxyz

    k = {"energy": "energy", "forces": "forces", "stress": "stress"}
    k.update(keys or {})
    frames = read_extxyz(path, energy_key=k["energy"], forces_key=k["forces"],
                         stress_key=k["stress"])
    for n, f in enumerate(frames, start=1):
        for need in ("energy", "forces"):
            if need not in f:
                raise ValueError(
                    f"dataset: '{path}' frame {n} has no {need} label "
                    f"(extxyz key '{k[need]}')."
                )
        f.setdefault("stress", None)
    return frames


def _find_runs(sources: list[str], filename: str) -> list[str]:
    """A source holding ``filename`` is one run; otherwise each immediate
    sub-directory holding it is (sorted by name)."""
    if filename == _READERS["extxyz"][0]:
        return _find_extxyz_runs(sources)
    runs = []
    for src in sources:
        if os.path.isfile(os.path.join(src, filename)):
            runs.append(src)
            continue
        if not os.path.isdir(src):
            raise FileNotFoundError(f"dataset: source not found: '{src}'")
        subs = sorted(
            d for d in os.listdir(src) if os.path.isfile(os.path.join(src, d, filename))
        )
        if not subs:
            raise FileNotFoundError(
                f"dataset: no '{filename}' in '{src}' or its sub-directories."
            )
        runs.extend(os.path.join(src, d) for d in subs)
    return runs


_SOURCE_KEYS = ("path", "frames", "skip")


def _source_specs(sources, frames="all") -> list[dict]:
    """``dataset.sources`` -> [{"path", "frames", "skip"}] (ADR-0081).

    An entry is a path (the global ``frames``, skip 0, as before) or a
    mapping ``{path, frames, skip}``: ``frames`` overrides the global one
    for every run of that source; ``skip`` (default 0) drops each run's
    first ``skip`` ionic steps before ``frames`` is applied."""
    if isinstance(sources, (str, dict)):
        sources = [sources]
    specs = []
    for n, src in enumerate(sources, start=1):
        if isinstance(src, str):
            spec = {"path": src, "frames": frames, "skip": 0}
        elif isinstance(src, dict):
            bad = sorted(set(src) - set(_SOURCE_KEYS))
            if bad:
                raise ValueError(
                    f"dataset.sources entry {n}: unknown key(s) {bad} "
                    f"(allowed: {', '.join(_SOURCE_KEYS)})."
                )
            if not isinstance(src.get("path"), str) or not src["path"]:
                raise ValueError(f"dataset.sources entry {n}: 'path' is required.")
            skip = src.get("skip", 0)
            if isinstance(skip, bool) or not isinstance(skip, int) or skip < 0:
                raise ValueError(
                    f"dataset.sources entry {n}: skip must be an integer >= 0 "
                    f"(ionic steps), got {skip!r}."
                )
            spec = {"path": src["path"], "frames": src.get("frames", frames),
                    "skip": skip}
        else:
            raise ValueError(
                f"dataset.sources entry {n} must be a path or a mapping "
                f"{{path, frames, skip}}, got {src!r}."
            )
        _select([None], spec["frames"])  # the frames error, before any reading
        specs.append(spec)
    return specs


def _find_source_runs(specs: list[dict], filename: str) -> tuple[list, list]:
    """The runs of every source in order (as :func:`_find_runs` of all the
    paths) and, for each run, the spec of its source."""
    runs, of = [], []
    for spec in specs:
        r = _find_runs([spec["path"]], filename)
        runs += r
        of += [spec] * len(r)
    return runs, of


def _select_run(run: str, frames: list, mode, skip: int) -> list[int]:
    """Indices of the kept frames: the first ``skip`` dropped, then
    ``mode`` applied to the rest (a stride counts from step skip + 1)."""
    if skip >= len(frames):
        raise ValueError(
            f"{run}: skip {skip} leaves no ionic step ({len(frames)} in the run)."
        )
    return [skip + k for k in _select(frames[skip:], mode)]


def _select(frames: list, mode) -> list[int]:
    n = len(frames)
    if mode == "all":
        return list(range(n))
    if mode == "last":
        return [n - 1]
    if mode == "first_last":
        return sorted({0, n - 1})
    if isinstance(mode, int) and mode > 0:
        idx = list(range(0, n, mode))
        return idx if idx[-1] == n - 1 else idx + [n - 1]
    raise ValueError(
        f"dataset.frames must be all | last | first_last | a "
        f"positive stride, got {mode!r}."
    )


def _cross_check(run: str, a: list, b: list) -> None:
    if len(a) != len(b):
        raise ValueError(
            f"{run}: vasprun.xml has {len(a)} ionic steps, OUTCAR {len(b)}."
        )
    for k, (x, y) in enumerate(zip(a, b)):
        if x["atom_types"] != y["atom_types"]:
            raise ValueError(f"{run} step {k + 1}: species differ.")
        diffs = {
            "energy": max(abs(x[e] - y[e]) for e in _ENERGY_KEYS.values()),
            "lattice": np.abs(x["lattice"] - y["lattice"]).max(),
            "positions": np.abs(x["positions"] - y["positions"]).max(),
            "forces": np.abs(x["forces"] - y["forces"]).max(),
            "stress_kB": (
                0.0
                if x["stress"] is None and y["stress"] is None
                else np.abs(x["stress"] - y["stress"]).max() / VASP_KB_TO_EV_ANG3
            ),
        }
        bad = {q: d for q, d in diffs.items() if d > _CROSS_TOL[q]}
        if bad:
            raise ValueError(
                f"{run} step {k + 1}: vasprun.xml and OUTCAR "
                f"disagree: {bad} (tolerances {_CROSS_TOL})."
            )


def _half_width(lattice: np.ndarray) -> float:
    """Half the smallest perpendicular width of the cell [A]."""
    vol = abs(np.linalg.det(lattice))
    a, b, c = lattice
    return 0.5 * min(
        vol / np.linalg.norm(np.cross(b, c)),
        vol / np.linalg.norm(np.cross(c, a)),
        vol / np.linalg.norm(np.cross(a, b)),
    )


def _split_runs(
    comps: list[tuple], test_fraction: float, stratify: str, seed: int
) -> list[bool]:
    """True = test.  Stratified: runs sorted by composition, cut into
    n_test consecutive groups, one drawn at random from each (the draw is
    ``csv_io.draw_runs``, shared with mlip ``val_group: run``)."""
    from ..fitting.models.csv_io import draw_runs

    n = len(comps)
    n_test = int(round(test_fraction * n))
    if n_test == 0:
        return [False] * n
    if n_test >= n:
        raise ValueError(
            f"dataset.split.test_fraction {test_fraction} leaves "
            f"no training run ({n} runs)."
        )
    if stratify not in ("composition", "none"):
        raise ValueError(
            f"dataset.split.stratify must be composition | none, got {stratify!r}."
        )
    return draw_runs(comps, n_test, stratify, seed)


def attach_runs(structures, manifest: str, split: str = "train") -> list:
    """
    Copies of ``structures`` with ``"run"`` set from a ``dataset``
    manifest (ADR-0079), for mlip ``val_group: run``.

    Each structure is matched by its ``name`` (the ``struct_idx`` of
    ``<split>/structures.csv``, as :func:`load_training_set` names it)
    to the manifest row with that ``split`` and ``struct_idx``; the row's
    ``natoms`` must equal the structure's atom count.  Structures flagged
    ``train_only`` (active learning, ADR-0037) are copied unchanged.

    Raises FileNotFoundError when the manifest is missing and ValueError
    when it lacks a column, has no row for a structure, or disagrees on
    the atom count.
    """
    if not os.path.isfile(manifest):
        raise FileNotFoundError(f"val_manifest not found: '{manifest}'.")
    rows = {}
    with open(manifest, newline="") as fh:
        reader = csv.DictReader(fh)
        need = {"split", "struct_idx", "run", "natoms"}
        missing = sorted(need - set(reader.fieldnames or ()))
        if missing:
            raise ValueError(
                f"val_manifest '{manifest}' lacks column(s) {missing} "
                f"(expected the manifest.csv written by akitsushima dataset).")
        for r in reader:
            if r["split"] == split:
                rows[str(int(r["struct_idx"]))] = (r["run"], int(r["natoms"]))
    if not rows:
        raise ValueError(f"val_manifest '{manifest}' has no rows with "
                         f"split == {split!r}.")
    out, absent, wrong = [], [], []
    for k, s in enumerate(structures):
        s = dict(s)
        if not s.get("train_only"):
            name = str(s.get("name", k))
            try:
                key = str(int(name))
            except ValueError:
                key = name
            hit = rows.get(key)
            if hit is None:
                absent.append(name)
            else:
                run, natoms = hit
                if natoms != len(s["atom_types"]):
                    wrong.append(f"{name} ({len(s['atom_types'])} atoms, "
                                 f"manifest {natoms})")
                s["run"] = run
        out.append(s)
    if absent:
        raise ValueError(
            f"val_manifest '{manifest}' has no {split!r} row for "
            f"{len(absent)} of {len(out)} structure(s), e.g. struct_idx "
            f"{absent[:5]}; it must be the manifest of the dataset that wrote "
            f"structure.training_csv.")
    if wrong:
        raise ValueError(
            f"val_manifest '{manifest}' disagrees on the atom count of "
            f"{len(wrong)} structure(s), e.g. {wrong[:3]}; it must be the "
            f"manifest of the dataset that wrote structure.training_csv.")
    return out


def _grouped(frame: dict):
    """Atoms grouped by species in first-appearance order -- the order
    write_poscar writes -- so the F rows follow the POSCAR's atoms."""
    types = frame["atom_types"]
    order = []
    for sp in dict.fromkeys(types):
        order.extend(i for i, t in enumerate(types) if t == sp)
    order = np.array(order)
    return (
        [types[i] for i in order],
        frame["positions"][order],
        frame["forces"][order],
    )


def _write_split(out: str, items: list) -> None:
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "structures.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["target", "label", "weight", "struct_idx"])
        for k, it in enumerate(items):
            types, pos, forces = _grouped(it["frame"])
            d = os.path.join(out, str(k))
            os.makedirs(d, exist_ok=True)
            write_poscar(
                os.path.join(d, "POSCAR"),
                it["frame"]["lattice"],
                pos,
                types,
                title=f"{it['run']} step {it['step']}",
            )
            w.writerow([f"{it['target']:.12g}", "E", 1.0, k])
            for f in forces.reshape(-1):
                w.writerow([f"{f:.10g}", "F", 1.0, k])
            s = it["frame"]["stress"]
            if s is not None and not it.get("drop_stress"):
                for r, c in ((0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1)):
                    w.writerow([f"{s[r, c]:.10g}", "S", 1.0, k])
            it["struct_idx"] = k



def _stress_limit(stress_frames) -> float:
    """dataset.stress_frames -> the largest |V - V_first| / V_first whose
    stress is kept: inf ("all"), -1 ("first_cell": any changed cell is
    dropped, the volume aside) or the number given (ADR-0074)."""
    if isinstance(stress_frames, str):
        v = stress_frames.strip().lower()
        if v == "all":
            return float("inf")
        if v == "first_cell":
            return -1.0
        try:
            stress_frames = float(v)
        except ValueError:
            stress_frames = None
    if isinstance(stress_frames, bool) or stress_frames is None or not np.isfinite(
        float(stress_frames)
    ) or float(stress_frames) < 0:
        raise ValueError(
            "dataset.stress_frames must be all | first_cell | a number >= 0 "
            f"(largest |dV/V_first| whose stress is kept), got '{stress_frames}'."
        )
    return float(stress_frames)


def build_training_set(sources, output_dir="./training_set", reader="vasprun",
                       energy="wo_entropy", frames="all", isolated_atom_energy=None,
                       test_fraction=0.0, stratify="composition", seed=0,
                       cross_check=True, extxyz_keys=None,
                       stress_frames=0.02) -> dict:
    """Write a fit-layout training set from VASP runs; return a summary.

    sources : a run directory (holding vasprun.xml / OUTCAR) or a directory
        of run sub-directories, or a list of those.  An entry may also be a
        mapping ``{path, frames, skip}`` (ADR-0081): ``frames`` overrides
        the global one for that source's runs, ``skip`` (default 0) drops
        the first ``skip`` ionic steps of each of its runs before
        ``frames`` is applied (e.g. AIMD equilibration).  The manifest
        keeps the true step numbers; ``stress_frames`` measures dV from
        the run's first step, skipped or not; ``cross_check`` compares
        every step.
    reader : "vasprun" | "outcar" (the other file cross-checks it when
        ``cross_check``, within OUTCAR's printed precision) | "extxyz"
        (ADR-0034: each source file, or each ``*.xyz`` / ``*.extxyz`` of a
        source directory, is one run; ``energy`` and ``cross_check`` do not
        apply).
    extxyz_keys : {"energy", "forces", "stress"} -> the extxyz key names
        (default ASE's; stress in ASE's sign, or a ``virial``).
    energy : "wo_entropy" | "free" | "sigma0".
    frames : "all" | "last" | "first_last" | a positive stride (the last
        step is always kept with a stride), for sources without their own.
    isolated_atom_energy : {species: eV or path}; subtracted per atom when
        given.  A path (a run directory or its OUTCAR) gives the energy of
        that run's last step, read with ``energy`` (ADR-0026).
    test_fraction, stratify ("composition" | "none"), seed : run-level split.
    stress_frames : a number (default 0.02) | "first_cell" | "all"
        (ADR-0074).  A VASP run that changes the cell (ISIF 3) keeps the
        plane-wave basis of its first cell, so the stress of a later frame
        carries a Pulay offset (GeSn, ENCUT 500 eV: ~ +5 GPa x dV/V_first,
        ADR-0010 A6).  A number drops the S rows of frames with
        |V - V_first| / V_first above it (0.02: offsets above ~0.1 GPa on
        GeSn); "first_cell" drops them for every frame whose cell differs
        from the first; their E and F rows always stay.  Not applied to
        extxyz, whose frames need not come from one run.

    Writes ``output_dir/{train,test}/structures.csv``, ``<k>/POSCAR`` and
    ``output_dir/manifest.csv``; read them back with
    :func:`akitsushima.io.load_training_set`.  Raises ValueError or
    FileNotFoundError on bad input.  The summary has ``runs``, ``is_test``,
    ``species``, ``n_train`` / ``n_test`` (structures), ``target_min`` /
    ``target_max`` (eV/atom) and ``min_half_width`` (A), ``isolated_atom_energy`` ({species: eV}) and
    ``n_stress_dropped`` / ``n_variable_cell_runs`` (``stress_frames``).
    """
    from ..fitting.descriptors import sort_species

    reader = str(reader).lower()
    if reader not in _READERS:
        raise ValueError(
            f"dataset.reader must be vasprun | outcar | extxyz, got '{reader}'."
        )
    energy = str(energy).lower()
    if energy not in _ENERGY_KEYS:
        raise ValueError(f"dataset.energy must be one of {list(_ENERGY_KEYS)}, got '{energy}'.")
    if not sources:
        raise ValueError("dataset.sources is required (VASP run directories).")
    max_dv = _stress_limit(stress_frames)
    specs = _source_specs(sources, frames)
    e_atom = _resolve_isolated_atoms(isolated_atom_energy, energy)
    fname, read = _READERS[reader]
    runs, run_specs = _find_source_runs(specs, fname)

    comps, run_items = [], []
    n_dropped = n_varcell = 0
    ekey = "energy" if reader == "extxyz" else _ENERGY_KEYS[energy]
    for run, spec in zip(runs, run_specs):
        if reader == "extxyz":
            fr = _read_extxyz_run(run, extxyz_keys)
        else:
            fr = read(os.path.join(run, fname))
        if cross_check and reader != "extxyz":
            other = "OUTCAR" if reader == "vasprun" else "vasprun.xml"
            oread = read_outcar if reader == "vasprun" else read_vasprun
            _cross_check(run, fr, oread(os.path.join(run, other)))
        types = fr[0]["atom_types"]
        missing = sorted(set(types) - set(e_atom)) if e_atom else []
        if missing:
            raise ValueError(f"{run}: no isolated_atom_energy for {missing}.")
        shift = sum(e_atom[t] for t in types) if e_atom else 0.0
        mine = []
        cell0 = np.asarray(fr[0]["lattice"], float)
        v0 = abs(np.linalg.det(cell0))
        moved = [
            not np.allclose(np.asarray(f["lattice"], float), cell0, rtol=0.0, atol=1e-6)
            for f in fr
        ]
        dv = [abs(abs(np.linalg.det(np.asarray(f["lattice"], float))) - v0) / v0 for f in fr]
        n_varcell += any(moved)
        # V_first is the run's own first step, skipped or not: VASP keeps the
        # plane-wave basis of that cell for the whole run (ADR-0081)
        for k in _select_run(run, fr, spec["frames"], spec["skip"]):
            f = fr[k]
            drop = (reader != "extxyz" and moved[k] and f["stress"] is not None
                    and dv[k] > max_dv)
            n_dropped += drop
            mine.append({"run": run, "step": k + 1, "frame": f,
                         "e_raw": f[ekey],
                         "target": (f[ekey] - shift) / f["natoms"],
                         "drop_stress": drop})
        run_items.append(mine)
        n = len(types)
        comps.append(tuple(types.count(sp) / n for sp in sort_species(types)))

    is_test = _split_runs(comps, float(test_fraction), str(stratify).lower(), int(seed))
    train = [it for t, mine in zip(is_test, run_items) if not t for it in mine]
    test = [it for t, mine in zip(is_test, run_items) if t for it in mine]
    _write_split(os.path.join(output_dir, "train"), train)
    if test:
        _write_split(os.path.join(output_dir, "test"), test)

    species = sort_species([t for mine in run_items for t in mine[0]["frame"]["atom_types"]])
    hw = [_half_width(it["frame"]["lattice"]) for mine in run_items for it in mine]
    with open(os.path.join(output_dir, "manifest.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "struct_idx", "run", "step", "natoms"]
                   + [f"n_{sp}" for sp in species]
                   + ["energy_eV", "target_eV_per_atom", "max_force_eV_A", "half_width_A"])
        for split_name, lst in (("train", train), ("test", test)):
            for it in lst:
                f = it["frame"]
                w.writerow([split_name, it["struct_idx"], it["run"], it["step"], f["natoms"]]
                           + [f["atom_types"].count(sp) for sp in species]
                           + [f"{it['e_raw']:.8f}", f"{it['target']:.10f}",
                              f"{np.linalg.norm(f['forces'], axis=1).max():.6f}",
                              f"{_half_width(f['lattice']):.4f}"])
    tgt = np.array([it["target"] for mine in run_items for it in mine])
    return {"runs": runs, "is_test": is_test, "species": species,
            "n_train": len(train), "n_test": len(test),
            "target_min": float(tgt.min()), "target_max": float(tgt.max()),
            "min_half_width": float(min(hw)),
            "isolated_atom_energy": e_atom,
            "n_stress_dropped": int(n_dropped), "n_variable_cell_runs": int(n_varcell)}
