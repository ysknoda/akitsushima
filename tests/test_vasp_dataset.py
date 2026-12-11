"""VASP readers (akitsushima.io.vasp) and the ``dataset`` command (ADR-0021)."""

import csv
import os
import warnings

import numpy as np
import pytest
import yaml
from test_cli_smoke import _ns
from vasp_synth import make_frames, write_outcar, write_run, write_vasprun

from akitsushima.cli.cmd_dataset import cmd_dataset
from akitsushima.io.dataset import _split_runs
from akitsushima.cli.cmd_fit import _structures_from_csv
from akitsushima.constants import VASP_KB_TO_EV_ANG3
from akitsushima.fitting.models.csv_io import load_mlip_csv
from akitsushima.io import (
    build_training_set,
    parse_poscar,
    read_outcar,
    read_vasprun,
)

REAL = os.path.join(os.path.dirname(__file__), "data", "vasp_gesn")
ENERGIES = ("energy_free", "energy_wo_entropy", "energy_sigma0")


# ---------------------------------------------------------------- readers


@pytest.mark.parametrize("which", ["vasprun", "outcar"])
def test_reader_recovers_synthetic_frames(tmp_path, which):
    frames = make_frames([("Ge", 5), ("Sn", 3)], n_steps=3)
    if which == "vasprun":
        write_vasprun(tmp_path / "f", frames)
        got = read_vasprun(str(tmp_path / "f"))
        tol = 1e-7
    else:
        write_outcar(tmp_path / "f", frames)
        got = read_outcar(str(tmp_path / "f"))
        tol = 1e-5  # OUTCAR prints 5-6 decimals
    assert len(got) == 3
    for f, g in zip(frames, got):
        assert g["atom_types"] == f["atom_types"] and g["natoms"] == 8
        for e in ENERGIES:
            assert g[e] == pytest.approx(f[e], abs=1e-7)
        assert np.allclose(g["lattice"], f["lattice"], atol=1e-8)
        assert np.allclose(g["positions"], f["positions"], atol=tol)
        assert np.allclose(g["forces"], f["forces"], atol=tol)
        # every component in its place: no sign flip, kB -> eV/A^3
        assert np.allclose(
            g["stress"],
            f["stress_kB"] * VASP_KB_TO_EV_ANG3,
            atol=tol * VASP_KB_TO_EV_ANG3,
        )


def test_truncated_vasprun_keeps_complete_steps(tmp_path):
    frames = make_frames([("Si", 4)], n_steps=3)
    write_vasprun(tmp_path / "v", frames, truncate=True)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        got = read_vasprun(str(tmp_path / "v"))
    assert len(got) == 2 and any("truncated" in str(x.message) for x in w)


def test_real_gesn_excerpt_both_readers_agree():
    """Two ionic steps of a VASP 6 GeSn relaxation (63 atoms, 60 Ge + 3 Sn)."""
    a = read_vasprun(os.path.join(REAL, "vasprun.xml"))
    b = read_outcar(os.path.join(REAL, "OUTCAR"))
    assert len(a) == len(b) == 2
    assert a[0]["atom_types"] == ["Ge"] * 60 + ["Sn"] * 3
    # values as printed in the OUTCAR of step 1
    assert a[0]["energy_wo_entropy"] == pytest.approx(-298.38941090, abs=1e-8)
    assert a[0]["energy_free"] == pytest.approx(-298.38943478, abs=1e-8)
    assert np.allclose(a[0]["forces"][0], [0.540031, -0.394073, -0.229797], atol=1e-6)
    kB = a[0]["stress"] / VASP_KB_TO_EV_ANG3
    # in kB  56.45944 53.98175 40.77224 -4.99684(xy) 79.88234(yz) -28.12972(zx)
    assert np.allclose(
        [kB[0, 0], kB[1, 1], kB[2, 2], kB[0, 1], kB[1, 2], kB[2, 0]],
        [56.45944, 53.98175, 40.77224, -4.99684, 79.88234, -28.12972],
        atol=1e-5,
    )
    for x, y in zip(a, b):
        for e in ENERGIES:
            assert x[e] == pytest.approx(y[e], abs=1e-8)
        assert np.abs(x["lattice"] - y["lattice"]).max() < 1e-8
        assert np.abs(x["positions"] - y["positions"]).max() < 1e-5
        assert np.abs(x["forces"] - y["forces"]).max() < 1e-6
        assert np.abs(x["stress"] - y["stress"]).max() / VASP_KB_TO_EV_ANG3 < 1e-5


# ---------------------------------------------------------------- dataset


def _runs(root, n_runs=5, interleave=False):
    """Runs with Sn content rising with the run index."""
    all_frames = {}
    for r in range(n_runs):
        fr = make_frames(
            [("Ge", 7 - r % 4), ("Sn", 1 + r % 4)],
            n_steps=2 + r % 2,
            seed=r,
            interleave=interleave,
        )
        write_run(root / f"{r + 1:05d}", fr)
        all_frames[f"{r + 1:05d}"] = fr
    return all_frames


def _run_dataset(tmp_path, **sec):
    cfg = {
        "dataset": {
            "sources": [str(tmp_path / "runs")],
            "output_dir": str(tmp_path / "out"),
            **sec,
        }
    }
    p = tmp_path / "dataset.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return cmd_dataset(_ns(p))


def _manifest(tmp_path):
    with open(tmp_path / "out" / "manifest.csv") as fh:
        return list(csv.DictReader(fh))


def test_dataset_rows_follow_poscar_atoms_and_energy_shift(tmp_path):
    frames = _runs(tmp_path / "runs", n_runs=3, interleave=True)
    e_atom = {"Ge": -0.5, "Sn": -0.7}
    assert (
        _run_dataset(
            tmp_path,
            isolated_atom_energy=e_atom,
            split={"test_fraction": 0.0},
            stress_frames="all",  # the synthetic cells change every step
        )
        == 0
    )
    out = tmp_path / "out" / "train"
    t, lab, _, X = load_mlip_csv(str(out / "structures.csv"), verbose=False)
    structs = {
        s["name"]: s for s in _structures_from_csv(t, lab, X, str(out), verbose=False)
    }
    rows = _manifest(tmp_path)
    assert len(rows) == sum(len(f) for f in frames.values()) == len(structs)
    for row in rows:
        f = frames[os.path.basename(row["run"])][int(row["step"]) - 1]
        s = structs[row["struct_idx"]]
        # POSCAR groups atoms by species; each F row must move with its atom
        for i, (typ, pos) in enumerate(zip(s["atom_types"], s["positions"])):
            j = int(np.argmin(np.linalg.norm(f["positions"] - pos, axis=1)))
            assert f["atom_types"][j] == typ
            assert np.allclose(s["ref_forces"][i], f["forces"][j], atol=1e-8)
        shift = sum(e_atom[x] for x in f["atom_types"])
        assert s["ref_energy"] == pytest.approx(
            (f["energy_wo_entropy"] - shift) / len(f["atom_types"])
        )
        assert np.allclose(
            s["ref_stress"], f["stress_kB"] * VASP_KB_TO_EV_ANG3, atol=1e-12
        )


# ------------------------------------------------- stress_frames (ADR-0074)


def _s_rows(csv_path):
    _, lab, _, X = load_mlip_csv(str(csv_path), verbose=False)
    sid = np.asarray(X).ravel().astype(int)
    return {k: int(((lab == "S") & (sid == k)).sum()) for k in np.unique(sid)}, lab


def _scaled_run(dvs, seed):
    """An ISIF 3-like run: frame k's cell is the first one scaled to
    volume (1 + dvs[k]) V_first (dvs[0] must be 0)."""
    frames = make_frames([("Ge", 6), ("Sn", 2)], n_steps=len(dvs), seed=seed)
    lat0 = frames[0]["lattice"].copy()
    for f, dv in zip(frames, dvs):
        frac = f["positions"] @ np.linalg.inv(f["lattice"])
        f["lattice"] = lat0 * (1.0 + dv) ** (1.0 / 3.0)
        f["positions"] = frac @ f["lattice"]
    return frames


@pytest.mark.parametrize(
    "setting, kept",
    [
        (None, {1, 2, 4}),  # default 0.02
        (0.04, {1, 2, 4, 5}),
        ("first_cell", {1}),
        ("all", {1, 2, 3, 4, 5}),
    ],
)
def test_stress_rows_follow_the_volume_change_from_the_first_frame(tmp_path, setting, kept):
    dvs = [0.0, 0.01, 0.05, -0.015, 0.03]
    write_run(tmp_path / "runs" / "00001", _scaled_run(dvs, 1))
    fixed = make_frames([("Ge", 6), ("Sn", 2)], n_steps=3, seed=2)
    for f in fixed[1:]:  # ISIF 2: same cell, atoms move
        f["positions"] = f["positions"] @ np.linalg.inv(f["lattice"]) @ fixed[0]["lattice"]
        f["lattice"] = fixed[0]["lattice"].copy()
    write_run(tmp_path / "runs" / "00002", fixed)
    kw = {} if setting is None else {"stress_frames": setting}
    res = build_training_set(str(tmp_path / "runs"), output_dir=str(tmp_path / "out"), **kw)
    assert res["n_variable_cell_runs"] == 1
    assert res["n_stress_dropped"] == 5 - len(kept)
    n_s, lab = _s_rows(tmp_path / "out" / "train" / "structures.csv")
    for r in _manifest(tmp_path):
        k = int(r["struct_idx"])
        keep = r["run"].endswith("00002") or int(r["step"]) in kept
        assert n_s[k] == (6 if keep else 0), r
    # E and F rows are all there
    assert (lab == "E").sum() == 8 and (lab == "F").sum() == 8 * 8 * 3


def test_dataset_cli_reports_dropped_stress_and_refuses_a_bad_value(tmp_path, capsys):
    _runs(tmp_path / "runs", n_runs=2)
    assert _run_dataset(tmp_path, split={"test_fraction": 0.0}) == 0
    assert "Stress      : stress_frames 0.02" in capsys.readouterr().out
    assert _run_dataset(tmp_path, stress_frames="first_cell") == 0
    assert "2 runs change the cell; S rows dropped for 3 frames" in capsys.readouterr().out
    for bad in ("last", -0.1):
        assert _run_dataset(tmp_path, stress_frames=bad) == 1
        assert "stress_frames must be all | first_cell | a number" in capsys.readouterr().out


def test_dataset_splits_whole_runs(tmp_path):
    _runs(tmp_path / "runs", n_runs=5)
    assert _run_dataset(tmp_path, split={"test_fraction": 0.4, "seed": 3}) == 0
    rows = _manifest(tmp_path)
    by_run = {}
    for r in rows:
        by_run.setdefault(r["run"], set()).add(r["split"])
    assert all(len(v) == 1 for v in by_run.values())
    assert sum(v == {"test"} for v in by_run.values()) == 2
    assert (tmp_path / "out" / "test" / "structures.csv").is_file()
    assert parse_poscar(str(tmp_path / "out" / "test" / "0" / "POSCAR"))["natoms"] == 8


def test_stratified_split_takes_one_run_per_composition_group():
    comps = [(1 - x, x) for x in np.linspace(0.0, 0.3, 50)]
    test = _split_runs(comps, 0.2, "composition", seed=0)
    idx = np.flatnonzero(test)
    assert len(idx) == 10
    assert sorted(i // 5 for i in idx) == list(range(10))


def test_dataset_refuses_disagreeing_files(tmp_path):
    frames = make_frames([("Si", 4)], n_steps=2)
    write_run(tmp_path / "runs" / "a", frames)
    bad = [dict(f) for f in frames]
    bad[1] = dict(bad[1], forces=bad[1]["forces"] + 1e-3)
    write_outcar(tmp_path / "runs" / "a" / "OUTCAR", bad)
    assert _run_dataset(tmp_path) == 1
    assert _run_dataset(tmp_path, cross_check=False) == 0


def test_dataset_requires_every_isolated_atom_energy(tmp_path):
    _runs(tmp_path / "runs", n_runs=2)
    assert _run_dataset(tmp_path, isolated_atom_energy={"Ge": -0.5}) == 1


# ------------------------------------------------- isolated atoms (ADR-0026)


def _atom_run(d, sp, energy=-0.75):
    fr = make_frames([(sp, 1)], n_steps=2, seed=7)
    fr[-1] = dict(fr[-1], energy_free=energy - 0.02, energy_wo_entropy=energy,
                  energy_sigma0=energy - 0.01)
    write_run(d, fr)


def test_isolated_atom_path_gives_the_last_step_energy_with_the_dataset_key(tmp_path):
    _runs(tmp_path / "runs", n_runs=3, interleave=True)
    _atom_run(tmp_path / "atoms" / "Ge", "Ge", energy=-0.75)
    with warnings.catch_warnings():
        warnings.simplefilter("error")      # no warning about the reference
        res = build_training_set(
            str(tmp_path / "runs"), output_dir=str(tmp_path / "out"),
            isolated_atom_energy={"Ge": str(tmp_path / "atoms" / "Ge"), "Sn": -0.6})
    assert res["isolated_atom_energy"] == {"Ge": -0.75, "Sn": -0.6}
    res = build_training_set(
        str(tmp_path / "runs"), output_dir=str(tmp_path / "out2"), energy="sigma0",
        isolated_atom_energy={"Ge": str(tmp_path / "atoms" / "Ge" / "OUTCAR"), "Sn": -0.6})
    assert res["isolated_atom_energy"]["Ge"] == pytest.approx(-0.76)


def test_dataset_cli_subtracts_an_isolated_atom_given_by_path(tmp_path, capsys):
    frames = _runs(tmp_path / "runs", n_runs=2)
    _atom_run(tmp_path / "atoms" / "Ge", "Ge", energy=-0.75)
    assert _run_dataset(tmp_path, split={"test_fraction": 0.0}, isolated_atom_energy={
        "Ge": str(tmp_path / "atoms" / "Ge"), "Sn": -0.6}) == 0
    assert "Isolated atoms : Ge -0.75000000 eV, Sn -0.60000000 eV" in capsys.readouterr().out
    row = _manifest(tmp_path)[0]
    f = frames[os.path.basename(row["run"])][int(row["step"]) - 1]
    shift = sum(-0.75 if t == "Ge" else -0.6 for t in f["atom_types"])
    assert float(row["target_eV_per_atom"]) == pytest.approx(
        (f["energy_wo_entropy"] - shift) / len(f["atom_types"]))


def test_isolated_atom_path_must_hold_one_atom_of_that_species(tmp_path):
    _runs(tmp_path / "runs", n_runs=2)
    _atom_run(tmp_path / "atoms" / "Sn", "Sn")
    with pytest.raises(ValueError, match="not one Ge atom"):
        build_training_set(str(tmp_path / "runs"), output_dir=str(tmp_path / "out"),
                           isolated_atom_energy={"Ge": str(tmp_path / "atoms" / "Sn"),
                                                 "Sn": -0.6})
    with pytest.raises(FileNotFoundError, match="no OUTCAR"):
        build_training_set(str(tmp_path / "runs"), output_dir=str(tmp_path / "out"),
                           isolated_atom_energy={"Ge": str(tmp_path / "nowhere"), "Sn": -0.6})


# ------------------------------------- per-source frames / skip (ADR-0081)
from akitsushima.io.dataset import _select, _select_run, _source_specs  # noqa: E402


def test_skip_then_stride_on_a_750_step_aimd_run():
    """750 steps, skip 250, frames 10: steps 251, 261, ..., 741 and the
    last one, 750 (indices 250..740 by 10, then 749): 51 frames."""
    idx = _select_run("r", [None] * 750, 10, 250)
    assert idx == list(range(250, 750, 10)) + [749]
    assert len(idx) == 51 and idx[0] == 250
    # skip 0 is the global rule unchanged
    for mode in ("all", "last", "first_last", 1, 3, 7):
        assert _select_run("r", [None] * 20, mode, 0) == _select([None] * 20, mode)
    assert _select_run("r", [None] * 20, "first_last", 5) == [5, 19]
    with pytest.raises(ValueError, match="skip 20 leaves no ionic step"):
        _select_run("r", [None] * 20, "all", 20)


def test_source_specs_spelling_and_errors():
    assert _source_specs("a", 4) == [{"path": "a", "frames": 4, "skip": 0}]
    assert _source_specs(["a", {"path": "b", "frames": 10, "skip": 250},
                          {"path": "c"}], "all") == [
        {"path": "a", "frames": "all", "skip": 0},
        {"path": "b", "frames": 10, "skip": 250},
        {"path": "c", "frames": "all", "skip": 0},
    ]
    for bad, msg in [
        ({"path": "b", "stride": 10}, "unknown key"),
        ({"frames": 10}, "'path' is required"),
        ({"path": "b", "skip": -1}, "skip must be an integer >= 0"),
        ({"path": "b", "skip": 2.5}, "skip must be an integer >= 0"),
        ({"path": "b", "frames": 0}, "dataset.frames must be"),
        (3, "must be a path or a mapping"),
    ]:
        with pytest.raises(ValueError, match=msg):
            _source_specs(["a", bad])


def _mixed_sources(tmp_path):
    """Relaxation runs (plain path) next to two 'AIMD' runs of 30 steps."""
    _runs(tmp_path / "relax", n_runs=4)
    for r in range(2):
        write_run(tmp_path / "aimd" / f"x{r}" / "00001",
                  make_frames([("Ge", 6), ("Sn", 2)], n_steps=30, seed=10 + r))
    return [str(tmp_path / "relax"),
            {"path": str(tmp_path / "aimd" / "x0"), "frames": 10, "skip": 5},
            {"path": str(tmp_path / "aimd" / "x1"), "frames": 10, "skip": 5}]


def test_mixed_plain_and_mapping_sources(tmp_path):
    """Plain sources keep every step (global frames all); each AIMD run
    keeps steps 6, 16, 26 and its last, 30, with the true step numbers;
    cross_check against OUTCAR passes on the full runs."""
    srcs = _mixed_sources(tmp_path)
    res = build_training_set(srcs, output_dir=str(tmp_path / "out"),
                             stress_frames="all")
    assert len(res["runs"]) == 6
    steps = {}
    for r in _manifest(tmp_path):
        steps.setdefault(r["run"], []).append(int(r["step"]))
    for run, st in steps.items():
        if "aimd" in run:
            assert st == [6, 16, 26, 30], run
        else:
            assert st == list(range(1, len(st) + 1)) and len(st) in (2, 3)
    assert res["n_train"] == 2 * 4 + (2 + 3 + 2 + 3)


def test_mapping_without_keys_is_the_plain_path(tmp_path):
    _runs(tmp_path / "runs", n_runs=3)
    for name, src in (("a", str(tmp_path / "runs")),
                      ("b", [{"path": str(tmp_path / "runs")}])):
        build_training_set(src, output_dir=str(tmp_path / name), frames=2,
                           test_fraction=0.34, seed=1)
    for f in ("manifest.csv", "train/structures.csv", "test/structures.csv"):
        assert (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes()


def test_skipped_aimd_run_stays_whole_in_the_run_split(tmp_path):
    """One AIMD run is one run of the split: its kept steps are all train
    or all test, and the run count is the number of run directories."""
    srcs = _mixed_sources(tmp_path)
    res = build_training_set(srcs, output_dir=str(tmp_path / "out"),
                             stress_frames="all", test_fraction=0.5, seed=0,
                             stratify="none")
    assert len(res["is_test"]) == 6 and sum(res["is_test"]) == 3
    by_run = {}
    for r in _manifest(tmp_path):
        by_run.setdefault(r["run"], set()).add(r["split"])
    assert len(by_run) == 6 and all(len(v) == 1 for v in by_run.values())


def test_skip_keeps_v_first_at_the_true_first_step(tmp_path):
    """dV is measured from the run's step 1 even when it is skipped: steps
    2-4 at +5 % stay above 0.02 and lose their S rows."""
    write_run(tmp_path / "runs" / "00001", _scaled_run([0.0, 0.05, 0.05, 0.05], 1))
    res = build_training_set([{"path": str(tmp_path / "runs"), "skip": 1}],
                             output_dir=str(tmp_path / "out"))
    assert res["n_train"] == 3 and res["n_stress_dropped"] == 3
    assert [int(r["step"]) for r in _manifest(tmp_path)] == [2, 3, 4]


def test_dataset_cli_reads_mapping_sources(tmp_path, capsys):
    srcs = _mixed_sources(tmp_path)
    cfg = {"dataset": {"sources": srcs, "output_dir": str(tmp_path / "out"),
                       "stress_frames": "all"}}
    p = tmp_path / "dataset.yaml"
    p.write_text(yaml.safe_dump(cfg))
    assert cmd_dataset(_ns(p)) == 0
    out = capsys.readouterr().out
    assert "Runs        : 6" in out and "frames 10, skip 5" in out
    cfg["dataset"]["sources"][1]["skip"] = 30
    p.write_text(yaml.safe_dump(cfg))
    assert cmd_dataset(_ns(p)) == 1
    assert "skip 30 leaves no ionic step" in capsys.readouterr().out
