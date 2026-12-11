"""Run-grouped validation split for the atom-centred mlip fits (ADR-0079).

``val_group: run`` holds out whole VASP runs (read from the ``dataset``
manifest) instead of single ionic steps; absent, the structure-grouped
split of F17 is used exactly as before.
"""

import json

import numpy as np
import pytest
import yaml
from test_cli_smoke import _ns
from vasp_synth import make_frames, write_run

from akitsushima.cli.cmd_dataset import cmd_dataset
from akitsushima.cli.cmd_mlip import cmd_mlip
from akitsushima.fitting.descriptors import ACSF
from akitsushima.fitting.models.atomic import AtomicData, AtomicELMModel, _prepare
from akitsushima.fitting.models.csv_io import (
    draw_runs,
    run_grouped_split,
    structure_grouped_split,
)
from akitsushima.io import attach_runs
from akitsushima.io.dataset import _split_runs

# ------------------------------------------------------------------ helpers


def _old_split_runs(comps, test_fraction, stratify, seed):
    """``io.dataset._split_runs`` as of 0.4.0a30, verbatim (before the draw
    moved to ``csv_io.draw_runs``)."""
    n = len(comps)
    n_test = int(round(test_fraction * n))
    is_test = [False] * n
    if n_test == 0:
        return is_test
    if n_test >= n:
        raise ValueError("no training run")
    rng = np.random.default_rng(seed)
    if stratify == "composition":
        order = sorted(range(n), key=lambda i: (comps[i], i))
        for group in np.array_split(np.array(order), n_test):
            is_test[int(rng.choice(group))] = True
    elif stratify == "none":
        for i in rng.choice(n, size=n_test, replace=False):
            is_test[int(i)] = True
    return is_test


def _structs(n_runs=6, steps=(2, 3, 4), seed=0):
    """Small Ge/Sn cells, run r with Sn count 1 + r % 3 and
    steps[r % len(steps)] frames; the run label goes in ``"run"``."""
    rng = np.random.default_rng(seed)
    out = []
    for r in range(n_runs):
        n_sn = 1 + r % 3
        types = ["Ge"] * (4 - n_sn) + ["Sn"] * n_sn
        for _ in range(steps[r % len(steps)]):
            lat = np.eye(3) * 4.2 + rng.uniform(-0.1, 0.1, (3, 3))
            out.append(
                dict(
                    name=str(len(out)),
                    run=f"run{r:02d}",
                    lattice=lat,
                    positions=rng.uniform(0, 1, (4, 3)) @ lat,
                    atom_types=types,
                    natoms=4,
                    ref_energy=-4.0 + 0.1 * rng.normal(),
                    ref_forces=rng.normal(size=(4, 3)),
                    ref_stress=0.01 * rng.normal(size=(3, 3)),
                )
            )
    return out


def _acsf():
    # r_cut beyond the cell edge: every atom sees at least its own images
    return ACSF.from_grid(["Ge", "Sn"], 4.6, {"eta": [2.0], "rs": [2.4, 2.8]})


def _model():
    return AtomicELMModel(n_hidden=8, verbose=False)


# ------------------------------------------------------- draw / dataset split


@pytest.mark.parametrize("stratify", ["composition", "none"])
@pytest.mark.parametrize("seed", [0, 1, 7])
def test_dataset_test_split_unchanged_by_the_shared_draw(stratify, seed):
    rng = np.random.default_rng(seed)
    comps = [tuple(c) for c in rng.choice([0.0, 0.25, 0.5, 1.0], size=(37, 2))]
    for f in (0.1, 0.2, 0.35):
        assert _split_runs(comps, f, stratify, seed) == _old_split_runs(
            comps, f, stratify, seed
        )


def test_draw_runs_rejects_an_unknown_stratify():
    with pytest.raises(ValueError, match="composition | none"):
        draw_runs([(1.0,), (0.5,)], 1, "random", 0)


# ------------------------------------------------------- run_grouped_split


def _labels(n_runs=20, seed=0):
    rng = np.random.default_rng(seed)
    runs, comps = [], []
    for r in range(n_runs):
        x = r / n_runs
        for _ in range(int(rng.integers(1, 6))):
            runs.append(f"r{r}")
            comps.append((1 - x, x))
    return runs, comps


@pytest.mark.parametrize("stratify", ["composition", "none"])
@pytest.mark.parametrize("seed", [0, 3, 11])
def test_no_run_on_both_sides(stratify, seed):
    runs, comps = _labels()
    is_val = run_grouped_split(runs, comps, 0.2, seed, stratify)
    val_runs = {r for r, v in zip(runs, is_val) if v}
    train_runs = {r for r, v in zip(runs, is_val) if not v}
    assert not val_runs & train_runs
    assert len(val_runs) == 4 and len(train_runs) == 16


def test_stratified_run_split_takes_one_run_per_composition_group():
    runs, comps = _labels(n_runs=50)
    is_val = run_grouped_split(runs, comps, 0.2, 0, "composition")
    idx = sorted({int(r[1:]) for r, v in zip(runs, is_val) if v})
    assert len(idx) == 10
    # runs are in composition order, so each block of 5 gives exactly one
    assert sorted(i // 5 for i in idx) == list(range(10))


def test_run_split_is_reproducible_and_seeded():
    runs, comps = _labels(n_runs=40)
    a = run_grouped_split(runs, comps, 0.2, 5)
    np.testing.assert_array_equal(a, run_grouped_split(runs, comps, 0.2, 5))
    assert any(
        not np.array_equal(a, run_grouped_split(runs, comps, 0.2, s)) for s in (6, 7, 8)
    )


def test_run_split_order_follows_the_runs_not_the_frames():
    """The draw sees one entry per run, so a run with many frames is not
    more likely to land in validation."""
    runs, comps = _labels(n_runs=30)
    is_val = run_grouped_split(runs, comps, 0.2, 2, "none")
    first = {}
    for r, c in zip(runs, comps):
        first.setdefault(r, c)
    expect = draw_runs(list(first.values()), 6, "none", 2)
    got = [bool(is_val[runs.index(r)]) for r in first]
    assert got == expect


def test_run_split_disabled_and_minimum_one_run():
    runs, comps = _labels(n_runs=4)
    assert not run_grouped_split(runs, comps, 0.0, 0).any()
    is_val = run_grouped_split(runs, comps, 0.01, 0)
    assert len({r for r, v in zip(runs, is_val) if v}) == 1


@pytest.mark.parametrize(
    "runs, comps, frac, msg",
    [
        (["a", "a"], [(1.0,), (1.0,)], 0.2, "leaving no training run"),
        (["a", "b"], [(1.0,), (0.5,)], 0.9, "leaving no training run"),
        (["a", "a", "b"], [(1.0,), (0.5,), (0.5,)], 0.2, "different composition"),
    ],
)
def test_run_split_errors(runs, comps, frac, msg):
    with pytest.raises(ValueError, match=msg):
        run_grouped_split(runs, comps, frac, 0)


def test_run_split_rejects_an_unknown_stratify():
    runs, comps = _labels(n_runs=5)
    with pytest.raises(ValueError, match="stratify"):
        run_grouped_split(runs, comps, 0.2, 0, "random")


# --------------------------------------------------------------- _prepare


def test_default_split_unchanged():
    """No val_group (and val_group 'structure') is the structure-grouped
    split of 0.4.0a30: the validation structures below were recorded with
    that version on this fixture."""
    data = AtomicData(_structs(), _acsf())
    for kw in ({}, {"val_group": None}, {"val_group": "structure"}):
        m = _model()
        *_, val = _prepare(m, data, None, None, 0.3, 7, **kw)
        assert val.tolist() == PINNED_VAL_STRUCTURES
        assert m.val_split_ == {
            "group": "structure",
            "n_train_structures": 18 - len(PINNED_VAL_STRUCTURES),
            "n_val_structures": len(PINNED_VAL_STRUCTURES),
        }
    _, _, lab, _, sid, _, _, val = _prepare(_model(), data, None, None, 0.3, 7)
    _, i_val = structure_grouped_split(lab, 0.3, 7)
    assert np.unique(sid[i_val]).tolist() == val.tolist()


# recorded with akitsushima 0.4.0a30 (43dcd66): _prepare(..., 0.3, 7) on _structs()
PINNED_VAL_STRUCTURES = [1, 3, 6, 8, 14]


def test_prepare_by_run_keeps_runs_whole():
    structs = _structs()
    data = AtomicData(structs, _acsf())
    m = _model()
    *_, tr, val = _prepare(m, data, None, None, 0.3, 7, val_group="run")
    run_of = [s["run"] for s in structs]
    assert not {run_of[k] for k in tr} & {run_of[k] for k in val}
    assert sorted(np.concatenate([tr, val]).tolist()) == list(range(len(structs)))
    assert m.val_split_["group"] == "run"
    assert m.val_split_["n_val_runs"] == 2 and m.val_split_["n_train_runs"] == 4
    assert m.val_split_["n_val_structures"] == len(val)


def test_prepare_by_run_keeps_train_only_out_of_validation():
    structs = _structs()
    extra = [dict(s, train_only=True, run=None) for s in _structs(2, seed=9)]
    data_a = AtomicData(structs, _acsf())
    data_b = AtomicData(structs + extra, _acsf())
    a = _prepare(_model(), data_a, None, None, 0.3, 7, val_group="run")
    m = _model()
    b = _prepare(m, data_b, None, None, 0.3, 7, val_group="run")
    np.testing.assert_array_equal(a[-1], b[-1])
    assert set(b[-2]) == set(a[-2]) | set(
        range(len(structs), len(structs) + len(extra))
    )
    assert m.val_split_["n_train_only"] == len(extra)


def test_prepare_by_run_needs_a_run_label():
    structs = _structs()
    del structs[3]["run"]
    with pytest.raises(ValueError, match="needs a 'run' entry"):
        _prepare(_model(), structs, _acsf(), None, 0.3, 7, val_group="run")
    with pytest.raises(ValueError, match="structure | run"):
        _prepare(_model(), _structs(), _acsf(), None, 0.3, 7, val_group="step")


@pytest.mark.slow
def test_elm_qelm_nn_fit_accept_val_group_run():
    from akitsushima.fitting.models.atomic import AtomicQELMModel

    structs = _structs()
    desc = _acsf()
    models = [_model(), AtomicQELMModel(n_hidden=8, verbose=False)]
    try:
        from akitsushima.fitting.models.atomic_nn import AtomicNNModel

        models.append(
            AtomicNNModel(hidden_layers=[4], epochs=2, verbose=False, device="cpu")
        )
    except ImportError:
        pass
    run_of = [s["run"] for s in structs]
    for m in models:
        m.fit(structs, desc, val_fraction=0.3, val_seed=7, val_group="run")
        assert m.val_split_["group"] == "run" and m.val_split_["n_val_runs"] == 2
    data = AtomicData(structs, desc)
    *_, tr, val = _prepare(_model(), data, None, None, 0.3, 7, val_group="run")
    assert {run_of[k] for k in val} and not {run_of[k] for k in tr} & {
        run_of[k] for k in val
    }


@pytest.mark.slow
def test_ensemble_fit_accepts_val_group_run():
    from akitsushima.fitting.models.ensemble import AtomicELMEnsemble

    ens = AtomicELMEnsemble(n_members=2, n_hidden=8, verbose=False)
    ens.fit(_structs(), _acsf(), val_fraction=0.3, val_seed=7, val_group="run")
    assert ens.val_split_["group"] == "run"
    assert all(m.val_split_ == ens.val_split_ for m in ens.members)


# ------------------------------------------------------------- attach_runs


def _manifest(path, rows):
    header = "split,struct_idx,run,step,natoms\n"
    path.write_text(header + "".join(",".join(map(str, r)) + "\n" for r in rows))
    return str(path)


def test_attach_runs_reads_the_train_rows(tmp_path):
    structs = _structs(2, steps=(2,))
    man = _manifest(
        tmp_path / "m.csv",
        [("train", k, f"/runs/{k // 2}", 1 + k % 2, 4) for k in range(4)]
        + [("test", 0, "/runs/x", 1, 7)],
    )
    out = attach_runs(structs, man)
    assert [s["run"] for s in out] == ["/runs/0", "/runs/0", "/runs/1", "/runs/1"]
    assert structs[0]["run"] == "run00"  # inputs are not modified
    only = dict(structs[0], name="ex", train_only=True)
    assert attach_runs([only], man)[0]["run"] == "run00"


def test_attach_runs_errors(tmp_path):
    structs = _structs(2, steps=(2,))
    with pytest.raises(FileNotFoundError, match="val_manifest not found"):
        attach_runs(structs, str(tmp_path / "none.csv"))
    bad = tmp_path / "b.csv"
    bad.write_text("split,struct_idx,natoms\ntrain,0,4\n")
    with pytest.raises(ValueError, match="lacks column"):
        attach_runs(structs, str(bad))
    short = _manifest(tmp_path / "s.csv", [("train", k, "r", 1, 4) for k in range(3)])
    with pytest.raises(ValueError, match="no 'train' row for 1 of 4"):
        attach_runs(structs, short)
    wrong = _manifest(tmp_path / "w.csv", [("train", k, "r", 1, 5) for k in range(4)])
    with pytest.raises(ValueError, match="atom count"):
        attach_runs(structs, wrong)
    test_only = _manifest(
        tmp_path / "t.csv", [("test", k, "r", 1, 4) for k in range(4)]
    )
    with pytest.raises(ValueError, match="no rows with split"):
        attach_runs(structs, test_only)


# ----------------------------------------------------------------- CLI


def _dataset(tmp_path, n_runs=10):
    for r in range(n_runs):
        fr = make_frames(
            [("Ge", 3 - r % 3), ("Sn", 1 + r % 3)], n_steps=2 + r % 3, seed=r, a=6.0
        )
        write_run(tmp_path / "runs" / f"{r + 1:05d}", fr)
    cfg = {
        "dataset": {
            "sources": [str(tmp_path / "runs")],
            "output_dir": str(tmp_path / "ts"),
            "stress_frames": "all",
            "split": {"test_fraction": 0.2, "seed": 0},
        }
    }
    p = tmp_path / "dataset.yaml"
    p.write_text(yaml.safe_dump(cfg))
    assert cmd_dataset(_ns(p)) == 0


def _mlip(tmp_path, **ml):
    cfg = {
        "structure": {
            "training_csv": str(tmp_path / "ts" / "train" / "structures.csv")
        },
        "potential": {"species": ["Ge", "Sn"]},
        "mlip": {
            "output_dir": str(tmp_path / "out"),
            "form": "atom_centred",
            "model": "elm",
            "n_hidden": 8,
            "val_fraction": 0.25,
            "check_laws": False,
            "descriptor": {
                "type": "acsf",
                "r_cut": 6.5,  # beyond the 6 A cell edge
                "g2": {"eta": [2.0], "rs": [2.4, 2.8]},
            },
            **ml,
        },
    }
    p = tmp_path / "mlip.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return cmd_mlip(_ns(p))


@pytest.mark.slow
def test_cli_mlip_val_group_run(tmp_path, capsys):
    _dataset(tmp_path)
    man = str(tmp_path / "ts" / "manifest.csv")
    assert _mlip(tmp_path, val_group="run", val_manifest=man) == 0
    out = capsys.readouterr().out
    assert "Validation  : by run (composition" in out
    summary = json.loads((tmp_path / "out" / "mlip_summary.json").read_text())
    sp = summary["val_split"]
    # 8 training runs (dataset held 2 out), 25 % -> 2 validation runs
    assert sp["group"] == "run" and sp["n_val_runs"] == 2 and sp["n_train_runs"] == 6
    assert (
        f"train 6 runs / {sp['n_train_structures']} structures, "
        f"val 2 runs / {sp['n_val_structures']} structures"
    ) in out
    # the default stays the structure split
    assert _mlip(tmp_path) == 0
    out = capsys.readouterr().out
    assert "Validation  : by structure (val_fraction=0.25" in out
    assert (
        json.loads((tmp_path / "out" / "mlip_summary.json").read_text())["val_split"][
            "group"
        ]
        == "structure"
    )


@pytest.mark.slow
def test_cli_mlip_val_group_run_errors(tmp_path, capsys):
    _dataset(tmp_path, n_runs=5)
    man = str(tmp_path / "ts" / "manifest.csv")
    assert _mlip(tmp_path, val_group="run") == 1
    assert "needs mlip.val_manifest" in capsys.readouterr().out
    assert _mlip(tmp_path, val_group="run", val_manifest=str(tmp_path / "x.csv")) == 1
    assert "val_manifest not found" in capsys.readouterr().out
    assert _mlip(tmp_path, val_group="step") == 1
    assert "val_group must be structure | run" in capsys.readouterr().out
    assert _mlip(tmp_path, val_group="run", val_manifest=man, val_stratify="x") == 1
    assert "val_stratify must be composition | none" in capsys.readouterr().out
    assert _mlip(tmp_path, val_group="run", val_manifest=man, form="tabular") == 1
    assert "needs mlip.form: atom_centred" in capsys.readouterr().out
    # 4 training runs, val_fraction 0.9 -> no training run left
    assert _mlip(tmp_path, val_group="run", val_manifest=man, val_fraction=0.9) == 1
    assert "leaving no training run" in capsys.readouterr().out
    # a manifest of another dataset (struct_idx beyond its rows)
    other = tmp_path / "other.csv"
    with open(man) as fh:
        head, *rows = fh.read().splitlines()
    other.write_text("\n".join([head] + rows[:3]) + "\n")
    assert _mlip(tmp_path, val_group="run", val_manifest=str(other)) == 1
    assert "has no 'train' row" in capsys.readouterr().out
