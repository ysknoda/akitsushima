"""NEB checkpoint, restart, STOP file and max_walltime (ADR-0066, S4 of
ADR-0062).

The central check (yamatsumi ADR 0012, ADR-0031 decision 2): a run
interrupted and continued from its checkpoint ends with the same images,
energies, step count and neb.log, bit for bit, as the run that was not
interrupted.
"""

import argparse
import json

import numpy as np
import pytest
import yaml
from test_neb_core import (
    _db_images,
    _mb_endpoints,
    double_barrier_fn,
    mb_force_fn,
)

from akitsushima.solvers.neb import NEBChain, NEBOptimiser


class _Interrupt(Exception):
    pass


def _db_chain():
    """Two-barrier line: the climbing image changes during the run, so the
    restored optimiser state matters (ADR-0063)."""
    lat = np.eye(3) * 20.0
    return NEBChain(
        _db_images(),
        lat,
        ["X"],
        double_barrier_fn,
        r_cut=1.0,
        fix_atoms=np.array([[False, True, True]]),
    )


def _mb_chain():
    lat, a, b, fix = _mb_endpoints()
    return NEBChain.from_endpoints(
        a, b, lat, ["H"], mb_force_fn, n_images=5, r_cut=1.0, fix_atoms=fix
    )


def _opt(chain, out, optimizer, **kw):
    opts = dict(
        fmax=1e-7,
        max_steps=5000,
        verbose=False,
        output_dir=str(out),
        optimizer=optimizer,
        step_size=0.05,
    )
    opts.update(kw)
    return NEBOptimiser(chain, **opts)


def _same_run(a, b, dir_a, dir_b):
    assert a["converged"] and b["converged"]
    assert a["n_steps"] == b["n_steps"]
    for p, q in zip(a["chain"].images, b["chain"].images):
        assert np.array_equal(p, q)
    assert a["chain"].energies == b["chain"].energies
    assert (dir_a / "neb.log").read_text() == (dir_b / "neb.log").read_text()


@pytest.mark.parametrize("optimizer", ["fire_global", "fire", "quickmin"])
def test_interrupted_run_continues_bit_for_bit(tmp_path, optimizer):
    ref = _opt(_db_chain(), tmp_path / "ref", optimizer).run()
    assert "optimiser state reset" in (tmp_path / "ref" / "neb.log").read_text()

    out = tmp_path / "run"
    ck = str(out / "neb_checkpoint.npz")
    chain = _db_chain()
    calls = [0]
    orig = chain.evaluate

    def failing(ci_active=None):
        calls[0] += 1
        if calls[0] == 23:  # mid-run, between two checkpoints
            raise _Interrupt
        return orig(ci_active)

    chain.evaluate = failing
    with pytest.raises(_Interrupt):
        _opt(chain, out, optimizer).run(checkpoint=ck, checkpoint_every=4)
    cont = _opt(_db_chain(), out, optimizer).run(checkpoint=ck, checkpoint_every=4)
    _same_run(ref, cont, tmp_path / "ref", out)


def test_stop_file_stops_at_a_step_boundary_and_the_run_continues(tmp_path):
    ref = _opt(_mb_chain(), tmp_path / "ref", "fire").run()
    out = tmp_path / "run"
    out.mkdir()
    (out / "STOP").write_text("")
    ck = str(out / "neb_checkpoint.npz")
    stopped = _opt(_mb_chain(), out, "fire").run(checkpoint=ck, checkpoint_every=50)
    assert not stopped["converged"] and stopped["exit_code"] == 2
    assert stopped["stop_reason"] == "stop_file" and stopped["n_steps"] == 1
    assert not (out / "STOP").exists()  # consumed
    assert (out / "POSCAR_CI").exists()
    rec = json.loads((out / "neb_result.json").read_text())
    assert rec["stop_reason"] == "stop_file"
    assert "stop_file" in rec["ts_verification"]["skip_reason"]
    cont = _opt(_mb_chain(), out, "fire").run(checkpoint=ck, checkpoint_every=50)
    _same_run(ref, cont, tmp_path / "ref", out)
    assert (out / "POSCAR_TS").exists() and not (out / "POSCAR_CI").exists()


def test_max_walltime_and_raised_max_steps(tmp_path):
    ref = _opt(_mb_chain(), tmp_path / "ref", "fire_global").run()
    out = tmp_path / "run"
    ck = str(out / "neb_checkpoint.npz")
    res = _opt(_mb_chain(), out, "fire_global", max_walltime=1e-12).run(checkpoint=ck)
    assert res["stop_reason"] == "max_walltime" and res["n_steps"] == 1
    res = _opt(_mb_chain(), out, "fire_global", max_steps=7).run(checkpoint=ck)
    assert res["stop_reason"] == "max_steps" and res["n_steps"] == 7
    cont = _opt(_mb_chain(), out, "fire_global").run(checkpoint=ck)
    _same_run(ref, cont, tmp_path / "ref", out)
    # A finished run continued again: no new step, same result.
    again = _opt(_mb_chain(), out, "fire_global").run(checkpoint=ck)
    _same_run(ref, again, tmp_path / "ref", out)


def test_restart_refuses_other_settings(tmp_path):
    out = tmp_path / "run"
    ck = str(out / "neb_checkpoint.npz")
    _opt(_mb_chain(), out, "fire", max_steps=3).run(checkpoint=ck)
    with pytest.raises(ValueError, match="optimizer"):
        _opt(_mb_chain(), out, "quickmin").run(checkpoint=ck)
    lat, a, b, fix = _mb_endpoints()
    other = NEBChain.from_endpoints(
        a,
        b,
        lat,
        ["H"],
        mb_force_fn,
        n_images=5,
        r_cut=1.0,
        fix_atoms=fix,
        perturb=0.01,
        seed=1,
    )
    with pytest.raises(ValueError, match="initial_path"):
        _opt(other, out, "fire").run(checkpoint=ck)
    with pytest.raises(ValueError, match="potential_hash"):
        _opt(_mb_chain(), out, "fire").run(
            checkpoint=ck, checkpoint_meta={"potential_hash": "x"}
        )
    with pytest.raises(ValueError, match="max_walltime"):
        _opt(_mb_chain(), out, "fire", max_walltime=0.0)


def test_cli_checkpoint_restart_and_stop(tmp_path, monkeypatch, capsys):
    from akitsushima.cli import cmd_neb as mod
    from akitsushima.io.poscar import write_poscar

    monkeypatch.setattr(
        mod, "_build_force_fn_from_yaml", lambda cfg: (mb_force_fn, 1.0, None, None)
    )
    lat, a, b, fix = _mb_endpoints()
    write_poscar(str(tmp_path / "IS"), lat, a, ["H"], fix_atoms=fix)
    write_poscar(str(tmp_path / "FS"), lat, b, ["H"], fix_atoms=fix)
    out = tmp_path / "out"

    def cfg(**neb):
        c = {
            "structure": {
                "poscar_initial": str(tmp_path / "IS"),
                "poscar_final": str(tmp_path / "FS"),
            },
            "potential": {
                "type": "LJ",
                "species": ["H"],
                "params": {"epsilon": 0.01, "sigma": 1.0},
                "r_cut": 2.0,
            },
            "neb": {
                "output_dir": str(out),
                "n_images": 5,
                "fmax": 1e-5,
                "optimizer": "fire",
                "step_size": 0.05,
                "max_steps": 5000,
                "verbose": False,
                **neb,
            },
        }
        p = tmp_path / "neb.yaml"
        p.write_text(yaml.safe_dump(c))
        return argparse.Namespace(yaml=str(p), quiet=True)

    out.mkdir()
    (out / "STOP").write_text("")
    assert mod.cmd_neb(cfg()) == 2
    assert (out / "neb_checkpoint.npz").exists()
    assert mod.cmd_neb(cfg()) == 0  # continues and converges
    log_continued = (out / "neb.log").read_text()
    assert mod.cmd_neb(cfg(restart=False)) == 0  # afresh: same path
    assert (out / "neb.log").read_text() == log_continued
    capsys.readouterr()
    assert mod.cmd_neb(cfg(k_spring=3.0)) == 1  # differs from the checkpoint
    assert "k_spring" in capsys.readouterr().out
