"""mdspec P5 (ADR-0057): Raman-active Gamma modes against temperature
(ADR-0050 decision 15)."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from akitsushima.mdspec import config as cf
from akitsushima.mdspec import raman_shift as rs
from akitsushima.mdspec.prepare import load as prepare_load

from .test_p4 import EX, _example

# --------------------------------------------------------------------------
# temperature fits and the collection of results
# --------------------------------------------------------------------------


def test_fit_recovers_a_quadratic_and_its_errors():
    T = np.array([100.0, 200.0, 300.0, 400.0, 500.0])
    y = 16.0 - 2e-4 * T - 3e-7 * T**2
    c, ce, chi = rs.fit(T, y, np.full(5, 1e-3), [0, 1, 2])
    assert np.allclose(c, [16.0, -2e-4, -3e-7], rtol=1e-8)
    assert chi == pytest.approx(0.0, abs=1e-12) and np.all(ce > 0)
    assert rs._powers(4, False) == ([0, 1, 2], [1, 2])
    assert rs._powers(3, False) == ([0, 1], [1, 2])
    assert rs._powers(2, True) == ([0, 1], [0, 1])
    assert rs._powers(1, False) == ([], [1])


def _results(path, T, f0, fwhm, harmonic=16.0, proxy=False, sets=None):
    rows = sets or [
        {
            "set": 2,
            "harmonic_THz": 7.0,
            "degeneracy": 6,
            "raman_active": False,
            "f0": 7.0,
            "f0_err": 1e-3,
            "fwhm": 0.01,
            "fwhm_err": 1e-3,
        },
        {
            "set": 5,
            "harmonic_THz": harmonic,
            "degeneracy": 3,
            "raman_active": True,
            "f0": f0,
            "f0_err": 1e-3,
            "fwhm": fwhm,
            "fwhm_err": 1e-3,
        },
    ]
    Path(path).write_text(
        json.dumps(
            {
                "raman": {
                    "proxy": proxy,
                    "raman_weighted": False,
                    "temperature_K": T,
                    "sets": rows,
                }
            }
        )
    )
    return str(path)


def test_raman_shift_collects_the_active_sets(tmp_path):
    T = [100.0, 200.0, 300.0, 400.0]
    files = [
        _results(
            tmp_path / f"r{t:.0f}.json",
            t,
            16.0 - 1e-4 * t - 1e-7 * t * t,
            2e-5 * t + 1e-8 * t * t,
        )
        for t in T
    ]
    s = rs.run(files[::-1], tmp_path / "out", log=lambda *_: None, plot=False)
    assert list(s["sets"]) == ["5"]  # the Raman-active set only
    e = s["sets"]["5"]
    assert e["temperatures_K"] == T  # sorted
    assert np.allclose(e["f0_fit"]["coef"], [16.0, -1e-4, -1e-7], rtol=1e-6)
    assert np.allclose(e["fwhm_fit"]["coef"], [2e-5, 1e-8], rtol=1e-6)
    assert e["f0_at_0K_rel_dev_from_harmonic"] == pytest.approx(0.0, abs=1e-9)
    d = np.loadtxt(tmp_path / "out" / "raman_shift.dat")
    assert d.shape == (4, 9) and np.allclose(d[:, 7], d[:, 3] * rs.THZ_TO_CM)


def test_raman_shift_refuses_mixed_inputs(tmp_path):
    a = _results(tmp_path / "a.json", 100.0, 16.0, 0.01)
    b = _results(tmp_path / "b.json", 200.0, 15.9, 0.02, proxy=True)
    with pytest.raises(ValueError, match="proxy"):
        rs.run([a, b], tmp_path / "o", log=lambda *_: None, plot=False)
    c = _results(
        tmp_path / "c.json",
        200.0,
        15.9,
        0.02,
        sets=[
            {
                "set": 7,
                "harmonic_THz": 16.0,
                "degeneracy": 3,
                "raman_active": True,
                "f0": 15.9,
                "f0_err": 1e-3,
                "fwhm": 0.02,
                "fwhm_err": 1e-3,
            }
        ],
    )
    with pytest.raises(ValueError, match="other Gamma sets"):
        rs.run([a, c], tmp_path / "o", log=lambda *_: None, plot=False)
    (tmp_path / "x.json").write_text(json.dumps({"vdos": {}}))
    with pytest.raises(ValueError, match="no 'raman'"):
        rs.run(
            [a, str(tmp_path / "x.json")],
            tmp_path / "o",
            log=lambda *_: None,
            plot=False,
        )


def test_cli_raman_shift(tmp_path):
    from akitsushima.cli.cmd_mdspec import cmd_mdspec

    files = [
        _results(tmp_path / f"r{t}.json", float(t), 16.0 - 1e-4 * t, 1e-5 * t)
        for t in (100, 300)
    ]
    ns = argparse.Namespace(
        yaml=None, raman_shift=files, out=str(tmp_path / "o"), prefix="x", quiet=True
    )
    assert cmd_mdspec(ns) == 0
    assert (tmp_path / "o" / "x.json").is_file()
    with pytest.raises(SystemExit):
        cmd_mdspec(
            argparse.Namespace(
                yaml="in.yaml", raman_shift=files, out="o", prefix="x", quiet=True
            )
        )


def test_config_raman_block():
    raw = {
        "trajectory": {"files": ["x"], "timestep_fs": 1.0, "frame_every": 1},
        "dielectric": False,
        "raman": {"unit_cell": "u", "supercell": [2, 2, 2]},
    }
    cfg = cf.validate(raw)
    assert cfg["raman"]["activity"] == "auto" and cfg["vdos"] is not None
    raw["raman"]["activity"] = "yes"
    with pytest.raises(cf.ConfigError, match="activity"):
        cf.validate(raw)


# --------------------------------------------------------------------------
# synthetic harmonic Si (P4 example): one Raman-active set, exact
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def harmonic_si_raman(tmp_path_factory):
    d = tmp_path_factory.mktemp("si_raman")
    _example("harmonic_si").build(d, n_frames=2000, dt_fs=10.0)
    y = yaml.safe_load((EX / "vdos_sed.yaml").read_text())
    y["mdspec"].pop("sed")
    y["mdspec"]["raman"] = {"unit_cell": "POSCAR_unit", "supercell": [2, 2, 2]}
    y["mdspec"]["output"] = {"dir": "out", "prefix": "si", "plot": False}
    (d / "a.yaml").write_text(yaml.safe_dump(y))
    from akitsushima.mdspec import run

    return d, run(prepare_load(d / "a.yaml", log=lambda *_: None), log=lambda *_: None)


@pytest.mark.slow
def test_harmonic_si_raman_active_set_is_exact(harmonic_si_raman):
    pytest.importorskip("spglib")
    d, s = harmonic_si_raman
    r = s["raman"]
    assert r["proxy"] is False and r["raman_weighted"] is False
    act = [x for x in r["sets"] if x["raman_active"]]
    assert (
        len(act) == 1
    )  # F2g; the folded X modes of the conventional cell are inactive
    a = act[0]
    assert a["degeneracy"] == 3 and a["n_ir"] == pytest.approx(0.0, abs=1e-6)
    assert a["f0"] == pytest.approx(a["harmonic_THz"], rel=1e-5)
    assert a["area"] == pytest.approx(3.0, rel=1e-4)
    assert all(x["area"] == pytest.approx(x["degeneracy"], rel=1e-4) for x in r["sets"])
    assert (d / "out" / "si_raman_peaks.dat").is_file()


@pytest.mark.slow
def test_alloy_gives_the_q0_sed_proxy(harmonic_si_raman, tmp_path):
    """Atoms not of the unit cell's species: the q = 0 SED stands in."""
    d, _ = harmonic_si_raman
    lines = (d / "traj.extxyz").read_text().splitlines(keepends=True)
    out, k = [], 0
    for ln in lines:  # every frame: atoms 0-31 stay Si, 32-63 become Ge (contiguous)
        if ln.startswith("Si ") and k % 64 >= 32:
            ln = "Ge" + ln[2:]
        if ln.startswith(("Si ", "Ge ")):
            k += 1
        out.append(ln)
    (tmp_path / "traj.extxyz").write_text("".join(out))
    (tmp_path / "POSCAR_unit").write_text((d / "POSCAR_unit").read_text())
    y = {
        "mdspec": {
            "dielectric": False,
            "trajectory": {
                "files": ["traj.extxyz"],
                "timestep_fs": 10.0,
                "frame_every": 1,
            },
            "raman": {"unit_cell": "POSCAR_unit", "supercell": [2, 2, 2]},
            "output": {"dir": "o", "plot": False},
        }
    }
    (tmp_path / "in.yaml").write_text(yaml.safe_dump(y))
    from akitsushima.mdspec import run

    s = run(
        prepare_load(tmp_path / "in.yaml", log=lambda *_: None), log=lambda *_: None
    )
    assert s["raman"]["proxy"] is True and s["raman"]["raman_weighted"] is False
    assert len(s["raman"]["sets"]) >= 1


# --------------------------------------------------------------------------
# Tersoff Si MD at three temperatures: softening and broadening
# --------------------------------------------------------------------------


@pytest.mark.slow
def test_si_raman_mode_softens_and_broadens_with_temperature(tmp_path):
    pytest.importorskip("spglib")
    from akitsushima.cli.cmd_md import cmd_md
    from akitsushima.io.poscar import write_poscar
    from akitsushima.mdspec import run

    hs = _example("harmonic_si")
    cells = np.array([[i, j, k] for i in range(2) for j in range(2) for k in range(2)])
    lat_u = np.eye(3) * hs.A0
    cart = (hs.DIAMOND[None] + cells[:, None]).reshape(-1, 3) @ lat_u
    write_poscar(str(tmp_path / "POSCAR"), lat_u * 2, cart, ["Si"] * 64)
    write_poscar(str(tmp_path / "POSCAR_unit"), lat_u, hs.DIAMOND @ lat_u, ["Si"] * 8)
    files = []
    for T in (100.0, 250.0, 450.0):
        t = f"T{int(T)}"
        md = {
            "structure": {"poscar": str(tmp_path / "POSCAR")},
            "potential": hs.POTENTIAL,
            "md": {
                "ensemble": "nve",
                "output_dir": str(tmp_path / t),
                "temperature": T,
                "timestep": 1.0,
                "n_steps": 6000,
                "equil_steps": 1000,
                "velocity_rescale_steps": 1000,
                "traj_every": 5,
                "traj_format": "extxyz",
                "traj_velocities": True,
                "thermo_every": 100,
                "seed": 3,
                "verbose": False,
                "timing": False,
                "checkpoint_every": 0,
                "restart": False,
            },
        }
        (tmp_path / f"{t}.yaml").write_text(yaml.safe_dump(md))
        with contextlib.redirect_stdout(io.StringIO()):
            cmd_md(argparse.Namespace(yaml=str(tmp_path / f"{t}.yaml"), quiet=True))
        y = {
            "potential": hs.POTENTIAL,
            "mdspec": {
                "dielectric": False,
                "trajectory": {
                    "files": [f"{t}/traj_nve.extxyz"],
                    "timestep_fs": 1.0,
                    "frame_every": 5,
                },
                "raman": {
                    "unit_cell": "POSCAR_unit",
                    "supercell": [2, 2, 2],
                    "segment_ps": 3.0,
                },
                "output": {"dir": f"o{t}", "prefix": "si", "plot": False},
            },
        }
        (tmp_path / f"m{t}.yaml").write_text(yaml.safe_dump(y))
        run(
            prepare_load(tmp_path / f"m{t}.yaml", log=lambda *_: None),
            log=lambda *_: None,
        )
        files.append(str(tmp_path / f"o{t}" / "si_results.json"))
    s = rs.run(files, tmp_path / "shift", log=lambda *_: None, plot=False)
    (e,) = s["sets"].values()
    f, w = np.array(e["f0_THz"]), np.array(e["fwhm_THz"])
    assert np.all(np.diff(f) < 0)  # softens
    assert w[-1] > w[0]  # broadens
    assert abs(e["f0_at_0K_rel_dev_from_harmonic"]) < 0.003
