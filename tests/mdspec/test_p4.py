"""mdspec P4 (ADR-0055): VDOS and SED (ADR-0050 decisions 12-14, 17)."""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

from akitsushima.mdspec import config as cf
from akitsushima.mdspec import sed as sd
from akitsushima.mdspec import vdos as vd
from akitsushima.mdspec.prepare import load as prepare_load

from .conftest import write_xdatcar

EX = Path(__file__).resolve().parents[2] / "docs" / "examples" / "mdspec"


def _example(name):
    spec = importlib.util.spec_from_file_location(name, EX / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------
# Welch estimator and the expected-periodogram line model
# --------------------------------------------------------------------------


@pytest.mark.parametrize("window", ["hann", "boxcar"])
def test_line_model_is_the_expected_welch_estimate(window):
    """A cosine of random phase: the Welch average over many phases equals
    lines_density (window leakage included), and its integral is <x^2>."""
    rng = np.random.default_rng(1)
    dt, n, f0, area = 2.0, 128, 3.37, 0.7
    t = np.arange(4 * n) * dt * 1e-3
    wl = vd.Welch(n, lambda p: p, window)
    for _ in range(400):
        wl.push(
            np.sqrt(2 * area)
            * np.cos(2 * np.pi * f0 * t + rng.uniform(0, 2 * np.pi))[:, None]
        )
        wl.end_run()
    f, d, _ = wl.result(dt)
    model = vd.lines_density(f0, 0.0, area, dt, vd.lag_product(vd.taper(window, n)))
    assert model.sum() * (f[1] - f[0]) == pytest.approx(area, rel=1e-12)
    assert np.abs(d[:, 0] - model).max() < 0.01 * model.max()


def test_forward_difference_response_is_divided_out():
    """Forward-difference velocities of a cosine, corrected by sinc^2, give the
    power of the exact velocities (frames 10 fs apart, 30 THz of a 50 THz band)."""
    dt, n = 10.0, 256
    f0 = 30.0 * 64 / 64  # a bin-centred tone keeps the comparison leakage-free
    f0 = round(f0 * n * dt * 1e-3) / (n * dt * 1e-3)
    t = np.arange(n + 1) * dt
    w = 2 * np.pi * f0 * 1e-3
    x = np.cos(w * t)
    v_fd = np.diff(x) / dt
    v = -w * np.sin(w * (t[:-1] + 0.5 * dt))
    a = vd.Welch(n, lambda p: p, "hann", vd.fd_response(n, dt))
    b = vd.Welch(n, lambda p: p, "hann")
    a.push(v_fd[:, None])
    b.push(v[:, None])
    (_, da, _), (_, db, _) = a.result(dt), b.result(dt)
    k = int(np.argmax(db[:, 0]))
    assert da[k, 0] == pytest.approx(db[k, 0], rel=1e-10)
    assert vd.fd_response(n, dt)[-1] == pytest.approx((2 / np.pi) ** 2, rel=1e-12)


def test_segment_length_rules():
    assert vd.segment_length(900, 1.0) == 200  # about 8 half-overlapping segments
    assert vd.segment_length(900, 2.0, 0.5) == 250
    with pytest.raises(ValueError, match="too short"):
        vd.segment_length(40, 1.0)
    with pytest.raises(ValueError, match="more than"):
        vd.segment_length(100, 1.0, 1.0)


# --------------------------------------------------------------------------
# q-points and the reference lattice
# --------------------------------------------------------------------------


def test_commensurate_points_on_a_path():
    path = [
        ["G", [0, 0, 0]],
        ["X", [0.5, 0, 0]],
        ["M", [0.5, 0.5, 0]],
        ["G", [0, 0, 0]],
    ]
    q, dist, labels = sd.resolve_qpoints(path, None, [4, 4, 4], np.eye(3) * 5.0)
    assert np.allclose(
        q,
        [
            [0, 0, 0],
            [0.25, 0, 0],
            [0.5, 0, 0],
            [0.5, 0.25, 0],
            [0.5, 0.5, 0],
            [0.25, 0.25, 0],
            [0, 0, 0],
        ],
    )
    assert [s for _, s in labels] == ["G", "X", "M", "G"]
    assert np.all(np.diff(dist) > 0)
    # a non-diagonal supercell (S q integer): (1/2, 1/2, 1/2) is commensurate, (1/2, 1/2, 0) not
    S = [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
    assert sd.is_commensurate([0.5, 0.5, 0.5], S)
    assert not sd.is_commensurate([0.5, 0.5, 0], S)
    assert not sd.is_commensurate([0.25, 0, 0], S)
    with pytest.raises(ValueError, match="not commensurate"):
        sd.resolve_qpoints(None, [[0.25, 0, 0]], [3, 3, 3], np.eye(3))


def test_reference_lattice_mapping_of_an_alloy():
    """Random species on the diamond sites, thermal noise and a rigid shift: every
    atom gets its site and integer cell index, whatever its species."""
    rng = np.random.default_rng(5)
    dia = _example("harmonic_si").DIAMOND
    cells = np.array([[i, j, k] for i in range(3) for j in range(2) for k in range(2)])
    S = np.array([3, 2, 2])
    lat_u = np.eye(3) * 5.6
    lat = lat_u * S[:, None]
    site = np.tile(np.arange(8), len(cells))
    cell = np.repeat(cells, 8, axis=0)
    cart = (
        (dia[site] + cell) @ lat_u
        + 0.08 * rng.normal(size=(len(site), 3))
        + [0.3, -0.2, 0.1]
    )
    frac = (cart @ np.linalg.inv(lat)) % 1.0
    perm = rng.permutation(len(site))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        s2, c2 = sd.map_cells(frac[perm], lat, dia, lat_u, S, 0.6)
    assert np.array_equal(s2, site[perm])
    # the cell index is defined up to a supercell translation: compare the phases
    q = np.array([[1 / 3, 0.5, 0.5], [2 / 3, 0, 0.5]])
    assert np.allclose(sd.phases(q, c2), sd.phases(q, cell[perm]))


# --------------------------------------------------------------------------
# configuration
# --------------------------------------------------------------------------


def _raw(**kw):
    raw = {"trajectory": {"files": ["x"], "timestep_fs": 1.0, "frame_every": 1}}
    raw.update(kw)
    return raw


def test_config_dielectric_switch():
    cfg = cf.validate(_raw(dielectric=False, vdos=True))
    assert cfg["vdos"]["velocities"] == "auto" and cfg["sed"] is None
    assert cfg["temperature"] is None
    with pytest.raises(cf.ConfigError, match="nothing to compute"):
        cf.validate(_raw(dielectric=False))
    with pytest.raises(cf.ConfigError, match="dipole needs dielectric"):
        cf.validate(_raw(dielectric=False, vdos=True, dipole={"model": "point_charge"}))
    with pytest.raises(cf.ConfigError, match="q_path"):
        cf.validate(
            _raw(dielectric=False, sed={"unit_cell": "u", "supercell": [2, 2, 2]})
        )
    cfg = cf.validate(
        _raw(
            dielectric=False,
            sed={"unit_cell": "u", "supercell": [2, 2, 2], "q_points": [[0, 0, 0]]},
        )
    )
    assert cfg["vdos"] is not None  # sed implies vdos (its kT normalisation)
    with pytest.raises(cf.ConfigError, match="velocities"):
        cf.validate(_raw(dielectric=False, vdos={"velocities": "x"}))


# --------------------------------------------------------------------------
# partials and normalisation on random velocities (two species)
# --------------------------------------------------------------------------


def _write_extxyz(path, symbols, lat, pos, vel):
    flat = " ".join(f"{x:.8f}" for x in lat.ravel())
    with open(path, "w") as fh:
        for p, v in zip(pos, vel):
            fh.write(
                f'{len(symbols)}\nLattice="{flat}" Properties=species:S:1:pos:R:3:velocities:R:3\n'
            )
            fh.writelines(f"{s} {a[0]:.8f} {a[1]:.8f} {a[2]:.8f} {b[0]:.8e} {b[1]:.8e} {b[2]:.8e}\n" for s, a, b in zip(symbols, p, v))


def test_partials_sum_to_the_total_and_integrate_to_3n_minus_3(tmp_path):
    rng = np.random.default_rng(2)
    symbols = ["Mg"] * 4 + ["O"] * 4
    lat = np.eye(3) * 8.0
    n = 400
    pos = rng.uniform(0, 8, size=(1, 8, 3)) + np.zeros((n, 1, 1))
    vel = rng.normal(scale=0.01, size=(n, 8, 3))
    _write_extxyz(tmp_path / "t.extxyz", symbols, lat, pos, vel)
    y = {
        "mdspec": {
            "dielectric": False,
            "vdos": {},
            "output": {"dir": "o", "plot": False},
            "trajectory": {"files": ["t.extxyz"], "timestep_fs": 2.0, "frame_every": 1},
        }
    }
    (tmp_path / "in.yaml").write_text(yaml.safe_dump(y))
    from akitsushima.mdspec import run

    s = run(
        prepare_load(tmp_path / "in.yaml", log=lambda *_: None), log=lambda *_: None
    )
    d = np.loadtxt(tmp_path / "o" / "mdspec_vdos.dat")
    df = d[1, 0] - d[0, 0]
    assert d[:, 1].sum() * df == pytest.approx(21.0, rel=1e-10)
    assert np.allclose(d[:, 3] + d[:, 4], d[:, 1], rtol=1e-10, atol=1e-14)
    assert s["vdos"]["velocities"] == "trajectory" and s["vdos"]["n_dof"] == 21
    assert "eps_static" not in s


def test_aliasing_warning(tmp_path):
    """Weight above 0.6 f_N (a 40 THz tone in frames 10 fs apart) is warned."""
    n, dt = 600, 10.0
    t = np.arange(n) * dt
    base = np.array([[0.1, 0.1, 0.1], [0.6, 0.6, 0.6]])
    lat = np.eye(3) * 6.0
    x = 0.02 * np.cos(2 * np.pi * 40e-3 * t)
    frac = base[None] + np.stack([x, -x], axis=1)[:, :, None] / 6.0 * np.array(
        [1, 0, 0]
    )
    write_xdatcar(tmp_path / "XDATCAR", ["Si"], [2], frac % 1.0, lat)
    y = {
        "mdspec": {
            "dielectric": False,
            "vdos": {},
            "output": {"dir": "o", "plot": False},
            "trajectory": {"files": ["XDATCAR"], "timestep_fs": 10.0, "frame_every": 1},
        }
    }
    (tmp_path / "in.yaml").write_text(yaml.safe_dump(y))
    from akitsushima.mdspec import run

    s = run(
        prepare_load(tmp_path / "in.yaml", log=lambda *_: None), log=lambda *_: None
    )
    assert s["vdos"]["velocities"] == "positions"
    assert any("aliasing" in w for w in s["warnings"])


# --------------------------------------------------------------------------
# synthetic harmonic Si: the exact answer (slow: writes a 64-atom trajectory)
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def harmonic_si(tmp_path_factory):
    d = tmp_path_factory.mktemp("harmonic_si")
    freqs = _example("harmonic_si").build(d, n_frames=2000, dt_fs=10.0)
    text = (EX / "vdos_sed.yaml").read_text().replace("plot: true", "plot: false")
    (d / "v.yaml").write_text(text.replace("dir: mdspec_output", "dir: out_v"))
    (d / "x.yaml").write_text(
        text.replace("dir: mdspec_output", "dir: out_x").replace(
            "[traj.extxyz]", "[XDATCAR]"
        )
    )
    from akitsushima.mdspec import run

    out = {}
    for tag in ("v", "x"):
        cfg = prepare_load(d / f"{tag}.yaml", log=lambda *_: None)
        out[tag] = run(cfg, log=lambda *_: None)
    return d, freqs, out


@pytest.mark.slow
def test_harmonic_si_vdos_is_the_harmonic_dos(harmonic_si):
    d, _, out = harmonic_si
    v = out["v"]["vdos"]
    assert v["n_dof"] == 189 and v["velocities"] == "trajectory"
    assert v["temperature_spectrum_K"] == pytest.approx(300.0, rel=1e-6)
    assert v["harmonic_overlap"] > 0.999
    a = np.loadtxt(d / "out_v" / "si_vdos.dat")
    df = a[1, 0] - a[0, 0]
    assert a[:, 1].sum() * df == pytest.approx(189.0, rel=1e-10)
    sites = a[:, 4:12]
    assert np.allclose(sites.sum(axis=1), a[:, 1], rtol=1e-9, atol=1e-12)


@pytest.mark.slow
def test_harmonic_si_finite_difference_velocities_agree(harmonic_si):
    """XDATCAR (forward differences, sinc^2 divided out) against the exact velocities."""
    d, _, out = harmonic_si
    assert out["x"]["vdos"]["velocities"] == "positions"
    assert out["x"]["vdos"]["temperature_spectrum_K"] == pytest.approx(300.0, rel=1e-3)
    assert (
        out["x"]["vdos"]["temperature_velocities_K"] < 295.0
    )  # the uncorrected filter
    a = np.loadtxt(d / "out_v" / "si_vdos.dat")
    b = np.loadtxt(d / "out_x" / "si_vdos.dat")
    df = a[1, 0] - a[0, 0]
    assert np.abs(a[:, 1] - b[:, 1]).sum() * df / 189 < 0.005


@pytest.mark.slow
def test_harmonic_si_sed_peaks_and_areas(harmonic_si):
    """Every resolved SED peak at the harmonic frequency (undamped lines: the
    fit removes the window), with the area of its degeneracy."""
    d, freqs, out = harmonic_si
    s = out["v"]["sed"]
    assert s["harmonic_max_abs_rel_dev"] < 1e-4
    gamma = s["peaks"][0]
    f = np.sort(freqs[0][freqs[0] > 0.5])
    exact = f[np.concatenate([[True], np.diff(f) > 1e-6])]
    assert np.allclose([p["f0"] for p in gamma], exact, rtol=1e-5)
    assert np.allclose([p["area"] for p in gamma], [6, 6, 6, 3], rtol=1e-4)
    assert all(p["resolution_limited"] and p["tau_ps"] is None for p in gamma)
    resolved = [p for pk in s["peaks"] for p in pk if not p["unresolved"]]
    assert len(resolved) >= 18
    # int SED df = the modes at each q: 3 n_b, the three translations missing at Gamma
    sed = np.loadtxt(d / "out_v" / "si_sed.dat")
    integ = sed[:, 1:].sum(axis=0) * (sed[1, 0] - sed[0, 0])
    assert np.allclose(integ, [21, 24, 24, 21, 24], rtol=1e-6)
    # forward-difference velocities: the same peaks
    px = [p["f0"] for pk in out["x"]["sed"]["peaks"] for p in pk]
    pv = [p["f0"] for pk in s["peaks"] for p in pk]
    assert np.allclose(px, pv, rtol=1e-4)


# --------------------------------------------------------------------------
# low-temperature Tersoff Si MD: SED peaks on the harmonic dispersion (ADR-0050 decision 17)
# --------------------------------------------------------------------------


@pytest.mark.slow
def test_low_temperature_md_sed_matches_the_dispersion(tmp_path):
    from akitsushima.cli.cmd_md import cmd_md
    from akitsushima.io.poscar import write_poscar
    from akitsushima.mdspec import run

    hs = _example("harmonic_si")
    cells = np.array([[i, j, k] for i in range(2) for j in range(2) for k in range(2)])
    lat_u = np.eye(3) * hs.A0
    cart = (hs.DIAMOND[None] + cells[:, None]).reshape(-1, 3) @ lat_u
    write_poscar(str(tmp_path / "POSCAR"), lat_u * 2, cart, ["Si"] * 64)
    write_poscar(str(tmp_path / "POSCAR_unit"), lat_u, hs.DIAMOND @ lat_u, ["Si"] * 8)
    md = {
        "structure": {"poscar": str(tmp_path / "POSCAR")},
        "potential": hs.POTENTIAL,
        "md": {
            "ensemble": "nve",
            "output_dir": str(tmp_path / "md"),
            "temperature": 20.0,
            "timestep": 1.0,
            "n_steps": 6000,
            "equil_steps": 500,
            "traj_every": 5,
            "traj_format": "extxyz",
            "traj_velocities": True,
            "thermo_every": 50,
            "seed": 11,
            "verbose": False,
            "timing": False,
            "checkpoint_every": 0,
            "restart": False,
        },
    }
    (tmp_path / "md.yaml").write_text(yaml.safe_dump(md))
    with contextlib.redirect_stdout(io.StringIO()):
        assert (
            cmd_md(argparse.Namespace(yaml=str(tmp_path / "md.yaml"), quiet=True)) == 0
        )
    y = {
        "potential": hs.POTENTIAL,
        "mdspec": {
            "dielectric": False,
            "trajectory": {
                "files": ["md/traj_nve.extxyz"],
                "timestep_fs": 1.0,
                "frame_every": 5,
            },
            "sed": {
                "unit_cell": "POSCAR_unit",
                "supercell": [2, 2, 2],
                "segment_ps": 3.0,
                "q_path": [
                    ["G", [0, 0, 0]],
                    ["X", [0.5, 0, 0]],
                    ["M", [0.5, 0.5, 0]],
                    ["G", [0, 0, 0]],
                    ["R", [0.5, 0.5, 0.5]],
                ],
            },
            "output": {"dir": "out", "plot": False},
        },
    }
    (tmp_path / "in.yaml").write_text(yaml.safe_dump(y))
    s = run(
        prepare_load(tmp_path / "in.yaml", log=lambda *_: None), log=lambda *_: None
    )
    resolved = [p for pk in s["sed"]["peaks"] for p in pk if not p["unresolved"]]
    assert len(resolved) >= 15
    assert max(abs(p["harmonic_rel_dev"]) for p in resolved) < 0.01
    assert s["vdos"]["temperature_spectrum_K"] < 15.0
    js = json.loads((tmp_path / "out" / "mdspec_results.json").read_text())
    assert js["sed"]["q_points"][1] == [0.5, 0.0, 0.0]


# --------------------------------------------------------------------------
# permittivity and VDOS in one run (the P3 harmonic crystal)
# --------------------------------------------------------------------------


@pytest.mark.slow
def test_dielectric_and_vdos_in_one_run(tmp_path):
    hc = _example("harmonic_crystal")
    hc.build(tmp_path, n_frames=8000)
    y = yaml.safe_load((EX / "mdspec.yaml").read_text())
    y["mdspec"]["output"]["plot"] = False
    y["mdspec"]["vdos"] = {"segment_ps": 4.0}
    (tmp_path / "in.yaml").write_text(yaml.safe_dump(y))
    from akitsushima.mdspec import run

    s = run(
        prepare_load(tmp_path / "in.yaml", log=lambda *_: None), log=lambda *_: None
    )
    assert "eps_static" in s and s["vdos"]["velocities"] == "positions"
    d = np.loadtxt(tmp_path / "mdspec_output" / "harmonic_vdos.dat")
    f, g = d[:, 0], d[:, 1]
    from scipy.signal import find_peaks

    pk, _ = find_peaks(g, prominence=0.02 * g.max())
    assert np.allclose(np.sort(f[pk])[-6:], hc.FREQ, atol=f[1] - f[0])
