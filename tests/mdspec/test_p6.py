"""mdspec P6 (ADR-0058): MD Raman spectrum from the bond polarisability model
(ADR-0050 decision 6)."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest
import yaml

from akitsushima.mdspec import config as cf
from akitsushima.mdspec import raman_spectrum as rsp
from akitsushima.mdspec import yaml_io
from akitsushima.mdspec.prepare import load as prepare_load
from akitsushima.solvers.raman import thermal_factor
from akitsushima.solvers.response import BondPolarizabilityModel

from .test_p4 import _example

BONDS = {
    "Si-Si": {
        "r_cut": 2.8,
        "r0": 2.35,
        "alpha_diff": 1.5,
        "d_alpha_l": 2.5,
        "d_alpha_p": 0.5,
    }
}
CM = 33.35640951981521


# --------------------------------------------------------------------------
# quantum correction, fixed bonds, configuration
# --------------------------------------------------------------------------


def test_harmonic_correction_turns_kT_over_w2_into_n_plus_1_over_w():
    """Classical line area kT / w^2 times the correction is proportional to the
    Stokes factor (n + 1) / w of the harmonic `raman` (ADR-0049) at every f."""
    T = 300.0
    f = np.array([1.0, 5.0, 15.0, 30.0])
    c = rsp.correction(f, T)
    ratio = c / f**2 / thermal_factor(f * CM, T)
    assert np.allclose(ratio, ratio[0], rtol=1e-6)
    assert rsp.correction([1e-6], T)[0] == pytest.approx(1.0, rel=1e-6)
    a = rsp.correction(f, T, anti_stokes=True) / c
    assert np.allclose(a, np.exp(-rsp.H_OVER_KB_K_PER_THZ * f / T), rtol=1e-9)
    assert np.allclose(rsp.correction(f, T, kind="none"), 1.0)
    lz = rsp.correction(f, T, laser_nm=532.0) / c
    fl = 299792458.0 / 532e-9 / 1e12
    assert np.allclose(lz, ((fl - f) / fl) ** 4)


def test_fixed_bond_alpha_follows_the_bpm():
    """alpha of the fixed bond list changes like the BPM's own alpha between
    two snapshots (no bond crosses r_cut; self-image bonds are constant), and
    a whole-cell wrap of one atom does not change it."""
    hs = _example("harmonic_si")
    cells = np.array([[i, j, k] for i in range(2) for j in range(2) for k in range(2)])
    lat_u = np.eye(3) * hs.A0
    lat = lat_u * 2
    cart0 = (hs.DIAMOND[None] + cells[:, None]).reshape(-1, 3) @ lat_u
    sym = ["Si"] * len(cart0)
    rng = np.random.default_rng(1)
    cart1 = cart0 + 0.05 * rng.normal(size=cart0.shape)
    ctx = rsp.setup(
        {"polarizability": {"bonds": BONDS}}, sym, cart0, lat, log=lambda *_: None
    )
    assert len(ctx["i"]) == 64 * 4 // 2
    a = rsp.alpha(ctx, np.stack([cart0, cart1]))
    bpm = BondPolarizabilityModel(BONDS)
    ref = bpm.polarizability(lat, cart1, sym) - bpm.polarizability(lat, cart0, sym)
    assert np.allclose(a[1] - a[0], ref, atol=1e-10)
    moved = cart1.copy()
    moved[5] += lat[0]  # an atom unwrapped one cell further
    assert np.allclose(rsp.alpha(ctx, moved[None])[0], a[1], atol=1e-10)


def test_config_and_yaml_translation(tmp_path):
    y = {
        "polarizability": {"source": "bpm", "bonds": BONDS},
        "mdspec": {
            "dielectric": False,
            "trajectory": {"files": ["x"], "timestep_fs": 1.0, "frame_every": 1},
            "raman_spectrum": {
                "geometries": [
                    {"name": "zz", "incident": [0, 0, 1], "scattered": [0, 0, 1]}
                ]
            },
        },
    }
    cfg = cf.validate(yaml_io.to_internal(y))
    rs = cfg["raman_spectrum"]
    assert (
        rs["polarizability"]["bonds"] == BONDS
        and rs["quantum_correction"] == "harmonic"
    )
    assert cfg["vdos"] is not None  # T of the correction
    y["mdspec"]["raman_spectrum"]["geometries"][0]["name"] = "powder"
    with pytest.raises(cf.ConfigError, match="unique"):
        cf.validate(yaml_io.to_internal(y))
    y["mdspec"]["raman_spectrum"] = {"quantum_correction": "bader"}
    with pytest.raises(cf.ConfigError, match="quantum_correction"):
        cf.validate(yaml_io.to_internal(y))
    del y["polarizability"]
    y["mdspec"]["raman_spectrum"] = {}
    with pytest.raises(cf.ConfigError, match="polarizability"):
        cf.validate(yaml_io.to_internal(y))
    y["polarizability"] = {"bonds": BONDS}
    y["mdspec"].pop("raman_spectrum")
    y["mdspec"]["vdos"] = {}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        yaml_io.to_internal(y)
    assert any("ignored" in str(x.message) for x in w)


# --------------------------------------------------------------------------
# synthetic harmonic wurtzite AlN: the harmonic `raman` intensities
# --------------------------------------------------------------------------


@pytest.mark.slow
def test_md_raman_reproduces_the_harmonic_intensities(tmp_path):
    """Gamma-only harmonic motion at 10 K: every Raman-active peak (three
    within 0.9 THz) at its harmonic frequency, with the harmonic relative
    powder intensity, depolarisation ratio and geometry selection rules."""
    pytest.importorskip("spglib")
    hr = _example("harmonic_raman")
    hr.build(tmp_path, n_frames=4000, dt_fs=5.0, temperature=10.0)
    geos = [
        {"name": "z(xx)-z", "incident": [1, 0, 0], "scattered": [1, 0, 0]},
        {"name": "z(xy)-z", "incident": [1, 0, 0], "scattered": [0, 1, 0]},
        {"name": "x(zz)-x", "incident": [0, 0, 1], "scattered": [0, 0, 1]},
    ]
    y = {
        "polarizability": {"source": "bpm", "bonds": hr.BONDS},
        "mdspec": {
            "dielectric": False,
            "trajectory": {
                "files": ["traj.extxyz"],
                "timestep_fs": 5.0,
                "frame_every": 1,
            },
            "raman_spectrum": {"segment_ps": 10.0, "geometries": geos},
            "output": {"dir": "out", "prefix": "aln", "plot": False},
        },
    }
    (tmp_path / "in.yaml").write_text(yaml.safe_dump(y))
    from akitsushima.mdspec import run

    s = run(
        prepare_load(tmp_path / "in.yaml", log=lambda *_: None), log=lambda *_: None
    )
    r = s["raman_spectrum"]
    h = json.loads((tmp_path / "harmonic.json").read_text())["sets"]
    act = [x for x in h if x["raman_active"]]
    T = r["temperature_K"]
    with np.errstate(over="ignore"):  # n(w) at ~1 K overflows harmlessly
        for x in act:
            x["I"] = (x["I_par"] + x["I_perp"]) * thermal_factor([x["freq_THz"] * CM], T)[0]
    top = max(x["I"] for x in act)
    strong = [x for x in act if x["I"] > 0.01 * top]
    assert len(r["peaks"]) == len(strong) == 3
    for p in r["peaks"]:
        x = min(strong, key=lambda x: abs(x["freq_THz"] - p["f0"]))
        assert p["f0"] == pytest.approx(x["freq_THz"], rel=1e-5)
        assert p["powder_relative"] == pytest.approx(x["I"] / top, rel=2e-3)
        assert p["rho"] == pytest.approx(x["rho"], abs=2e-3)
    zz = {
        round(p["f0"], 2): p["intensity"]["x(zz)-x"] / p["intensity"]["powder"]
        for p in r["peaks"]
    }
    xy = {
        round(p["f0"], 2): p["intensity"]["z(xy)-z"] / p["intensity"]["powder"]
        for p in r["peaks"]
    }
    assert zz[22.72] > 0.05 and xy[22.72] < 1e-3  # A1: zz, no xy
    assert xy[23.01] > 0.01 and zz[23.01] < 1e-3  # E2: xy, no zz
    d = np.loadtxt(tmp_path / "out" / "aln_raman_md.dat")
    assert d.shape[1] == 2 + 3 + 3 and d[:, 4].max() == pytest.approx(1.0)


@pytest.mark.slow
def test_md_raman_of_si_f2g_selection_rule(tmp_path):
    """Diamond Si (P4 example): one F2g peak, rho = 3/4, forbidden in
    z(xx)-z and allowed in z(xy)-z (cubic axes)."""
    _example("harmonic_si").build(tmp_path, n_frames=2000, dt_fs=10.0)
    y = {
        "polarizability": {"source": "bpm", "bonds": BONDS},
        "mdspec": {
            "dielectric": False,
            "trajectory": {
                "files": ["traj.extxyz"],
                "timestep_fs": 10.0,
                "frame_every": 1,
            },
            "raman_spectrum": {
                "geometries": [
                    {"name": "xx", "incident": [1, 0, 0], "scattered": [1, 0, 0]},
                    {"name": "xy", "incident": [1, 0, 0], "scattered": [0, 1, 0]},
                ]
            },
            "output": {"dir": "out", "plot": False},
        },
    }
    (tmp_path / "in.yaml").write_text(yaml.safe_dump(y))
    from akitsushima.mdspec import run

    s = run(
        prepare_load(tmp_path / "in.yaml", log=lambda *_: None), log=lambda *_: None
    )
    (p,) = [q for q in s["raman_spectrum"]["peaks"] if q["powder_relative"] > 0.05]
    assert p["f0"] == pytest.approx(16.0688, rel=1e-4)
    assert p["rho"] == pytest.approx(0.75, abs=1e-3)
    assert p["intensity"]["xx"] < 1e-3 * p["intensity"]["xy"]
