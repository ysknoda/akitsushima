"""ADR-0060 (ADR-0046 stage S4): BTE linewidths for the Raman and IR spectra
(`load_bte` of `raman` and `dielectric.spectrum`)."""

import json
import os
import sys

import numpy as np
import pytest
import yaml

sys.path.insert(0, os.path.dirname(__file__))

from akitsushima.solvers.bte import gamma_linewidths, widths_for_modes

CM = 33.35640951981521


def _fake_bte(d, input_hash, freqs, g3, giso=None, temps=(200.0, 400.0)):
    """bte_results.json + bte_modes.npz with Gamma first (q_frac_ir[0] = 0)."""
    d.mkdir(parents=True, exist_ok=True)
    meta = {
        "temperatures_K": list(temps),
        "occupation": "quantum",
        "mesh": [4, 4, 4],
        "sigma_THz": 0.1,
    }
    if input_hash is not None:
        meta["input_hash"] = input_hash
    (d / "bte_results.json").write_text(json.dumps(meta))
    nb = len(freqs)
    np.savez(
        d / "bte_modes.npz",
        temperatures_K=np.array(temps),
        q_frac_ir=np.array([[0.0, 0, 0], [0.25, 0, 0]]),
        frequencies_THz=np.array([freqs, freqs]),
        gamma_THz=np.array(g3)[:, None, :].repeat(2, axis=1),
        gamma_isotope_THz=np.array([giso if giso is not None else np.zeros(nb)] * 2),
    )


def test_gamma_linewidths_interpolation_and_refusals(tmp_path):
    """FWHM = 2 (gamma_3ph(T) + gamma_iso); linear in T between the run's
    temperatures; refusals: other hash, no hash, T outside the run."""
    f = [0.0, 0.0, 0.0, 10.0, 10.0, 15.0]
    g3 = [[0, 0, 0, 0.01, 0.01, 0.0], [0, 0, 0, 0.03, 0.03, 0.0]]
    _fake_bte(tmp_path / "b", "h1", f, g3, giso=[0, 0, 0, 0.002, 0.002, 0])
    bw = gamma_linewidths(str(tmp_path / "b"), "h1", 300.0)
    assert np.allclose(bw["fwhm_THz"], [0, 0, 0, 0.044, 0.044, 0.0])
    assert bw["interpolated"]
    assert not gamma_linewidths(str(tmp_path / "b"), "h1", 400.0)["interpolated"]
    w, n_fb, dmax = widths_for_modes(bw, [0, 0, 0, 10.01, 10.01, 15.0], 0.09)
    assert n_fb == 4 and dmax == pytest.approx(0.01)
    assert np.allclose(w, [0.09, 0.09, 0.09, 0.044, 0.044, 0.09])
    with pytest.raises(ValueError, match="another cell"):
        widths_for_modes(bw, [1.0, 2.0], 0.09)
    with pytest.raises(ValueError, match="input hash differs"):
        gamma_linewidths(str(tmp_path / "b"), "h2", 300.0)
    with pytest.raises(ValueError, match="outside"):
        gamma_linewidths(str(tmp_path / "b"), "h1", 500.0)
    _fake_bte(tmp_path / "old", None, f, g3)
    with pytest.raises(ValueError, match="rerun bte"):
        gamma_linewidths(str(tmp_path / "old"), "h1", 300.0)


@pytest.mark.slow
def test_raman_with_bte_linewidths_si(tmp_path, monkeypatch):
    """Si (8-atom cell, Tersoff of the bte template): bte on a 4^3 mesh at
    200 and 400 K, then raman at 300 K with load_bte.  Every set's FWHM is
    2 (gamma(200) + gamma(400)) / 2 of its bands, the frequencies agree
    with the bte run's, and the spectrum peak has that width."""
    pytest.importorskip("spglib")
    from test_cli_smoke import _ns

    from akitsushima.cli.cmd_bte import cmd_bte
    from akitsushima.cli.cmd_raman import cmd_raman
    from akitsushima.cli.templates import _DUMP_MAP
    from akitsushima.io.poscar import write_poscar

    monkeypatch.chdir(tmp_path)
    f8 = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    f8 = np.vstack([f8, f8 + 0.25])
    lat = 5.432 * np.eye(3)
    write_poscar(str(tmp_path / "POSCAR"), lat, f8 @ lat, ["Si"] * 8)
    cfg = yaml.safe_load(_DUMP_MAP["bte"])
    cfg["bte"].update(
        mesh=[4, 4, 4], sigma=0.2, temperatures=[200.0, 400.0], verbose=False
    )
    (tmp_path / "bte.yaml").write_text(yaml.safe_dump(cfg))
    assert cmd_bte(_ns(tmp_path / "bte.yaml")) == 0
    rc = {
        "structure": cfg["structure"],
        "potential": cfg["potential"],
        "polarizability": {
            "source": "bpm",
            "bonds": {
                "Si-Si": {
                    "r_cut": 2.8,
                    "r0": 2.35,
                    "alpha_diff": 1.5,
                    "d_alpha_l": 2.5,
                    "d_alpha_p": 0.5,
                }
            },
        },
        "raman": {
            "pre_relax": False,
            "temperature": 300.0,
            "load_bte": "./bte_output",
            "verbose": False,
        },
    }
    (tmp_path / "r.yaml").write_text(yaml.safe_dump(rc))
    assert cmd_raman(_ns(tmp_path / "r.yaml")) == 0
    out = json.loads((tmp_path / "raman_output" / "raman_results.json").read_text())
    s = out["structures"][0]
    lw = s["linewidth"]
    assert lw["source"] == "bte" and lw["interpolated"]
    assert lw["max_freq_diff_THz"] < 1e-6
    d = np.load(tmp_path / "bte_output" / "bte_modes.npz")
    g = 0.5 * (d["gamma_THz"][0, 0] + d["gamma_THz"][1, 0])  # 300 K, midway
    act = [r for r in s["sets"] if r.get("raman_active")]
    assert len(act) == 1  # F2g of diamond
    (f2g,) = act
    assert f2g["fwhm_cm"] == pytest.approx(2 * np.mean(g[f2g["modes"]]) * CM, rel=1e-9)
    assert f2g["fwhm_cm"] > 0.05
    spec = np.loadtxt(tmp_path / "raman_output" / "raman_spectrum.dat")
    x, y = spec[:, 0], spec[:, 1]
    half = x[y > 0.5 * y.max()]
    step = x[1] - x[0]
    assert half[-1] - half[0] == pytest.approx(f2g["fwhm_cm"], abs=2 * step)
    rc["raman"]["temperature"] = 450.0
    (tmp_path / "r.yaml").write_text(yaml.safe_dump(rc))
    with pytest.raises(ValueError, match="outside"):
        cmd_raman(_ns(tmp_path / "r.yaml"))


@pytest.mark.slow
def test_dielectric_spectrum_with_bte_linewidths_mgo(tmp_path, monkeypatch):
    """MgO: a bte directory with this run's hash and chosen Gamma widths;
    every optical mode gets 2 (gamma_3ph + gamma_iso), a zero width falls
    back to fwhm_cm, and the eps'' peak has the polar mode's width."""
    from test_cli_smoke import _ns
    from test_dielectric import write_mgo

    from akitsushima.cli.cmd_dielectric import cmd_dielectric
    from akitsushima.cli.common import _input_hash
    from akitsushima.cli.templates import _DUMP_MAP
    from akitsushima.io.poscar import parse_poscar

    monkeypatch.chdir(tmp_path)
    write_mgo(tmp_path, n=1)
    cfg = yaml.safe_load(_DUMP_MAP["dielectric"])
    cfg["dielectric"]["spectrum"] = True
    (tmp_path / "d.yaml").write_text(yaml.safe_dump(cfg))
    assert cmd_dielectric(_ns(tmp_path / "d.yaml")) == 0
    r = json.loads(
        (tmp_path / "dielectric_output" / "dielectric_results.json").read_text()
    )
    f = np.array([m["frequency_THz"] for m in r["modes"]])
    polar = np.array([m["ir_intensity_e2_amu"] > 1e-6 for m in r["modes"]])
    g = np.where(polar, 0.05, 0.02)
    g[:3] = 0.0
    g[-1] = 0.0  # one optical mode without a width -> fallback
    p = parse_poscar(str(tmp_path / "POSCAR"))
    h = _input_hash(p["lattice"], p["positions"], p["atom_types"], cfg["potential"])
    _fake_bte(tmp_path / "bte_output", h, f, [g, g], temps=(300.0,))
    cfg["dielectric"]["spectrum"] = {
        "load_bte": "./bte_output",
        "temperature": 300.0,
        "fwhm_cm": 3.0,
        "grid": {"step": 0.002},
    }
    (tmp_path / "d.yaml").write_text(yaml.safe_dump(cfg))
    assert cmd_dielectric(_ns(tmp_path / "d.yaml")) == 0
    s = json.loads(
        (tmp_path / "dielectric_output" / "dielectric_results.json").read_text()
    )["spectrum"]
    assert s["linewidth"]["source"] == "bte" and s["linewidth"]["n_fallback"] == 1
    want = np.where(polar, 0.1, 0.04)[3:] * CM
    want[-1] = 3.0
    assert np.allclose(s["fwhm_cm"], want)
    e = np.loadtxt(tmp_path / "dielectric_output" / "dielectric_eps.dat")
    x, im = e[:, 0], e[:, 2]
    half = x[im > 0.5 * im.max()]
    assert half[-1] - half[0] == pytest.approx(0.1, abs=0.01)
    cfg["dielectric"]["spectrum"] = {"temperature": 300.0}
    (tmp_path / "d.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="load_bte"):
        cmd_dielectric(_ns(tmp_path / "d.yaml"))
