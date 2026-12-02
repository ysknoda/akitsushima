"""ADR-0059 (ADR-0046 stage S3): harmonic infrared permittivity eps(omega)
and optical quantities from ``dielectric.spectrum``."""

import json

import numpy as np
import pytest

from akitsushima.mdspec.spectrum import kk_real
from akitsushima.solvers.dielectric import ir_permittivity


def _mode(f0, d_eps):
    return {
        "frequency_THz": f0,
        "acoustic": False,
        "delta_epsilon": np.asarray(d_eps, float),
    }


ACOUSTIC = {"frequency_THz": 0.0, "acoustic": True, "delta_epsilon": np.zeros((3, 3))}


def test_static_limit_sign_and_line_shape():
    """eps(0) = eps_inf + sum Delta eps exactly; eps'' = -Im eps > 0 (nozuchi
    convention eps = eps' - i eps''); the eps'' peak sits at f0 and its
    half-maximum points are f0 -+ G/2 to O(G^2 / f0)."""
    eps_inf = np.diag([2.0, 3.0, 4.0])
    d1 = np.diag([5.0, 0.0, 1.0])
    d2 = np.array([[0.0, 0.5, 0.0], [0.5, 2.0, 0.0], [0.0, 0.0, 0.0]])
    modes = [ACOUSTIC, _mode(8.0, d1), _mode(15.0, d2)]
    f = np.linspace(0.0, 40.0, 40001)
    eps = ir_permittivity(modes, eps_inf, f, [0.05, 0.2])
    assert np.array_equal(eps[0], (eps_inf + d1 + d2).astype(complex))
    assert np.all(-eps.imag[1:, 0, 0] > 0)
    im = -eps.imag[:, 0, 0]
    assert f[np.argmax(im)] == pytest.approx(8.0, abs=1e-3)
    half = f[im > 0.5 * im.max()]
    assert half[-1] - half[0] == pytest.approx(0.05, rel=2e-2)
    # the off-diagonal component follows its own oscillator only
    assert np.allclose(
        eps[:, 0, 1].real,
        0.5 * (15.0**2 * (15.0**2 - f**2)) / ((15.0**2 - f**2) ** 2 + (0.2 * f) ** 2),
    )
    with pytest.raises(ValueError, match="negative"):
        ir_permittivity(modes, eps_inf, f, -1.0)


@pytest.mark.slow
def test_kramers_kronig_consistency():
    """eps' - eps_inf rebuilt from eps'' by Kramers-Kronig (the mdspec
    routine) on a wide grid, against the analytic real part."""
    modes = [_mode(6.0, np.eye(3) * 3.0), _mode(11.0, np.eye(3) * 1.0)]
    f = np.arange(0.0, 200.0, 0.02)
    eps = ir_permittivity(modes, np.eye(3) * 2.5, f, 0.3)
    kk = kk_real(f, -eps.imag[:, 0, 0])
    sel = f < 20.0
    err = np.abs(kk[sel] - (eps.real[sel, 0, 0] - 2.5))
    assert err.max() < 5e-3 * np.abs(eps.real[sel, 0, 0] - 2.5).max()


@pytest.mark.slow
def test_dielectric_spectrum_mgo_lst_and_files(tmp_path, monkeypatch):
    """Rocksalt MgO (template): eps(0) = eps_0 to round-off, the loss peak
    at the NAC LO frequency, LST within the grid step, mdspec-format files;
    a wrong-length fwhm list and unknown keys are refused."""
    import yaml
    from test_cli_smoke import _ns
    from test_dielectric import write_mgo

    from akitsushima.cli.cmd_dielectric import cmd_dielectric
    from akitsushima.cli.templates import _DUMP_MAP

    monkeypatch.chdir(tmp_path)
    write_mgo(tmp_path, n=1)
    cfg = yaml.safe_load(_DUMP_MAP["dielectric"])
    cfg["dielectric"]["spectrum"] = {"fwhm_cm": 3.0, "grid": {"step": 0.005}}
    (tmp_path / "d.yaml").write_text(yaml.safe_dump(cfg))
    assert cmd_dielectric(_ns(tmp_path / "d.yaml")) == 0
    out = tmp_path / "dielectric_output"
    r = json.loads((out / "dielectric_results.json").read_text())
    s = r["spectrum"]
    assert s["eps_at_zero_minus_eps_0"] < 1e-12
    lo = s["lo_nac"]["z"]
    assert len(lo) == 1  # rocksalt: one polar triplet, one LO per direction
    o = s["optics"]["zz"]
    assert o["lo_peaks"][0] == pytest.approx(lo[0], abs=0.02)
    to = [m["frequency_THz"] for m in r["modes"] if m["ir_intensity_e2_amu"] > 1e-6]
    assert o["to_peaks"][0] == pytest.approx(to[0], abs=0.01)
    assert o["lst"]["ratio"] == pytest.approx(1.0, abs=2e-3)
    e = np.loadtxt(out / "dielectric_eps.dat")
    hdr = (out / "dielectric_eps.dat").read_text().splitlines()[0]
    assert hdr.split()[1:4] == ["freq_THz", "eps_re_xx", "eps_im_xx"]
    # the .dat column is written "%.10e": up to 5e-11 relative of rounding
    assert e[0, 1] == pytest.approx(r["epsilon_0"][0][0], rel=1e-10)
    assert np.all(e[:, -2:] == 0.0)  # error columns: no statistical error
    q = np.loadtxt(out / "dielectric_optics.dat")
    assert q.shape[1] == 1 + 4 * 5 and q[:, 3].max() < 1.0
    assert (out / "dielectric_spectrum.png").stat().st_size > 10000
    cfg["dielectric"]["spectrum"] = {"fwhm_cm": [3.0, 4.0]}
    (tmp_path / "d.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="optical modes"):
        cmd_dielectric(_ns(tmp_path / "d.yaml"))
    cfg["dielectric"]["spectrum"] = {"damping": 3.0}
    (tmp_path / "d.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="unknown keys"):
        cmd_dielectric(_ns(tmp_path / "d.yaml"))
