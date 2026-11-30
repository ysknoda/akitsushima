"""mdspec P3: nozuchi 0.3.0a1 items B1-B8 (ADR-0054)."""

import json
import warnings

import numpy as np
import pytest

from akitsushima import mdspec
from akitsushima.mdspec import charges as ch
from akitsushima.mdspec import check as chk
from akitsushima.mdspec import config, fitting, modespec, optics
from akitsushima.mdspec import forces as fr
from akitsushima.mdspec import spectrum as sp
from akitsushima.mdspec.dipole import Run

from .test_modes import FREQ, _cfg, _harmonic_crystal

QUIET = {"log": lambda *a: None}


# ---------------------------------------------------------------- B5 D_eff guard


def _qg(d_diag, n=4000, seed=0):
    """Positions Q and forces G = -D Q for a diagonal D (G drawn exactly, no noise)."""
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, len(d_diag)))
    return q, -q * np.asarray(d_diag)[None]


def test_force_guard_negative_eigenvalue_gives_null_component():
    q, g = _qg([2.0, -1.0])
    p = np.array(
        [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]
    )  # x on mode 0, y on the unstable mode 1
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        t = fr.static_tensor(q, g, p, 100.0, warn=True)
    assert np.isfinite(t[0, 0]) and t[0, 0] > 0
    assert np.isnan(t[1, 1]) and np.isnan(t[0, 1])
    assert any("non-positive eigenvalue" in str(x.message) for x in w)
    # blocks stay silent
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fr.static_tensor(q, g, p, 100.0)
    assert not w


def test_force_guard_warns_large_condition_number():
    q, g = _qg([1.0, 1e-7])
    p = np.array([[1.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        t = fr.static_tensor(q, g, p, 100.0, warn=True)
    assert np.isfinite(t[0, 0])
    assert any("condition number" in str(x.message) for x in w)


def test_pooled_d_eff_removes_per_run_means():
    q1, g1 = _qg([3.0, 1.0], seed=1)
    q2, g2 = _qg([3.0, 1.0], seed=2)
    q2, g2 = q2 + 5.0, g2 - 15.0  # a different mean position (and force) in run 2
    d = fr.d_eff_pooled([(q1, g1), (q2, g2)])
    assert np.allclose(d, np.diag([3.0, 1.0]), atol=1e-12)


# ---------------------------------------------------------------- B2 effective basis


def _amp_case(seed=3, n=3000, nm=5):
    rng = np.random.default_rng(seed)
    qd = rng.normal(size=(n, nm)).cumsum(axis=0) * 0.01 + rng.normal(size=(n, nm))
    qd -= qd.mean(axis=0)
    pm = rng.normal(size=(3, nm))
    sm = rng.uniform(0.5, 2.0, nm)
    groups = [np.array([1, 2]), np.array([3, 4])]
    return qd, pm, sm, groups


def test_basis_identity_reproduces_harmonic_decomposition():
    qd, pm, sm, groups = _amp_case()
    s0, d0 = modespec.mode_correlations(qd, pm, sm, groups, 50)
    s1, d1 = modespec.mode_correlations_basis(qd, pm, sm, groups, np.eye(5), 50)
    scale = np.abs(s0).max()
    assert np.abs(s1 - s0).max() < 1e-12 * scale
    assert np.abs(d1 - d0).max() < 1e-12 * np.abs(d0).max()


def test_basis_rotation_keeps_the_estimator_total():
    qd, pm, sm, groups = _amp_case()
    u, _ = np.linalg.qr(np.random.default_rng(9).normal(size=(5, 5)))
    split, _ = modespec.mode_correlations_basis(qd, pm, sm, groups, u, 50)
    # the estimator total of _mode_single (degenerate cross terms dropped)
    _, _, _, c = sp._mode_single(qd, pm, sm, groups, 1e-15, 50, "none", 256)
    total = np.einsum("taa->ta", c)
    assert np.abs(split.sum(axis=1) - total).max() < 1e-10 * np.abs(total).max()
    # lag-0 split from the covariance matches the FFT route
    s0, _ = modespec.split_static(qd, pm, sm, groups, u)
    assert np.allclose(s0, split[0], rtol=1e-9, atol=1e-12 * np.abs(split[0]).max())


@pytest.fixture(scope="module")
def rotated(tmp_path_factory):
    """Harmonic crystal whose modes file holds eigenvectors rotated inside the optical space."""
    d = tmp_path_factory.mktemp("rot")
    d_eps = _harmonic_crystal(d, n_frames=20000)
    z = np.load(d / "modes.npz")
    f, e = z["frequencies_THz"], z["eigenvectors"].copy()
    c, s = np.cos(0.5), np.sin(0.5)
    for i, j in ((3, 4), (5, 6), (7, 8)):
        a, b = e[i].copy(), e[j].copy()
        e[i], e[j] = c * a + s * b, -s * a + c * b
    np.savez(d / "modes.npz", frequencies_THz=f, eigenvectors=e)
    return d, d_eps


def test_effective_basis_removes_cross_share_and_keeps_total(rotated):
    d, _ = rotated
    forces = {"files": ["forces.npy"]}
    harm = mdspec.run(_cfg(d, "mode", forces=forces), **QUIET)
    modes = {"file": "modes.npz", "unit_cell": "POSCAR_unit", "supercell": [2, 1, 1]}
    cfg = _cfg(d, "mode", forces=forces, modes=dict(modes, basis="effective"))
    cfg["output"]["prefix"] = "eff"
    eff = mdspec.run(cfg, **QUIET)
    # same estimator total
    assert np.allclose(
        eff["eps_static_mode"], harm["eps_static_mode"], rtol=1e-12, atol=1e-14
    )
    assert eff["mode_basis"] == "effective"
    hx = np.abs(harm["mode_residual"]["cross_share_static"]).max()
    ex = np.abs(eff["mode_residual"]["cross_share_static"]).max()
    assert hx > 0.05 and ex < 0.01, (hx, ex)
    rows = eff["mode_table"]
    assert all(min(r["d_eps"]) > -1e-6 for r in rows)  # no negative mode
    # effective modes are the true ones: force frequencies equal the generating set
    ff = sorted(r["freq_force"] for r in rows)
    assert np.allclose(ff, FREQ, rtol=1e-6)
    assert all(r["harmonic_overlap"] > 0.5 for r in rows)
    assert eff["eps_static_mode_effective_norm"] is not None


def test_effective_basis_needs_forces(rotated):
    d, _ = rotated
    modes = {"file": "modes.npz", "unit_cell": "POSCAR_unit", "supercell": [2, 1, 1]}
    with pytest.raises(config.ConfigError, match="needs forces"):
        _cfg(d, "mode", modes=dict(modes, basis="effective"))


# ---------------------------------------------------------------- B1 Parzen window


def _sharp_run(n=20000, seed=5):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * 1e-15
    m = np.zeros((n, 3))
    for a, f in enumerate((15e12, 22e12, 31e12)):
        m[:, a] = np.cos(2 * np.pi * f * t + rng.uniform(0, 6)) + 0.05 * rng.normal(
            size=n
        )
    return Run(m, np.full(n, 500.0), 1.0, ["sharp"])


def test_parzen_spectrum_is_non_negative_and_static_unchanged():
    cfg = {"max_lag_ps": 2.0, "zero_pad_factor": 4, "kk_check": False, "n_blocks": 5,
           "estimator": "raw"}  # fmt: skip
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hann = sp.analyse([_sharp_run()], np.zeros((1, 3, 3)), None, 300.0, np.eye(3),
                          dict(cfg, window="hann"), **QUIET)  # fmt: skip
        parz = sp.analyse([_sharp_run()], np.zeros((1, 3, 3)), None, 300.0, np.eye(3),
                          dict(cfg, window="parzen"), **QUIET)  # fmt: skip
    for a in range(3):
        top = parz["eps_im"][:, a, a].max()
        assert parz["eps_im"][:, a, a].min() >= -1e-12 * top
    assert hann["eps_im"][:, 0, 0].min() < -1e-3 * hann["eps_im"][:, 0, 0].max()
    assert np.allclose(parz["static_raw"], hann["static_raw"], rtol=1e-12)


def test_parzen_needs_series_length():
    with pytest.raises(ValueError, match="n_series"):
        sp.fdt_transform(np.ones((5, 3, 3)), 1e-15, "parzen", 16)


# ---------------------------------------------------------------- B3 errors


def test_combine_errors_rule():
    r, b = np.array([1.0, 3.0]), np.array([2.0, 2.0])
    assert sp.combine_errors(None, b, 1)[0] is b
    assert np.allclose(sp.combine_errors(r, b, 3)[0], [2.0, 3.0])
    assert np.allclose(sp.combine_errors(r, b, 5)[0], r)


def test_two_runs_report_block_and_run_errors():
    cfg = {"max_lag_ps": 1.0, "zero_pad_factor": 2, "kk_check": False, "n_blocks": 5,
           "estimator": "raw", "window": "hann"}  # fmt: skip
    runs = [_sharp_run(seed=s) for s in (1, 2)]
    res = sp.analyse(runs, np.zeros((1, 3, 3)), None, 300.0, np.eye(3), cfg, **QUIET)
    assert res["n_runs"] == 2
    head, blk, rr = (
        res["static_raw_err"],
        res["static_raw_err_block"],
        res["static_raw_err_runs"],
    )
    assert np.allclose(head, np.fmax(blk, rr))
    assert res["per_run_re"].shape[0] == 2


@pytest.fixture(scope="module")
def plain(tmp_path_factory):
    d = tmp_path_factory.mktemp("plain")
    _harmonic_crystal(d, n_frames=20000)
    return d


def test_mode_table_errors_single_run(plain):
    d = plain
    res = mdspec.run(_cfg(d, "mode"), **QUIET)
    for r in res["mode_table"]:
        assert r["d_eps_err"] is not None and len(r["d_eps_err"]) == 3
        assert r["freq_peak_err"] is not None and r["freq_peak_err"] < 1e-3
        # exact for a harmonic crystal block by block: no block scatter of Delta eps
        assert max(r["d_eps_err"]) < 1e-10
    assert res["eps_static_err_runs"] is None
    for lab in ("xx", "iso"):
        assert res["optics"][lab]["to_peaks_err"] is None  # one run: null


def test_optics_errors_from_runs():
    freq = np.linspace(0, 40, 801)
    f_hz = freq * 1e12

    def eps(f0):
        e = 1 + 2 * f0**2 / (f0**2 - freq**2 + 1j * 0.5 * freq)
        t = np.zeros((len(freq), 3, 3), complex)
        for a in range(3):
            t[:, a, a] = e
        return t.real, -t.imag

    runs = [eps(f0) for f0 in (10.0, 10.2, 9.9)]
    re_m = np.mean([r[0] for r in runs], axis=0)
    im_m = np.mean([r[1] for r in runs], axis=0)
    res = {"n_runs": 3, "per_run_re": np.array([r[0] - 1 for r in runs]),
           "per_run_im": np.array([r[1] for r in runs]), "estimator": "raw",
           "static_raw": 3 * np.eye(3)}  # fmt: skip
    _, summ = optics.analyse(freq, f_hz, re_m, im_m, 3 * np.eye(3), np.eye(3))
    mdspec._optics_errors(summ, res, freq, "THz", np.eye(3))
    e = summ["xx"]["to_peaks_err"]
    assert e is not None and e[0] == pytest.approx(np.std([10.0, 10.2, 9.9], ddof=1) / np.sqrt(3),
                                                    abs=0.05)  # fmt: skip


# ---------------------------------------------------------------- B6 outputs


def test_eps_tensor_file_and_modes_figure(rotated, tmp_path):
    d, _ = rotated
    cfg = _cfg(d, "mode")
    cfg["output"].update({"dir": str(tmp_path), "prefix": "t", "plot": True})
    res = mdspec.run(cfg, **QUIET)
    a = np.loadtxt(tmp_path / "t_eps_tensor.dat")
    assert a.shape[1] == 1 + 6 * 4
    head = (tmp_path / "t_eps_tensor.dat").read_text().splitlines()[0]
    assert "eps_re_yz" in head and "err_im_xy" in head
    e = np.loadtxt(tmp_path / "t_eps.dat")
    assert np.allclose(a[:, 1], e[:, 1]) and np.allclose(a[:, 2], e[:, 2])
    from akitsushima.utils.optional_matplotlib import have_matplotlib

    if have_matplotlib():
        assert (tmp_path / "t_modes.png").stat().st_size > 10000
    assert res["mode_table"]


# ---------------------------------------------------------------- B7 fits


def test_fit_auto_from_mode_table_and_all_components(plain, tmp_path):
    d = plain
    cfg = _cfg(d, "mode")
    cfg["fit"] = config._merge(
        config.FIT_SCHEMA, {"terms": "auto", "use_component": "all", "freq_range": [2.0, 16.0]},
        "fit",
    )  # fmt: skip
    cfg["output"].update({"dir": str(tmp_path), "prefix": "f"})
    res = mdspec.run(cfg, **QUIET)
    assert set(res["fit"]) == {"xx", "yy", "zz", "iso"}
    for comp in ("xx", "yy", "zz", "iso"):
        assert (tmp_path / f"f_fit_{comp}.dat").exists()
        f0 = [v for n, v in zip(res["fit"][comp]["names"], res["fit"][comp]["params"])
              if n.endswith(".f0")]  # fmt: skip
        # every fitted line sits on one of the generating frequencies
        assert all(np.min(np.abs(FREQ - x)) < 0.1 for x in f0), (comp, f0)
    # one term per mode above 1 % of the component's Delta eps (all six for xx)
    assert sum(n.endswith(".f0") for n in res["fit"]["xx"]["names"]) == 6
    # the starting values are the mode table's
    rows = res["mode_table"]
    t = fitting.auto_terms("additive", 0, np.linspace(0.1, 20, 50), None, None, rows, None)
    by_f = sorted(rows, key=lambda r: r["freq_peak"])
    assert [x["delta"] for x in t] == pytest.approx([r["d_eps"][0] for r in by_f])
    assert all(x["gamma"] == pytest.approx(0.05 * x["f0"]) for x in t)  # unresolved lines


def test_fit_parameter_at_bound_has_null_error():
    # a Debye curve fitted with Cole-Cole: alpha runs to its upper bound 1
    f = np.linspace(0.01, 5, 300)
    e = 1 + 4 / (1 + 1j * 2 * np.pi * f * 0.3)
    terms = [{"type": "cole_cole", "tau_ps": 0.2, "alpha": 0.7}]
    r = fitting.fit(f, e.real, -e.imag, 1.0, "additive", terms)
    assert r["at_bound"] == ["0:cole_cole.alpha"]
    assert np.isnan(r["errors"][2]) and np.isfinite(r["errors"][0])
    assert r["params"][0] == pytest.approx(4.0, rel=1e-5)


def test_gervais_piriou_auto_needs_matching_peak_counts():
    f = np.linspace(0.1, 30, 600)
    eps = 2 * (1 + 4 * 10.0**2 / (10.0**2 - f**2 + 1j * 0.3 * f))
    t = fitting.auto_terms(
        "gervais_piriou", 0, f, eps.real, -eps.imag, None, optics.peaks
    )
    assert len(t) == 1 and t[0]["f_to"] == pytest.approx(10.0, abs=0.1)
    assert t[0]["f_lo"] == pytest.approx(10.0 * np.sqrt(5), abs=0.2)  # LST
    calls = iter([[10.0], [20.0, 25.0]])  # one TO peak, two LO peaks
    with pytest.raises(ValueError, match="peaks"):
        fitting.auto_terms(
            "gervais_piriou", 0, f, eps.real, -eps.imag, None, lambda ff, y: next(calls)
        )


# ---------------------------------------------------------------- B8 masses


def test_masses_source_yaml_and_outcar(tmp_path):
    (tmp_path / "md.yaml").write_text("md:\n  masses: {H: 2.014}\n")
    m, src = ch.atom_masses(
        ["O", "H", "H"], ["O", "H"], {}, None, str(tmp_path / "md.yaml")
    )
    assert np.allclose(m, [15.999, 2.014, 2.014])
    assert src["H"] == "akitsushima md input"
    assert src["O"].startswith("akitsushima md input (standard")
    (tmp_path / "OUTCAR").write_text(
        "   VRHFIN =O: s2p4\n   POMASS =   16.000; ZVAL   =    6.000\n"
        "   VRHFIN =H: ultrasoft\n   POMASS =    1.000; ZVAL   =    1.000\n"
    )
    m, src = ch.atom_masses(
        ["O", "H"], ["O", "H"], {"O": 17.0}, None, str(tmp_path / "OUTCAR")
    )
    assert np.allclose(m, [17.0, 1.0])  # YAML masses win over masses_source
    assert src == {"O": "YAML", "H": "OUTCAR POMASS (masses_source)"}
    # masses_source wins over the temperature_source POMASS
    (tmp_path / "OUTCAR_T").write_text(
        "   POMASS =   15.000; ZVAL   =    6.000\n   POMASS =    3.000; ZVAL   =    1.000\n"
    )
    m, _ = ch.atom_masses(["O", "H"], ["O", "H"], {}, [str(tmp_path / "OUTCAR_T")],
                          str(tmp_path / "md.yaml"))  # fmt: skip
    assert np.allclose(m, [15.999, 2.014])


def test_masses_source_is_validated(rotated):
    d, _ = rotated
    raw = {"trajectory": {"files": ["XDATCAR"], "timestep_fs": 1.0, "frame_every": 1},
           "temperature": 300.0, "dipole": {"model": "point_charge", "charges": {"Mg": 2.0,
           "O": -1.0}}, "masses_source": "md.yaml"}  # fmt: skip
    cfg = config.validate(raw, d)
    assert cfg["masses_source"] == str((d / "md.yaml").resolve())
    with pytest.raises(config.ConfigError, match="masses_source"):
        config.validate(dict(raw, masses_source=3), d)


# ---------------------------------------------------------------- B4 check


VASP_HEAD = """ INCAR:
   POTIM = 2.0
   IBRION =      0    ionic relax: 0-MD 1-quasi-New 2-CG
   ISIF   =      {isif}    stress and relaxation
   NBLOCK =      {nblock};   KBLOCK =  10000    inner block; outer block
   POTIM  = 2.0000    time-step for ionic-motion
   TEBEG  =  300.0;   TEEND  = 300.0 temperature during run
   SMASS  =  {smass}    Nose mass-parameter (am)
                MDALGO =   {mdalgo}
         ANDERSEN_PROB =  {ap}
 --------------------------------------- Iteration      1(   1)
   POTIM  = 9.0000
"""


@pytest.mark.parametrize(
    "mdalgo,smass,ap,expect",
    [
        (0, -3.0, 0.0, ("NVE", "OK")),
        (0, 0.0, 0.0, ("Nose-Hoover (SMASS >= 0)", "INFO")),
        (1, -3.0, 0.1, ("Andersen", "WARN")),
        (1, -3.0, 0.0, ("NVE", "OK")),
        (2, 0.0, 0.0, ("Nose-Hoover", "INFO")),
        (5, 0.0, 0.0, ("CSVR", "INFO")),
    ],
)
def test_vasp_header_and_ensemble(tmp_path, mdalgo, smass, ap, expect):
    p = tmp_path / "OUTCAR"
    p.write_text(VASP_HEAD.format(isif=0, nblock=2, smass=smass, mdalgo=mdalgo, ap=ap))
    h = chk.vasp_header(p)
    assert h["POTIM"] == 2.0 and h["NBLOCK"] == 2 and h["TEBEG"] == 300.0  # header only
    assert chk._vasp_ensemble(h) == expect


def _checkpoint(path, ensemble="langevin", traj_every=2, temperature=300.0):
    from akitsushima.solvers._checkpoint import save_checkpoint

    st = {"ensemble": ensemble, "timestep": 1.0, "traj_every": traj_every,
          "temperature": temperature}  # fmt: skip
    save_checkpoint(
        str(path), {"step": 1, "settings": st}, {"positions": np.zeros((1, 3))}
    )


def test_check_reads_akitsushima_checkpoint_and_nyquist(rotated, tmp_path):
    d, _ = rotated
    _checkpoint(d / "md_checkpoint.npz")
    try:
        cfg = _cfg(d, "mode")
        cfg["output"].update({"dir": str(tmp_path), "plot": True})
        rep = chk.check(cfg, **QUIET)
        st = {x["item"].split(" (")[0]: x for x in rep["items"]}
        assert st["MD time step vs trajectory.timestep_fs"]["status"] == "OK"
        fe = st["MD frame interval"]
        assert fe["status"] == "WARN" and fe["value"] == 2 and fe["threshold"] == 1
        assert st["ensemble of the production run"]["status"] == "WARN"
        ny = next(x for x in rep["items"] if x["item"].startswith("highest IR mode"))
        assert ny["status"] == "OK" and ny["value"] == pytest.approx(
            12.0 / 500.0, rel=1e-6
        )
        from akitsushima.utils.optional_matplotlib import have_matplotlib

        if have_matplotlib():
            assert rep["figure"] == str(tmp_path / "mode_check.png")
            assert (tmp_path / "mode_check.png").stat().st_size > 10000
        # run warns about the frame interval too
        cfg2 = _cfg(d, "mode")
        cfg2["output"]["dir"] = str(tmp_path / "run")
        res = mdspec.run(cfg2, **QUIET)
        assert any("frame interval" in w for w in res["warnings"])
    finally:
        (d / "md_checkpoint.npz").unlink()


def test_check_nyquist_warns_for_coarse_frames(rotated, tmp_path):
    d, _ = rotated
    cfg = _cfg(d, "mode")
    cfg["trajectory"]["timestep_fs"] = 30.0  # Nyquist 16.7 THz, top IR mode 12 THz
    cfg["output"].update({"dir": str(tmp_path), "plot": False})
    rep = chk.check(cfg, **QUIET)
    ny = next(x for x in rep["items"] if x["item"].startswith("highest IR mode"))
    assert ny["status"] == "WARN" and ny["value"] == pytest.approx(
        12.0 / (500 / 30), rel=1e-6
    )


def test_results_json_is_strict(rotated, tmp_path):
    d, _ = rotated
    cfg = _cfg(d, "mode")
    cfg["output"].update({"dir": str(tmp_path), "prefix": "j"})
    mdspec.run(cfg, **QUIET)
    txt = (tmp_path / "j_results.json").read_text()
    data = json.loads(txt)
    assert "NaN" not in txt and data["n_runs"] == 1 and data["mode_basis"] == "harmonic"


# ---------------------------------------------------------------- D5 example


def test_docs_example_runs_and_matches_exact(tmp_path):
    import importlib.util
    import shutil
    from pathlib import Path

    from akitsushima.mdspec import yaml_io

    ex = Path(__file__).resolve().parents[2] / "docs" / "examples" / "mdspec"
    spec = importlib.util.spec_from_file_location("harmonic_crystal", ex / "harmonic_crystal.py")
    hc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hc)
    exact = hc.build(tmp_path, n_frames=12000, rotate=True)
    shutil.copy(ex / "mdspec.yaml", tmp_path / "mdspec.yaml")
    cfg = yaml_io.load(tmp_path / "mdspec.yaml")
    cfg["output"]["plot"] = False
    res = mdspec.run(cfg, **QUIET)
    # rotated (wrong) modes: the s_m normalisation in that basis biases the mode estimator,
    # the force estimator and the effective-basis normalisation are exact
    force = np.diag(np.array(res["eps_static_force"])) - 1
    effn = np.diag(np.array(res["eps_static_mode_effective_norm"])) - 1
    mode = np.diag(np.array(res["eps_static_mode"])) - 1
    assert np.allclose(force, exact, rtol=1e-3), (force, exact)
    assert np.allclose(effn, exact, rtol=0.01), (effn, exact)
    assert np.abs(mode / exact - 1).max() > 0.05
    assert np.abs(res["mode_residual"]["cross_share_static"]).max() < 0.01
    assert set(res["fit"]) == {"xx", "yy", "zz", "iso"}
