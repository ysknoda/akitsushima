"""Transition-state verification and HTST (ADR-0065, S3 of ADR-0062).

* Against yamatsumi (``pytest.importorskip``): signed frequencies,
  atom-list parsing and the partial-Hessian atom selection.
* Physics: the finite-difference Hessian against the analytic Muller-Brown
  Hessian, the verdicts (verified / consistent_partial / failed), zero
  modes, the eigenvector-tangent alignment, the Vineyard prefactor
  (synthetic and against the independent SW Si value of ADR-0003).
* NEB and CLI integration: exit code 3, verify_ts: false, early refusal of
  bad ts_atoms, the tsa threshold key.
"""

import argparse
import json
import os

import numpy as np
import pytest
import yaml
from test_neb_core import (
    _MB_A,
    _MB_SCALE,
    _MB_a,
    _MB_b,
    _MB_c,
    _mb_endpoints,
    _MB_x0,
    _MB_y0,
    _vacancy_case,
    mb_force_fn,
    mb_saddle,
)

from akitsushima.solvers.neb import NEBChain, NEBOptimiser
from akitsushima.solvers.tsa import (
    DEFAULT_ZERO_MODE_TOL_MEV,
    H_PLANCK_EV_S,
    TransitionStateAnalyser,
    harmonic_prefactor,
    parse_atom_list,
    signed_frequencies,
)


def mb_hessian(x, y):
    """Analytic Hessian of the Muller-Brown surface / 20."""
    dx, dy = x - _MB_x0, y - _MB_y0
    t = _MB_A * np.exp(_MB_a * dx**2 + _MB_b * dx * dy + _MB_c * dy**2)
    gx = 2 * _MB_a * dx + _MB_b * dy
    gy = _MB_b * dx + 2 * _MB_c * dy
    hxx = np.sum(t * (gx * gx + 2 * _MB_a))
    hxy = np.sum(t * (gx * gy + _MB_b))
    hyy = np.sum(t * (gy * gy + 2 * _MB_c))
    return np.array([[hxx, hxy], [hxy, hyy]]) / _MB_SCALE


def _mb_tsa(xy, masses=(1.0,)):
    lat, _, _, fix = _mb_endpoints()
    pos = np.array([[xy[0], xy[1], 10.0]])
    return TransitionStateAnalyser(
        lat, pos, ["H"], mb_force_fn, masses=np.array(masses), fix_atoms=fix
    )


def _yam():
    return pytest.importorskip("yamatsumi")


# ===========================================================================
# Against yamatsumi
# ===========================================================================


def test_signed_frequencies_match_yamatsumi():
    _yam()
    from yamatsumi.phonon import hessian_frequencies_mev

    rng = np.random.default_rng(2)
    a = rng.normal(size=(9, 9))
    H = a + a.T
    masses = np.repeat([28.0855, 1.008, 72.63], 3)
    _, _, f_mev, f_cm = signed_frequencies(H, masses)
    ref = hessian_frequencies_mev(H, masses)
    # Exact e since ADR-0067 (2e-10 apart before, with a 9-digit e).
    np.testing.assert_allclose(f_mev, ref, rtol=1e-12)
    np.testing.assert_allclose(
        f_cm, f_mev / 0.123984198, rtol=1e-6
    )  # 1 meV = 8.0655 cm^-1


@pytest.mark.parametrize("spec", ["12,15-18", "1", " 3 , 5-5 ,7-9 "])
def test_atom_list_matches_yamatsumi(spec):
    _yam()
    from yamatsumi.phonon import parse_atom_list as y_parse

    assert parse_atom_list(spec) == sorted(set(y_parse(spec)))
    assert parse_atom_list([12, 15, "16-18"]) == parse_atom_list("12,15-18")
    with pytest.raises(ValueError, match="1-based"):
        parse_atom_list("0,2")


def test_partial_selection_matches_yamatsumi():
    _yam()
    from yamatsumi.phonon import select_phonon_atoms
    from yamatsumi.poscar import Poscar

    rng = np.random.default_rng(4)
    lat = np.array([[8.0, 0.0, 0.0], [1.0, 7.5, 0.0], [0.3, 0.2, 9.0]])
    frac = rng.uniform(0, 1, (30, 3))
    fix = np.zeros((30, 3), bool)
    fix[[4, 9]] = True
    fix[11, 2] = True  # partly frozen: still free
    sd = ~fix
    p = Poscar(
        comment="t",
        scale=1.0,
        lattice=lat,
        species=["X"],
        counts=[30],
        coord_type="Direct",
        positions=frac,
        selective_dynamics=sd,
    )
    tsa = TransitionStateAnalyser(
        lat, frac @ lat, ["X"] * 30, mb_force_fn, fix_atoms=fix
    )
    for spec, r in (("3,12", 3.0), ("1-2", 4.5), ("20", None)):
        assert tsa.select_atoms(spec, r) == sorted(select_phonon_atoms(p, spec, r))
    with pytest.raises(ValueError, match="frozen"):
        tsa.select_atoms("5")
    with pytest.raises(ValueError, match="does not exist"):
        tsa.select_atoms("31")
    with pytest.raises(ValueError, match="needs ts_atoms"):
        tsa.select_atoms(None, 2.0)


# ===========================================================================
# Hessian and verdicts
# ===========================================================================


def test_finite_difference_hessian_matches_analytic_muller_brown():
    (xs, ys), _ = mb_saddle()
    ref = mb_hessian(xs, ys)
    for delta, rtol in ((0.01, 2e-3), (1e-4, 1e-6)):
        tsa = _mb_tsa((xs, ys))
        tsa.verbose_hessian = False
        H = tsa.compute_hessian(delta=delta)  # z frozen: (x, y) only
        assert H.shape == (2, 2)
        np.testing.assert_allclose(H, ref, rtol=rtol, atol=rtol * np.abs(ref).max())


def test_verify_at_the_muller_brown_saddle_and_minimum():
    (xs, ys), _ = mb_saddle()
    tsa = _mb_tsa((xs, ys))
    tsa.verbose_hessian = False
    lam, vec = np.linalg.eigh(mb_hessian(xs, ys))
    tangent = np.zeros((1, 3))
    tangent[0, :2] = vec[:, 0] + 0.1 * vec[:, 1]  # nearly along the unstable mode
    out = tsa.verify(tangent=tangent, delta=1e-4)
    assert out["verdict"] == "verified" and out["n_imaginary"] == 1
    assert out["n_zero_modes"] == 0 and out["warnings"] == []  # z frozen: no warning
    assert out["eigenvector_tangent_alignment"] == pytest.approx(
        1 / np.sqrt(1.01), abs=1e-6
    )
    # signed frequency from the analytic curvature, unit mass
    f_ref = signed_frequencies(mb_hessian(xs, ys), np.ones(2))[2]
    np.testing.assert_allclose(out["frequencies"], f_ref, rtol=1e-6)
    json.dumps(out)  # JSON-able

    lat, a, _, _ = _mb_endpoints()
    m = _mb_tsa(a[0, :2])
    m.verbose_hessian = False
    out = m.verify()
    assert out["verdict"] == "failed" and out["n_imaginary"] == 0


def _quadratic_fn(k):
    """V = 1/2 sum k_i x_i^2 for one atom around (5, 5, 5): a saddle of
    order equal to the number of negative k_i."""
    k = np.asarray(k, dtype=float)

    def fn(lattice, positions, atom_types, neigh_list=None, need_stress=True):
        d = positions[0] - 5.0
        return (
            0.5 * float(np.sum(k * d * d)),
            (-k * d)[None, :],
            np.zeros((3, 3)) if need_stress else None,
        )

    return fn


def test_second_order_saddle_fails_and_tolerance_classifies_soft_modes():
    lat = np.eye(3) * 10.0
    t = TransitionStateAnalyser(
        lat, np.full((1, 3), 5.0), ["H"], _quadratic_fn([-2, -1, 3])
    )
    t.verbose_hessian = False
    out = t.verify()
    assert out["verdict"] == "failed" and out["n_imaginary"] == 2
    # A very soft negative curvature is a zero mode under the tolerance.
    t = TransitionStateAnalyser(
        lat, np.full((1, 3), 5.0), ["H"], _quadratic_fn([-2, -1e-9, 3])
    )
    t.verbose_hessian = False
    out = t.verify()
    assert out["n_imaginary"] == 1 and out["n_zero_modes"] == 1
    assert out["verdict"] == "verified"
    assert any("Expected 3 translational zero modes" in w for w in out["warnings"])


@pytest.mark.slow
def test_lj_vacancy_verdicts_full_and_partial(tmp_path):
    lat, ini, fin, types, fn = _vacancy_case("lj_ar")
    chain = NEBChain.linear_interpolation(ini, fin, lat, types, fn, n_images=5)
    res = NEBOptimiser(
        chain,
        fmax=1e-4,
        max_steps=5000,
        verbose=False,
        output_dir=str(tmp_path),
        optimizer="fire",
    ).run()
    ts = res["ts_verification"]
    assert res["converged"] and res["exit_code"] == 0
    assert ts["verdict"] == "verified" and ts["n_imaginary"] == 1
    assert ts["n_zero_modes"] == 3 and ts["warnings"] == []
    assert ts["eigenvector_tangent_alignment"] > 0.9
    assert (tmp_path / "ts_modes.csv").exists()
    # Partial: the hopping atom (number 1) and its neighbours within 4 A.
    tsa = TransitionStateAnalyser(lat, res["climbing_image_pos"], types, fn)
    tsa.verbose_hessian = False
    part = tsa.verify(
        atoms="1", radius=4.0, tangent=chain.tangents[res["climbing_image_index"]]
    )
    assert part["verdict"] == "consistent_partial" and part["partial"]
    assert part["displaced_atoms"] < part["free_atoms"] == len(types)
    assert part["displaced_atom_numbers"][0] == 1
    # Cauchy interlacing: the partial Hessian's lowest eigenvalue is not
    # below the full one's (mass-weighted, single species).
    assert part["imag_freq_meV"] >= ts["imag_freq_meV"] - 1e-9
    assert part["imag_freq_meV"] == pytest.approx(ts["imag_freq_meV"], rel=0.1)


def test_molecule_in_a_box_warns_about_its_zero_modes():
    """A dimer in a box: 3 translations + 2 rotations are zero modes."""
    import akitsushima as ak

    fn = ak.make_force_fn(
        ak.PotentialEngine().add(
            ak.LennardJonesPotential(
                {frozenset({"Ar"}): {"epsilon": 0.0103, "sigma": 3.405}}, r_cut=8.0
            )
        )
    )
    lat = np.eye(3) * 20.0

    def f_bond(r):  # force on atom 2 along the bond
        p = np.array([[10.0, 10.0, 10.0], [10.0 + r, 10.0, 10.0]])
        return fn(lat, p, ["Ar", "Ar"])[1][1, 0]

    # The truncated LJ's minimum is not exactly 2^(1/6) sigma, and away
    # from it the bond tension makes the rotations stiff: find F = 0.
    lo, hi = 3.6, 4.2
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f_bond(mid) > 0 else (lo, mid)
    pos = np.array([[10.0, 10.0, 10.0], [10.0 + lo, 10.0, 10.0]])
    t = TransitionStateAnalyser(lat, pos, ["Ar", "Ar"], fn)
    t.verbose_hessian = False
    out = t.verify(zero_mode_tol=0.05)
    assert out["n_zero_modes"] == 5 and out["verdict"] == "failed"
    assert any("6 is normal for a molecule" in w for w in out["warnings"])


# ===========================================================================
# HTST
# ===========================================================================


def test_harmonic_prefactor_synthetic():
    tol = 0.1
    nu, n_is, n_ts = harmonic_prefactor(
        [0.0, 1e-3, 1.0, 2.0, 3.0], [-5.0, 0.0, 1e-3, 2.0, 3.0], tol
    )
    assert (n_is, n_ts) == (3, 2)
    assert nu == pytest.approx(1.0e-3 / H_PLANCK_EV_S, rel=1e-12)  # 1 meV in Hz
    with pytest.raises(ValueError, match="not a minimum"):
        harmonic_prefactor([-1.0, 1.0, 2.0], [-5.0, 2.0], tol)
    with pytest.raises(ValueError, match="imaginary modes, not 1"):
        harmonic_prefactor([1.0, 2.0, 3.0], [-5.0, -4.0, 3.0], tol)
    with pytest.raises(ValueError, match="differ by exactly one"):
        harmonic_prefactor([1.0, 2.0, 3.0], [-5.0, 2.0, 3.0, 4.0], tol)
    # Large products: log sums, no overflow.
    big_is = np.full(3000, 40.0)
    big_ts = np.concatenate([[-10.0], np.full(2999, 40.0)])
    assert harmonic_prefactor(big_is, big_ts, tol)[0] == pytest.approx(
        40e-3 / H_PLANCK_EV_S
    )


# Frozen copies of a check_neb_tsa.py run (tests/data/sw_si_vacancy_hop/
# README.md).  The test read them from the git-ignored example/ until
# 2026-12-03, where a later run of the script replaced the saddle and the
# reference value with it.
_SW_DATA = os.path.join(os.path.dirname(__file__), "data", "sw_si_vacancy_hop")
_SW_POTENTIAL = {
    "type": "SW",
    "species": ["Si"],
    "params": {"A": 7.049556, "B": 0.6022246, "a": 1.8, "costheta0": -0.333333,
               "epsilon": 2.1682, "gamma": 1.2, "lambda": 21.0, "p": 4, "q": 0,
               "sigma": 2.0951},
}


@pytest.mark.slow
def test_htst_prefactor_matches_independent_sw_si_value(tmp_path):
    """SW Si vacancy hop, 63 atoms (ADR-0003 T5): the Vineyard prefactor
    from neb's rate_estimate: htst, and the same code on check_neb_tsa.py's
    saddle against the value that script computed from its own independent
    Hessians, 7.5535e13 Hz and -178.553 cm^-1."""
    from akitsushima.io.poscar import parse_poscar
    from akitsushima.solvers.config_bridge import _build_force_fn_from_yaml

    fn, _, _, _ = _build_force_fn_from_yaml(_SW_POTENTIAL)
    s_is = parse_poscar(os.path.join(_SW_DATA, "POSCAR_IS"))
    s_fs = parse_poscar(os.path.join(_SW_DATA, "POSCAR_FS"))
    chain = NEBChain.linear_interpolation(
        s_is["positions"],
        s_fs["positions"],
        s_is["lattice"],
        s_is["atom_types"],
        fn,
        n_images=7,
    )
    res = NEBOptimiser(
        chain,
        fmax=1e-4,
        max_steps=5000,
        verbose=False,
        output_dir=str(tmp_path),
        optimizer="fire",
        rate_estimate="htst",
        temperature=300.0,
    ).run()
    assert res["converged"] and res["ts_verification"]["verdict"] == "verified"
    assert res["ts_verification"]["imag_freq_cm"] == pytest.approx(-178.48, abs=0.05)
    rate = res["rate"]
    assert rate["model"] == "htst" and rate["n_modes_is"] == 3 * 63 - 3
    # Converged saddle: 7.44e13 Hz (fmax 1e-5); the reference 7.5535e13 of
    # check_neb_tsa.py comes from a saddle converged only to fmax 1e-3
    # (6.892e13 from its fmax 0.01 saddle before 2026-12-02).
    assert rate["prefactor_Hz"] == pytest.approx(7.44e13, rel=5e-3)
    assert not any("HTST prefactor from a saddle" in w for w in res["warnings"])
    # The same code on that saddle reproduces the independent value.
    old = parse_poscar(os.path.join(_SW_DATA, "POSCAR_TS_check"))["positions"]
    m = np.full(63, 28.0855)  # check_neb_tsa.py's mass
    f = []
    for pos in (s_is["positions"], old):
        t = TransitionStateAnalyser(
            s_is["lattice"], pos, s_is["atom_types"], fn, masses=m
        )
        t.verbose_hessian = False
        t.compute_hessian(delta=0.005)  # its displacement
        f.append(t.analyse_modes()["frequencies_meV"])
    assert harmonic_prefactor(f[0], f[1], 0.1)[0] == pytest.approx(7.5535e13, rel=1e-3)
    assert f[1][0] * 8.0655439 == pytest.approx(-178.553, abs=0.01)
    assert rate["rate_per_s"] == pytest.approx(
        rate["prefactor_Hz"]
        * np.exp(-res["activation_energy"] / (8.617333262e-5 * 300)),
        rel=1e-8,
    )


# ===========================================================================
# NEB / CLI integration
# ===========================================================================


def _mb_neb(tmp_path, **kw):
    lat, a, b, fix = _mb_endpoints()
    chain = NEBChain.from_endpoints(
        a, b, lat, ["H"], mb_force_fn, n_images=5, r_cut=1.0, fix_atoms=fix
    )
    opts = dict(
        fmax=1e-5,
        max_steps=5000,
        verbose=False,
        output_dir=str(tmp_path),
        optimizer="fire",
        step_size=0.05,
    )
    opts.update(kw)
    return NEBOptimiser(chain, **opts).run()


def test_neb_exit_codes_with_the_ts_check(tmp_path):
    res = _mb_neb(tmp_path / "ok")
    assert res["exit_code"] == 0 and res["ts_verification"]["verdict"] == "verified"
    txt = (tmp_path / "ok" / "neb_result.txt").read_text()
    assert "TS verdict                  : verified" in txt and "alignment" in txt
    # An absurd tolerance hides the imaginary mode: failed, exit code 3,
    # still POSCAR_TS (the path converged).
    res = _mb_neb(tmp_path / "bad", zero_mode_tol=1e4)
    assert res["exit_code"] == 3 and res["ts_verification"]["verdict"] == "failed"
    assert (tmp_path / "bad" / "POSCAR_TS").exists()
    assert any("not a first-order saddle" in w for w in res["warnings"])
    res = _mb_neb(tmp_path / "off", verify_ts=False)
    ts = res["ts_verification"]
    assert res["exit_code"] == 0 and ts["verdict"] == "not_checked"
    assert ts["skipped_on_request"]


def test_neb_refuses_bad_ts_atoms_before_running(tmp_path):
    lat, a, b, fix = _mb_endpoints()
    chain = NEBChain.from_endpoints(
        a, b, lat, ["H"], mb_force_fn, n_images=3, r_cut=1.0, fix_atoms=fix
    )
    with pytest.raises(ValueError, match="does not exist"):
        NEBOptimiser(chain, ts_atoms="2")
    with pytest.raises(ValueError, match="ts_delta"):
        NEBOptimiser(chain, ts_delta=0.0)


def test_tsa_cli_refuses_the_old_threshold_key(tmp_path, capsys):
    from akitsushima.cli.cmd_tsa import cmd_tsa
    from akitsushima.io.poscar import write_poscar

    lat, a, _, _ = _mb_endpoints()
    write_poscar(str(tmp_path / "TS"), lat, a, ["Ar"])
    cfg = {
        "structure": {"poscar": str(tmp_path / "TS")},
        "potential": {
            "type": "LJ",
            "species": ["Ar"],
            "params": {"epsilon": 0.0103, "sigma": 3.405},
            "r_cut": 8.0,
        },
        "tsa": {
            "output_dir": str(tmp_path / "out"),
            "threshold": -1e-3,
            "run_irc": False,
        },
    }
    path = tmp_path / "tsa.yaml"
    path.write_text(yaml.safe_dump(cfg))
    assert cmd_tsa(argparse.Namespace(yaml=str(path), quiet=True)) == 1
    assert "zero_mode_tol" in capsys.readouterr().out


def test_default_tolerance_is_the_calibrated_value():
    assert DEFAULT_ZERO_MODE_TOL_MEV == 0.1
