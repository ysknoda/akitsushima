"""NEB initial path, profile, result files and exit codes (ADR-0064,
S2 of ADR-0062).

Equivalence with yamatsumi (``pytest.importorskip``) for IDPP, the
perturbation, F.tau, the Hermite spline, neb.dat and the Arrhenius rate;
behaviour of the result files, warnings and exit codes through the API
and the CLI.
"""

import argparse
import json

import numpy as np
import pytest
import yaml
from test_neb_core import _mb_endpoints, mb_energy_grad, mb_force_fn, mb_saddle

from akitsushima.solvers import neb_profile as npr
from akitsushima.solvers.neb import (
    NEBChain,
    NEBOptimiser,
    idpp_interpolate,
    perturb_images,
)


def _yam():
    return pytest.importorskip("yamatsumi")


def _yam_poscar(lat, cart, free=None, types=None):
    from yamatsumi.poscar import Poscar

    n = len(cart)
    types = types or ["X"] * n
    species, counts = [], []
    for t in types:
        if species and species[-1] == t:
            counts[-1] += 1
        else:
            species.append(t)
            counts.append(1)
    return Poscar(
        comment="t",
        scale=1.0,
        lattice=lat,
        species=species,
        counts=counts,
        coord_type="Direct",
        positions=cart @ np.linalg.inv(lat),
        selective_dynamics=None if free is None else free.copy(),
    )


def _cluster_case():
    """Six atoms in a skewed cell; atom 0 crosses a cell face between the
    endpoints and two atoms swap places, so IDPP differs from linear."""
    lat = np.array([[9.0, 0.0, 0.0], [1.5, 8.5, 0.0], [0.5, -0.8, 9.5]])
    a = np.array(
        [
            [0.2, 4.0, 4.0],
            [2.6, 4.1, 4.2],
            [4.9, 4.0, 3.9],
            [3.7, 6.2, 4.1],
            [3.8, 1.9, 4.0],
            [7.0, 4.0, 4.0],
        ]
    )
    b = a.copy()
    b[0] = a[0] + np.array([-0.9, 0.3, 0.0]) + lat[0]  # wrapped back into the cell
    b[1], b[2] = a[2].copy(), a[1].copy()  # swap
    b[3] += [0.3, -0.2, 0.1]
    return lat, a, b


# ===========================================================================
# Equivalence with yamatsumi
# ===========================================================================


@pytest.mark.parametrize("frozen", [False, True])
def test_idpp_matches_yamatsumi(frozen):
    _yam()
    from yamatsumi.interpolate import idpp_interpolate_images

    lat, a, b = _cluster_case()
    fix = np.zeros((6, 3), bool)
    if frozen:
        fix[5] = True
        fix[4, 2] = True
    # 100 steps: the fixed-length steepest descent of yamatsumi's IDPP does
    # not reach its 1e-3 tolerance on images 3 and 4 of this case and ends
    # in a limit cycle, where round-off (akitsushima steps in Cartesian,
    # yamatsumi converts to fractional each step) grows to ~3e-6 A by step
    # 300.  Up to step 100 the two agree to 2e-12 A (ADR-0064).
    ours = idpp_interpolate(
        a, b, lat, 4, fix_atoms=fix if frozen else None, max_steps=100
    )
    free = None if not frozen else ~fix
    ref = idpp_interpolate_images(
        _yam_poscar(lat, a, free), _yam_poscar(lat, b, free), 4, max_steps=100
    )
    assert len(ours) == len(ref) == 6
    for k, (p, q) in enumerate(zip(ours, ref)):
        np.testing.assert_allclose(
            p, q.positions @ lat, rtol=0, atol=1e-10, err_msg=f"image {k}"
        )
    # IDPP moved the images off the straight line.
    for k in range(1, 5):
        assert np.max(np.abs(ours[k] - (a + k / 5 * (ours[-1] - a)))) > 1e-2
    if frozen:
        for p in ours:
            assert np.all(p[5] == a[5]) and p[4, 2] == a[4, 2]


@pytest.mark.parametrize("frozen", [False, True])
def test_perturbation_matches_yamatsumi(frozen):
    _yam()
    from yamatsumi.interpolate import perturb_images as y_perturb

    lat, a, b = _cluster_case()
    fix = np.zeros((6, 3), bool)
    if frozen:
        fix[0] = True
    images = [a + t * (b - a) for t in np.linspace(0, 1, 5)]
    ours = perturb_images(images, 0.07, 11, fix_atoms=fix if frozen else None)
    free = None if not frozen else ~fix
    ref = y_perturb([_yam_poscar(lat, p, free) for p in images], 0.07, 11)
    for p, q in zip(ours, ref):
        np.testing.assert_allclose(p, q.positions @ lat, rtol=0, atol=1e-10)
    d = ours[2] - images[2]
    assert np.max(np.linalg.norm(d, axis=1)) == pytest.approx(0.07)
    if frozen:
        assert np.all(d[0] == 0.0)
    else:
        np.testing.assert_allclose(d.mean(axis=0), 0.0, atol=1e-15)
    assert np.all(ours[0] == images[0]) and np.all(ours[-1] == images[-1])


def test_profile_kernels_match_yamatsumi(tmp_path):
    _yam()
    from yamatsumi import kinetics, profile

    rng = np.random.default_rng(5)
    lat = np.eye(3) * 10.0
    images = [rng.uniform(0, 5, (3, 3)) + 0.3 * k for k in range(5)]
    forces = [rng.normal(size=(3, 3)) for _ in range(5)]
    tangents = [rng.normal(size=9) for _ in range(3)]
    tangents = [t / np.linalg.norm(t) for t in tangents]
    free = np.ones((3, 3), bool)
    free[1, 2] = False
    ours = npr.forces_along_path(images, forces, tangents, free)
    ref = profile.forces_along_path(
        [_yam_poscar(lat, p, free) for p in images], forces, tangents
    )
    np.testing.assert_allclose(ours, ref, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        npr.path_coordinates(images),
        profile.path_coordinates([_yam_poscar(lat, p) for p in images]),
        rtol=0,
        atol=1e-12,
    )

    s = npr.path_coordinates(images)
    e = rng.normal(size=5)
    xs, ys = npr.hermite_curve(s, e, ours)
    xr, yr = profile.hermite_curve(s, e, ours)
    np.testing.assert_allclose(xs, xr, rtol=0, atol=0)
    np.testing.assert_allclose(ys, yr, rtol=0, atol=0)

    npr.write_neb_dat(str(tmp_path / "a.dat"), s, e - e[0], ours)
    dirs = [tmp_path / f"{i:02d}" for i in range(5)]
    profile.write_neb_dat(tmp_path / "b.dat", dirs, s, e - e[0], ours)
    assert (tmp_path / "a.dat").read_text() == (tmp_path / "b.dat").read_text()

    for ea, t, nu in ((0.5, 300.0, 1e13), (1.2, 900.0, 3e12)):
        # akitsushima's K_B (from the rounded EV_PER_JOULE) is 7e-11 below
        # CODATA's 8.617333262e-5 that yamatsumi uses: 1e-9 relative here.
        assert npr.arrhenius_rate(ea, t, nu) == pytest.approx(
            kinetics.arrhenius_rate(ea, t, nu), rel=1e-8
        )


# ===========================================================================
# Behaviour
# ===========================================================================


def test_hermite_spline_reproduces_a_cubic_exactly():
    """With exact slopes, a cubic is reproduced exactly on every segment."""
    f = lambda x: 0.3 * x**3 - x**2 + 0.5 * x
    df = lambda x: 0.9 * x**2 - 2 * x + 0.5
    s = np.array([0.0, 0.7, 1.1, 2.0, 2.9])
    xs, ys = npr.hermite_curve(s, f(s), df(s))
    np.testing.assert_allclose(ys, f(xs), atol=1e-12)


def _mb_run(tmp_path, **kw):
    lat, a, b, fix = _mb_endpoints()
    chain = NEBChain.from_endpoints(
        a, b, lat, ["X"], mb_force_fn, n_images=5, r_cut=1.0, fix_atoms=fix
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


def test_converged_run_writes_result_files(tmp_path):
    res = _mb_run(tmp_path, rate_estimate="arrhenius", temperature=500.0)
    assert res["converged"] and res["exit_code"] == 0
    assert (tmp_path / "POSCAR_TS").exists() and not (tmp_path / "POSCAR_CI").exists()
    rec = json.loads((tmp_path / "neb_result.json").read_text())
    assert rec["format"] == 1 and rec["stop_reason"] == "converged"
    assert rec["geometry_file"] == "POSCAR_TS"
    assert rec["ci_index"] == res["climbing_image_index"] + 1
    assert rec["convergence"]["force_definition"] == "max_component"
    assert rec["convergence"]["max_force_ci"] < 1e-5
    # Since ADR-0065 a converged run is verified: on Muller-Brown the
    # frozen z leaves (x, y), with one imaginary mode.
    assert rec["ts_verification"]["verdict"] == "verified"
    # F.tau vanishes at the converged climbing image; the spline maximum
    # sits on it.
    ci = rec["ci_index"]
    assert abs(rec["images"][ci]["force_along_path"]) < 1e-5
    assert rec["barriers"]["spline_max_eV"] == pytest.approx(
        rec["barriers"]["forward_eV"], abs=1e-6
    )
    assert rec["barriers"]["spline_max_reported"] is False
    (xs, ys), es = mb_saddle()
    assert rec["barriers"]["forward_eV"] == pytest.approx(
        es - mb_energy_grad(*_mb_endpoints()[1][0, :2])[0], abs=1e-8
    )
    r = rec["rate"]
    assert r["rate_per_s"] == pytest.approx(
        npr.arrhenius_rate(rec["barriers"]["forward_eV"], 500.0, 1e13)
    )
    dat = (tmp_path / "neb.dat").read_text().splitlines()
    assert len(dat) == 7 and dat[0].split()[0] == "0" and dat[-1].split()[-1] == "6"
    csv = (tmp_path / "neb_path.csv").read_text().splitlines()
    assert csv[0].endswith("force_along_path_eV_per_Ang") and len(csv) == 8
    txt = (tmp_path / "neb_result.txt").read_text()
    assert "Arrhenius rate estimate" in txt and "largest Cartesian component" in txt


def test_unconverged_run_writes_ci_poscar_and_exit_code_2(tmp_path):
    (tmp_path / "POSCAR_TS").write_text("stale\n")
    res = _mb_run(tmp_path, max_steps=5)
    assert not res["converged"] and res["exit_code"] == 2 and res["n_steps"] == 5
    assert (tmp_path / "POSCAR_CI").exists() and not (tmp_path / "POSCAR_TS").exists()
    rec = json.loads((tmp_path / "neb_result.json").read_text())
    assert rec["stop_reason"] == "max_steps" and rec["geometry_file"] == "POSCAR_CI"
    assert rec["convergence"]["step"] == 5
    # The residuals are those of the path as written, not of the check
    # before the last move.
    chain = res["chain"]
    assert rec["convergence"]["max_force_ci"] == pytest.approx(chain.residuals()[0])
    assert "not converged" in rec["ts_verification"]["skip_reason"]


def test_warnings_for_intermediate_minimum_and_unrelaxed_endpoint():
    w = npr.intermediate_minimum_warnings([0.0, 0.5, 0.3, 0.6, 0.1], 10.0)
    assert len(w) == 1 and "Image 2" in w[0] and "200.0 meV" in w[0]
    assert npr.intermediate_minimum_warnings([0.0, 0.5, 0.495, 0.6, 0.1], 10.0) == []
    w = npr.endpoint_force_warnings(
        [np.full((2, 3), 0.01), np.array([[0.2, 0, 0]])], 0.05, 6
    )
    assert len(w) == 1 and "Endpoint image 6" in w[0]


def test_rate_settings_are_checked():
    lat, a, b, fix = _mb_endpoints()
    chain = NEBChain.from_endpoints(
        a, b, lat, ["X"], mb_force_fn, n_images=3, r_cut=1.0, fix_atoms=fix
    )
    with pytest.raises(ValueError, match="htst needs verify_ts"):
        NEBOptimiser(chain, rate_estimate="htst", verify_ts=False)
    with pytest.raises(ValueError, match="rate_estimate must be"):
        NEBOptimiser(chain, rate_estimate="eyring")
    with pytest.raises(ValueError, match="temperature"):
        NEBOptimiser(chain, rate_estimate="arrhenius", temperature=0.0)
    with pytest.raises(ValueError, match="interpolation"):
        NEBChain.from_endpoints(
            a, b, lat, ["X"], mb_force_fn, interpolation="spline", r_cut=1.0
        )


def test_idpp_keeps_endpoints_and_lowers_the_idpp_objective():
    lat, a, b = _cluster_case()
    lin = NEBChain.linear_interpolation(
        a, b, lat, ["X"] * 6, mb_force_fn, n_images=4, r_cut=1.0
    ).images
    idpp = idpp_interpolate(a, b, lat, 4)
    np.testing.assert_array_equal(idpp[0], lin[0])
    np.testing.assert_array_equal(idpp[-1], lin[-1])

    from akitsushima.solvers.neb import _pairwise_mic

    _, d0 = _pairwise_mic(a, lat)
    _, d1 = _pairwise_mic(idpp[-1], lat)
    off = ~np.eye(6, dtype=bool)
    for k in range(1, 5):
        t = k / 5
        target = d0 + t * (d1 - d0)
        w = np.zeros_like(target)
        w[off] = 1 / target[off] ** 4

        def S(p):
            return float(np.sum(w * (_pairwise_mic(p, lat)[1] - target) ** 2) / 2)

        assert S(idpp[k]) < S(lin[k])


# ===========================================================================
# CLI
# ===========================================================================


def _write_mb_case(tmp_path, neb_extra, images=False):
    from akitsushima.io.poscar import write_poscar

    lat, a, b, fix = _mb_endpoints()
    write_poscar(str(tmp_path / "IS"), lat, a, ["H"], fix_atoms=fix)
    write_poscar(str(tmp_path / "FS"), lat, b, ["H"], fix_atoms=fix)
    struct = {
        "poscar_initial": str(tmp_path / "IS"),
        "poscar_final": str(tmp_path / "FS"),
    }
    if images:
        struct = {
            "images": [str(tmp_path / "IS"), str(tmp_path / "FS"), str(tmp_path / "FS")]
        }
    cfg = {
        "structure": struct,
        "potential": {
            "type": "LJ",
            "species": ["H"],
            "params": {"epsilon": 0.01, "sigma": 1.0},
            "r_cut": 2.0,
        },
        "neb": {
            "output_dir": str(tmp_path / "out"),
            "n_images": 5,
            "verbose": False,
            # each call is a new run in the same output_dir (ADR-0066)
            "restart": False,
            **neb_extra,
        },
    }
    path = tmp_path / "neb.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_cli_exit_codes_and_image_options(tmp_path, monkeypatch, capsys):
    from akitsushima.cli import cmd_neb as mod

    # Drive the CLI with the Muller-Brown force function.
    monkeypatch.setattr(
        mod, "_build_force_fn_from_yaml", lambda cfg: (mb_force_fn, 1.0, None, None)
    )
    ns = argparse.Namespace
    path = _write_mb_case(
        tmp_path, {"fmax": 1e-4, "max_steps": 3, "optimizer": "fire", "step_size": 0.05}
    )
    assert mod.cmd_neb(ns(yaml=str(path), quiet=True)) == 2
    path = _write_mb_case(
        tmp_path,
        {
            "fmax": 1e-4,
            "max_steps": 5000,
            "optimizer": "fire",
            "step_size": 0.05,
            "interpolation": "idpp",
            "perturb_images": 0.02,
            "seed": 3,
            "rate_estimate": "arrhenius",
        },
    )
    assert mod.cmd_neb(ns(yaml=str(path), quiet=True)) == 0
    out = capsys.readouterr().out
    assert "idpp interpolation, perturbed 0.02 A, seed 3" in out and "k_Arrh" in out
    path = _write_mb_case(tmp_path, {"interpolation": "idpp"}, images=True)
    assert mod.cmd_neb(ns(yaml=str(path), quiet=True)) == 1
    assert "structure.images" in capsys.readouterr().out
