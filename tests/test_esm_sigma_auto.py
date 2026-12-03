"""Automatic sigma for point-charge ESM, and ESM exclusion zones in
Monte Carlo (ADR-0070).

sigma = min(0.9 W / 22, gap / 8, 1.25 A; ADR-0073): the point-charge result does not
depend on sigma, and with the auto grid of ADR-0069 a larger sigma is both
cheaper and more accurate.  A Monte Carlo trial that puts an atom within
4 sigma of the ESM boundary is rejected (infinite energy); it used to
raise and stop GCMC.
"""

import contextlib
import io
import warnings

import numpy as np
import pytest
from test_esm_coulomb import BUCK, CH, _mgo_slab
from test_esm_paper_reference import b10_energy, mgo_slab

from akitsushima.engine.coulomb.esm import (
    ESMBoundaryError,
    ESMCoulomb,
    resolve_esm_sigma,
)
from akitsushima.fitting.force_fn import make_force_fn

pytestmark = pytest.mark.filterwarnings("ignore:ESMCalculator. bc=:UserWarning")


def _quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def test_auto_sigma_takes_the_tightest_limit():
    slab = np.array([[0.0, 0.0, -1.0], [1.0, 1.0, 1.0]])
    # in-plane width: 0.9 * 12.63 / 22
    assert resolve_esm_sigma(np.diag([12.63, 12.63, 30.0]), slab) == pytest.approx(
        0.9 * 12.63 / 22
    )
    # vacuum gap: (Lz/2 - 1) / 8
    assert resolve_esm_sigma(np.diag([40.0, 40.0, 12.0]), slab) == pytest.approx(
        5.0 / 8
    )
    # cap
    assert resolve_esm_sigma(np.diag([60.0, 60.0, 60.0]), slab) == 1.25
    # explicit
    assert resolve_esm_sigma(np.diag([12.63, 12.63, 30.0]), slab, 0.7) == 0.7
    # a slab wrapped across fractional z = 1 is centred first
    wrapped = slab + np.array([0.0, 0.0, 30.0])
    assert resolve_esm_sigma(np.diag([60.0, 60.0, 30.0]), wrapped) == 1.25


def test_auto_sigma_warns_when_small_and_refuses_no_room():
    slab = np.array([[0.0, 0.0, -1.0], [1.0, 1.0, 1.0]])
    with pytest.warns(UserWarning, match="0.1 meV"):
        resolve_esm_sigma(np.diag([5.0, 5.0, 30.0]), slab)
    with pytest.raises(ESMBoundaryError, match="no room"):
        resolve_esm_sigma(np.diag([12.0, 12.0, 2.0]), slab)


def test_point_charge_energy_does_not_depend_on_sigma():
    lat, pos, q = mgo_slab()
    ref = b10_energy(lat, pos, q, "bc1")
    c = ESMCoulomb("bc1")
    E_auto = _quiet(c.compute, lat, pos, ["X"] * 72, q, need_stress=False)[0]
    assert c.sigma == pytest.approx(0.9 * lat[0, 0] / 22)
    E_05 = _quiet(
        ESMCoulomb("bc1", 0.5).compute, lat, pos, ["X"] * 72, q, need_stress=False
    )[0]
    assert abs(E_auto - ref) / 72 < 1e-4  # ADR-0070 gate (i): 0.052
    assert abs(E_auto - E_05) / 72 < 1e-4


def test_sigma_is_fixed_for_the_run_and_a_new_lz_resolves_it():
    lat, pos, q = mgo_slab()
    c = ESMCoulomb("bc1")
    _quiet(c.compute, lat, pos, ["X"] * 72, q, need_stress=False)
    s0, g0 = c.sigma, c.grid
    shrunk = lat.copy()
    shrunk[:2, :2] *= 0.95  # in-plane relax / barostat
    _quiet(c.compute, shrunk, pos * [0.95, 0.95, 1.0], ["X"] * 72, q, need_stress=False)
    assert (c.sigma, c.grid) == (s0, g0)
    taller = lat.copy()
    taller[2, 2] = 40.0
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        c.compute(taller, pos, ["X"] * 72, q, need_stress=False)
    assert c.grid != g0 and "sigma = " in out.getvalue()


def _fn(bc):
    return make_force_fn(
        "buckingham",
        buck_params=BUCK,
        charges=CH,
        r_cut=6.0,
        coulomb_method="esm",
        esm={"bc": bc},
    )


def test_gcmc_insertion_into_the_exclusion_zone_is_rejected(tmp_path):
    """ADR-0070: a uniform trial position within 4 sigma of the medium
    raised ValueError from the force function and stopped GCMC (13 % of
    the trials for sigma 0.5 in a 30 A cell)."""
    from akitsushima.solvers.gcmc import GCMCMDSimulation

    lat, pos, t = _mgo_slab()
    sim = _quiet(
        GCMCMDSimulation,
        lat,
        pos,
        t,
        force_fn=_fn("bc3"),
        species="Mg",
        temperature=300.0,
        mu=-1.0,
        n_cycles=1,
        verbose=False,
        output_dir=str(tmp_path),
        skin_width=0.2,
    )
    _quiet(sim._get_energy)
    near = np.array([5.0, 5.0, 0.5 * lat[2, 2] - 0.3])
    assert sim._probe_energy(near) == float("inf")
    inside = np.array([5.0, 5.0, 6.0])
    assert np.isfinite(sim._probe_energy(inside))


@pytest.mark.slow
def test_gcmc_run_survives_trials_near_the_boundary(tmp_path):
    from akitsushima.solvers.gcmc import GCMCMDSimulation

    lat, pos, t = _mgo_slab()
    sim = _quiet(
        GCMCMDSimulation,
        lat,
        pos,
        t,
        force_fn=_fn("bc3"),
        species="Mg",
        temperature=300.0,
        mu=-1.0,
        n_cycles=2,
        md_steps_per_cycle=1,
        gcmc_attempts_per_cycle=40,
        verbose=False,
        output_dir=str(tmp_path),
        skin_width=0.2,
        seed=3,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _quiet(sim.run)
    assert sim._n_ins_try + sim._n_del_try + sim._n_disp_try > 0
