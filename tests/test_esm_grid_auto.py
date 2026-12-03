"""Automatic ESM grid (ADR-0069).

The z-grid error after ADR-0068 goes as (dz / sigma)^4 q^2 / sigma; 'auto'
takes dz <= 0.20 sigma (<= 0.1 meV per ion for q = +-2, sigma >= 0.25 A)
and dxy <= 1.0 sigma, fixed from the first cell for the run.
"""

import contextlib
import io
import math
import warnings

import numpy as np
import pytest
from test_esm_paper_reference import b10_energy, mgo_slab

from akitsushima.engine.coulomb.esm import ESMCalculator, ESMCoulomb, resolve_esm_grid
from akitsushima.fitting.force_fn import make_force_fn

pytestmark = pytest.mark.filterwarnings("ignore:ESMCalculator. bc=:UserWarning")


def test_auto_takes_the_fewest_points_meeting_the_targets():
    lat = np.diag([12.63, 12.63, 30.0])
    nxy, nz = resolve_esm_grid(lat, 0.5)
    assert nz == 300 and 30.0 / nz <= 0.2 * 0.5 < 30.0 / (nz - 1)
    assert 12.63 / nxy <= 0.5 and nxy == 27          # 26 -> FFT-friendly 27
    nxy, nz = resolve_esm_grid(lat, 0.5, 40, 128)    # explicit: as given
    assert (nxy, nz) == (40, 128)


def test_explicit_grid_warns_only_when_clearly_coarse():
    lat = np.diag([12.0, 12.0, 30.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        resolve_esm_grid(lat, 0.5, 16, 120)            # dxy 1.5, dz 0.5 sigma
    with pytest.warns(UserWarning, match="n_grid_z = 100"):
        resolve_esm_grid(lat, 0.5, 16, 100)
    with pytest.warns(UserWarning, match="n_grid_xy = 15"):
        resolve_esm_grid(lat, 0.5, 15, 120)


def test_large_grid_warns_about_memory():
    with pytest.warns(UserWarning, match="GB"):
        resolve_esm_grid(np.diag([200.0, 200.0, 60.0]), 0.5)


@pytest.mark.slow
@pytest.mark.parametrize("Lz", [30.0, 60.0])
@pytest.mark.parametrize("sigma", [0.35, 0.5])
def test_auto_grid_is_within_0p1_mev_per_ion(Lz, sigma):
    """ADR-0069 gate (i): 0.13 / 0.19 meV per ion at dz = 0.25 sigma made
    the target 0.20 sigma (0.053 / 0.075 now)."""
    lat, pos, q = mgo_slab(Lz=Lz)
    c = ESMCoulomb("bc1", sigma)
    with contextlib.redirect_stdout(io.StringIO()):
        E = c.compute(lat, pos, ["X"] * len(q), q, need_stress=False)[0]
    nxy, nz = c.grid
    assert nz == math.ceil(Lz / (0.2 * sigma) - 1e-9)
    assert lat[0, 0] / nxy <= sigma
    assert abs(E - b10_energy(lat, pos, q, "bc1")) / len(q) < 1e-4


def _calc(lat):
    pos = np.array([[2.0, 2.0, -1.5], [3.0, 3.0, 1.5]])
    return ESMCalculator(lat, pos, ["Na", "Cl"], {"Na": 1.0, "Cl": -1.0},
                         sigma=0.5), pos


def test_grid_is_fixed_for_the_run_and_warns_once_when_stretched():
    lat = np.diag([10.0, 10.0, 20.0])
    c, pos = _calc(lat)
    grid = (c.n_grid_xy, c.n_grid_z)
    c(lat, pos, ["Na", "Cl"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c(np.diag([11.0, 11.0, 20.0]), pos, ["Na", "Cl"])     # within 1.25x
    assert (c.n_grid_xy, c.n_grid_z) == grid
    big = np.diag([13.0, 13.0, 20.0])                       # 1.3x
    with pytest.warns(UserWarning, match="kept for the run"):
        c(big, pos, ["Na", "Cl"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")                       # once only
        c(np.diag([13.5, 13.5, 20.0]), pos, ["Na", "Cl"])
    assert (c.n_grid_xy, c.n_grid_z) == grid


def test_a_new_lz_is_a_new_system():
    c, pos = _calc(np.diag([10.0, 10.0, 20.0]))
    c(np.diag([10.0, 10.0, 30.0]), pos, ["Na", "Cl"])
    assert c.n_grid_z == math.ceil(30.0 / 0.1 - 1e-9)


def test_each_force_function_owns_its_grid():
    """ADR-0069 Q10: two force functions with the same settings on two
    cells keep their own grids (the process-wide cache shared them)."""
    buck = {frozenset({"Na", "Cl"}): {"A": 1000.0, "rho": 0.3, "C": 0.0}}
    kw = dict(buck_params=buck, charges={"Na": 1.0, "Cl": -1.0}, r_cut=5.0,
              coulomb_method="esm", esm={"bc": "bc1", "sigma": 0.5})
    pos = np.array([[2.0, 2.0, -1.5], [3.0, 3.0, 1.5]])
    f1 = make_force_fn("buckingham", **kw)
    f2 = make_force_fn("buckingham", **kw)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        f1(np.diag([12.0, 12.0, 20.0]), pos, ["Na", "Cl"])
        f2(np.diag([24.0, 24.0, 40.0]), pos, ["Na", "Cl"])
    lines = [ln for ln in out.getvalue().splitlines() if "ESM grid" in ln]
    assert len(lines) == 2
    assert "n_grid_z = 200 (auto)" in lines[0]
    assert "n_grid_z = 400 (auto)" in lines[1]
