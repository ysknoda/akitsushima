"""ESM grid side (ADR-0072): the energy is a smooth function of the cell,
and the in-plane charge assignment."""

import contextlib
import io

import numpy as np
import pytest
from test_esm_paper_reference import mgo_slab

from akitsushima.engine.coulomb.esm import (
    ESMCalculator,
    ESMCoulomb,
    _bspline_weights,
)

pytestmark = pytest.mark.filterwarnings("ignore:ESM:UserWarning")


def _grid_side(lat, pos, q, bc="bc1", sigma=0.5, nxy=27, nz=300):
    """Energy and stress of ESMCoulomb without its real-space complement."""
    c = ESMCoulomb(bc, sigma, nxy, nz)
    with contextlib.redirect_stdout(io.StringIO()):
        E, F, S = c.compute(lat, pos, ["X"] * len(q), q)
    Er, Fr, Sr = c._real_space(lat, pos, q)
    return E - Er, F - Fr, S - Sr


@pytest.mark.parametrize("bc", ["bc1", "bc3"])
def test_stress_matches_a_small_strain_difference(bc):
    """|G| used to be rounded to 8 significant digits, so the energy moved
    in steps of ~2e-5 eV as the cell was strained: a strain difference with
    h = 1e-4 was off by 1.9e-5 eV/A^3 (|S| = 0.13)."""
    lat, pos, q = mgo_slab(n=3)
    _, _, S = _grid_side(lat, pos, q, bc)
    V = abs(np.linalg.det(lat))
    h = 1e-4
    for a in (0, 1):
        T = np.eye(3)
        T[a, a] += h
        ep = _grid_side(lat @ T, pos @ T, q, bc)[0]
        T[a, a] -= 2 * h
        em = _grid_side(lat @ T, pos @ T, q, bc)[0]
        assert S[a, a] == pytest.approx(-(ep - em) / (2 * h) / V, abs=1e-7)


# ---------------------------------------------------------------------------
#  B-spline in-plane assignment (ADR-0072)
# ---------------------------------------------------------------------------


def _exact(monkeypatch):
    """Swap the grid side back to the exact structure factor (the 0.4.0a21
    implementation, kept as the reference)."""

    def build(self, positions, charges, keep=True):
        n = self.n_grid_xy
        return ESMCalculator._charge_density_exact(
            positions, charges, n, n, self.n_grid_z, self._Lz, self._Lx,
            self._Ly, self.sigma, self._z_grid, self._GX, self._GY)

    def forces(self, positions, charges, V_Gz):
        n = self.n_grid_xy
        return self._forces_exact(positions, charges, V_Gz, n, n,
                                  self.n_grid_z, self._Lx, self._Ly,
                                  self._Lz, self._GX, self._GY)

    monkeypatch.setattr(ESMCalculator, "_build_charge_density_2d", build)
    monkeypatch.setattr(ESMCalculator, "_compute_forces", forces)


def _full(lat, pos, q, bc, sigma):
    c = ESMCoulomb(bc, sigma)
    with contextlib.redirect_stdout(io.StringIO()):
        return c.compute(lat, pos, ["X"] * len(q), q)


@pytest.mark.parametrize(
    "n, sigma, bc", [(3, 0.5, "bc1"), (3, 0.5, "bc3"), (6, "auto", "bc2")])
def test_matches_the_exact_structure_factor(monkeypatch, n, sigma, bc):
    """ADR-0072 gate: <= 1e-3 meV per ion, 1e-5 eV/A, 1e-6 eV/A^3 (measured
    1.6e-4 / 4.4e-6 / 1.3e-8 for 72 ions at sigma 0.5, 1.6e-6 / 9.4e-7 /
    1.3e-10 for 288 at auto sigma 1.03)."""
    lat, pos, q = mgo_slab(n=n)
    E, F, S = _full(lat, pos, q, bc, sigma)
    with monkeypatch.context() as mp:
        _exact(mp)
        E0, F0, S0 = _full(lat, pos, q, bc, sigma)
    assert abs(E - E0) / len(q) < 1e-6
    np.testing.assert_allclose(F, F0, atol=1e-5)
    np.testing.assert_allclose(S, S0, atol=1e-6)


@pytest.mark.parametrize("bc", ["bc1", "bc2", "bc3"])
def test_forces_are_energy_derivatives(bc):
    lat, pos, q = mgo_slab(n=3)
    _, F, _ = _grid_side(lat, pos, q, bc)
    h = 1e-4
    for i, a in ((0, 0), (5, 1), (17, 2), (40, 0)):
        p = pos.copy()
        p[i, a] += h
        ep = _grid_side(lat, p, q, bc)[0]
        p[i, a] -= 2 * h
        em = _grid_side(lat, p, q, bc)[0]
        assert F[i, a] == pytest.approx(-(ep - em) / (2 * h), abs=1e-6)


@pytest.mark.parametrize("p", [4, 6, 8])
def test_bspline_weights_partition_unity_and_derivative(p):
    rng = np.random.default_rng(0)
    u = rng.uniform(0.0, 50.0, 200)
    i0, w, dw = _bspline_weights(u, p)
    np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-14)
    np.testing.assert_allclose(dw.sum(axis=1), 0.0, atol=1e-13)
    # weights are those of the grid points i0 .. i0 + p - 1
    h = 1e-6
    ip, wp, _ = _bspline_weights(u + h, p)
    im, wm, _ = _bspline_weights(u - h, p)
    assert np.all(ip == i0) and np.all(im == i0)
    np.testing.assert_allclose(dw, (wp - wm) / (2 * h), atol=1e-8)
    # centred: the weighted mean of the grid points is u itself
    k = i0[:, None] + np.arange(p)[None, :]
    np.testing.assert_allclose((w * k).sum(axis=1), u, atol=1e-10)


def test_density_peaks_at_the_ion_and_its_planar_average_is_exact():
    lat = np.diag([6.0, 6.0, 12.0])
    c = ESMCalculator(lat, np.array([[1.03, 2.07, 0.5]]), ["X"],
                      charges=np.array([1.0]), bc="bc3", sigma=0.4,
                      n_grid_xy=64, n_grid_z=64)
    pos = np.array([[1.03, 2.07, 0.5]])
    rho = c._build_charge_density_2d(pos, np.array([1.0]))
    real = (64 * 64) * np.fft.ifft2(rho, axes=(0, 1)).real
    ix, iy, _ = np.unravel_index(np.argmax(real), real.shape)
    assert abs(ix * 6.0 / 64 - 1.03) < 6.0 / 64
    assert abs(iy * 6.0 / 64 - 2.07) < 6.0 / 64
    g, _ = c._z_gaussians(pos[:, 2])
    np.testing.assert_allclose(rho[0, 0].real * 36.0, g[0], atol=1e-14)


def test_z_chunks_do_not_change_the_result(monkeypatch):
    import akitsushima.engine.coulomb.esm as esm_mod

    lat, pos, q = mgo_slab(n=3)
    E, F, S = _grid_side(lat, pos, q, "bc3")
    monkeypatch.setattr(esm_mod, "_ASSIGN_CHUNK_POINTS", 2 * 54 * 54 + 5)
    E2, F2, S2 = _grid_side(lat, pos, q, "bc3")
    assert E2 == pytest.approx(E, abs=1e-10)
    np.testing.assert_allclose(F2, F, atol=1e-11)
    np.testing.assert_allclose(S2, S, atol=1e-13)


@pytest.mark.slow
def test_grid_side_memory_does_not_grow_as_n_times_grid():
    """2e4 ions, 70 x 70 G grid: the exact structure factor held several
    (N, Nxy^2) complex arrays (~1.6 GB each)."""
    import tracemalloc

    from test_esm_realspace_pairs import _slab

    N = 20000
    L = (N / 2.0) ** 0.5
    lat, pos, q = _slab(n=N, L=(L, L), thick=20.0, Lz=60.0, seed=1)
    q = q - q.mean()
    c = ESMCoulomb("bc1")
    c._real_space = lambda *a: (0.0, np.zeros((N, 3)), np.zeros((3, 3)))
    tracemalloc.start()
    with contextlib.redirect_stdout(io.StringIO()):
        c.compute(lat, pos, ["X"] * N, q)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 1.0e9
