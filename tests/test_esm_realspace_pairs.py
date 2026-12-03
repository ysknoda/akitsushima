"""ESMCoulomb's real-space complement from the cell-list NeighbourList on
a cell open along z (ADR-0071), against the all-pairs construction it
replaced."""

import numpy as np
import pytest
from scipy.special import erfc

from akitsushima.engine.coulomb.esm import _ESM_EV_PER_E2_ANG as K
from akitsushima.engine.coulomb.esm import ESMCoulomb, _pairs_within


def _all_pairs_reference(lattice, pos, q, sigma):
    """The 0.4.0a20 implementation: every pair, then the 11 sigma cut."""
    r_real = 11.0 * sigma
    N = len(pos)
    ii, jj = np.triu_indices(N, k=1)
    d = pos[jj] - pos[ii]
    s = d @ np.linalg.inv(lattice)
    s[:, :2] -= np.round(s[:, :2])
    d = s @ lattice
    r = np.linalg.norm(d, axis=1)
    m = (r < r_real) & (r > 1e-12)
    ii, jj, d, r = ii[m], jj[m], d[m], r[m]
    qq = q[ii] * q[jj] * K
    a = 1.0 / (2.0 * sigma)
    e = qq * erfc(a * r) / r
    dedr = -qq * (
        erfc(a * r) / r**2 + 2.0 * a / np.sqrt(np.pi) * np.exp(-((a * r) ** 2)) / r
    )
    f = (dedr / r)[:, None] * d
    F = np.zeros((N, 3))
    np.add.at(F, ii, f)
    np.add.at(F, jj, -f)
    S = -np.einsum("ma,mb->ab", f, d) / abs(np.linalg.det(lattice))
    return float(e.sum()), F, 0.5 * (S + S.T)


def _slab(n=200, L=(14.0, 12.5), Lz=30.0, thick=8.0, angle=0.0, seed=0):
    rng = np.random.default_rng(seed)
    c, s = np.cos(angle), np.sin(angle)
    lat = np.array([[L[0] * c, L[0] * s, 0.0], [-L[1] * s, L[1] * c, 0.0], [0, 0, Lz]])
    frac = rng.uniform(-0.3, 1.3, (n, 2))  # some atoms outside the cell
    z = rng.uniform(-thick / 2, thick / 2, n)
    pos = frac @ lat[:2] + np.outer(z, [0, 0, 1.0])
    q = rng.choice([-1.0, 2.0, -2.0, 1.0], n)
    return lat, pos, q


@pytest.mark.parametrize("angle", [0.0, 0.7])
def test_same_pairs_and_results_as_all_pairs(angle):
    lat, pos, q = _slab(angle=angle)
    coul = ESMCoulomb("bc1", 0.5)
    coul.r_real = 11.0 * 0.5
    coul.sigma = 0.5
    E, F, S = coul._real_space(lat, pos, q)
    E0, F0, S0 = _all_pairs_reference(lat, pos, q, 0.5)
    assert E == pytest.approx(E0, abs=1e-10)
    np.testing.assert_allclose(F, F0, atol=1e-11)
    np.testing.assert_allclose(S, S0, atol=1e-13)


def test_real_space_forces_and_stress_are_derivatives():
    lat, pos, q = _slab(n=40, angle=0.3, seed=2)
    coul = ESMCoulomb("bc1", 0.5)
    coul.sigma, coul.r_real = 0.5, 5.5
    E, F, S = coul._real_space(lat, pos, q)
    h = 1e-5
    for i, a in ((0, 0), (7, 1), (13, 2)):
        p = pos.copy()
        p[i, a] += h
        ep = coul._real_space(lat, p, q)[0]
        p[i, a] -= 2 * h
        em = coul._real_space(lat, p, q)[0]
        assert F[i, a] == pytest.approx(-(ep - em) / (2 * h), abs=1e-6)
    V = abs(np.linalg.det(lat))
    for a, b in ((0, 0), (1, 1), (0, 1)):
        eps = np.zeros((3, 3))
        eps[a, b] = eps[b, a] = h
        ep = coul._real_space(lat @ (np.eye(3) + eps), pos @ (np.eye(3) + eps), q)[0]
        em = coul._real_space(lat @ (np.eye(3) - eps), pos @ (np.eye(3) - eps), q)[0]
        dE = (ep - em) / (2 * h) / (1 if a == b else 2)
        assert S[a, b] == pytest.approx(-dE / V, abs=1e-8)


def test_no_pairs_across_the_medium():
    """z is open: two ions near +Lz/2 and -Lz/2, 8 sigma apart through the
    periodic image along z, are not a pair."""
    lat = np.diag([20.0, 20.0, 20.0])
    pos = np.array([[5.0, 5.0, 8.0], [5.0, 5.0, -8.0]])
    ii, jj, _, _ = _pairs_within(lat, pos, 16.5 / 2)
    assert len(ii) == 0


@pytest.mark.slow
def test_memory_does_not_grow_as_n_squared():
    """2e4 ions: all pairs would hold 2e8 index pairs (several GB); the
    cell list holds only the pairs within reach."""
    import tracemalloc

    lat, pos, q = _slab(n=20000, L=(120.0, 120.0), thick=40.0, Lz=80.0, seed=5)
    coul = ESMCoulomb("bc1", 0.5)
    coul.sigma, coul.r_real = 0.5, 5.5
    tracemalloc.start()
    coul._real_space(lat, pos, q)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 1.0e9
