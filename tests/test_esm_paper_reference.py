"""ESM against the closed-form Ewald sum of Otani & Sugino (ADR-0068).

The reference is Appendix B of M. Otani and O. Sugino, Phys. Rev. B 73,
115407 (2006), eqs. (B6)-(B10), written there for bc2 (metal | slab |
metal) and generalised here to bc1 and bc3 with the same Gaussian split:

    E = E_R + E_G - K sum_i q_i^2 eta / sqrt(pi)
    E_R = (K/2) sum'_{i, j, lateral images} q_i q_j erfc(eta r) / r      (B9)
    E_G = K sum_{G != 0} sum_ij q_i q_j / (2 S0) cos(G.r_ij) [F1 + F2]
        + K sum_ij (pi q_i q_j / S0) g0(tau_i, tau_j)

F1 is (B7) (bare Coulomb, Gaussian against point), F2 the image part of
the Green function between point charges ((B8) for bc2, -(2 pi / G)
exp(-G (2 z1 - tau_i - tau_j)) for bc3, none for bc1), and g0 the G = 0
term: (B6) for bc2, and for bc1 / bc3 the same smoothing of the 1-D Green
functions -2 pi |z - z'| and 4 pi (z1 - max(z, z')).  The electrode sits at
z1 = Lz/2.  Nothing is sampled on a z grid, so the result is exact up to
the G and image cut-offs (independent of eta to 1e-14 eV).

Before ADR-0068 the grid energies were off by 17 meV per ion (MgO, n_grid_z
512, a constant ~ q^2 from the Gaussians' own cusp term) and, for a
charged cell under bc2 / bc3, by up to 68 meV from the G = 0 gauge; now by
< 0.01 meV per ion.
"""

import numpy as np
import pytest
from scipy.special import erf, erfc

from akitsushima.constants import K_E
from akitsushima.engine.coulomb.esm import ESMCalculator, ESMCoulomb

pytestmark = pytest.mark.filterwarnings("ignore:ESMCalculator. bc=:UserWarning")


def b10_energy(lat, pos, q, bc, eta=0.9, gmax=12.0):
    """Point-charge ESM energy [eV] from Appendix B (see module docstring);
    orthorhombic cell, slab centred at z = 0."""
    pos = np.asarray(pos, float)
    q = np.asarray(q, float)
    Lx, Ly, Lz = lat[0, 0], lat[1, 1], lat[2, 2]
    z1, S0 = 0.5 * Lz, Lx * Ly
    rcut = 6.0 / eta
    # real space, bare Coulomb only (B9), lateral images
    nx, ny = int(np.ceil(rcut / Lx)) + 1, int(np.ceil(rcut / Ly)) + 1
    sh = np.array(
        [[a * Lx, b * Ly, 0.0] for a in range(-nx, nx + 1) for b in range(-ny, ny + 1)]
    )
    d = pos[None, :, None, :] - pos[:, None, None, :] + sh[None, None, :, :]
    r = np.linalg.norm(d, axis=-1)
    qq = (q[:, None] * q[None, :])[:, :, None] * np.ones(len(sh))
    m = (r > 1e-12) & (r < rcut)
    E_R = 0.5 * np.sum(qq[m] * erfc(eta * r[m]) / r[m])
    E_self = -np.sum(q**2) * eta / np.sqrt(np.pi)
    # reciprocal space
    mx, my = int(gmax * Lx / (2 * np.pi)) + 1, int(gmax * Ly / (2 * np.pi)) + 1
    gx = 2 * np.pi * np.arange(-mx, mx + 1) / Lx
    gy = 2 * np.pi * np.arange(-my, my + 1) / Ly
    GX, GY = (a.ravel() for a in np.meshgrid(gx, gy, indexing="ij"))
    G = np.hypot(GX, GY)
    keep = (G > 1e-12) & (G <= gmax)
    GX, GY, G = GX[keep], GY[keep], G[keep]
    ii, jj = (
        a.ravel()
        for a in np.meshgrid(np.arange(len(q)), np.arange(len(q)), indexing="ij")
    )
    E_G = 0.0
    for k in range(0, len(ii), 256):
        i, j = ii[k : k + 256], jj[k : k + 256]
        dxy = pos[i, :2] - pos[j, :2]
        tau = (pos[i, 2] - pos[j, 2])[:, None]
        ts = (pos[i, 2] + pos[j, 2])[:, None]
        ph = np.cos(np.outer(dxy[:, 0], GX) + np.outer(dxy[:, 1], GY))
        F1 = (
            np.pi
            / G
            * (
                np.exp(-G * tau) * erfc(G / (2 * eta) - eta * tau)
                + np.exp(G * tau) * erfc(G / (2 * eta) + eta * tau)
            )
        )
        if bc == "bc1":
            F2 = 0.0
        elif bc == "bc3":
            F2 = -2 * np.pi / G * np.exp(-G * (2 * z1 - ts))
        else:
            F2 = (
                2
                * np.pi
                / G
                * (np.exp(-2 * G * z1) * np.cosh(G * tau) - np.cosh(G * ts))
                / np.sinh(2 * G * z1)
            )
        w = q[i] * q[j]
        E_G += np.sum(w / (2 * S0) * np.sum(ph * (F1 + F2), axis=1))
        t, s_ = tau[:, 0], ts[:, 0]
        sm = -t * erf(eta * t) - np.exp(-((eta * t) ** 2)) / (eta * np.sqrt(np.pi))
        if bc == "bc1":
            g0 = sm
        elif bc == "bc3":
            g0 = 2 * z1 - s_ + sm
        else:
            g0 = z1 - pos[i, 2] * pos[j, 2] / z1 + sm
        E_G += np.sum(np.pi * w / S0 * g0)
    return K_E * (E_R + E_self + E_G)


def mgo_slab(n=3, a=4.21, Lz=30.0, seed=1):
    """Two-layer MgO(001) slab centred at z = 0, positions jittered."""
    pos, q = [], []
    for iz, z in enumerate((-a / 4, a / 4)):
        for i in range(n):
            for j in range(n):
                for fx, fy, s in ((0, 0, 2), (0.5, 0.5, 2), (0.5, 0, -2), (0, 0.5, -2)):
                    pos.append([(i + fx) * a, (j + fy) * a, z])
                    q.append(-s if iz else s)
    pos = np.array(pos) + np.random.default_rng(seed).normal(0, 0.05, (len(q), 3))
    return np.diag([n * a, n * a, Lz]), pos, np.array(q, float)


LAT = np.diag([16.0, 16.0, 32.0])
PAIR = np.array([[8.0, 8.0, -1.5], [8.0, 8.0, 1.5]])


def _esm_energy(lat, pos, q, bc, nz=512, nxy=32):
    return ESMCoulomb(bc, 0.5, nxy, nz).compute(
        lat, pos, ["X"] * len(q), q, need_stress=False
    )[0]


def test_reference_does_not_depend_on_eta():
    for bc in ("bc1", "bc2", "bc3"):
        a = b10_energy(LAT, PAIR, [1.0, -1.0], bc, eta=0.9)
        b = b10_energy(LAT, PAIR, [1.0, -1.0], bc, eta=0.7, gmax=14.0)
        assert abs(a - b) < 1e-10


@pytest.mark.parametrize("bc", ["bc1", "bc2", "bc3"])
def test_neutral_pair_matches_appendix_b(bc):
    q = np.array([1.0, -1.0])
    E = _esm_energy(LAT, PAIR, q, bc)
    assert abs(E - b10_energy(LAT, PAIR, q, bc)) / 2 < 1e-4


@pytest.mark.parametrize("bc", ["bc2", "bc3"])
@pytest.mark.parametrize("charge", [1.0, 2.0])
def test_charged_cell_matches_appendix_b(bc, charge):
    """B1: the G = 0 gauge sat at the grid point Lz/2 - dz, not at the
    electrode -- -68 / -39 / -21 meV for +2 at n_grid_z 512 / 1024 / 2048."""
    pos = np.array([[8.0, 8.0, 2.0]])
    q = np.array([charge])
    E = _esm_energy(LAT, pos, q, bc, nz=512)
    assert abs(E - b10_energy(LAT, pos, q, bc)) < 1e-4


@pytest.mark.slow
@pytest.mark.parametrize("bc", ["bc1", "bc2", "bc3"])
def test_mgo_slab_matches_appendix_b(bc):
    """B2: 17.5 meV per ion before ADR-0068 (the cusp of exp(-G |z - z'|)
    on the z grid, mostly each ion's own term)."""
    lat, pos, q = mgo_slab()
    E = _esm_energy(lat, pos, q, bc)
    assert abs(E - b10_energy(lat, pos, q, bc)) / len(q) < 1e-4


@pytest.mark.slow
def test_mgo_forces_match_appendix_b():
    """Forces against central differences of the reference: 0.5-4.7
    meV/A before ADR-0068, ~3e-6 eV/A now."""
    lat, pos, q = mgo_slab()
    F = ESMCoulomb("bc1", 0.5, 32, 512).compute(
        lat, pos, ["X"] * len(q), q, need_stress=False
    )[1]
    h = 1e-4
    for i in (0, 40):
        for a in (0, 2):
            p = pos.copy()
            p[i, a] += h
            ep = b10_energy(lat, p, q, "bc1")
            p[i, a] -= 2 * h
            em = b10_energy(lat, p, q, "bc1")
            assert abs(F[i, a] + (ep - em) / (2 * h)) < 2e-5


@pytest.mark.slow
@pytest.mark.parametrize("bc", ["bc2", "bc3"])
def test_gcmc_insertion_energy_matches_appendix_b(bc):
    """An Mg2+ inserted above the slab with the same ESMCoulomb (the GCMC
    path: the charge array changes and the calculator is rebuilt): the
    insertion energy within 0.1 meV of the reference."""
    lat, pos, q = mgo_slab()
    coul = ESMCoulomb(bc, 0.5, 32, 512)
    E0 = coul.compute(lat, pos, ["X"] * len(q), q, need_stress=False)[0]
    pos1 = np.vstack([pos, [3.0, 4.0, 5.0]])
    q1 = np.append(q, 2.0)
    E1 = coul.compute(lat, pos1, ["X"] * len(q1), q1, need_stress=False)[0]
    ref = b10_energy(lat, pos1, q1, bc) - b10_energy(lat, pos, q, bc)
    assert abs((E1 - E0) - ref) < 1e-4


def test_bc1_refuses_a_net_charge():
    """Otani & Sugino p. 4: bc1 holds for neutral systems only (was a
    warning)."""
    calc = ESMCalculator(
        LAT, PAIR, ["Na", "Na"], {"Na": 1.0}, bc="bc1", n_grid_xy=16, n_grid_z=64
    )
    with pytest.raises(ValueError, match="neutral"):
        calc(LAT, PAIR, ["Na", "Na"])


def _calc(bc, pos, field=0.0):
    c = ESMCalculator(
        LAT,
        pos,
        ["Na", "Cl"],
        {"Na": 1.0, "Cl": -1.0},
        bc=bc,
        sigma=0.5,
        n_grid_xy=16,
        n_grid_z=256,
        external_field=field,
    )
    c(LAT, pos, ["Na", "Cl"])
    return c


def test_bc1_vacuum_levels_differ_by_the_dipole_step():
    """No dipole correction under bc1 (paper p. 4): the two vacuum levels
    are -/+ 2 pi K p / A, and the profile is flat at both ends."""
    c = _calc("bc1", PAIR)
    v_l, v_r = c.vacuum_levels()
    p = 1.0 * (-1.5) + (-1.0) * 1.5  # sum q z: Na (+1) at -1.5, Cl (-1) at +1.5
    step = 4.0 * np.pi * K_E * p / (16.0 * 16.0)
    assert v_r - v_l == pytest.approx(step, abs=1e-10)
    assert v_l + v_r == pytest.approx(0.0, abs=1e-10)
    _, V = c.get_potential_profile()
    assert V[0] == pytest.approx(v_l, abs=1e-9)
    assert V[-1] == pytest.approx(v_r, abs=1e-6)


@pytest.mark.parametrize("bc,field", [("bc2", 0.0), ("bc2", 0.1), ("bc3", 0.0)])
def test_electrode_potentials(bc, field):
    c = _calc(bc, PAIR, field)
    v_l, v_r = c.vacuum_levels()
    if bc == "bc2":
        assert v_l == pytest.approx(+field * 16.0, abs=1e-10)
        assert v_r == pytest.approx(-field * 16.0, abs=1e-10)
    else:
        assert v_r == pytest.approx(0.0, abs=1e-10)
        _, V = c.get_potential_profile()
        assert V[0] == pytest.approx(v_l, abs=1e-9)  # flat vacuum side


def test_macroscopic_average_does_not_wrap_across_the_medium():
    """The FFT convolution wrapped -Lz/2 onto +Lz/2, mixing the two vacuum
    levels of a dipolar slab; with edge padding the ends keep them."""
    c = _calc("bc1", PAIR)
    v_l, v_r = c.vacuum_levels()
    _, Vm = c.macroscopic_average(lambda_avg=2.0)
    assert Vm[0] == pytest.approx(v_l, abs=1e-6)
    assert Vm[-1] == pytest.approx(v_r, abs=1e-6)


def test_removed_helpers_are_gone():
    c = _calc("bc1", PAIR)
    assert not hasattr(c, "work_function")
    assert not hasattr(c, "surface_dipole_correction")


def test_cusp_coefficient_series_and_derivative():
    c = ESMCalculator(
        LAT,
        PAIR,
        ["Na", "Cl"],
        {"Na": 1.0, "Cl": -1.0},
        bc="bc1",
        n_grid_xy=16,
        n_grid_z=256,
    )
    dz = c._dz
    k = np.array([0.999e-2, 1.001e-2]) / dz  # either side of the switch
    C, dC = c._cusp_coeff(k)
    assert C[1] / C[0] == pytest.approx(k[1] / k[0], rel=1e-5)
    kk = np.array([0.05, 0.5, 3.0, 9.0])
    C, dC = c._cusp_coeff(kk)
    h = 1e-6
    Cp, _ = c._cusp_coeff(kk + h)
    Cm, _ = c._cusp_coeff(kk - h)
    np.testing.assert_allclose(dC, (Cp - Cm) / (2 * h), rtol=1e-6)
    # constant density: grid sum of exp(-G |u|) = dz coth(G dz / 2) exactly
    g = 0.5
    m = np.arange(-4000, 4001)
    s = dz * np.sum(np.exp(-g * dz * np.abs(m)))
    assert s - 2.0 / g == pytest.approx(c._cusp_coeff(np.array([g]))[0][0], rel=1e-9)
