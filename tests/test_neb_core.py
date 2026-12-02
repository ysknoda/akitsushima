"""NEB core ported from yamatsumi (ADR-0062, ADR-0063).

* Equivalence with yamatsumi (imported with ``pytest.importorskip``; not a
  dependency): kernels on the same arrays, one step of every stepper, and
  a Muller-Brown path step by step against a loop driven by yamatsumi's
  own functions.
* Physics: the exact Muller-Brown saddle, equal image spacing on a flat
  surface, unwrapped chains, frozen atoms, endpoint checks, climbing-image
  activation and reset.
"""

import numpy as np
import pytest

from akitsushima.solvers.neb import (
    ImageOptimiserState,
    NEBChain,
    NEBOptimiser,
    check_endpoint_consistency,
    neb_image_force,
    step_fire,
    step_quickmin,
    step_sd,
    tangent_vector,
    unwrap_against,
)

# ---------------------------------------------------------------------------
# Muller-Brown surface (Muller & Brown, Theor. Chim. Acta 53, 75 (1979)),
# divided by 20 as in yamatsumi's mock VASP (tests/fixtures/mock_vasp.py),
# on one atom whose (x, y) is the surface coordinate; z is frozen.
# ---------------------------------------------------------------------------

_MB_A = np.array([-200.0, -100.0, -170.0, 15.0])
_MB_a = np.array([-1.0, -1.0, -6.5, 0.7])
_MB_b = np.array([0.0, 0.0, 11.0, 0.6])
_MB_c = np.array([-10.0, -10.0, -6.5, 0.7])
_MB_x0 = np.array([1.0, 0.0, -0.5, -1.0])
_MB_y0 = np.array([0.0, 0.5, 1.5, 1.0])
_MB_SCALE = 20.0
MB_BOX = 20.0
MB_MIN3 = (-0.050011, 0.466694)  # yamatsumi examples/muller_brown_demo
MB_MIN2 = (0.623499, 0.028038)


def mb_energy_grad(x, y):
    dx, dy = x - _MB_x0, y - _MB_y0
    terms = _MB_A * np.exp(_MB_a * dx**2 + _MB_b * dx * dy + _MB_c * dy**2)
    v = np.sum(terms)
    gx = np.sum(terms * (2.0 * _MB_a * dx + _MB_b * dy))
    gy = np.sum(terms * (_MB_b * dx + 2.0 * _MB_c * dy))
    return v / _MB_SCALE, gx / _MB_SCALE, gy / _MB_SCALE


def mb_force_fn(lattice, positions, atom_types, neigh_list=None, need_stress=True):
    # The chain hands over coordinates wrapped into the cell; the surface is
    # centred on the origin, so take the minimum image of the origin.
    p = positions[0] - MB_BOX * np.round(positions[0] / MB_BOX)
    e, gx, gy = mb_energy_grad(p[0], p[1])
    return e, np.array([[-gx, -gy, 0.0]]), (np.zeros((3, 3)) if need_stress else None)


def mb_saddle(x=0.2, y=0.3):
    """Newton iteration on the analytic gradient (Hessian by central
    differences of the analytic gradient)."""
    z = np.array([x, y], dtype=float)
    h = 1e-6
    for _ in range(50):
        _, gx, gy = mb_energy_grad(*z)
        g = np.array([gx, gy])
        H = np.zeros((2, 2))
        for j in range(2):
            e = np.zeros(2)
            e[j] = h
            _, ax, ay = mb_energy_grad(*(z + e))
            _, bx, by = mb_energy_grad(*(z - e))
            H[:, j] = (np.array([ax, ay]) - np.array([bx, by])) / (2 * h)
        z = z - np.linalg.solve(H, g)
        if np.linalg.norm(g) < 1e-13:
            break
    return z, mb_energy_grad(*z)[0]


def _mb_endpoints():
    lat = np.eye(3) * MB_BOX
    a = np.array([[MB_MIN3[0], MB_MIN3[1], 10.0]])
    b = np.array([[MB_MIN2[0], MB_MIN2[1], 10.0]])
    fix = np.array([[False, False, True]])
    return lat, a, b, fix


# ===========================================================================
# Equivalence with yamatsumi
# ===========================================================================


def _yam():
    return pytest.importorskip("yamatsumi")


@pytest.mark.parametrize(
    "energies",
    [
        (0.0, 1.0, 2.0),
        (2.0, 1.0, 0.0),
        (0.0, 2.0, 1.0),
        (1.0, 2.0, 0.0),
        (1.0, 0.0, 2.0),
        (2.0, 0.0, 1.0),
        (1.0, 1.0, 1.0),
        (0.0, 1.0, 1.0),
    ],
)
def test_tangent_and_neb_force_match_yamatsumi(energies):
    _yam()
    from yamatsumi.neb_forces import _neb_force_kernel, _tangent_kernel

    rng = np.random.default_rng(7)
    dRp, dRm, F = rng.normal(size=(3, 12))
    t_ak = tangent_vector(dRp, dRm, *energies)
    t_ya = _tangent_kernel(dRp, dRm, *energies)
    np.testing.assert_allclose(t_ak, t_ya, rtol=0, atol=1e-12)
    assert np.linalg.norm(t_ak) == pytest.approx(1.0, abs=1e-12)
    for is_ci in (False, True):
        np.testing.assert_allclose(
            neb_image_force(F, t_ak, dRp, dRm, 5.0, is_ci),
            _neb_force_kernel(F, t_ya, dRp, dRm, 5.0, is_ci),
            rtol=0,
            atol=1e-12,
        )


def _yam_poscar(lat, cart, free):
    from yamatsumi.poscar import Poscar

    frac = cart @ np.linalg.inv(lat)
    return Poscar(
        comment="t",
        scale=1.0,
        lattice=lat,
        species=["X"],
        counts=[len(cart)],
        coord_type="Direct",
        positions=frac,
        selective_dynamics=free.copy(),
    )


@pytest.mark.parametrize("opt", ["sd", "quickmin", "fire"])
@pytest.mark.parametrize("big", [False, True])
def test_one_step_matches_yamatsumi(opt, big):
    """One step of each stepper, from a state with a velocity and a few
    positive-power steps, on a skewed cell with one atom partly frozen.
    ``big`` forces trigger the step-size cap."""
    _yam()
    from yamatsumi.optimizers import OptimizerState, update_all_images

    rng = np.random.default_rng(3)
    lat = np.array([[5.0, 0.0, 0.0], [1.2, 4.6, 0.0], [0.4, -0.7, 6.1]])
    cart = rng.uniform(0.0, 4.0, size=(4, 3))
    free = np.ones((4, 3), dtype=bool)
    free[2, 1] = False
    free[3] = False
    force = rng.normal(size=(4, 3)) * (20.0 if big else 0.3)
    vel = rng.normal(size=(4, 3)) * 0.2
    vel = vel + 0.5 * force  # mostly downhill: P > 0
    kw = dict(
        dt0=0.1,
        dt_max=1.0,
        n_min=2,
        f_inc=1.1,
        f_dec=0.5,
        alpha0=0.1,
        f_alpha=0.99,
        sd_alpha=0.01,
        quickmin_dt=0.1,
    )

    ya = OptimizerState(4, **kw)
    ak = ImageOptimiserState(4, **kw)
    for st in (ya, ak):
        st.velocity = vel.copy()
        st.n_pos = 4
        st.dt = 0.3
        st.alpha = 0.08

    end = _yam_poscar(lat, cart, free)
    new_ya = update_all_images(
        [end, _yam_poscar(lat, cart, free), end], [force], [ya], opt, 0.05
    )[0]
    stepper = {"sd": step_sd, "quickmin": step_quickmin, "fire": step_fire}[opt]
    new_ak = stepper(cart.copy(), force, free.astype(float), ak, 0.05)

    np.testing.assert_allclose(new_ak, new_ya.positions @ lat, rtol=0, atol=1e-12)
    np.testing.assert_allclose(ak.velocity, ya.velocity, rtol=0, atol=1e-12)
    assert (ak.dt, ak.alpha, ak.n_pos) == pytest.approx((ya.dt, ya.alpha, ya.n_pos))
    assert np.all(new_ak[3] == cart[3]) and new_ak[2, 1] == cart[2, 1]


def _yamatsumi_mb_path(n_steps, optimizer, ci_start_iter, n_images, k=5.0, step=0.05):
    """The Muller-Brown NEB iterated with yamatsumi's own functions."""
    from yamatsumi.interpolate import interpolate_images

    lat, a, b, fix = _mb_endpoints()
    free = ~fix
    images = interpolate_images(
        _yam_poscar(lat, a, free), _yam_poscar(lat, b, free), n_images
    )
    return _yamatsumi_path(
        images, lat, mb_force_fn, n_steps, optimizer, ci_start_iter, k, step
    )


def _yamatsumi_path(
    images, lat, force_fn, n_steps, optimizer, ci_start_iter, k=5.0, step=0.05
):
    """A NEB iterated with yamatsumi's own functions, in the order of its
    neb_phase loop, without disk I/O.  Returns the Cartesian intermediate
    positions at every iteration (before its update)."""
    from yamatsumi.neb_forces import compute_neb_forces
    from yamatsumi.optimizers import OptimizerState, update_all_images
    from yamatsumi.phases.common import climbing_index

    n_images = len(images) - 2
    states = [OptimizerState(1, dt0=0.1, dt_max=1.0) for _ in range(n_images)]
    prev_ci, out = None, []
    for it in range(1, n_steps + 1):
        cart = [p.positions @ lat for p in images]
        ef = [force_fn(lat, c, ["X"]) for c in cart]
        energies = [e for e, _, _ in ef]
        forces = [f for _, f, _ in ef]
        ci = climbing_index(energies)
        ci_active = it >= ci_start_iter
        if ci_active and prev_ci is not None and ci != prev_ci:
            for old in (prev_ci, ci):
                states[old - 1].full_reset()
        if ci_active:
            prev_ci = ci
        neb_f, _ = compute_neb_forces(
            images, forces, energies, k, ci if ci_active else -1
        )
        out.append(np.array([c for c in cart[1:-1]]))
        images = (
            [images[0]]
            + update_all_images(images, neb_f, states, optimizer, step)
            + [images[-1]]
        )
    return out


@pytest.mark.parametrize(
    "optimizer,ci_start_step", [("fire", 0), ("fire", 5), ("quickmin", 0), ("sd", 3)]
)
def test_muller_brown_path_matches_yamatsumi_step_by_step(
    tmp_path, optimizer, ci_start_step
):
    """Same path at every step for 80 steps (ADR-0062 decision 25).  The
    convergence criteria differ by definition, so the comparison runs a
    fixed number of steps; akitsushima's step j is yamatsumi's iteration
    j + 1 (ci_start_step 0 = ci_start_iter 1)."""
    _yam()
    n_steps, n_img = 80, 5
    ref = _yamatsumi_mb_path(n_steps, optimizer, ci_start_step + 1, n_img)

    lat, a, b, fix = _mb_endpoints()
    chain = NEBChain.linear_interpolation(
        a,
        b,
        lat,
        ["X"],
        mb_force_fn,
        n_images=n_img,
        k_spring=5.0,
        r_cut=1.0,
        fix_atoms=fix,
    )
    seen = []
    orig = chain.evaluate

    def recording(ci_active=None):
        seen.append(np.array([p.copy() for p in chain.images[1:-1]]))
        return orig(ci_active)

    chain.evaluate = recording
    NEBOptimiser(
        chain,
        fmax=1e-12,
        max_steps=n_steps - 1,
        verbose=False,
        output_dir=str(tmp_path),
        optimizer=optimizer,
        step_size=0.05,
        ci_start_step=ci_start_step,
    ).run()
    assert len(seen) == n_steps
    for j, (got, want) in enumerate(zip(seen, ref)):
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-10, err_msg=f"step {j}")
    # The path really moved, so the comparison is not vacuous.
    assert np.max(np.abs(seen[-1] - seen[0])) > 0.05


# ===========================================================================
# Physics and behaviour
# ===========================================================================


@pytest.mark.parametrize("optimizer", ["fire_global", "fire", "quickmin"])
def test_muller_brown_climbing_image_reaches_exact_saddle(tmp_path, optimizer):
    lat, a, b, fix = _mb_endpoints()
    (xs, ys), es = mb_saddle()
    chain = NEBChain.linear_interpolation(
        a,
        b,
        lat,
        ["X"],
        mb_force_fn,
        n_images=5,
        k_spring=5.0,
        r_cut=1.0,
        fix_atoms=fix,
    )
    res = NEBOptimiser(
        chain,
        fmax=1e-6,
        max_steps=5000,
        verbose=False,
        output_dir=str(tmp_path),
        optimizer=optimizer,
        step_size=0.05,
    ).run()
    assert res["converged"] and res["ci_active"]
    ts = res["climbing_image_pos"][0]
    assert ts[0] == pytest.approx(xs, abs=1e-4)
    assert ts[1] == pytest.approx(ys, abs=1e-4)
    e0 = mb_energy_grad(*MB_MIN3)[0]
    assert res["activation_energy"] == pytest.approx(es - e0, abs=1e-8)
    assert ts[2] == 10.0  # frozen z never moved


def _flat_force_fn(lattice, positions, atom_types, neigh_list=None, need_stress=True):
    return 0.0, np.zeros_like(positions), (np.zeros((3, 3)) if need_stress else None)


def test_spring_force_equalises_image_spacing(tmp_path):
    """On a flat surface only the spring acts: k(|dR+| - |dR-|) drives the
    images to equal 3N-dimensional spacing (ADR-0062 decision 7)."""
    lat = np.eye(3) * 30.0
    a = np.array([[1.0, 1.0, 1.0], [5.0, 5.0, 5.0]])
    b = a + np.array([[3.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    images = [a, a + 0.1 * (b - a), a + 0.2 * (b - a), a + 0.9 * (b - a), b]
    chain = NEBChain(
        images, lat, ["X", "X"], _flat_force_fn, k_spring=5.0, climbing=False, r_cut=1.0
    )
    res = NEBOptimiser(
        chain,
        fmax=1e-8,
        max_steps=3000,
        verbose=False,
        output_dir=str(tmp_path),
        optimizer="fire",
    ).run()
    assert res["converged"]
    d = [np.linalg.norm(chain.images[k + 1] - chain.images[k]) for k in range(4)]
    np.testing.assert_allclose(d, np.full(4, np.linalg.norm(b - a) / 4), rtol=1e-6)


def test_unwrap_against_moves_only_atoms_that_crossed():
    lat = np.array([[10.0, 0.0, 0.0], [2.0, 9.0, 0.0], [0.0, 0.0, 8.0]])
    ref = np.array([[0.1, 0.1, 0.1], [5.0, 5.0, 4.0]])
    pos = ref.copy()
    pos[0] += np.array([-0.3, 0.0, 0.0]) + lat[0]  # crossed, came back wrapped
    pos[1] += np.array([0.2, 0.1, 0.0])
    out, moved = unwrap_against(ref, pos, lat)
    assert moved == [0]
    np.testing.assert_allclose(out[0], ref[0] + [-0.3, 0.0, 0.0], atol=1e-12)
    assert np.all(out[1] == pos[1])


def test_chain_keeps_unwrapped_coordinates_across_the_cell_face(tmp_path):
    """A final endpoint written wrapped (as relax / VASP write it) is
    unwrapped, the chain never folds images back, and the force function
    only ever sees wrapped coordinates (ADR-0062 decision 8)."""
    lat = np.eye(3) * 10.0
    seen = []

    def fn(lattice, positions, atom_types, neigh_list=None, need_stress=True):
        frac = positions @ np.linalg.inv(lattice)
        seen.append(bool(np.all((frac >= 0.0) & (frac < 1.0))))
        # harmonic wells along x around 0.2 and -0.2 (= 9.8), barrier at 0
        x = positions[0, 0] - 10.0 * np.round(positions[0, 0] / 10.0)
        e = (x * x - 0.04) ** 2
        f = np.zeros_like(positions)
        f[0, 0] = -4.0 * x * (x * x - 0.04)
        return e, f, (np.zeros((3, 3)) if need_stress else None)

    a = np.array([[0.2, 5.0, 5.0]])
    b = np.array([[9.8, 5.0, 5.0]])  # = -0.2, wrapped
    chain = NEBChain.linear_interpolation(a, b, lat, ["X"], fn, n_images=4, r_cut=1.0)
    assert chain.unwrapped_atoms == [(5, [0])]
    assert chain.images[-1][0, 0] == pytest.approx(-0.2)
    res = NEBOptimiser(
        chain,
        fmax=1e-6,
        max_steps=2000,
        verbose=False,
        output_dir=str(tmp_path),
        optimizer="fire",
    ).run()
    assert res["converged"] and all(seen)
    xs = [p[0, 0] for p in chain.images]
    assert min(xs) < 0.0  # images on the negative side stay there
    assert np.all(np.diff(xs) < 0.0)  # a continuous path, no lattice jump
    s, _ = chain.reaction_path()
    assert s[-1] == pytest.approx(0.4, abs=1e-3)


def test_frozen_atoms_never_move_and_do_not_enter_residuals(tmp_path):
    lat, a, b, fix = _mb_endpoints()
    a2 = np.vstack([a, [[3.0, 3.0, 3.0]]])
    b2 = np.vstack([b, [[3.0, 3.0, 3.0]]])
    fix2 = np.vstack([fix, [[True, True, True]]])

    def fn(lattice, positions, atom_types, neigh_list=None, need_stress=True):
        e, f, s = mb_force_fn(lattice, positions[:1], atom_types)
        big = np.array([[50.0, -50.0, 50.0]])  # a large force on the frozen atom
        return e, np.vstack([f, big]), (np.zeros((3, 3)) if need_stress else None)

    chain = NEBChain.linear_interpolation(
        a2, b2, lat, ["X", "Y"], fn, n_images=3, r_cut=1.0, fix_atoms=fix2
    )
    res = NEBOptimiser(
        chain,
        fmax=1e-4,
        max_steps=3000,
        verbose=False,
        output_dir=str(tmp_path),
        optimizer="fire_global",
    ).run()
    assert res["converged"]
    for p in chain.images:
        assert np.all(p[1] == [3.0, 3.0, 3.0])
        assert p[0, 2] == 10.0
    assert np.all(chain.neb_forces[:, 1] == 0.0)


def _struct(lat, n, fix=None, types=None):
    return {
        "lattice": lat,
        "atom_types": types or ["X"] * n,
        "fix_atoms": np.zeros((n, 3), bool) if fix is None else fix,
    }


def test_endpoint_checks():
    lat = np.eye(3) * 10.0
    check_endpoint_consistency([_struct(lat, 2), _struct(lat, 2)])
    with pytest.raises(ValueError, match="atom count"):
        check_endpoint_consistency([_struct(lat, 2), _struct(lat, 3)])
    with pytest.raises(ValueError, match="species order"):
        check_endpoint_consistency(
            [_struct(lat, 2, types=["A", "B"]), _struct(lat, 2, types=["B", "A"])]
        )
    with pytest.raises(ValueError, match="lattice"):
        check_endpoint_consistency([_struct(lat, 2), _struct(lat * 1.001, 2)])
    fix = np.zeros((2, 3), bool)
    fix[1, 2] = True
    with pytest.raises(ValueError, match="only one"):
        check_endpoint_consistency([_struct(lat, 2, fix=fix), _struct(lat, 2)])
    fix_b = np.zeros((2, 3), bool)
    fix_b[1, 1] = True
    with pytest.raises(ValueError, match="fix_atoms mismatch at atom 2"):
        check_endpoint_consistency(
            [_struct(lat, 2, fix=fix), _struct(lat, 2, fix=fix_b)]
        )


def test_climbing_starts_at_ci_start_step(tmp_path):
    """Before ci_start_step no image climbs and every image is held to
    fmax; the log marks the step at which climbing begins."""
    lat, a, b, fix = _mb_endpoints()
    chain = NEBChain.linear_interpolation(
        a, b, lat, ["X"], mb_force_fn, n_images=5, r_cut=1.0, fix_atoms=fix
    )
    flags = []
    orig = chain.evaluate

    def rec(ci_active=None):
        flags.append(ci_active)
        return orig(ci_active)

    chain.evaluate = rec
    NEBOptimiser(
        chain,
        fmax=1e-12,
        max_steps=10,
        verbose=False,
        output_dir=str(tmp_path),
        optimizer="fire",
        ci_start_step=4,
    ).run()
    assert flags == [False] * 4 + [True] * 7
    climb_col = [
        ln.split()[5]
        for ln in (tmp_path / "neb.log").read_text().splitlines()
        if ln.strip() and ln.split()[0].isdigit()
    ]
    assert climb_col[:4] == ["F"] * 4 and set(climb_col[4:]) == {"T"}


def test_convergence_uses_component_maxima_and_two_tolerances(tmp_path):
    lat, a, b, fix = _mb_endpoints()
    chain = NEBChain.linear_interpolation(
        a, b, lat, ["X"], mb_force_fn, n_images=3, r_cut=1.0, fix_atoms=fix
    )
    chain.evaluate(True)
    f_ci, f_path = chain.residuals()
    comp = np.max(np.abs(chain.neb_forces), axis=(1, 2))
    ci = chain.climbing_image_index
    assert f_ci == comp[ci]
    assert f_path == max(c for j, c in enumerate(comp) if j != ci)
    opt = NEBOptimiser(
        chain,
        fmax=f_ci * 1.01,
        fmax_path=f_path * 0.99,
        verbose=False,
        output_dir=str(tmp_path),
    )
    assert opt.converged(True)[0] is False
    opt.fmax_path = f_path * 1.01
    assert opt.converged(True)[0] is True
    # With no image climbing, fmax applies to every image.
    opt.fmax = max(f_ci, f_path) * 0.99
    assert opt.converged(False)[0] is False


# Two Gaussian barriers on a line, the second higher.  The starting
# images put one image on top of the lower barrier and none near the
# higher one, so the highest image changes once the spring spreads them.
_DB_H1, _DB_H2, _DB_W, _DB_X0 = 1.0, 1.3, 0.3, 5.0
_DB_XS = [0.0, 1.0, 2.0, 2.6, 4.0]


def double_barrier_fn(
    lattice, positions, atom_types, neigh_list=None, need_stress=True
):
    x = positions[0, 0] - _DB_X0
    g1 = _DB_H1 * np.exp(-((x - 1.0) ** 2) / (2 * _DB_W**2))
    g2 = _DB_H2 * np.exp(-((x - 3.0) ** 2) / (2 * _DB_W**2))
    f = np.zeros_like(positions)
    f[0, 0] = g1 * (x - 1.0) / _DB_W**2 + g2 * (x - 3.0) / _DB_W**2
    return g1 + g2, f, (np.zeros((3, 3)) if need_stress else None)


def _db_images():
    return [np.array([[_DB_X0 + x, 10.0, 10.0]]) for x in _DB_XS]


@pytest.mark.parametrize("optimizer", ["fire_global", "fire", "quickmin", "sd"])
def test_climbing_image_change_resets_and_climbs_the_higher_barrier(
    tmp_path, optimizer
):
    """The highest image moves from the lower to the higher barrier; the
    optimiser state is reset (ADR-0062 decision 9) and the climbing image
    ends on the higher barrier's maximum."""
    lat = np.eye(3) * 20.0
    fix = np.array([[False, True, True]])
    chain = NEBChain(
        _db_images(), lat, ["X"], double_barrier_fn, r_cut=1.0, fix_atoms=fix
    )
    res = NEBOptimiser(
        chain,
        fmax=1e-7,
        max_steps=5000,
        verbose=False,
        output_dir=str(tmp_path),
        optimizer=optimizer,
    ).run()
    log = (tmp_path / "neb.log").read_text()
    assert log.count("optimiser state reset") == 1
    assert res["converged"] and res["climbing_image_index"] == 2
    # Maximum of the higher barrier: dV/dx = 0 near x = 3 (bisection).
    lo, hi = 2.5, 3.5
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        f = double_barrier_fn(lat, np.array([[_DB_X0 + mid, 10.0, 10.0]]), ["X"])[1][
            0, 0
        ]
        # F = -dV/dx is negative below the maximum and positive above it.
        lo, hi = (lo, mid) if f > 0 else (mid, hi)
    assert res["climbing_image_pos"][0, 0] - _DB_X0 == pytest.approx(lo, abs=1e-6)


def test_climbing_image_change_matches_yamatsumi_step_by_step(tmp_path):
    """The reset on a climbing-image change happens at the same step and
    the paths agree throughout (per-image FIRE)."""
    _yam()
    lat = np.eye(3) * 20.0
    fix = np.array([[False, True, True]])
    n_steps = 120
    ref = _yamatsumi_path(
        [_yam_poscar(lat, p, ~fix) for p in _db_images()],
        lat,
        double_barrier_fn,
        n_steps,
        "fire",
        1,
    )
    chain = NEBChain(
        _db_images(), lat, ["X"], double_barrier_fn, r_cut=1.0, fix_atoms=fix
    )
    seen = []
    orig = chain.evaluate

    def recording(ci_active=None):
        seen.append(np.array([p.copy() for p in chain.images[1:-1]]))
        return orig(ci_active)

    chain.evaluate = recording
    NEBOptimiser(
        chain,
        fmax=1e-14,
        max_steps=n_steps - 1,
        verbose=False,
        output_dir=str(tmp_path),
        optimizer="fire",
    ).run()
    assert "optimiser state reset" in (tmp_path / "neb.log").read_text()
    for j, (got, want) in enumerate(zip(seen, ref)):
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-10, err_msg=f"step {j}")


def test_unknown_optimizer_and_bad_settings_are_refused():
    lat, a, b, fix = _mb_endpoints()
    chain = NEBChain.linear_interpolation(
        a, b, lat, ["X"], mb_force_fn, n_images=3, r_cut=1.0, fix_atoms=fix
    )
    with pytest.raises(ValueError, match="optimizer"):
        NEBOptimiser(chain, optimizer="lbfgs")
    with pytest.raises(ValueError, match="step_size"):
        NEBOptimiser(chain, step_size=0.0)
    with pytest.raises(ValueError, match="ci_start_step"):
        NEBOptimiser(chain, ci_start_step=-1)
    with pytest.raises(ValueError, match="fix_atoms"):
        NEBChain.linear_interpolation(
            a,
            b,
            lat,
            ["X"],
            mb_force_fn,
            n_images=3,
            r_cut=1.0,
            fix_atoms=np.zeros((2, 3), bool),
        )


# ===========================================================================
# Periodic vacancy migration against ASE's NEB (ADR-0062 decision 25)
# ===========================================================================


def _vacancy_case(name):
    import tempfile

    from conftest import diamond_si_dict

    import akitsushima as ak
    from akitsushima.engine import TersoffPotential
    from akitsushima.solvers import GeometryOptimiser

    if name == "lj_ar":
        a, n = 5.256, 3
        base = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
        cells = np.array(
            [[i, j, k] for i in range(n) for j in range(n) for k in range(n)]
        )
        pos = (cells[:, None, :] + base[None]).reshape(-1, 3) * a
        lat = np.eye(3) * a * n
        eng = ak.PotentialEngine().add(
            ak.LennardJonesPotential(
                {frozenset({"Ar"}): {"epsilon": 0.0103, "sigma": 3.405}},
                r_cut=6.5,
                shift=True,
            )
        )
        hop, sp = 1, "Ar"
    else:
        s = diamond_si_dict(2)
        lat, pos = s["lattice"], s["positions"]
        # Tersoff Si(C) / T3, PRB 38, 9902 (1988), lambda3 = 0 (the template's)
        eng = ak.PotentialEngine().add(
            TersoffPotential(
                dict(
                    A=1830.8,
                    B=471.18,
                    lambda1=2.4799,
                    lambda2=1.7322,
                    lambda3=0.0,
                    beta=1.1e-6,
                    n=0.78734,
                    c=100390.0,
                    d=16.217,
                    h=-0.59825,
                    R=2.85,
                    D=0.15,
                ),
                species=["Si"],
            )
        )
        hop, sp = 4, "Si"  # atom 4 is a nearest neighbour of the vacancy (atom 0)
    types = [sp] * (len(pos) - 1)
    fn = ak.make_force_fn(eng)
    ini = pos[1:].copy()
    fin = ini.copy()
    fin[hop - 1] = pos[0]

    def relax(p):
        r = GeometryOptimiser(
            lattice=lat,
            positions=p,
            atom_types=types,
            force_fn=fn,
            fmax=1e-5,
            max_steps=5000,
            verbose=False,
            output_dir=tempfile.mkdtemp(),
        ).run()
        assert r["converged"]
        return r["positions"]

    return lat, relax(ini), relax(fin), types, fn


@pytest.mark.slow
@pytest.mark.parametrize("name", ["lj_ar", "si_tersoff"])
def test_vacancy_migration_matches_ase_neb(tmp_path, name):
    """Same potential, same 5 starting images, k = 5 eV/A^2, improved
    tangent and climbing image in both: barrier within 1 meV and climbing
    image within 0.01 A RMSD (measured 2026-12-02: 0.0007 meV / 5e-4 A for
    LJ Ar, <1e-6 meV / 4e-6 A for Tersoff Si).  The Tersoff barrier
    (6.50 eV on the straight hop) is far above experiment: the moving
    atom sits 2.96 A from its six neighbours at the bond centre, at the
    edge of the R + D = 3.0 A cutoff -- a property of the potential."""
    pytest.importorskip("ase")
    from ase.mep import NEB
    from ase.optimize import FIRE

    from akitsushima.engine.neighborlist import wrap_positions_into_cell
    from akitsushima.io.ase_adapter import AkitsushimaCalculator, to_ase_atoms

    lat, ini, fin, types, fn = _vacancy_case(name)
    chain = NEBChain.linear_interpolation(
        ini, fin, lat, types, fn, n_images=5, k_spring=5.0
    )
    start = [p.copy() for p in chain.images]
    res = NEBOptimiser(
        chain,
        fmax=1e-4,
        max_steps=5000,
        verbose=False,
        output_dir=str(tmp_path),
        optimizer="fire",
    ).run()
    assert res["converged"]

    def wrapped(lattice, positions, atom_types):
        return fn(
            lattice,
            wrap_positions_into_cell(np.asarray(positions), lattice),
            atom_types,
        )

    imgs = [to_ase_atoms(lat, p, types, AkitsushimaCalculator(wrapped)) for p in start]
    neb = NEB(imgs, k=5.0, climb=True, method="improvedtangent")
    assert FIRE(neb, logfile=None).run(fmax=1e-4, steps=5000)
    e = [im.get_potential_energy() for im in imgs]
    ci = int(np.argmax(e[1:-1])) + 1
    assert res["climbing_image_index"] + 1 == ci
    assert res["activation_energy"] == pytest.approx(e[ci] - e[0], abs=1e-3)
    d = res["climbing_image_pos"] - imgs[ci].get_positions()
    assert np.sqrt(np.mean(np.sum(d * d, axis=1))) < 0.01


# ===========================================================================
# CLI
# ===========================================================================


def _lj_ar_vacancy_poscars(tmp_path, fix_last=False, final_lattice_scale=1.0):
    """fcc Ar 2x2x2 with a vacancy; atom 0 hops into it.  Optionally the
    last atom is frozen (Selective Dynamics) on both endpoints."""
    import yaml

    from akitsushima.io.poscar import write_poscar

    a, n = 5.256, 2
    base = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    cells = np.array([[i, j, k] for i in range(n) for j in range(n) for k in range(n)])
    pos = (cells[:, None, :] + base[None]).reshape(-1, 3) * a
    lat = np.eye(3) * a * n
    ini = pos[1:].copy()
    fin = ini.copy()
    fin[0] = pos[0]
    fix = np.zeros((len(ini), 3), bool)
    if fix_last:
        fix[-1] = True
    write_poscar(
        str(tmp_path / "POSCAR_initial"),
        lat,
        ini,
        ["Ar"] * len(ini),
        fix_atoms=fix if fix_last else None,
    )
    write_poscar(
        str(tmp_path / "POSCAR_final"),
        lat * final_lattice_scale,
        fin,
        ["Ar"] * len(ini),
        fix_atoms=fix if fix_last else None,
    )
    cfg = {
        "structure": {
            "poscar_initial": str(tmp_path / "POSCAR_initial"),
            "poscar_final": str(tmp_path / "POSCAR_final"),
        },
        "potential": {
            "type": "LJ",
            "species": ["Ar"],
            "params": {"epsilon": 0.0103, "sigma": 3.405},
            "r_cut": 4.5,
        },
        "neb": {
            "output_dir": str(tmp_path / "out"),
            "n_images": 3,
            "fmax": 0.01,
            "fmax_path": 0.02,
            "optimizer": "fire",
            "step_size": 0.05,
            "ci_start_step": 2,
            "max_steps": 400,
            "verbose": False,
        },
    }
    path = tmp_path / "neb.yaml"
    with open(path, "w") as fh:
        yaml.safe_dump(cfg, fh)
    return path, ini


def _cli_args(path):
    import argparse

    return argparse.Namespace(yaml=str(path), quiet=True)


def test_cli_neb_honours_new_keys_and_selective_dynamics(tmp_path):
    from akitsushima.cli.cmd_neb import cmd_neb
    from akitsushima.io.poscar import parse_poscar

    path, ini = _lj_ar_vacancy_poscars(tmp_path, fix_last=True)
    assert cmd_neb(_cli_args(path)) == 0
    log = (tmp_path / "out" / "neb.log").read_text()
    rows = [
        ln.split() for ln in log.splitlines() if ln.strip() and ln.split()[0].isdigit()
    ]
    assert [r[5] for r in rows[:2]] == ["F", "F"] and rows[2][5] == "T"
    ts = parse_poscar(str(tmp_path / "out" / "POSCAR_TS"))
    assert ts["fix_atoms"][-1].all() and not ts["fix_atoms"][0].any()
    np.testing.assert_allclose(ts["positions"][-1], ini[-1], atol=1e-6)


def test_cli_neb_refuses_mismatched_endpoints(tmp_path, capsys):
    from akitsushima.cli.cmd_neb import cmd_neb

    path, _ = _lj_ar_vacancy_poscars(tmp_path, final_lattice_scale=1.01)
    assert cmd_neb(_cli_args(path)) == 1
    assert "lattice mismatch" in capsys.readouterr().out
