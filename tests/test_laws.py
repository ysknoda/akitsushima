"""a1: the law suite over every force field (ADR-0077 decision 1, K4).

Every force field the solvers accept -- the nine classical potentials of
``fitting/registry.py``, the Zhou EAM, Buckingham + Ewald / PPPM / ESM,
the ZBL pair baseline and the MLIPs (atom-centred ELM, QELM, linear,
quadratic, ensemble, NN; tabular ELM and linear) -- is a callable
``fn(lattice, positions, atom_types) -> (E [eV], F [eV/A], S [eV/A^3])``
(stress compressive-positive, ADR-0001).  Each one is checked against the
laws below; a law that does not apply to a model is listed in its
``skip`` with the reason (the "not applicable" of decision 3, a3).

Laws (all on a randomly perturbed structure, never a symmetric one):

- translate / rotate / permute / rewrap / unimodular: E invariant, F
  equivariant (F R^T under a rotation R, permuted under a permutation),
  S a rank-2 tensor (R S R^T), for a translation, a proper rotation, a
  permutation of the atoms, adding integer lattice vectors to positions,
  and an integer change of the cell basis with det +1;
- sequence: identity, inverse and composition as consecutive calls on the
  same object (x, g x, h g x, x again): the first and last results agree
  and E(h g x) = E(x) -- this is what catches stale caches;
- fd: forces and stress against fourth-order differences of E;
- cutoff: E and F continuous where a pair crosses the cutoff;
- additive: E(A + B) = E(A) + E(B), F likewise, for fragments farther
  apart than the cutoff.

Long-range Coulomb (Ewald, PPPM, ESM) is exempt from cutoff and additive
and is checked against its analytic interaction instead (the rock-salt
Madelung constant).  PPPM and ESM put charges on a mesh, so their
invariance laws hold to the mesh accuracy only (approximate laws).

Cells host every cutoff under the minimum-image convention also after
the basis change (the sheared cell is 1/sqrt(2) as thin).
"""

import itertools
import zlib

import numpy as np
import pytest
from conftest import (
    diamond_si_dict,
    fcc_al_dict,
    randomly_perturbed,
    rocksalt_nacl_dict,
)

KE = 14.399645  # e^2 / (4 pi eps0) [eV A] (CODATA 2018)
MADELUNG_NACL = 1.747565  # rock-salt Madelung constant (nearest-neighbour)

SHEAR = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]])  # det +1


# --------------------------------------------------------------- structures
def _struct(d):
    return d["lattice"].copy(), d["positions"].copy(), list(d["atom_types"])


def _al(n=4, seed=3):
    return _struct(randomly_perturbed(fcc_al_dict(n), magnitude=0.1, seed=seed))


def _si(seed=4):
    return _struct(randomly_perturbed(diamond_si_dict(2), magnitude=0.08, seed=seed))


def _nacl(seed=5):
    return _struct(randomly_perturbed(rocksalt_nacl_dict(2), magnitude=0.08, seed=seed))


def _ni3al(n=6, a=3.646, seed=6):
    cell = np.array(
        [(0.0, 0.0, 0.0), (0.5, 0.5, 0.0), (0.5, 0.0, 0.5), (0.0, 0.5, 0.5)]
    )
    frac = np.concatenate(
        [(cell + c) / n for c in itertools.product(range(n), repeat=3)]
    )
    lat = np.eye(3) * n * a
    types = ["Al", "Ni", "Ni", "Ni"] * n**3
    rng = np.random.default_rng(seed)
    return lat, frac @ lat + rng.uniform(-0.08, 0.08, (len(types), 3)), types


def _slab(seed=7):
    """ESM slab: four ions in 8 x 8 x 16 A, |z| < 3 A (the cell is
    centred at z = 0 with the electrodes at +-8 A)."""
    rng = np.random.default_rng(seed)
    lat = np.diag([8.0, 8.0, 16.0])
    pos = np.array(
        [[1.2, 2.3, -1.1], [3.4, 4.5, 1.2], [5.6, 1.4, 0.4], [2.1, 6.3, -0.6]]
    )
    pos += rng.uniform(-0.1, 0.1, pos.shape)
    return lat, pos, ["Na", "Cl", "Na", "Cl"]


# ------------------------------------------------------------------ models
def _pair(cls, params, **kw):
    def build():
        from akitsushima.engine import PotentialEngine

        pot = cls({frozenset({"Al"}): params}, r_cut=5.0, **kw)
        return PotentialEngine().add(pot).compute, _al(), 5.0

    return build


def _lj():
    from akitsushima.engine import LennardJonesPotential

    return _pair(LennardJonesPotential, {"epsilon": 0.4, "sigma": 2.6})()


def _mie():
    from akitsushima.engine import MiePotential

    return _pair(MiePotential, {"epsilon": 0.4, "sigma": 2.6, "n": 10.0, "m": 5.0})()


def _morse():
    from akitsushima.engine import MorsePotential

    return _pair(MorsePotential, {"D_e": 0.3, "alpha": 1.5, "r0": 2.86})()


def _bornmayer():
    from akitsushima.engine import BornMayerPotential

    return _pair(BornMayerPotential, {"A": 1000.0, "rho": 0.3})()


def _buckingham():
    from akitsushima.engine import BuckinghamPotential

    return _pair(BuckinghamPotential, {"A": 1000.0, "rho": 0.3, "C": 10.0})()


def _yukawa():
    from akitsushima.engine import YukawaPotential

    return _pair(YukawaPotential, {"A": -20.0}, kappa=1.2)()


def _sw():
    from akitsushima.engine import PotentialEngine, StillingerWeberPotential

    pot = StillingerWeberPotential({"sigma": 2.0951}, species=["Si"])
    return PotentialEngine().add(pot).compute, _si(), 1.80 * 2.0951


def _tersoff():
    from akitsushima.engine import PotentialEngine, TersoffPotential

    # Tersoff, PRB 38, 9902 (1988), Si(C): R + D = 3.0 A
    p = dict(
        A=1830.8,
        B=471.18,
        lambda1=2.4799,
        lambda2=1.7322,
        lambda3=1.7322,
        beta=1.1e-6,
        n=0.78734,
        c=100390.0,
        d=16.217,
        h=-0.59825,
        R=2.85,
        D=0.15,
    )
    return (
        PotentialEngine().add(TersoffPotential(p, species=["Si"])).compute,
        _si(),
        3.0,
    )


def _eam():
    """Analytic EAM whose functions vanish with two derivatives at r_c, so
    the cutoff law tests the engine, not a truncated test function."""
    from akitsushima.engine import EAMPotential, PotentialEngine

    rc = 5.0

    def taper(r):
        return np.where(r < rc, (1.0 - r / rc) ** 3, 0.0)

    def rho_fn(r):
        return np.exp(-r / 1.5) * taper(r)

    def F_fn(rho):
        return 0.5 - 0.5 * np.sqrt(1.0 + rho)  # F(0) = 0, smooth at rho = 0

    def phi_fn(r):
        return 500.0 * np.exp(-r / 0.4) * taper(r)

    pot = EAMPotential(F_fn, rho_fn, phi_fn, r_cut=rc, species=["Al"])
    return PotentialEngine().add(pot).compute, _al(), rc


def _zhou():
    from akitsushima.engine.eam_zhou import zhou_eam
    from akitsushima.engine.published_parameters import ZHOU_2004

    pot = zhou_eam({s: ZHOU_2004[s] for s in ("Al", "Ni")}, ["Al", "Ni"])
    return pot.compute, _ni3al(), pot.r_cut


def _coulomb(method):
    def build():
        from akitsushima.fitting import make_force_fn

        bp = {
            frozenset({"Na", "Cl"}): {"A": 1200.0, "rho": 0.32, "C": 0.0},
            frozenset({"Cl"}): {"A": 3500.0, "rho": 0.33, "C": 0.0},
        }
        fn = make_force_fn(
            "buckingham",
            buck_params=bp,
            charges={"Na": 1.0, "Cl": -1.0},
            r_cut=3.9,
            coulomb_method=method,
        )
        return fn, _nacl(), 3.9

    return build


def _esm():
    from akitsushima.engine.coulomb.esm import ESMCalculator

    lat, pos, types = _slab()
    esm = ESMCalculator(
        lat,
        pos,
        types,
        charges={"Na": 1.0, "Cl": -1.0},
        bc="bc1",
        sigma=0.3,
        n_grid_xy=32,
        n_grid_z=128,
    )
    return esm, (lat, pos, types), None


def _zbl():
    from akitsushima.fitting.physics import PairBaseline

    b = PairBaseline(["Si"], [{"type": "zbl", "r_inner": 1.5, "r_outer": 2.4}])
    lat, pos, types = _si()
    # squeeze to bring neighbours inside the ZBL range (2.35 A -> 2.12 A)
    return b.compute, (0.9 * lat, 0.9 * pos, types), 2.4


_TRAINED = {}


def _training():
    if "data" not in _TRAINED:
        from test_mlip_chain_rule import _sw_si_structures

        from akitsushima.fitting.descriptors import ACSF

        acsf = ACSF.from_grid(
            ["Si"],
            3.771,
            g2={"eta": [4.0], "rs": [2.2, 2.6, 3.0, 3.4]},
            g5={"eta": [0.05], "zeta": [1, 3, 5], "lambda": [-1, 1]},
        )
        _TRAINED["data"] = (_sw_si_structures(16, 11), acsf)
    return _TRAINED["data"]


def _mlip(make):
    def build():
        from akitsushima.fitting.mlip_engine import MLIPForceField

        structs, acsf = _training()
        m = make()
        if getattr(m, "atom_centred", False) or hasattr(
            m, "member_energies_and_gradients"
        ):
            m.fit(structs, acsf)
        else:  # tabular: the structure descriptor table
            from akitsushima.fitting.descriptors import build_table

            y, lab, w, X = build_table(structs, acsf)
            m.fit(y, lab, X, weights=w)
            m.descriptor_config = acsf.to_json()
        return MLIPForceField(m), _si(), acsf.r_cut

    return build


_KW = {"verbose": False}


def _atomic_elm():
    from akitsushima.fitting.models.atomic import AtomicELMModel

    return AtomicELMModel(n_hidden=24, seed=1, **_KW)


def _atomic_qelm():
    from akitsushima.fitting.models.atomic import AtomicQELMModel

    return AtomicQELMModel(n_hidden=24, seed=1, **_KW)


def _atomic_linear():
    from akitsushima.fitting.models.atomic import AtomicLinearModel

    return AtomicLinearModel(**_KW)


def _atomic_quadratic():
    from akitsushima.fitting.models.atomic import AtomicLinearModel

    return AtomicLinearModel(quadratic=True, **_KW)


def _atomic_ensemble():
    from akitsushima.fitting.models.ensemble import AtomicELMEnsemble

    return AtomicELMEnsemble(n_members=2, n_hidden=16, **_KW)


def _atomic_nn():
    from akitsushima.fitting.models.atomic_nn import AtomicNNModel

    return AtomicNNModel(hidden_layers=[8], epochs=2, batch_structures=4, **_KW)


def _tabular_elm():
    from akitsushima.fitting.models.elm import ELMModel

    return ELMModel(n_hidden=24, seed=1, **_KW)


def _tabular_linear():
    from akitsushima.fitting.models.linear import LinearModel

    return LinearModel(**_KW)


LONG_RANGE = "long-range Coulomb: checked against the Madelung energy instead"
EXTENSIVE = "tabular model: E = N f(mean descriptor) is not a sum of site energies"
SLAB = "ESM: periodic in x, y only; z is fixed by the electrodes"

# name: (builder, options, skipped law -> reason)
MODELS = {
    "lj": (_lj, {}, {}),
    "mie": (_mie, {}, {}),
    "morse": (_morse, {}, {}),
    "bornmayer": (_bornmayer, {}, {}),
    "buckingham": (_buckingham, {}, {}),
    "yukawa": (_yukawa, {}, {}),
    "sw": (_sw, {}, {}),
    "tersoff": (_tersoff, {}, {}),
    "eam": (_eam, {}, {}),
    "eam_zhou": (_zhou, {}, {}),
    "buckingham_ewald": (
        _coulomb("ewald"),
        {},
        {"cutoff": LONG_RANGE, "additive": LONG_RANGE},
    ),
    "buckingham_pppm": (
        _coulomb("pppm"),
        {"mesh": True},
        {"cutoff": LONG_RANGE, "additive": LONG_RANGE},
    ),
    "esm": (
        _esm,
        {"mesh": True},
        {
            "cutoff": LONG_RANGE,
            "additive": LONG_RANGE,
            "unimodular": SLAB,
            "fd_stress": SLAB,
        },
    ),
    "zbl": (_zbl, {}, {}),
    "atomic_elm": (_mlip(_atomic_elm), {"curved": True}, {}),
    "atomic_qelm": (_mlip(_atomic_qelm), {"curved": True}, {}),
    "atomic_linear": (_mlip(_atomic_linear), {"curved": True}, {}),
    "atomic_quadratic": (_mlip(_atomic_quadratic), {"curved": True}, {}),
    "atomic_ensemble": (_mlip(_atomic_ensemble), {"curved": True}, {}),
    "atomic_nn": (_mlip(_atomic_nn), {"float32": True}, {}),
    "tabular_elm": (_mlip(_tabular_elm), {"curved": True}, {"additive": EXTENSIVE}),
    "tabular_linear": (_mlip(_tabular_linear), {"curved": True}, {"additive": EXTENSIVE}),
}
LAWS = (
    "translate",
    "rotate",
    "permute",
    "rewrap",
    "unimodular",
    "sequence",
    "fd_forces",
    "fd_stress",
    "cutoff",
    "additive",
)

_BUILT = {}


def _model(name):
    if name not in _BUILT:
        if name == "atomic_nn":
            pytest.importorskip("torch")
        _BUILT[name] = MODELS[name][0]()
    return _BUILT[name]


def _tol(name, n):
    """(E [eV], F [eV/A], S [eV/A^3]) tolerances of an exact law; mesh
    methods (PPPM, ESM) hold their invariance laws to the mesh accuracy."""
    opt = MODELS[name][1]
    if opt.get("mesh"):
        return 1e-4 * n, 1e-3, 1e-5
    if opt.get("float32"):  # torch float32 (AtomicNNModel)
        return 2e-6 * n, 1e-4, 1e-6
    return 1e-9 * n, 1e-8, 1e-10


def _fd(name):
    """(position step [A], F tol abs/rel, strain step, S tol abs/rel) of
    the fourth-order differences.  PPPM forces are mesh forces, not the
    derivative of the mesh energy (approximate law); float32 energies
    need wide steps against round-off; the MLIPs' whitened (strongly
    curved) energies need short ones."""
    opt = MODELS[name][1]
    if opt.get("mesh"):
        return 1e-3, 2e-4, 1e-4, 1e-6
    if opt.get("float32"):
        return 1e-2, 2e-3, 1e-3, 2e-5
    if opt.get("curved"):
        return 1e-4, 1e-6, 1e-5, 1e-7
    return 1e-3, 1e-6, 1e-4, 1e-7


def _call(fn, lat, pos, types):
    E, F, S = fn(np.asarray(lat, float), np.asarray(pos, float), list(types))
    return float(E), np.asarray(F), np.asarray(S)


def _check(name, a, b, F_map=lambda F: F, S_map=lambda S: S, what=""):
    tE, tF, tS = _tol(name, len(a[1]))
    assert abs(a[0] - b[0]) <= tE, f"{name} {what}: dE = {a[0] - b[0]:.3g}"
    np.testing.assert_allclose(
        F_map(a[1]), b[1], atol=tF, rtol=0, err_msg=f"{name} {what} F"
    )
    np.testing.assert_allclose(
        S_map(a[2]), b[2], atol=tS, rtol=0, err_msg=f"{name} {what} S"
    )


def _rotation(rng, about_z=False):
    if about_z:
        t = rng.uniform(0, 2 * np.pi)
        return np.array(
            [[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]]
        )
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    return q * np.sign(np.linalg.det(q))


def _cases():
    for name in MODELS:
        for law in LAWS:
            reason = MODELS[name][2].get(law)
            marks = [pytest.mark.skip(reason=reason)] if reason else []
            yield pytest.param(name, law, marks=marks, id=f"{name}-{law}")


@pytest.mark.parametrize("name,law", list(_cases()))
def test_law(name, law):
    fn, (lat, pos, types), r_cut = _model(name)
    rng = np.random.default_rng(zlib.crc32(f"{name}-{law}".encode()))
    slab = name == "esm"
    ref = _call(fn, lat, pos, types)
    N = len(types)

    if law == "translate":
        t = rng.uniform(-3, 3, 3)
        if slab:
            t[2] = 0.0
        _check(name, ref, _call(fn, lat, pos + t, types), what=law)

    elif law == "rotate":
        R = _rotation(rng, about_z=slab)
        out = _call(fn, lat @ R.T, pos @ R.T, types)
        _check(
            name,
            ref,
            out,
            F_map=lambda F: F @ R.T,
            S_map=lambda S: R @ S @ R.T,
            what=law,
        )

    elif law == "permute":
        p = rng.permutation(N)
        out = _call(fn, lat, pos[p], [types[i] for i in p])
        _check(name, ref, out, F_map=lambda F: F[p], what=law)

    elif law == "rewrap":
        n = rng.integers(-2, 3, size=(N, 3))
        if slab:
            n[:, 2] = 0
        _check(name, ref, _call(fn, lat, pos + n @ lat, types), what=law)

    elif law == "unimodular":
        _check(name, ref, _call(fn, SHEAR @ lat, pos, types), what=law)

    elif law == "sequence":
        R = _rotation(rng, about_z=slab)
        t = rng.uniform(-2, 2, 3)
        if slab:
            t[2] = 0.0
        g = _call(fn, lat @ R.T, pos @ R.T, types)  # g x
        hg = _call(fn, lat @ R.T, pos @ R.T + t, types)  # h g x
        again = _call(fn, lat, pos, types)  # g^-1 h^-1 h g x = x
        _check(
            name,
            ref,
            g,
            F_map=lambda F: F @ R.T,
            S_map=lambda S: R @ S @ R.T,
            what="g x",
        )
        _check(name, g, hg, what="h g x")
        tE, tF, tS = 1e-12 * N * max(1.0, abs(ref[0]) / N), 1e-12, 1e-14
        assert abs(again[0] - ref[0]) <= tE and np.abs(again[1] - ref[1]).max() <= tF
        assert np.abs(again[2] - ref[2]).max() <= tS

    elif law == "fd_forces":
        h, tolf, _, _ = _fd(name)
        for i in rng.choice(N, size=min(3, N), replace=False):
            for a in range(3):
                e = []
                for k in (2, 1, -1, -2):
                    p2 = pos.copy()
                    p2[i, a] += k * h
                    e.append(_call(fn, lat, p2, types)[0])
                fd = -(-e[0] + 8 * e[1] - 8 * e[2] + e[3]) / (12 * h)
                assert abs(fd - ref[1][i, a]) <= tolf * (1 + abs(fd)), (
                    f"{name} F[{i},{a}] {ref[1][i, a]:.10g} vs FD {fd:.10g}"
                )

    elif law == "fd_stress":
        _, _, h, tols = _fd(name)
        V = abs(np.linalg.det(lat))
        frac = pos @ np.linalg.inv(lat)
        for a, b in ((0, 0), (1, 2), (2, 1), (0, 1)):
            e = []
            for k in (2, 1, -1, -2):
                T = np.eye(3)
                T[a, b] += k * h
                lt = lat @ T
                e.append(_call(fn, lt, frac @ lt, types)[0])
            fd = -(-e[0] + 8 * e[1] - 8 * e[2] + e[3]) / (12 * h) / V
            assert abs(fd - ref[2][a, b]) <= tols + 1e-6 * abs(fd), (
                f"{name} S[{a},{b}] {ref[2][a, b]:.6g} vs FD {fd:.6g}"
            )

    elif law == "cutoff":
        L = 3.0 * r_cut + 2.0
        box = np.eye(3) * L
        sp = types[0]
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        x0 = np.full(3, L / 2 - r_cut / 2)
        # A jump that does not shrink with the gap is a discontinuity; a
        # continuous function's difference across r_cut +- delta shrinks
        # with delta (allow the float floor of the model's tolerances).
        tE, tF, _ = _tol(name, 2)

        def jump(delta):
            a, b = (_call(fn, box, np.array([x0, x0 + r * d]), [sp, sp])
                    for r in (r_cut - delta, r_cut + delta))
            return abs(a[0] - b[0]), np.abs(a[1] - b[1]).max()

        (e1, f1), (e2, f2) = jump(1e-6), jump(1e-8)
        assert e2 <= max(tE, e1 / 20), f"{name}: E jumps by {e2:.3g} (gap 2e-8), {e1:.3g} (2e-6)"
        assert f2 <= max(tF, f1 / 20), f"{name}: F jumps by {f2:.3g} (gap 2e-8), {f1:.3g} (2e-6)"

    elif law == "additive":
        # two compact fragments of the structure, >= r_cut + 1 A apart
        c = pos[0]
        frag = np.argsort(np.linalg.norm(pos - c, axis=1))[:5]
        A = pos[frag] - pos[frag].mean(axis=0)
        span = np.ptp(A, axis=0).max()
        L = 2 * (span + r_cut + 1.0) + 2.0
        box = np.eye(3) * L
        tA = [types[i] for i in frag]
        R = _rotation(rng)
        B = A @ R.T + np.array([span + r_cut + 1.0, 0, 0])
        A, B = A + L / 4, B + L / 4
        eA, eB = _call(fn, box, A, tA), _call(fn, box, B, tA)
        eAB = _call(fn, box, np.vstack([A, B]), tA + tA)
        tE, tF, _ = _tol(name, 2 * len(tA))
        assert abs(eAB[0] - eA[0] - eB[0]) <= tE, (
            f"{name}: E(A+B) - E(A) - E(B) = {eAB[0] - eA[0] - eB[0]:.3g}"
        )
        np.testing.assert_allclose(eAB[1], np.vstack([eA[1], eB[1]]), atol=tF, rtol=0)


@pytest.mark.parametrize("method", ["ewald", "pppm"])
def test_coulomb_madelung(method):
    """Ideal rock salt with charges only: E = -N/2 M q^2 k_e / r0
    (r0 = a / 2 = 2.82 A, M = 1.747565)."""
    from akitsushima.fitting import make_force_fn

    d = rocksalt_nacl_dict(2)
    bp = {frozenset({"Na", "Cl"}): {"A": 0.0, "rho": 1.0, "C": 0.0}}
    fn = make_force_fn(
        "buckingham",
        buck_params=bp,
        charges={"Na": 1.0, "Cl": -1.0},
        r_cut=3.9,
        coulomb_method=method,
    )
    E, F, _ = fn(d["lattice"], d["positions"], d["atom_types"])
    N = len(d["atom_types"])
    ref = -N / 2 * MADELUNG_NACL * KE / 2.82
    assert abs(E - ref) / abs(ref) < 1e-5, (E, ref)
    assert np.abs(F).max() < 1e-4
