"""a1: the law suite over every force field (ADR-0077 decision 1, K4).

Every force field the solvers accept -- the nine classical potentials of
``fitting/registry.py``, the Zhou EAM, Buckingham + Ewald / PPPM / ESM,
the ZBL pair baseline and the MLIPs (atom-centred ELM, QELM, linear,
quadratic, ensemble, NN; tabular ELM and linear) -- is a callable
``fn(lattice, positions, atom_types) -> (E [eV], F [eV/A], S [eV/A^3])``
(stress compressive-positive, ADR-0001).  Each one is checked against the
laws below; a law that does not apply to a model is listed in its
declaration as not applicable, with the reason (decision 3, a3).  The
laws themselves live in ``akitsushima.symmetry.laws`` (K4), which the
fit reports also run.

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

from akitsushima.symmetry import laws

KE = 14.399645  # e^2 / (4 pi eps0) [eV A] (CODATA 2018)
MADELUNG_NACL = 1.747565  # rock-salt Madelung constant (nearest-neighbour)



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


# name: (builder, metadata of symmetry.laws.declare).  The declarations
# (exact / approximate / not applicable, with reasons and tolerances) come
# from the package, as in a fit report (ADR-0077 a3).
MODELS = {
    "lj": (_lj, {}),
    "mie": (_mie, {}),
    "morse": (_morse, {}),
    "bornmayer": (_bornmayer, {}),
    "buckingham": (_buckingham, {}),
    "yukawa": (_yukawa, {}),
    "sw": (_sw, {}),
    "tersoff": (_tersoff, {}),
    "eam": (_eam, {}),
    "eam_zhou": (_zhou, {}),
    "buckingham_ewald": (_coulomb("ewald"), {"coulomb": "ewald"}),
    "buckingham_pppm": (_coulomb("pppm"), {"coulomb": "pppm"}),
    "esm": (_esm, {"coulomb": "esm"}),
    "zbl": (_zbl, {}),
    "atomic_elm": (_mlip(_atomic_elm), None),
    "atomic_qelm": (_mlip(_atomic_qelm), None),
    "atomic_linear": (_mlip(_atomic_linear), None),
    "atomic_quadratic": (_mlip(_atomic_quadratic), None),
    "atomic_ensemble": (_mlip(_atomic_ensemble), None),
    "atomic_nn": (_mlip(_atomic_nn), None),
    "tabular_elm": (_mlip(_tabular_elm), None),
    "tabular_linear": (_mlip(_tabular_linear), None),
}

_BUILT = {}


def _model(name):
    """(fn, structure, LawSet); an MLIP declares its own laws
    (MLIPForceField.declared_laws), the others from their metadata."""
    if name not in _BUILT:
        if name == "atomic_nn":
            pytest.importorskip("torch")
        fn, structure, r_cut = MODELS[name][0]()
        meta = MODELS[name][1]
        if meta is None:
            lawset = fn.declared_laws()
        else:
            lawset = laws.declare(cutoffs=[r_cut] if r_cut else [], **meta)
        _BUILT[name] = (fn, structure, lawset)
    return _BUILT[name]


# the declarations below are what the package states for each force field;
# a change to them is a change to every fit report
EXPECTED_NOT_APPLICABLE = {
    "buckingham_ewald": {"cutoff", "additive"},
    "buckingham_pppm": {"cutoff", "additive"},
    "esm": {"cutoff", "additive", "unimodular", "fd_stress"},
    "tabular_elm": {"additive"},
    "tabular_linear": {"additive"},
}
EXPECTED_APPROXIMATE = {"buckingham_pppm", "esm", "atomic_nn"}


@pytest.mark.parametrize("name", list(MODELS))
def test_declaration(name):
    """Which laws each force field declares not applicable / approximate."""
    _, _, lawset = _model(name)
    na = {k for k, d in lawset.laws.items() if d.status == laws.NOT_APPLICABLE}
    approx = {k for k, d in lawset.laws.items() if d.status == laws.APPROXIMATE}
    assert na == EXPECTED_NOT_APPLICABLE.get(name, set())
    if name in EXPECTED_APPROXIMATE:
        assert approx == set(laws.LAWS) - na
    else:
        assert not approx


def _cases():
    for name in MODELS:
        for law in laws.LAWS:
            yield pytest.param(name, law, id=f"{name}-{law}")


@pytest.mark.parametrize("name,law", list(_cases()))
def test_law(name, law):
    fn, structure, lawset = _model(name)
    if lawset.laws[law].status == laws.NOT_APPLICABLE:
        pytest.skip(lawset.laws[law].reason)
    r = laws.check_law(fn, law, structure, lawset, seed=zlib.crc32(f"{name}-{law}".encode()))
    assert r.passed, f"{name} {law}: {r.ratio:.3g} of tolerance; {r.detail}"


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
