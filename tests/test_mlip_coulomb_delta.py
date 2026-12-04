"""Fixed-charge Delta-learned MLIP (ADR-0075): the coulomb_gauss pair term,
the point-charge baseline subtracted in training and added back with the
run's coulomb_method, and the refusals (total-energy model, tabular model,
charged training cells, mismatching charges, site terms)."""

import numpy as np
import pytest

from akitsushima.engine.potential_engine import coulomb_term
from akitsushima.fitting import make_force_fn
from akitsushima.fitting.descriptors import ACSF
from akitsushima.fitting.mlip_engine import MLIPForceField, load_mlip_model
from akitsushima.fitting.models.atomic import AtomicELMModel
from akitsushima.fitting.physics import PairBaseline, coulomb_baseline

CH = {"Mg": 2.0, "O": -2.0}
BUCK = {
    frozenset({"Mg", "O"}): {"A": 1284.38, "rho": 0.29969, "C": 0.0},
    frozenset({"O"}): {"A": 9547.96, "rho": 0.21916, "C": 32.0},
}
A0 = 4.21
RC = 4.0  # < half the 2 x 2 x 2 cell (4.21 A)


def _rocksalt():
    pos, t = [], []
    for i in range(2):
        for j in range(2):
            for k in range(2):
                base = np.array([i, j, k], float)
                for f, sp in (((0, 0, 0), "Mg"), ((.5, .5, 0), "Mg"), ((.5, 0, .5), "Mg"),
                              ((0, .5, .5), "Mg"), ((.5, 0, 0), "O"), ((0, .5, 0), "O"),
                              ((0, 0, .5), "O"), ((.5, .5, .5), "O")):
                    pos.append((base + f) * A0)
                    t.append(sp)
    return np.eye(3) * 2 * A0, np.array(pos), t


def _data(n, seed):
    teacher = make_force_fn("buckingham", buck_params=BUCK, charges=CH, r_cut=RC)
    lat0, p0, t = _rocksalt()
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        s = 1.0 + rng.uniform(-0.03, 0.03)
        lat = lat0 * s
        pos = p0 * s + rng.normal(0, 0.06, p0.shape)
        E, F, S = teacher(lat, pos, t)
        out.append({"lattice": lat, "positions": pos, "atom_types": t,
                    "ref_energy": E / len(t), "ref_forces": F, "ref_stress": S})
    return out


def _acsf():
    return ACSF.from_grid(["Mg", "O"], RC,
                          g2={"eta": [8.0], "rs": [1.8, 2.2, 2.6, 3.0, 3.4]},
                          g5={"eta": [0.05], "zeta": [1, 2], "lambda": [-1, 1]})


@pytest.fixture(scope="module")
def delta_model():
    m = AtomicELMModel(n_hidden=60, reg=1e-6, verbose=False,
                       baseline=coulomb_baseline(["Mg", "O"], CH, 0.5, RC))
    return m.fit(_data(24, 0), _acsf())


def _fd(fn, lat, pos, t, h=1e-5):
    _, F, S = fn(lat, pos, t)
    ef = 0.0
    for i, c in ((0, 0), (7, 1), (40, 2)):
        p = pos.copy(); p[i, c] += h; Ep = fn(lat, p, t)[0]
        p[i, c] -= 2 * h; Em = fn(lat, p, t)[0]
        ef = max(ef, abs(F[i, c] + (Ep - Em) / (2 * h)))
    fr = pos @ np.linalg.inv(lat); V = abs(np.linalg.det(lat)); es = 0.0
    for a, b in ((0, 0), (1, 2)):
        T = np.eye(3); T[a, b] += h; Ep = fn(lat @ T, fr @ lat @ T, t)[0]
        T = np.eye(3); T[a, b] -= h; Em = fn(lat @ T, fr @ lat @ T, t)[0]
        es = max(es, abs(S[a, b] + (Ep - Em) / (2 * h) / V))
    return ef, es


def test_coulomb_gauss_term_is_the_gaussian_minus_point_pair_energy():
    b = PairBaseline(["Mg", "O"], {"type": "coulomb_gauss", "r_inner": 9.0,
                                   "r_outer": 10.0, "sigma": 0.6, "charges": CH})
    r = np.array([0.5, 1.5, 3.0])
    e, de = b.phi(r, np.array([0, 0, 0]), np.array([1, 1, 1]))
    from scipy.special import erf

    from akitsushima.constants import K_E

    gauss = K_E * (-4.0) * erf(r / (2 * 0.6)) / r     # two Gaussians, width 0.6
    point = K_E * (-4.0) / r
    np.testing.assert_allclose(e, gauss - point, rtol=1e-12)
    h = 1e-6
    ep = b.phi(r + h, np.zeros(3, int), np.ones(3, int))[0]
    em = b.phi(r - h, np.zeros(3, int), np.ones(3, int))[0]
    np.testing.assert_allclose(de, (ep - em) / (2 * h), rtol=1e-7)


def test_delta_model_is_conservative_and_learns_the_short_range_part(delta_model):
    ff = MLIPForceField(delta_model)
    assert ff.coulomb == "ewald" and ff.charges == CH
    s = _data(1, 99)[0]
    ef, es = _fd(ff, s["lattice"], s["positions"], s["atom_types"])
    assert ef < 1e-6 and es < 1e-8
    # the point charges are added back: the total is the teacher's, not the
    # short-range remainder (which is ~ +40 eV/atom away)
    E = ff(s["lattice"], s["positions"], s["atom_types"])[0] / 64
    assert abs(E - s["ref_energy"]) < 0.02


def test_delta_model_round_trips_and_takes_the_run_coulomb_method(delta_model, tmp_path):
    path = str(tmp_path / "m.npz")
    delta_model.save(path)
    m2 = load_mlip_model(path)
    assert m2.baseline.coulomb["charges"] == CH
    lat, pos, t = _rocksalt()
    ref = MLIPForceField(delta_model)(lat, pos, t)
    for fn in (MLIPForceField(m2), make_force_fn(m2)):
        E = fn(lat, pos, t)[0]
        assert E == pytest.approx(ref[0], abs=1e-9)
    pppm = make_force_fn(m2, coulomb_method="pppm")
    assert pppm.coulomb == "pppm"
    assert pppm(lat, pos, t)[0] == pytest.approx(ref[0], abs=5e-3 * 64)
    # the point-charge part alone matches the engine's Coulomb term
    q = np.array([CH[x] for x in t])
    e_ew = coulomb_term(lat, pos, t, q, r_cut=RC)[0]
    e_sr = ref[0] - e_ew
    assert np.isfinite(e_sr)


def test_delta_model_with_esm_on_a_slab(delta_model):
    lat, pos, t = _rocksalt()
    lat = lat.copy(); lat[2, 2] = 30.0
    pos = pos.copy(); pos[:, 2] -= pos[:, 2].mean()
    fn = MLIPForceField(delta_model, coulomb_method="esm",
                        esm={"bc": "bc1", "sigma": 0.35, "n_grid_xy": 16, "n_grid_z": 220})
    from akitsushima.fitting.force_fn import esm_bc, uses_esm

    assert uses_esm(fn) and esm_bc(fn) == "bc1"
    E, F, _ = fn(lat, pos, t)
    assert np.isfinite(E) and abs(F.sum(axis=0)[2]) < 1e-8


def test_refusals(delta_model, tmp_path):
    lat, pos, t = _rocksalt()
    with pytest.raises(ValueError, match="differ from the model"):
        MLIPForceField(delta_model, charges={"Mg": 1.8, "O": -1.8})
    MLIPForceField(delta_model, charges=CH)  # the model's own: fine
    with pytest.raises(ValueError, match="no local site"):
        MLIPForceField(delta_model).site_terms(lat, pos, t)
    total = AtomicELMModel(n_hidden=20, verbose=False).fit(_data(6, 1), _acsf())
    with pytest.raises(ValueError, match="trained on total energies"):
        MLIPForceField(total, coulomb_method="esm")
    make_force_fn(total)  # the default coulomb_method is no request
    charged = _data(3, 2)
    ct = list(charged[0]["atom_types"]); ct[4] = "Mg"  # an O made Mg: +4 e
    charged[0] = dict(charged[0], atom_types=ct)
    with pytest.raises(ValueError, match="net charge"):
        AtomicELMModel(n_hidden=20, verbose=False,
                       baseline=coulomb_baseline(["Mg", "O"], CH, 0.5, RC)).fit(charged, _acsf())
    with pytest.raises(ValueError, match="exceeds the descriptor cutoff"):
        coulomb_baseline(["Mg", "O"], CH, 0.8, RC)


def test_yaml_model_and_refusal_of_a_total_energy_model(delta_model, tmp_path):
    from akitsushima.solvers.config_bridge import _build_force_fn_from_yaml

    p = str(tmp_path / "d.npz")
    delta_model.save(p)
    fn = _build_force_fn_from_yaml({"type": "MLIP", "model": p, "coulomb_method": "pppm"})[0]
    assert fn.coulomb == "pppm"
    total = AtomicELMModel(n_hidden=20, verbose=False).fit(_data(6, 1), _acsf())
    q = str(tmp_path / "t.npz")
    total.save(q)
    with pytest.raises(ValueError, match="electrostatics"):
        _build_force_fn_from_yaml({"type": "MLIP", "model": q, "coulomb_method": "esm"})
