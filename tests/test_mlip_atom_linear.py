"""Atom-centred linear and quadratic MLIP (ADR-0010 item 5, ADR-0076):
derivatives, invariances, locality, save / load, ridge on the weights but
not the intercept, the quadratic span, the CLI and gcmc's site energies."""

import json

import numpy as np
import pytest
from test_mlip_atom_centred import (
    _acsf,
    _fd4_check,
    _random_structs,
    _sw_si_structures,
    _write_layout_b,
)

from akitsushima.fitting.mlip_engine import MLIPForceField, load_mlip_model
from akitsushima.fitting.models.atomic import AtomicLinearModel


@pytest.fixture(scope="module", params=[False, True], ids=["linear", "quadratic"])
def model(request):
    m = AtomicLinearModel(quadratic=request.param, quadratic_k=6, r0=0.1, eps0=0.01,
                          verbose=False)
    return m.fit(_random_structs(14, 0), _acsf())


def test_forces_and_stress_are_energy_derivatives(model):
    s = _random_structs(1, 40)[0]
    # strain step 1e-5: at 3e-5 - 1e-3 the difference is not monotonic in h
    # on these random cells (pairs crossing the cutoff); at 1e-5 it agrees to 3e-11
    _fd4_check(MLIPForceField(model), s["lattice"], s["positions"], s["atom_types"],
               1e-4, h_strain=1e-5)


def test_invariances_locality_and_round_trip(model, tmp_path):
    ff = MLIPForceField(model)
    s = _random_structs(1, 41)[0]
    lat, pos, types = s["lattice"], s["positions"], s["atom_types"]
    E, F, S = ff(lat, pos, types)
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    Er, Fr, Sr = ff(lat @ R.T, pos @ R.T, types)
    assert Er == pytest.approx(E, rel=1e-12)
    np.testing.assert_allclose(Fr, F @ R.T, atol=1e-10)
    np.testing.assert_allclose(Sr, R @ S @ R.T, atol=1e-12)
    perm = np.random.default_rng(1).permutation(len(types))
    assert ff(lat, pos[perm], [types[k] for k in perm])[0] == pytest.approx(E, rel=1e-12)
    sh = np.array([[i, 0, 0] for i in range(2)]) @ lat
    p2 = (pos[None] + sh[:, None]).reshape(-1, 3)
    L2 = lat.copy(); L2[0] *= 2
    E2 = ff(L2, p2, types * 2)[0]
    assert E2 == pytest.approx(2 * E, rel=1e-11)
    path = str(tmp_path / "m.npz")
    model.save(path)
    m2 = load_mlip_model(path)
    assert type(m2) is AtomicLinearModel and m2.quadratic == model.quadratic
    assert MLIPForceField(m2)(lat, pos, types)[0] == pytest.approx(E, abs=1e-10)
    assert MLIPForceField(m2).per_atom_energy  # site energies (gcmc, kappa)


def test_linear_model_has_no_hidden_units_and_picks_reg_on_validation():
    m = AtomicLinearModel(r0=0.1, eps0=0.01, verbose=False).fit(_random_structs(14, 0), _acsf())
    assert m.n_hidden == 0 and all(u._n_hid() == 0 for u in m.units)
    regs = [r for r, _ in m.reg_search_results_]
    assert len(regs) == 11 and min(regs) == pytest.approx(1e-10)
    off = m._off
    hid = np.zeros(off[-1], bool)
    pen = m._penalty(hid, off, 0.5, 1e-12)
    assert np.all(pen[off[1:] - 1] == 1e-12)            # intercepts: jitter only
    assert np.all(np.delete(pen, off[1:] - 1) == 0.5)   # weights: ridge


def test_squared_projections_span_all_quadratic_forms():
    """k (k + 1) / 2 generic (w . x)^2 are linearly independent: their
    feature matrix over random x has full rank, so x^T Q x is reachable."""
    m = AtomicLinearModel(quadratic=True, quadratic_k=7, r0=0.1, eps0=0.01, verbose=False)
    m.fit(_random_structs(14, 0), _acsf())
    u = m.units[0]
    k = m._k
    assert u._n_hid() == k * (k + 1) // 2
    assert np.all(u._W[k:] == 0.0) and np.all(u._b == 0.0)
    x = np.random.default_rng(3).normal(size=(400, u._W.shape[0]))
    H = (x @ u._W) ** 2
    assert np.linalg.matrix_rank(H) == k * (k + 1) // 2


@pytest.mark.slow
def test_cli_linear_and_quadratic_then_gcmc_site_energies(tmp_path, monkeypatch):
    import yaml
    from test_cli_smoke import _ns

    from akitsushima.cli.parser import _DISPATCH

    monkeypatch.chdir(tmp_path)
    _write_layout_b(tmp_path / "train", _sw_si_structures(16, 1))
    _write_layout_b(tmp_path / "test", _sw_si_structures(4, 2))
    desc = {"type": "acsf", "r_cut": 3.771, "g2": {"eta": [4.0], "rs": [2.2, 2.6, 3.0]},
            "g5": {"eta": [0.05], "zeta": [1, 2], "lambda": [-1, 1]}}
    for quad in (False, True):
        out = f"out_{int(quad)}"
        ml = {"output_dir": out, "form": "atom_centred", "model": "linear",
              "quadratic": quad, "quadratic_k": 5, "descriptor": desc, "r0": 0.1,
              "eps0": 0.01, "test_csv": "test/structures.csv"}
        (tmp_path / "mlip.yaml").write_text(yaml.safe_dump(
            {"structure": {"training_csv": "train/structures.csv"},
             "potential": {"species": ["Si"]}, "mlip": ml}))
        assert _DISPATCH["mlip"](_ns(tmp_path / "mlip.yaml")) == 0
        summ = json.loads((tmp_path / out / "mlip_summary.json").read_text())
        assert summ["engine"] is True and set(summ["rmse_test"]) == {"E", "F", "S"}
        m = load_mlip_model(str(tmp_path / summ["model"]))
        assert isinstance(m, AtomicLinearModel) and m.quadratic == quad
    s = _sw_si_structures(1, 3)[0]
    st = MLIPForceField(m).site_terms(s["lattice"], s["positions"], s["atom_types"])
    E = MLIPForceField(m)(s["lattice"], s["positions"], s["atom_types"])[0]
    assert st.energy == pytest.approx(E, rel=1e-12)
