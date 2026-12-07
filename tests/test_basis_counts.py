"""a2: basis-function counts by orbit counting (ADR-0077 decision 2).

Law: the number of linearly independent functions of the ACSF used by
the atom-centred linear / quadratic models (ADR-0076), of the moment
tensors of the G5 kernel (ADR-0038) and of the quadratic products equals
the orbit count of their species-labelled patterns; it is checked
against the numerical rank on generic configurations.  The declared
count can exceed it: a G5 grid zeta {1, 2, 4} x lambda +-1 spans only
the polynomials of degree <= 4 in cos theta, one function fewer than
declared per (eta, species pair).  The ablation (no swap of the two
neighbours of a pair) over-counts whenever there are two or more species.
"""

import numpy as np
import pytest

from akitsushima.fitting.descriptors.acsf import ACSF
from akitsushima.symmetry.basis_counts import (
    acsf_basis_count,
    acsf_numerical_rank,
    angular_span_rank,
    moment_tensor_counts,
    quadratic_basis_count,
    random_configurations,
)

Z124 = {"eta": [0.0, 0.05], "zeta": [1, 2, 4], "lambda": [-1, 1]}

CASES = {
    # The Si SW template of the CLI (templates.py, mlip section).
    "si_template": (
        ["Si"],
        3.771,
        {"eta": [12.5], "rs": [2.0, 2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.6]},
        None,
        Z124,
        (21, 19, 19),
    ),
    # The GeSn ACSF of the CLI tests and the active-learning template.
    "gesn_template": (
        ["Ge", "Sn"],
        5.0,
        {"eta": [12.5], "rs": [2.0, 2.4, 2.8, 3.2, 3.6, 4.0, 4.4, 4.8]},
        None,
        Z124,
        (52, 46, 56),
    ),
    # The grid of test_mlip_atom_linear / test_mlip_atom_centred.
    "aln_test_grid": (
        ["Al", "N"],
        5.0,
        {"eta": [0.5, 2.0], "rs": [0.0]},
        None,
        {"eta": [0.05], "zeta": [1, 2], "lambda": [-1, 1]},
        (16, 13, 16),
    ),
    # Three species, G4 and G5 together, a non-integer zeta.
    "ternary_g4_g5": (
        ["Al", "Ga", "N"],
        5.0,
        {"eta": [0.5, 2.0], "rs": [0.0, 1.0]},
        {"eta": [0.01], "zeta": [1, 2, 4], "lambda": [-1, 1]},
        {"eta": [0.05], "zeta": [1, 1.5, 2, 4], "lambda": [-1, 1]},
        (96, 84, 120),
    ),
}


def _acsf(case):
    sp, rc, g2, g4, g5, _ = CASES[case]
    return ACSF.from_grid(sp, rc, g2=g2, g4=g4, g5=g5)


def test_angular_span_rank_exact():
    pm = lambda zs: [(z, l) for z in zs for l in (-1, 1)]
    assert angular_span_rank(pm([1])) == 2
    assert angular_span_rank(pm([1, 2])) == 3
    assert angular_span_rank(pm([1, 2, 4])) == 5  # 6 declared
    assert angular_span_rank(pm([1, 2, 3, 4])) == 5  # 8 declared
    assert angular_span_rank([(4, 1)]) == 1
    assert angular_span_rank(pm([4])) == 2
    assert angular_span_rank(pm([1, 1.5])) == 4  # 1.5: one function each
    assert angular_span_rank([(2, 1), (2, 1)]) == 1  # duplicates collapse


@pytest.mark.parametrize("case", list(CASES))
def test_orbit_count_equals_numerical_rank(case):
    d = _acsf(case)
    declared, predicted, ablation = CASES[case][-1]
    bc = acsf_basis_count(d)
    assert (bc.declared, bc.predicted, bc.ablation) == (declared, predicted, ablation)
    # The species layout of the descriptor is the orbit count with the
    # swap of the two neighbours (S (S + 1) / 2 pair blocks).
    assert bc.detail["declared_from_orbits"] == bc.declared
    configs = random_configurations(d.species, n_configs=30, n_atoms=12, seed=1)
    ranks = acsf_numerical_rank(d, configs)
    assert set(ranks) == set(d.species)
    for s, (r, last, below) in ranks.items():
        assert r == predicted, (case, s)
        assert last > 1e-7 and below < 1e-13, (case, s, last, below)  # clear gap


def test_template_grid_carries_one_redundant_g5_per_eta_and_pair():
    """The finding of a2: zeta {1, 2, 4} x lambda +-1 is 6 functions that
    span 5 (D_0..D_4 of ADR-0038), so every (eta, species pair) block has
    one exact linear dependency."""
    bc = acsf_basis_count(_acsf("gesn_template"))
    n_pairs, n_eta = 3, 2
    assert bc.redundant == n_pairs * n_eta * 1
    # The moment kernel computes exactly the independent ones.
    assert bc.detail["moment_contractions_per_pair"] == {"eta=0": 5, "eta=0.05": 5}
    assert sum(bc.detail["angular_span_rank"].values()) == 10


def test_ablation_shows_the_swap_symmetry():
    for case in CASES:
        bc = acsf_basis_count(_acsf(case))
        S = bc.detail["species"]
        assert bc.detail["pair_orbits"] == S * (S + 1) // 2
        assert bc.detail["pair_orbits_without_swap"] == S * S
        assert (bc.ablation > bc.predicted) == (S > 1)


def test_moment_tensor_components_are_orbits():
    for row in moment_tensor_counts(8):
        n = row["rank"]
        assert row["declared"] == row["orbits"] == (n + 1) * (n + 2) // 2
        assert row["ablation"] == 3**n == row["weights_sum"]
        assert row["weights_are_orbit_sizes"]


@pytest.mark.slow
def test_quadratic_products_are_orbits_of_index_pairs():
    from test_mlip_atom_linear import _acsf as lin_acsf
    from test_mlip_atom_linear import _random_structs

    from akitsushima.fitting.models.atomic import AtomicLinearModel

    m = AtomicLinearModel(
        quadratic=True, quadratic_k=7, r0=0.1, eps0=0.01, verbose=False
    )
    m.fit(_random_structs(14, 0), lin_acsf())
    u = m.units[0]
    bc = quadratic_basis_count(m._k, u._W)
    assert (bc.declared, bc.predicted, bc.numerical_rank) == (28, 28, 28)
    assert bc.ablation == 49
    # Without the top-k restriction the squares would need D (D + 1) / 2.
    assert quadratic_basis_count(3).predicted == 6


def test_random_configurations_respect_min_distance():
    for L, pos, types in random_configurations(["Si", "Ge"], n_configs=5, seed=4):
        frac = pos @ np.linalg.inv(L)
        d = (frac[:, None] - frac[None] + 0.5) % 1 - 0.5
        r = np.linalg.norm(d @ L, axis=2) + np.eye(len(pos)) * 99
        assert r.min() >= 1.6 and len(types) == len(pos)


def test_acsf_angular_rank_and_exact_dependency():
    """ACSF.angular_rank (used for the CLI note) and the identity behind
    it: G(1,+) - G(1,-) = G(2,+) - G(2,-) column by column."""
    g2 = {"eta": [12.5], "rs": [2.2, 2.6]}
    old = ACSF.from_grid(
        ["Si"],
        3.771,
        g2=g2,
        g5={"eta": [0.0, 0.05], "zeta": [1, 2, 4], "lambda": [-1, 1]},
    )
    new = ACSF.from_grid(
        ["Si"],
        3.771,
        g2=g2,
        g5={"eta": [0.0, 0.05], "zeta": [1, 3, 5], "lambda": [-1, 1]},
    )
    g4 = ACSF.from_grid(
        ["Ge", "Sn"], 5.0, g2=g2, g4={"eta": [0.05], "zeta": [1, 2], "lambda": [-1, 1]}
    )
    assert old.angular_rank() == (12, 10)
    assert new.angular_rank() == (12, 12)
    assert g4.angular_rank() == (12, 9)  # 3 species pairs x (4 declared, 3 independent)

    rng = np.random.default_rng(0)
    a = 5.43
    pos = np.array(
        [
            [0, 0, 0],
            [0.25, 0.25, 0.25],
            [0.5, 0.5, 0],
            [0.75, 0.75, 0.25],
            [0.5, 0, 0.5],
            [0.75, 0.25, 0.75],
            [0, 0.5, 0.5],
            [0.25, 0.75, 0.75],
        ]
    )
    pos = (pos + rng.normal(scale=0.02, size=pos.shape)) * a
    G = old.atomic(np.eye(3) * a, pos, ["Si"] * 8)
    names = old.feature_names()[: old.n_per_atom]
    col = {n.split("_", 2)[2]: k for k, n in enumerate(names) if n.startswith("Si:g5")}
    for eta in ("0", "0.05"):

        def c(z, sign, eta=eta):
            return G[:, col[f"eta{eta}_zeta{z}_lam{sign}1"]]

        lhs, rhs = c(1, "+") - c(1, "-"), c(2, "+") - c(2, "-")
        assert np.abs(lhs).max() > 0
        assert np.allclose(lhs, rhs, rtol=1e-12, atol=1e-12 * np.abs(lhs).max())
