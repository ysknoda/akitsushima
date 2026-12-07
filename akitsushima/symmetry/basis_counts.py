"""a2: basis-function counts derived by orbit counting (ADR-0077
decision 2, K5).

The number of linearly independent basis functions of an atom-centred
model is predicted from the orbits of its species-labelled neighbour
patterns under the model's symmetry, and compared with the count the
model declares and with the numerical rank of its feature matrix on
generic configurations.

ACSF (the linear and quadratic models of ADR-0076 use it as x):

- G2: a pattern is one neighbour labelled by its species; no symmetry
  acts on one slot, so S orbits per distinct radial function (eta, r_s).
- G4 / G5: a pattern is an unordered pair of neighbours, labelled
  (s_j, s_k); the swap of the two neighbours acts, so S (S + 1) / 2
  orbits (Burnside on S_2) per independent angular function.  Rotation
  invariance leaves cos theta_jk as the only angular variable, and for
  integer zeta (1 + lambda cos)^zeta is a polynomial in cos: the terms of
  one (eta, G4-or-G5) group span a space whose dimension is the exact
  rank of their coefficient matrix over the monomials cos^n.  A
  non-integer zeta counts as one more function.
- Ablation: without the swap the pair patterns have S^2 orbits.

Moment tensors (ADR-0038, the MTP-type kernel of G5): the stored
components of the rank-n tensor are the orbits of index tuples
{x, y, z}^n under permutation of the n slots, (n + 1)(n + 2) / 2 of
them, and each component's contraction weight is its orbit size (the
multinomial coefficient).  Ablation: 3^n without the permutation.

Quadratic model (ADR-0076): the products x_a x_b of the top k whitened
inputs are the orbits of index pairs under the swap, k (k + 1) / 2;
ablation k^2.

Excluded (stop condition of decision 2): the ELM's random hidden units,
whose count is a hyperparameter and not derivable from symmetry.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from akitsushima.symmetry.patterns import burnside_count, symmetric_group

__all__ = [
    "BasisCount",
    "acsf_basis_count",
    "acsf_numerical_rank",
    "angular_span_rank",
    "exact_rank",
    "moment_tensor_counts",
    "numerical_rank",
    "quadratic_basis_count",
    "random_configurations",
]


@dataclass
class BasisCount:
    """Declared, predicted (orbit count) and ablation counts of one
    model, with the numerical rank when it was measured."""

    model: str
    declared: int
    predicted: int
    ablation: int
    numerical_rank: int | None = None
    detail: dict = field(default_factory=dict)

    @property
    def redundant(self) -> int:
        """Declared functions that are linear combinations of others."""
        return self.declared - self.predicted


def exact_rank(rows: Sequence[Sequence[Fraction]]) -> int:
    """Rank over the rationals (Gaussian elimination in Fractions)."""
    m = [list(map(Fraction, r)) for r in rows]
    rank, n_col = 0, len(m[0]) if m else 0
    for c in range(n_col):
        piv = next((i for i in range(rank, len(m)) if m[i][c] != 0), None)
        if piv is None:
            continue
        m[rank], m[piv] = m[piv], m[rank]
        for i in range(len(m)):
            if i != rank and m[i][c] != 0:
                f = m[i][c] / m[rank][c]
                m[i] = [a - f * b for a, b in zip(m[i], m[rank])]
        rank += 1
    return rank


def angular_span_rank(terms: Sequence[tuple[float, float]]) -> int:
    """Dimension of the span of (1 + lambda x)^zeta over the given
    (zeta, lambda) terms, as functions of x = cos theta.

    Integer zeta: exact rank of the binomial coefficient vectors
    C(zeta, n) lambda^n over the monomials x^n (the prefactor 2^(1-zeta)
    does not change the span).  Each distinct non-integer (zeta, lambda)
    adds one function.
    """
    ints = sorted({(int(z), int(l)) for z, l in terms if float(z).is_integer()})
    other = {(float(z), float(l)) for z, l in terms if not float(z).is_integer()}
    if not ints:
        return len(other)
    deg = max(z for z, _ in ints)
    rows = [
        [
            Fraction(math.comb(z, n) * l**n) if n <= z else Fraction(0)
            for n in range(deg + 1)
        ]
        for z, l in ints
    ]
    return exact_rank(rows) + len(other)


def acsf_basis_count(acsf) -> BasisCount:
    """Orbit-count prediction for an ACSF descriptor (per atom)."""
    S = len(acsf.species)
    single = burnside_count([(0,)], S)  # = S
    pairs = burnside_count(symmetric_group(2), S)  # = S (S + 1) / 2
    pairs_no_swap = burnside_count([(0, 1)], S)  # = S^2
    radial = len({(e, r) for e, r in acsf.g2})
    groups: dict[tuple[float, float], list] = {}
    for eta, zeta, lam, jk in acsf._angular:
        groups.setdefault((eta, jk), []).append((zeta, lam))
    ang_declared = sum(len(v) for v in groups.values())
    ang_rank = {
        f"eta={k[0]:g},{'G4' if k[1] else 'G5'}": angular_span_rank(v)
        for k, v in groups.items()
    }
    ang = sum(ang_rank.values())
    # The moment kernel (ADR-0038) forms G5 with integer zeta from the
    # contractions D_n, n = 0 .. max zeta, per (eta, species pair).
    moments = {
        f"eta={k[0]:g}": int(max(z for z, _ in v)) + 1
        for k, v in groups.items()
        if not k[1] and all(float(z).is_integer() for z, _ in v)
    }
    return BasisCount(
        model="acsf",
        declared=int(acsf.n_per_atom),
        predicted=single * radial + pairs * ang,
        ablation=single * radial + pairs_no_swap * ang,
        detail={
            "species": S,
            "single_neighbour_orbits": single,
            "pair_orbits": pairs,
            "pair_orbits_without_swap": pairs_no_swap,
            "radial_functions": radial,
            "angular_functions_declared": ang_declared,
            "angular_span_rank": ang_rank,
            # The species layout alone (every declared function independent):
            "declared_from_orbits": single * len(acsf.g2) + pairs * ang_declared,
            "moment_contractions_per_pair": moments,
        },
    )


def moment_tensor_counts(L: int) -> list[dict]:
    """Per rank n <= L: the stored symmetric components of
    ``acsf._moment_components`` against the orbits of {x,y,z}^n under
    S_n, and each component's weight against its orbit size."""
    from akitsushima.fitting.descriptors.acsf import _moment_components

    ca, cb, cc, mult, ptr = _moment_components(L)
    out = []
    for n in range(L + 1):
        lo, hi = int(ptr[n]), int(ptr[n + 1])
        # Orbit of a component (a, b, c): the index tuples with that many
        # x, y and z, counted directly.
        sizes = [
            sum(
                1
                for t in np.ndindex(*(3,) * n)
                if (t.count(0), t.count(1), t.count(2)) == (ca[i], cb[i], cc[i])
            )
            if n <= 6
            else math.factorial(n)
            // (math.factorial(ca[i]) * math.factorial(cb[i]) * math.factorial(cc[i]))
            for i in range(lo, hi)
        ]
        out.append(
            {
                "rank": n,
                "declared": hi - lo,
                "orbits": burnside_count(symmetric_group(n), 3)
                if n <= 7
                else (n + 1) * (n + 2) // 2,
                "ablation": 3**n,
                "weights_are_orbit_sizes": bool(np.all(mult[lo:hi] == np.array(sizes))),
                "weights_sum": round(float(mult[lo:hi].sum())),
            }
        )
    return out


def quadratic_basis_count(
    k: int, W: np.ndarray | None = None, seed: int = 0
) -> BasisCount:
    """k (k + 1) / 2 products of k inputs (orbits of index pairs under
    the swap); with the model's projection matrix ``W`` (D, n_hidden)
    the numerical rank of (x W)^2 on generic x is measured too."""
    pred = burnside_count(symmetric_group(2), k)
    rank = None
    declared = pred
    if W is not None:
        declared = int(W.shape[1])
        x = np.random.default_rng(seed).normal(size=(4 * declared + 16, W.shape[0]))
        rank = numerical_rank((x @ W) ** 2)[0]
    return BasisCount(
        model="quadratic",
        declared=declared,
        predicted=pred,
        ablation=burnside_count([(0, 1)], k),
        numerical_rank=rank,
        detail={"k": k},
    )


def random_configurations(
    species: Sequence[str],
    n_configs: int = 30,
    n_atoms: int = 12,
    density_range: tuple[float, float] = (0.035, 0.06),
    min_distance: float = 1.6,
    seed: int = 0,
):
    """Generic configurations: random orthorhombic cells at a density in
    ``density_range`` [atoms / A^3], random positions at least
    ``min_distance`` [A] apart (minimum image), random species."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n_configs:
        vol = n_atoms / rng.uniform(*density_range)
        ratio = rng.uniform(0.85, 1.15, 3)
        L = np.diag(ratio * (vol / np.prod(ratio)) ** (1 / 3))
        frac: list[np.ndarray] = []
        tries = 0
        while len(frac) < n_atoms and tries < 5000:
            tries += 1
            f = rng.uniform(0, 1, 3)
            if all(
                np.linalg.norm(((f - g + 0.5) % 1 - 0.5) @ L) >= min_distance
                for g in frac
            ):
                frac.append(f)
        if len(frac) < n_atoms:
            continue
        types = [species[i] for i in rng.integers(0, len(species), n_atoms)]
        out.append((L, np.array(frac) @ L, types))
    return out


def numerical_rank(X: np.ndarray, rel_tol: float = 1e-9) -> tuple[int, float, float]:
    """(rank, s_rank / s_max, s_{rank+1} / s_max) of X with each column
    scaled to unit norm; the two ratios show the gap at the cut."""
    norms = np.linalg.norm(X, axis=0)
    Xs = X[:, norms > 0] / norms[norms > 0]
    s = np.linalg.svd(Xs, compute_uv=False)
    s = s / s[0]
    r = int(np.sum(s > rel_tol))
    below = float(s[r]) if r < len(s) else 0.0
    return r, float(s[r - 1]), below


def acsf_numerical_rank(acsf, configs, per_species: bool = True) -> dict:
    """Numerical rank of the per-atom ACSF matrix on ``configs``
    (lattice, positions, types), per centre species (each species has
    its own weights in the atom-centred models) or pooled."""
    rows, centre = [], []
    for L, pos, types in configs:
        rows.append(acsf.atomic(L, pos, types))
        centre += list(types)
    G = np.vstack(rows)
    centre = np.array(centre)
    if not per_species:
        return {"all": numerical_rank(G)}
    return {
        s: numerical_rank(G[centre == s]) for s in acsf.species if np.any(centre == s)
    }
