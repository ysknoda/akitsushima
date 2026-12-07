"""Shared symmetry core (ADR-0077 decision 5): the reference
implementation that other packages copy and check against the
conformance fixtures in ``tests/data/symmetry_conformance/``.

- K1 ``gset``: a structure as a G-set -- Wyckoff orbits (the connected
  components of the action groupoid), site-symmetry groups (its isotropy
  groups), orbit sizes and identity keys.
- K2 ``subgroups``: the subgroup category -- the finite factor group
  G/T, t-subgroups, k-subgroups from superlattices (Hermite normal
  form), index, Wyckoff splitting by double cosets, transformation paths
  as spans.
- K3 ``local``: local-symmetry classes -- clusters compared by a
  descriptor, with a morphism (an isometry) kept only to the class
  representative, because equivalence within a tolerance is not
  transitive.
- K4 ``laws`` (ADR-0077 decisions 1 and 3): the law suite over a force
  field (invariances, finite differences, cutoff continuity, additivity)
  and the laws each fitted force field declares; imported as
  ``akitsushima.symmetry.laws`` by ``fit`` / ``mlip`` and the tests.
- K5 ``patterns``: orbits of decorations and neighbour patterns under a
  finite permutation group (Burnside's lemma and explicit orbits).
- a2 ``basis_counts`` (ADR-0077 decision 2): basis-function counts of
  the ACSF, the moment tensors and the quadratic model from orbit
  counting, against the declared count and the numerical rank.

Only the functions that read a structure's operations (K1, the
operation-reading helpers of K2 and the fixture generator) need spglib,
the optional extra ``pip install akitsushima[symmetry]`` (ADR-0040).
The group algebra of K2, K3 and K5 and the laws of K4 are numpy only.
"""

from akitsushima.symmetry.gset import (
    GSet,
    WyckoffOrbit,
    primitive_gset,
    structure_gset,
)
from akitsushima.symmetry.local import (
    LocalClass,
    cluster_automorphisms,
    find_isometry,
    local_symmetry_classes,
    neighbour_cluster,
)
from akitsushima.symmetry.patterns import (
    burnside_count,
    decoration_orbits,
    point_cloud_permutations,
)
from akitsushima.symmetry.subgroups import (
    FactorGroup,
    KSubgroup,
    SplitOrbit,
    TransformationSpan,
    double_coset_count,
    hnf_matrices,
    invariant_superlattices,
    k_subgroups,
    ops_in_supercell,
    space_group_of_ops,
    t_subgroups,
    transformation_span,
    wyckoff_splitting,
)

__all__ = [
    "FactorGroup",
    "GSet",
    "KSubgroup",
    "LocalClass",
    "SplitOrbit",
    "TransformationSpan",
    "WyckoffOrbit",
    "burnside_count",
    "cluster_automorphisms",
    "decoration_orbits",
    "double_coset_count",
    "find_isometry",
    "hnf_matrices",
    "invariant_superlattices",
    "k_subgroups",
    "local_symmetry_classes",
    "neighbour_cluster",
    "ops_in_supercell",
    "point_cloud_permutations",
    "primitive_gset",
    "space_group_of_ops",
    "structure_gset",
    "t_subgroups",
    "transformation_span",
    "wyckoff_splitting",
]
