"""K5: orbits of patterns under a finite permutation group (ADR-0077
decisions 2 and 5).

A pattern is a labelling of n sites with k labels (a decoration of a
cluster, the species of the neighbours in a many-body term, the slots of
a tensor index).  A finite group acts on the sites by permutations; two
patterns are equivalent when one permutation carries one onto the other.

- ``burnside_count``: the number of orbits,
  (1 / |G|) sum_g k^(cycles of g) (Burnside's lemma);
- ``decoration_orbits``: the orbits themselves, with their sizes (the
  orbit-stabiliser law: sizes sum to k^n, and within one composition
  to the multinomial coefficient);
- ``point_cloud_permutations``: the permutation group of a finite set of
  points induced by its isometries (K3's isometry search), e.g. the
  vertex group of a tetrahedral cluster.

numpy only.
"""

import itertools
from collections.abc import Sequence
from fractions import Fraction
from math import factorial

import numpy as np

from akitsushima.symmetry.local import cluster_automorphisms

__all__ = [
    "Orbit",
    "burnside_count",
    "cycle_count",
    "decoration_orbits",
    "multinomial",
    "point_cloud_permutations",
    "symmetric_group",
]


def symmetric_group(n: int) -> list[tuple[int, ...]]:
    """Every permutation of n sites."""
    return list(itertools.permutations(range(n)))


def cycle_count(perm: Sequence[int]) -> int:
    seen = [False] * len(perm)
    cycles = 0
    for i in range(len(perm)):
        if seen[i]:
            continue
        cycles += 1
        j = i
        while not seen[j]:
            seen[j] = True
            j = perm[j]
    return cycles


def burnside_count(perms: Sequence[Sequence[int]], k: int) -> int:
    """Orbits of k-labellings under the permutation group ``perms``."""
    total = sum(Fraction(k) ** cycle_count(p) for p in perms)
    n_orb = total / len(perms)
    if n_orb.denominator != 1:
        raise ValueError("burnside_count: the permutations are not a group.")
    return int(n_orb)


def multinomial(counts: Sequence[int]) -> int:
    out = factorial(sum(counts))
    for c in counts:
        out //= factorial(c)
    return out


class Orbit(tuple):
    """(representative, size, composition): the lexicographically
    smallest labelling, the orbit size and the label counts."""

    @property
    def representative(self) -> tuple[int, ...]:
        return self[0]

    @property
    def size(self) -> int:
        return self[1]

    @property
    def composition(self) -> tuple[int, ...]:
        return self[2]


def decoration_orbits(perms: Sequence[Sequence[int]], k: int) -> list[Orbit]:
    """Every orbit of k-labellings of n = len(perms[0]) sites.

    A labelling d is mapped by p to d' with d'[i] = d[p[i]].  Orbits are
    returned in order of their smallest member.
    """
    n = len(perms[0])
    seen: set[tuple[int, ...]] = set()
    out = []
    for deco in itertools.product(range(k), repeat=n):
        if deco in seen:
            continue
        orb = {tuple(deco[p[i]] for i in range(n)) for p in perms}
        seen |= orb
        comp = tuple(deco.count(c) for c in range(k))
        out.append(Orbit((min(orb), len(orb), comp)))
    return out


def point_cloud_permutations(
    points, tol: float = 1e-6, labels: Sequence | None = None
) -> list[tuple[int, ...]]:
    """The permutations of a finite point set induced by its isometries
    about the centroid (all orthogonal maps, proper and improper), as
    found by the K3 isometry search.  ``labels`` restricts the maps to
    those that keep each point's label."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    rel = pts - pts.mean(axis=0)
    lab = ["x"] * len(pts) if labels is None else list(labels)
    # Points at the centroid have zero vectors; the search needs the rest.
    if np.any(np.linalg.norm(rel, axis=1) < 1e-12):
        raise ValueError("point_cloud_permutations: a point sits at the centroid.")
    autos = cluster_automorphisms(rel, lab, tol)
    return sorted({tuple(int(v) for v in perm) for _, perm in autos})
