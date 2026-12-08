"""K3: local-symmetry classes (ADR-0077 decisions 4 and 5).

Two atoms are locally equivalent at radius r and tolerance tol when an
orthogonal map Q (rotation or improper rotation) takes the cluster of
neighbours of one, within r, onto the cluster of the other, species by
species, with every neighbour landing within tol of its partner.

Equivalence within a tolerance is not transitive, so the classes are not
a groupoid.  The compromise of the framework is kept literally:

1. a cheap invariant descriptor (centre species, neighbour counts per
   species, sorted neighbour distances per species) screens candidates;
2. atoms are taken in index order and compared with the representatives
   found so far; the first representative whose descriptor agrees and to
   which an isometry exists takes the atom, and that isometry is stored
   as the atom's morphism to the representative;
3. no morphism between two members is stored.  On an ideal (reference)
   structure the classes are a true groupoid and the member-to-member
   map is the composition Q_j^T Q_i; on a relaxed one it need not be.

Laws (tests/test_symmetry_core.py):

- as tol -> 0 on an ideal structure, at a radius large enough, the
  classes are the Wyckoff orbits of the global space group;
- a larger radius gives the same or finer classes (monotone);
- the local automorphism group of an atom's cluster contains the global
  site-symmetry group, so its order is a multiple of |G_x|, and it does
  not grow with the radius.

numpy only (no spglib).
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "ClassLibrary",
    "LocalClass",
    "class_partition",
    "cluster_automorphisms",
    "find_isometry",
    "local_symmetry_classes",
    "neighbour_cluster",
]


def _labels(species: Sequence) -> np.ndarray:
    return np.array([str(s) for s in species])


def neighbour_cluster(
    lattice, positions, species: Sequence, i: int, radius: float
) -> tuple[np.ndarray, np.ndarray]:
    """Vectors from atom i to every atom and periodic image within
    ``radius`` [A] (the atom itself at zero shift excluded), and their
    species.  ``positions`` are Cartesian [A]; lattice vectors are rows."""
    lattice = np.asarray(lattice, dtype=float)
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)
    sp = _labels(species)
    recip = np.linalg.inv(lattice).T
    spacing = 1.0 / np.linalg.norm(recip, axis=1)
    reach = np.ceil(radius / spacing).astype(int)
    shifts = np.array(
        [
            (a, b, c)
            for a in range(-reach[0], reach[0] + 1)
            for b in range(-reach[1], reach[1] + 1)
            for c in range(-reach[2], reach[2] + 1)
        ],
        dtype=float,
    )
    d0 = pos - pos[i]  # (N, 3)
    vec = (d0[None, :, :] + (shifts @ lattice)[:, None, :]).reshape(-1, 3)
    who = np.tile(np.arange(len(pos)), len(shifts))
    dist = np.linalg.norm(vec, axis=1)
    keep = (dist <= radius) & (dist > 1e-8)
    vec, who, dist = vec[keep], who[keep], dist[keep]
    order = np.lexsort((vec[:, 2], vec[:, 1], vec[:, 0], dist))
    return vec[order], sp[who[order]]


def _descriptor(vec: np.ndarray, sp: np.ndarray):
    keys = sorted(set(sp.tolist()))
    counts = tuple((k, int(np.sum(sp == k))) for k in keys)
    norms = {k: np.sort(np.linalg.norm(vec[sp == k], axis=1)) for k in keys}
    return counts, norms


def _descriptors_agree(da, db, tol: float) -> bool:
    if da[0] != db[0]:
        return False
    return all(
        len(da[1][k]) == 0 or np.max(np.abs(da[1][k] - db[1][k])) <= tol
        for k, _ in da[0]
    )


def _frame(a: np.ndarray, b: np.ndarray, sign: float = 1.0) -> np.ndarray:
    e1 = a / np.linalg.norm(a)
    e2 = b - (b @ e1) * e1
    e2 /= np.linalg.norm(e2)
    return np.column_stack([e1, e2, sign * np.cross(e1, e2)])


def _householder(u: np.ndarray, w: np.ndarray) -> np.ndarray:
    """An orthogonal map taking unit vector u onto unit vector w."""
    d = u - w
    if np.linalg.norm(d) < 1e-12:
        return np.eye(3)
    d /= np.linalg.norm(d)
    return np.eye(3) - 2.0 * np.outer(d, d)


def _match(va, sa, vb, sb, Q, tol_init):
    """Neighbour assignment k -> perm[k] under Q, or None."""
    img = va @ Q.T
    dist = np.linalg.norm(img[:, None, :] - vb[None, :, :], axis=2)
    dist[sa[:, None] != sb[None, :]] = np.inf
    perm = np.argmin(dist, axis=1)
    if np.any(dist[np.arange(len(va)), perm] > tol_init):
        return None
    if len(np.unique(perm)) != len(va):
        return None
    return perm


def _refine(va, vb_perm, Q_frame, normal):
    """Orthogonal Procrustes fit of Q (improper allowed), with the frame's
    normal appended so that a planar cluster keeps the frame's choice of
    the out-of-plane direction."""
    w = 1e-2 * max(float(np.mean(np.linalg.norm(va, axis=1))), 1.0)
    A = np.vstack([va, w * normal])
    B = np.vstack([vb_perm, w * (Q_frame @ normal)])
    U, _, Vt = np.linalg.svd(A.T @ B)
    return (U @ Vt).T


def _candidates(va, sa, vb, sb, tol, first_only: bool):
    """Yield (Q, perm, residual) for isometries taking cluster a onto b."""
    m = len(va)
    if m == 0:
        yield np.eye(3), np.zeros(0, dtype=np.int64), 0.0
        return
    na = np.linalg.norm(va, axis=1)
    nb = np.linalg.norm(vb, axis=1)
    rmax = float(na.max())
    i0 = int(np.argmin(na))
    a = va[i0]
    cross = np.linalg.norm(np.cross(a, va), axis=1) / (na[i0] * na)
    noncol = np.nonzero(cross > 1e-3)[0]
    tol_init = tol * (1.0 + 2.0 * rmax / na[i0])
    cand_a = np.nonzero((sb == sa[i0]) & (np.abs(nb - na[i0]) <= tol))[0]
    if len(noncol) == 0:  # collinear cluster
        for ja in cand_a:
            Q = _householder(a / na[i0], vb[ja] / nb[ja])
            perm = _match(va, sa, vb, sb, Q, tol_init)
            if perm is None:
                continue
            res = float(np.max(np.linalg.norm(va @ Q.T - vb[perm], axis=1)))
            if res <= tol:
                yield Q, perm, res
                if first_only:
                    return
        return
    i1 = int(noncol[np.argmin(na[noncol])])
    b = va[i1]
    dot_ab = float(a @ b)
    F = _frame(a, b)
    normal = F[:, 2] * rmax
    cand_b = np.nonzero((sb == sa[i1]) & (np.abs(nb - na[i1]) <= tol))[0]
    for ja in cand_a:
        for jb in cand_b:
            if jb == ja:
                continue
            if abs(float(vb[ja] @ vb[jb]) - dot_ab) > tol * (na[i0] + na[i1]):
                continue
            if np.linalg.norm(np.cross(vb[ja], vb[jb])) < 1e-3 * nb[ja] * nb[jb]:
                continue
            for sign in (1.0, -1.0):
                Qf = _frame(vb[ja], vb[jb], sign) @ F.T
                perm = _match(va, sa, vb, sb, Qf, tol_init)
                if perm is None:
                    continue
                Q = _refine(va, vb[perm], Qf, normal)
                res = float(np.max(np.linalg.norm(va @ Q.T - vb[perm], axis=1)))
                if res <= tol:
                    yield Q, perm, res
                    if first_only:
                        return


def find_isometry(va, sa, vb, sb, tol: float):
    """(Q, perm, residual) with |Q va[k] - vb[perm[k]]| <= tol for every
    neighbour k and equal species, or None.  Q is orthogonal (det +-1)."""
    va = np.asarray(va, float).reshape(-1, 3)
    vb = np.asarray(vb, float).reshape(-1, 3)
    sa, sb = _labels(sa), _labels(sb)
    if len(va) != len(vb) or sorted(sa.tolist()) != sorted(sb.tolist()):
        return None
    for hit in _candidates(va, sa, vb, sb, tol, first_only=True):
        return hit
    return None


def cluster_automorphisms(vec, sp, tol: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Every isometry (Q, perm) of a cluster onto itself: the local
    point group of the centre atom at this radius.  Distinct Q are kept
    (a planar cluster's reflection in its plane has the same perm)."""
    vec = np.asarray(vec, float).reshape(-1, 3)
    sp = _labels(sp)
    out, seen = [], set()
    for Q, perm, _ in _candidates(vec, sp, vec, sp, tol, first_only=False):
        key = tuple(np.rint(Q * 1000).astype(int).ravel())
        if key not in seen:
            seen.add(key)
            out.append((Q, perm))
    return out


@dataclass
class LocalClass:
    """One local-symmetry class.

    representative : the atom that names the class (the first in index
                     order).
    members        : every atom of the class, the representative first.
    morphisms      : member -> (Q, perm): Q maps the member's cluster
                     onto the representative's, neighbour k of the
                     member landing on neighbour perm[k].
    residuals      : member -> largest neighbour distance after Q [A].
    """

    representative: int
    members: list[int] = field(default_factory=list)
    morphisms: dict = field(default_factory=dict)
    residuals: dict = field(default_factory=dict)

    @property
    def size(self) -> int:
        return len(self.members)


def local_symmetry_classes(
    lattice,
    positions,
    species: Sequence,
    radius: float,
    tol: float,
    fractional: bool = False,
) -> list[LocalClass]:
    """Local-symmetry classes of every atom of a periodic cell (K3).

    radius : cluster radius [A]; choose it inside a gap of the radial
             distribution, so that a neighbour does not sit on the
             boundary.
    tol    : largest allowed distance between a mapped neighbour and its
             partner [A].
    """
    lattice = np.asarray(lattice, dtype=float)
    pos = np.asarray(positions, dtype=float).reshape(-1, 3)
    if fractional:
        pos = pos @ lattice
    sp = _labels(species)
    clusters = [neighbour_cluster(lattice, pos, sp, i, radius) for i in range(len(pos))]
    desc = [(sp[i], _descriptor(*clusters[i])) for i in range(len(pos))]
    classes: list[LocalClass] = []
    for i in range(len(pos)):
        vi, si = clusters[i]
        placed = False
        for c in classes:
            r = c.representative
            if desc[r][0] != desc[i][0] or not _descriptors_agree(
                desc[r][1], desc[i][1], tol
            ):
                continue
            hit = find_isometry(vi, si, *clusters[r], tol)
            if hit is None:
                continue
            c.members.append(i)
            c.morphisms[i] = (hit[0], hit[1])
            c.residuals[i] = hit[2]
            placed = True
            break
        if not placed:
            c = LocalClass(representative=i, members=[i])
            c.morphisms[i] = (np.eye(3), np.arange(len(vi)))
            c.residuals[i] = 0.0
            classes.append(c)
    return classes


def class_partition(classes: Sequence[LocalClass]) -> list[tuple[int, ...]]:
    """The classes as a sorted list of sorted atom tuples (for comparing
    with Wyckoff orbits or with another radius)."""
    return sorted(tuple(sorted(c.members)) for c in classes)


class ClassLibrary:
    """Local-symmetry classes across many structures (ADR-0077 decision 4).

    A library holds one representative cluster per class.  An atom of any
    structure joins the first representative (in insertion order) whose
    centre species and descriptor agree and to which an isometry within
    ``tol`` exists -- the leader rule of ``local_symmetry_classes``, so a
    library built from one cell gives that cell's classes.  Members are
    never compared with each other, only with representatives.

    radius : cluster radius [A] (the descriptor's r_cut in active
             learning).
    tol    : largest allowed distance between a mapped neighbour and its
             partner [A].
    """

    def __init__(self, radius: float, tol: float):
        self.radius = float(radius)
        self.tol = float(tol)
        self._reps: list[tuple] = []  # (centre, vec, sp, descriptor)

    def __len__(self) -> int:
        return len(self._reps)

    def _find(self, centre, vec, sp) -> int:
        desc = _descriptor(vec, sp)
        for j, (c, v, s, d) in enumerate(self._reps):
            if c != centre or not _descriptors_agree(d, desc, self.tol):
                continue
            if find_isometry(vec, sp, v, s, self.tol) is not None:
                return j
        return -1

    def classify(self, lattice, positions, species, add: bool = False,
                 fractional: bool = False, stop_at_new: bool = False) -> np.ndarray:
        """Class index of every atom; -1 for an atom whose environment is
        in no class.  ``add`` makes such an atom a new representative.
        ``stop_at_new`` (without ``add``) returns at the first unknown
        atom, leaving the rest at -1."""
        lattice = np.asarray(lattice, dtype=float)
        pos = np.asarray(positions, dtype=float).reshape(-1, 3)
        if fractional:
            pos = pos @ lattice
        sp = _labels(species)
        ids = np.full(len(pos), -1, dtype=np.int64)
        for i in range(len(pos)):
            vec, nsp = neighbour_cluster(lattice, pos, sp, i, self.radius)
            j = self._find(sp[i], vec, nsp)
            if j < 0 and add:
                self._reps.append((sp[i], vec, nsp, _descriptor(vec, nsp)))
                j = len(self._reps) - 1
            ids[i] = j
            if j < 0 and stop_at_new:
                break
        return ids

    def add(self, lattice, positions, species, fractional: bool = False) -> np.ndarray:
        """Classify a structure, adding its new environments as classes."""
        return self.classify(lattice, positions, species, add=True,
                             fractional=fractional)

    def covers(self, lattice, positions, species, fractional: bool = False) -> bool:
        """True when every atom's environment is already a class (the set
        criterion of ADR-0077 decision 4, Q1)."""
        ids = self.classify(lattice, positions, species, fractional=fractional,
                            stop_at_new=True)
        return bool(np.all(ids >= 0))
