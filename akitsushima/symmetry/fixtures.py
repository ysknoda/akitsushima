"""Conformance fixtures of the shared symmetry core (ADR-0077 decision 6).

Six JSON files, one per category, each self-describing: the structures
(lattice rows, fractional positions, species numbers), the tolerance,
the spglib version, the values and the laws they satisfy.  Packages that
copy K1 / K2 / K3 / K5 load these files and check their copy against
them.  Regenerating them is a deliberate act, recorded in the commit
that does it (ADR-0077, Consequences).

    python -m akitsushima.symmetry.fixtures --out tests/data/symmetry_conformance

The lattice parameters are placeholders chosen to avoid accidental
symmetry (a = 1, c/a = 1.633 ...); the symmetry results do not depend on
them, except the K3 radii, which are in Angstrom for the Si cell given.
"""

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

from akitsushima.solvers.symmetry import require_spglib
from akitsushima.symmetry.gset import primitive_gset, structure_gset
from akitsushima.symmetry.local import class_partition, local_symmetry_classes
from akitsushima.symmetry.patterns import (
    burnside_count,
    decoration_orbits,
    multinomial,
    point_cloud_permutations,
)
from akitsushima.symmetry.subgroups import (
    FactorGroup,
    hnf_matrices,
    invariant_superlattices,
    k_subgroups,
    maximal,
    op_key,
    t_subgroups,
    transformation_span,
    wyckoff_splitting,
)

__all__ = ["FILES", "K1_STRUCTURES", "generate", "main", "write"]

SCHEMA = "akitsushima-symmetry-conformance/1"
ADR = "akitsushima ADR-0077 decision 6"
K1_SYMPREC = 1e-3
K2_SYMPREC = 1e-5

_S3 = math.sqrt(3.0)


def _hexlat(a, c):
    return [[a, 0.0, 0.0], [-a / 2, a * _S3 / 2, 0.0], [0.0, 0.0, c]]


def _cub(a):
    return [[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]


_FCC = [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]]
_DIA = _FCC + [[x + 0.25 for x in p] for p in _FCC]
_U = 3 / 8

# The ten K1 structures (name -> lattice rows, fractional positions,
# species numbers), as in the framework's check_sym.py.
K1_STRUCTURES = {
    "SC": (_cub(1.0), [[0, 0, 0]], [1]),
    "FCC": (_cub(1.0), _FCC, [1] * 4),
    "BCC": (_cub(1.0), [[0, 0, 0], [0.5, 0.5, 0.5]], [1] * 2),
    "HCP": (
        _hexlat(1.0, 1.633),
        [[1 / 3, 2 / 3, 1 / 4], [2 / 3, 1 / 3, 3 / 4]],
        [1] * 2,
    ),
    "Diamond": (_cub(1.0), _DIA, [6] * 8),
    "ZincBlende": (_cub(1.0), _DIA, [30] * 4 + [16] * 4),
    "Wurtzite": (
        _hexlat(1.0, 1.633),
        [
            [1 / 3, 2 / 3, 0],
            [2 / 3, 1 / 3, 0.5],
            [1 / 3, 2 / 3, _U],
            [2 / 3, 1 / 3, 0.5 + _U],
        ],
        [30, 30, 8, 8],
    ),
    "Graphite": (
        _hexlat(1.0, 2.7),
        [[0, 0, 0.25], [0, 0, 0.75], [1 / 3, 2 / 3, 0.25], [2 / 3, 1 / 3, 0.75]],
        [6] * 4,
    ),
    "Lonsdaleite": (
        _hexlat(1.0, 1.633),
        [
            [1 / 3, 2 / 3, 1 / 16],
            [2 / 3, 1 / 3, 9 / 16],
            [1 / 3, 2 / 3, 7 / 16],
            [2 / 3, 1 / 3, 15 / 16],
        ],
        [6] * 4,
    ),
    "Graphene_AA": (
        _hexlat(1.0, 1.35),
        [[1 / 3, 2 / 3, 0], [2 / 3, 1 / 3, 0]],
        [6] * 2,
    ),
}

FILES = {
    "k1": "k1_structures.json",
    "k2_t": "k2_t_subgroup.json",
    "k2_k": "k2_k_subgroup.json",
    "k2_span": "k2_bain_span.json",
    "k3": "k3_si_vacancy.json",
    "k5": "k5_tetrahedron_decorations.json",
}


def _r(x, nd=10):
    """Round floats for JSON so that regeneration is byte-stable."""
    if isinstance(x, float):
        v = round(x, nd)
        return 0.0 if v == 0 else v
    if isinstance(x, (list, tuple)):
        return [_r(v, nd) for v in x]
    if isinstance(x, np.ndarray):
        return _r(x.tolist(), nd)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return _r(float(x), nd)
    return x


def _struct(lat, frac, nums) -> dict:
    return {
        "lattice": _r(lat),
        "frac_positions": _r(frac),
        "numbers": list(map(int, nums)),
    }


def _ops(rot, trans) -> dict:
    keys = sorted(op_key(r, t) for r, t in zip(rot, trans))
    return {
        "rotations": [list(np.array(k[0]).reshape(3, 3).tolist()) for k in keys],
        "translations": [[v / 1_000_000 for v in k[1]] for k in keys],
    }


def _header(spglib, category: str, description: str, laws: list[str]) -> dict:
    return {
        "schema": SCHEMA,
        "source": ADR,
        "category": category,
        "description": description,
        "spglib_version": str(spglib.__version__),
        "generated_by": "python -m akitsushima.symmetry.fixtures",
        "conventions": (
            "Lattice vectors are rows [A]; positions are fractional; an "
            "operation (R, t) acts on fractional column vectors as "
            "f' = R f + t, t modulo 1.  Orbit sizes are per cell as given; "
            "n_o is per primitive cell; |G_x| is the order of the site's "
            "point group."
        ),
        "laws": laws,
    }


def _k1(spglib) -> dict:
    out = []
    for name, (lat, frac, nums) in K1_STRUCTURES.items():
        g = structure_gset(lat, frac, nums, symprec=K1_SYMPREC, fractional=True)
        p = primitive_gset(lat, frac, nums, symprec=K1_SYMPREC, fractional=True)
        n_prim = p.n_atoms
        n_o = sorted(o.size_primitive for o in p.orbits)
        gx = [o.site_symmetry_order for o in sorted(p.orbits, key=lambda o: o.size)]
        gmean = sum(o.size_primitive * o.site_symmetry_order for o in p.orbits) / n_prim
        if n_prim == 1:
            h = 0.0
        else:
            h = -sum((n / n_prim) * math.log(n / n_prim) for n in n_o) / math.log(
                n_prim
            )
            h = 0.0 if abs(h) < 1e-12 else h
        out.append(
            {
                "name": name,
                "structure": _struct(lat, frac, nums),
                "number": g.number,
                "international": g.international,
                "pointgroup": g.pointgroup,
                "point_group_order": g.point_group_order,
                "n_ops_in_cell": g.n_ops,
                "n_atoms_cell": g.n_atoms,
                "n_atoms_primitive": n_prim,
                "orbits": [
                    {
                        "atoms": list(o.atoms),
                        "species": o.species,
                        "wyckoff": o.wyckoff,
                        "site_symmetry": o.site_symmetry,
                        "site_symmetry_order": o.site_symmetry_order,
                        "size_cell": o.size,
                        "size_primitive": o.size_primitive,
                    }
                    for o in g.orbits
                ],
                "wyckoff_key": [
                    g.wyckoff_key()[0],
                    [list(x) for x in g.wyckoff_key()[1]],
                ],
                "identity_key": [
                    g.identity_key()[0],
                    [list(x) for x in g.identity_key()[1]],
                ],
                "descriptors": {
                    "n_orbits": len(p.orbits),
                    "n_o": n_o,
                    "site_symmetry_order_min": min(gx),
                    "site_symmetry_order_mean": _r(gmean),
                    "orbit_entropy": _r(h),
                },
            }
        )
    return {
        **_header(
            spglib,
            "K1",
            "Ten reference structures as G-sets: space group, Wyckoff orbits, "
            "site symmetries, orbit sizes, identity keys and the symmetry "
            "descriptors of tamanoya t1.  orbit_entropy = -sum p ln p / ln N "
            "with p = n_o / N over the primitive cell, 0 for N = 1.",
            [
                "sum of orbit sizes = number of atoms (cell and primitive cell)",
                "size_cell x site_symmetry_order = n_ops_in_cell",
                "size_primitive x site_symmetry_order = point_group_order",
            ],
        ),
        "symprec": K1_SYMPREC,
        "structures": out,
    }


def _fcc_prim(a):
    return (0.5 * a * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], float)).tolist()


def _k2_t(spglib) -> dict:
    lat = _fcc_prim(5.43)
    frac = [[0, 0, 0], [0.25, 0.25, 0.25]]
    par = structure_gset(lat, frac, [14, 14], symprec=K2_SYMPREC, fractional=True)
    chi = structure_gset(lat, frac, [30, 16], symprec=K2_SYMPREC, fractional=True)
    G = FactorGroup(par.rotations, par.translations)
    h = frozenset(G.indices_of(chi.rotations, chi.translations))
    subs = t_subgroups(
        par.rotations, par.translations, lattice=lat, identify=True, symprec=K2_SYMPREC
    )
    mx = maximal(subs, G.order)
    split = wyckoff_splitting(par, chi.rotations, chi.translations)
    return {
        **_header(
            spglib,
            "K2 t-subgroup",
            "Diamond Fd-3m (227) -> zinc blende F-43m (216), a t-subgroup of "
            "index 2, both in the same fcc primitive cell (a = 5.43 A).  Also "
            "the census of all t-subgroups of 227 (the subgroups of G/T).",
            [
                "child operations are a subset of the parent operations",
                "index = |G/T| / |H/T|",
                "per parent orbit: sum of split sizes = parent size",
                "per parent orbit: number of split orbits = |H\\G/G_x|",
                "maximal t-subgroups of Fd-3m: 203, 210, 216, 3 x 141, 4 x 166",
            ],
        ),
        "symprec": K2_SYMPREC,
        "parent": {
            "structure": _struct(lat, frac, [14, 14]),
            "number": par.number,
            "international": par.international,
            "n_ops": par.n_ops,
            "ops": _ops(par.rotations, par.translations),
        },
        "child": {
            "structure": _struct(lat, frac, [30, 16]),
            "number": chi.number,
            "international": chi.international,
            "n_ops": chi.n_ops,
            "ops": _ops(chi.rotations, chi.translations),
        },
        "child_subset_of_parent": h <= frozenset(range(G.order)),
        "child_in_t_subgroup_list": any(s.elements == h for s in subs),
        "index": G.order // len(h),
        "splitting": [
            {
                "parent_atoms": list(s.parent_atoms),
                "child_sizes": s.child_sizes,
                "double_cosets": s.double_cosets,
            }
            for s in split
        ],
        "t_subgroups_of_parent": {
            "count": len(subs),
            "maximal": sorted([s.number, s.order] for s in mx),
            "orders": sorted(s.order for s in subs),
        },
    }


def _k2_k(spglib) -> dict:
    a, c = 3.0, 3.3
    lat1 = _hexlat(a, c)
    frac1 = [[0, 0, 0], [1 / 3, 2 / 3, 0.5], [2 / 3, 1 / 3, 0.5]]
    lat2 = _hexlat(a, 2 * c)
    frac2 = [
        [0, 0, 0],
        [0, 0, 0.5],
        [1 / 3, 2 / 3, 0.25],
        [2 / 3, 1 / 3, 0.25],
        [2 / 3, 1 / 3, 0.75],
        [1 / 3, 2 / 3, 0.75],
    ]
    p1 = structure_gset(lat1, frac1, [13, 5, 5], symprec=K2_SYMPREC, fractional=True)
    p2 = structure_gset(
        lat2, frac2, [13, 13, 5, 5, 5, 5], symprec=K2_SYMPREC, fractional=True
    )
    ch = structure_gset(
        lat2, frac2, [40, 40, 4, 14, 4, 14], symprec=K2_SYMPREC, fractional=True
    )
    pk = {op_key(r, t) for r, t in zip(p2.rotations, p2.translations)}
    ck = {op_key(r, t) for r, t in zip(ch.rotations, ch.translations)}
    split = wyckoff_splitting(p2, ch.rotations, ch.translations)
    census = {}
    for n in (2, 3, 4):
        ks = k_subgroups(
            p1.rotations,
            p1.translations,
            n,
            lattice=lat1,
            identify=True,
            symprec=K2_SYMPREC,
        )
        lats = invariant_superlattices(p1.rotations, n)
        types: dict[str, int] = {}
        for k in ks:
            types[str(k.number)] = types.get(str(k.number), 0) + 1
        census[str(n)] = {
            "hnf_count": len(hnf_matrices(n)),
            "invariant_superlattices": [M.tolist() for M in lats],
            "k_subgroup_count": len(ks),
            "k_subgroup_types": dict(sorted(types.items())),
        }
    ks2 = k_subgroups(p1.rotations, p1.translations, 2)
    child_found = any(
        {op_key(r, t) for r, t in zip(k.rotations, k.translations)} == ck for k in ks2
    )
    return {
        **_header(
            spglib,
            "K2 k-subgroup",
            "AlB2-type P6/mmm (191) -> ZrBeSi-type P6_3/mmc (194) with c "
            "doubled, a k-subgroup of index 2 (a = 3.0 A, c = 3.3 A).  The "
            "parent is also given in the doubled cell, where its 48 "
            "operations contain the child's 24.  The census lists every "
            "k-subgroup of 191 of index 2, 3 and 4 from the Hermite normal "
            "forms (rows = sublattice vectors in the parent basis).",
            [
                "child operations are a subset of the parent operations in the doubled cell",
                "index = |G/T'| / |H/T'|",
                "per parent orbit: sum of split sizes = parent size",
                "per parent orbit: number of split orbits = |H\\G/G_x|",
                "the child is one of the enumerated k-subgroups of index 2",
                "number of HNFs of determinant n = number of sublattices of index n (1, 7, 13, 35)",
            ],
        ),
        "symprec": K2_SYMPREC,
        "parent_primitive": {
            "structure": _struct(lat1, frac1, [13, 5, 5]),
            "number": p1.number,
            "n_ops": p1.n_ops,
        },
        "parent_doubled": {
            "structure": _struct(lat2, frac2, [13, 13, 5, 5, 5, 5]),
            "number": p2.number,
            "n_ops": p2.n_ops,
            "supercell": [[1, 0, 0], [0, 1, 0], [0, 0, 2]],
        },
        "child": {
            "structure": _struct(lat2, frac2, [40, 40, 4, 14, 4, 14]),
            "number": ch.number,
            "international": ch.international,
            "n_ops": ch.n_ops,
            "ops": _ops(ch.rotations, ch.translations),
        },
        "child_subset_of_parent": ck <= pk,
        "index": p2.n_ops // ch.n_ops,
        "child_in_k_subgroup_list": child_found,
        "splitting": [
            {
                "parent_atoms": list(s.parent_atoms),
                "child_sizes": s.child_sizes,
                "double_cosets": s.double_cosets,
            }
            for s in split
        ],
        "census": census,
    }


def _k2_span(spglib) -> dict:
    ratios = [1.0, 1.2, math.sqrt(2.0)]
    frac = [[0, 0, 0], [0.5, 0.5, 0.5]]
    conv = transformation_span(
        [np.diag([1.0, 1.0, r]) for r in ratios], frac, [26, 26], symprec=K2_SYMPREC
    )
    P = np.array([[-0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, -0.5]])
    prim = transformation_span(
        [P @ np.diag([1.0, 1.0, r]) for r in ratios],
        [[0, 0, 0]],
        [26],
        symprec=K2_SYMPREC,
    )

    def leg(sp, which):
        g = getattr(sp, which)
        return {"number": g.number, "international": g.international, "n_ops": g.n_ops}

    def block(sp, cell, frac_):
        return {
            "cell": cell,
            "frac_positions": frac_,
            "left": leg(sp, "left"),
            "apex": leg(sp, "apex"),
            "right": leg(sp, "right"),
            "apex_in_left": sp.apex_in_left,
            "apex_in_right": sp.apex_in_right,
            "index_left": sp.index_left,
            "index_right": sp.index_right,
        }

    return {
        **_header(
            spglib,
            "K2 span",
            "The Bain path as a span 229 <- 139 -> 225: a body-centred "
            "tetragonal cell (a = 1) at c/a = 1, 1.2 and sqrt(2).  In the "
            "2-atom conventional cell only the operations that preserve the "
            "tetragonal cell lattice are integer matrices (225 shows 32); in "
            "the primitive cell (rows of P times the conventional lattice) "
            "every operation is, and both legs have index 3.",
            [
                "apex operations are a subset of each end's operations in the common cell",
                "index = |end| / |apex| (3 and 3 in the primitive cell)",
            ],
        ),
        "symprec": K2_SYMPREC,
        "c_over_a": _r(ratios),
        "species": [26],
        "conventional": block(conv, "diag(1, 1, c/a), 2 atoms", frac),
        "primitive": block(
            prim,
            "P @ diag(1, 1, c/a), P = 1/2 [[-1,1,1],[1,-1,1],[1,1,-1]]",
            [[0, 0, 0]],
        ),
    }


SI_A = (
    5.431  # Si lattice constant at room temperature [A] (NIST SRM 640 series ~5.4311)
)
K3_RADII = [2.5, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
K3_TOL = 1e-6


def si_vacancy_cell():
    """The 2 x 2 x 2 conventional Si cell (64 atoms) with atom 0 removed."""
    base = np.array([[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    basis = np.vstack([base, base + 0.25])
    pos = np.array(
        [
            (b + [i, j, k]) / 2
            for i in range(2)
            for j in range(2)
            for k in range(2)
            for b in basis
        ]
    )
    return np.eye(3) * 2 * SI_A, pos[1:], [14] * 63


def _k3(spglib) -> dict:
    lat, frac, nums = si_vacancy_cell()
    g = structure_gset(lat, frac, nums, symprec=K2_SYMPREC, fractional=True)
    orbits = sorted(tuple(o.atoms) for o in g.orbits)
    radii = []
    for r in K3_RADII:
        cl = local_symmetry_classes(lat, frac @ lat, nums, r, K3_TOL)
        part = class_partition(cl)
        radii.append(
            {
                "radius": r,
                "n_classes": len(part),
                "class_sizes": sorted(len(p) for p in part),
                "equals_orbits": part == orbits,
            }
        )
    return {
        **_header(
            spglib,
            "K3",
            "Si 2x2x2 conventional cell (64 atoms, a = 5.431 A) with atom 0 "
            "removed: P-43m (215), nine orbits.  Local-symmetry classes at "
            "tolerance 1e-6 A for growing cluster radii [A].",
            [
                "sum of orbit sizes = 63; size x |G_x| = n_ops_in_cell",
                "every Wyckoff orbit lies inside one local class (classes are coarser)",
                "a larger radius gives the same or finer classes (monotone)",
                "at a large enough radius and tol -> 0 the classes are the orbits",
            ],
        ),
        "symprec": K2_SYMPREC,
        "tolerance": K3_TOL,
        "structure": _struct(lat, frac, nums),
        "number": g.number,
        "international": g.international,
        "n_ops_in_cell": g.n_ops,
        "orbit_sizes": g.orbit_sizes,
        "site_symmetries": g.site_symmetries,
        "orbits": [
            {
                "atoms": list(o.atoms),
                "wyckoff": o.wyckoff,
                "site_symmetry": o.site_symmetry,
                "site_symmetry_order": o.site_symmetry_order,
                "size": o.size,
            }
            for o in g.orbits
        ],
        "local_classes": radii,
    }


K5_CLUSTERS = {
    # Regular tetrahedron of nearest neighbours in fcc (cube edge a = 1).
    "fcc": [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
    # Irregular tetrahedron in bcc: two cube corners a apart, two body
    # centres a apart; four edges sqrt(3) a / 2.
    "bcc": [[0, 0, 0], [1, 0, 0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5]],
}


def _k5(spglib) -> dict:
    out = {}
    for name, pts in K5_CLUSTERS.items():
        p = np.array(pts, float)
        edges = sorted(
            round(float(np.linalg.norm(p[i] - p[j])), 4)
            for i, j in itertools.combinations(range(4), 2)
        )
        perms = point_cloud_permutations(p)
        entry = {
            "vertices": pts,
            "edge_lengths": edges,
            "vertex_group_order": len(perms),
            "vertex_group": [list(q) for q in perms],
        }
        for k in (2, 3):
            orbs = decoration_orbits(perms, k)
            comps: dict[str, list[int]] = {}
            for o in orbs:
                comps.setdefault(",".join(map(str, o.composition)), []).append(o.size)
            entry[f"k{k}"] = {
                "n_decorations": k**4,
                "n_orbits": len(orbs),
                "burnside": burnside_count(perms, k),
                "orbits_by_composition": {
                    c: {
                        "sizes": sorted(s),
                        "multinomial": multinomial(list(map(int, c.split(",")))),
                    }
                    for c, s in sorted(comps.items(), reverse=True)
                },
            }
        out[name] = entry
    return {
        **_header(
            spglib,
            "K1/K5",
            "Decorations of a tetrahedral cluster by k species under the "
            "cluster's own vertex group (all isometries, found by the K3 "
            "search).  Compositions are label counts (n_0, n_1[, n_2]).",
            [
                "number of orbits = Burnside count",
                "sum of orbit sizes = k^4",
                "per composition: sum of orbit sizes = multinomial coefficient",
                "fcc: 16 -> 5 and 81 -> 15; bcc: 6 orbits, (2,2) splitting into 2 and 4, and 21",
            ],
        ),
        "clusters": out,
    }


def generate() -> dict[str, dict]:
    """Every fixture, keyed as in FILES."""
    spglib = require_spglib()
    return {
        "k1": _k1(spglib),
        "k2_t": _k2_t(spglib),
        "k2_k": _k2_k(spglib),
        "k2_span": _k2_span(spglib),
        "k3": _k3(spglib),
        "k5": _k5(spglib),
    }


def dumps(doc: dict) -> str:
    return json.dumps(doc, indent=1, sort_keys=False) + "\n"


def write(out_dir) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for key, doc in generate().items():
        path = out_dir / FILES[key]
        path.write_text(dumps(doc))
        paths.append(path)
    return paths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Write the conformance fixtures of the symmetry core (ADR-0077)."
    )
    ap.add_argument(
        "--out",
        default="tests/data/symmetry_conformance",
        help="output directory (default: %(default)s)",
    )
    args = ap.parse_args(argv)
    for p in write(args.out):
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
