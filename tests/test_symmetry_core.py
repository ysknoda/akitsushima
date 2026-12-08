"""Shared symmetry core K1-K3 / K5 and its conformance fixtures
(ADR-0077 decisions 5 and 6).

- The fixtures in tests/data/symmetry_conformance/ against the values
  verified with spglib 2.7.0 when the plan was written (the oracle,
  typed in below); this part needs no spglib.
- Regenerating the fixtures reproduces the files exactly.
- The laws: orbit-stabiliser and partition (K1); Lagrange, index,
  splitting sums and double cosets, HNF counts, known maximal subgroups
  (K2); tol -> 0 limit, monotone refinement, orbits inside classes,
  composition of morphisms, local automorphisms (K3); Burnside (K5).
- The core imports without spglib; only the spglib entry points refuse.
"""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from akitsushima.symmetry.local import (
    ClassLibrary,
    class_partition,
    cluster_automorphisms,
    find_isometry,
    local_symmetry_classes,
    neighbour_cluster,
)
from akitsushima.symmetry.patterns import (
    burnside_count,
    decoration_orbits,
    multinomial,
    point_cloud_permutations,
    symmetric_group,
)
from akitsushima.symmetry.subgroups import (
    FactorGroup,
    double_coset_count,
    hnf_matrices,
)

DATA = Path(__file__).parent / "data" / "symmetry_conformance"


def _load(name):
    return json.loads((DATA / name).read_text())


# ---------------------------------------------------------------------------
# Oracle: the values of ADR-0077 decision 6 (spglib 2.7.0, 2026-12-07).
# ---------------------------------------------------------------------------

K1_ORACLE = {
    # name: (number, n_orbits, sorted {(wyckoff, site symmetry)}, n_prim,
    #        n_ops_in_cell, |P|, n_o, |G_x| per orbit, orbit entropy)
    "SC": (221, 1, [("a", "m-3m")], 1, 48, 48, [1], [48], 0.0),
    "FCC": (225, 1, [("a", "m-3m")], 1, 192, 48, [1], [48], 0.0),
    "BCC": (229, 1, [("a", "m-3m")], 1, 96, 48, [1], [48], 0.0),
    "HCP": (194, 1, [("c", "-6m2")], 2, 24, 24, [2], [12], 0.0),
    "Diamond": (227, 1, [("a", "-43m")], 2, 192, 48, [2], [24], 0.0),
    "ZincBlende": (
        216,
        2,
        [("a", "-43m"), ("c", "-43m")],
        2,
        96,
        24,
        [1, 1],
        [24, 24],
        1.0,
    ),
    "Wurtzite": (186, 2, [("b", "3m.")], 4, 12, 12, [2, 2], [6, 6], 0.5),
    "Graphite": (
        194,
        2,
        [("b", "-6m2"), ("c", "-6m2")],
        4,
        24,
        24,
        [2, 2],
        [12, 12],
        0.5,
    ),
    "Lonsdaleite": (194, 1, [("f", "3m.")], 4, 24, 24, [4], [6], 0.0),
    "Graphene_AA": (191, 1, [("c", "-6m2")], 2, 24, 24, [2], [12], 0.0),
}


def test_fixture_files_are_self_describing():
    for name in (
        "k1_structures.json",
        "k2_t_subgroup.json",
        "k2_k_subgroup.json",
        "k2_bain_span.json",
        "k3_si_vacancy.json",
        "k5_tetrahedron_decorations.json",
    ):
        d = _load(name)
        assert d["schema"] == "akitsushima-symmetry-conformance/1"
        assert d["spglib_version"]
        assert d["laws"] and d["description"] and d["conventions"]


def test_k1_fixture_matches_oracle():
    d = _load("k1_structures.json")
    got = {s["name"]: s for s in d["structures"]}
    assert list(got) == list(K1_ORACLE)
    for name, (num, n_orb, sites, n_prim, n_ops, P, n_o, gx, h) in K1_ORACLE.items():
        s = got[name]
        assert s["number"] == num, name
        assert len(s["orbits"]) == n_orb, name
        assert (
            sorted({(o["wyckoff"], o["site_symmetry"]) for o in s["orbits"]}) == sites
        )
        assert s["n_atoms_primitive"] == n_prim
        assert s["n_ops_in_cell"] == n_ops
        assert s["point_group_order"] == P
        assert s["descriptors"]["n_o"] == n_o
        assert sorted(o["site_symmetry_order"] for o in s["orbits"]) == sorted(gx)
        assert s["descriptors"]["site_symmetry_order_min"] == min(gx)
        assert s["descriptors"]["orbit_entropy"] == pytest.approx(h, abs=1e-12)
        # The laws, read from the file.
        assert sum(o["size_cell"] for o in s["orbits"]) == s["n_atoms_cell"]
        for o in s["orbits"]:
            assert o["size_cell"] * o["site_symmetry_order"] == s["n_ops_in_cell"]
            assert (
                o["size_primitive"] * o["site_symmetry_order"] == s["point_group_order"]
            )


def test_k2_t_fixture_matches_oracle():
    d = _load("k2_t_subgroup.json")
    assert (d["parent"]["number"], d["parent"]["n_ops"]) == (227, 48)
    assert (d["child"]["number"], d["child"]["n_ops"]) == (216, 24)
    assert (
        d["index"] == 2
        and d["child_subset_of_parent"]
        and d["child_in_t_subgroup_list"]
    )
    assert [(s["child_sizes"], s["double_cosets"]) for s in d["splitting"]] == [
        ([1, 1], 2)
    ]
    t = d["t_subgroups_of_parent"]
    assert t["count"] == 98  # subgroups of m-3m
    assert Counter(n for n, _ in t["maximal"]) == {
        141: 3,
        166: 4,
        203: 1,
        210: 1,
        216: 1,
    }
    # The child's operations close and sit inside the parent's (no spglib).
    P = FactorGroup(d["parent"]["ops"]["rotations"], d["parent"]["ops"]["translations"])
    H = P.indices_of(d["child"]["ops"]["rotations"], d["child"]["ops"]["translations"])
    assert P.closure(H) == frozenset(H)


def test_k2_k_fixture_matches_oracle():
    d = _load("k2_k_subgroup.json")
    assert (d["parent_primitive"]["number"], d["parent_primitive"]["n_ops"]) == (
        191,
        24,
    )
    assert (d["parent_doubled"]["number"], d["parent_doubled"]["n_ops"]) == (191, 48)
    assert (d["child"]["number"], d["child"]["n_ops"]) == (194, 24)
    assert d["child_subset_of_parent"] and d["index"] == 2
    assert d["child_in_k_subgroup_list"]
    assert [(s["child_sizes"], s["double_cosets"]) for s in d["splitting"]] == [
        ([2], 1),
        ([2, 2], 2),
    ]
    c = d["census"]
    assert [c[n]["hnf_count"] for n in ("2", "3", "4")] == [7, 13, 35]
    assert c["2"]["k_subgroup_types"] == {"191": 2, "192": 2, "193": 2, "194": 2}


def test_k2_span_fixture_matches_oracle():
    d = _load("k2_bain_span.json")
    conv, prim = d["conventional"], d["primitive"]
    assert [conv[k]["number"] for k in ("left", "apex", "right")] == [229, 139, 225]
    assert [conv[k]["n_ops"] for k in ("left", "apex", "right")] == [96, 32, 32]
    assert [prim[k]["n_ops"] for k in ("left", "apex", "right")] == [48, 16, 48]
    assert prim["apex_in_left"] and prim["apex_in_right"]
    assert (prim["index_left"], prim["index_right"]) == (3, 3)


def test_k3_fixture_matches_oracle():
    d = _load("k3_si_vacancy.json")
    assert (d["number"], d["international"]) == (215, "P-43m")
    assert d["orbit_sizes"] == [1, 3, 3, 4, 4, 12, 12, 12, 12]
    assert sum(d["orbit_sizes"]) == 63
    assert d["site_symmetries"] == ["-42.m", "-43m", "..m", ".3m"]
    for o in d["orbits"]:
        assert o["size"] * o["site_symmetry_order"] == d["n_ops_in_cell"]
    counts = [r["n_classes"] for r in d["local_classes"]]
    assert counts == sorted(counts)  # monotone in the radius
    assert d["local_classes"][-1]["equals_orbits"]


def test_k5_fixture_matches_oracle():
    d = _load("k5_tetrahedron_decorations.json")["clusters"]
    fcc, bcc = d["fcc"], d["bcc"]
    assert fcc["vertex_group_order"] == 24 and bcc["vertex_group_order"] == 8
    assert (fcc["k2"]["n_decorations"], fcc["k2"]["n_orbits"]) == (16, 5)
    assert (fcc["k3"]["n_decorations"], fcc["k3"]["n_orbits"]) == (81, 15)
    assert bcc["k2"]["n_orbits"] == 6 and bcc["k3"]["n_orbits"] == 21
    assert bcc["k2"]["orbits_by_composition"]["2,2"]["sizes"] == [2, 4]
    assert bcc["edge_lengths"] == [0.866] * 4 + [1.0] * 2
    for c in (fcc, bcc):
        for k in ("k2", "k3"):
            assert c[k]["n_orbits"] == c[k]["burnside"]
            by = c[k]["orbits_by_composition"].values()
            assert sum(sum(v["sizes"]) for v in by) == c[k]["n_decorations"]
            assert all(sum(v["sizes"]) == v["multinomial"] for v in by)


# ---------------------------------------------------------------------------
# Regeneration (spglib)
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_fixtures_regenerate_exactly():
    pytest.importorskip("spglib")
    from akitsushima.symmetry import fixtures

    for key, doc in fixtures.generate().items():
        stored = (DATA / fixtures.FILES[key]).read_text()
        assert fixtures.dumps(doc) == stored, key


# ---------------------------------------------------------------------------
# K1 laws (spglib)
# ---------------------------------------------------------------------------


def _k1_structures():
    from akitsushima.symmetry.fixtures import K1_STRUCTURES

    return K1_STRUCTURES


def test_k1_laws_and_keys():
    pytest.importorskip("spglib")
    from akitsushima.symmetry.gset import primitive_gset, structure_gset

    for name, (lat, frac, nums) in _k1_structures().items():
        g = structure_gset(lat, frac, nums, symprec=1e-3, fractional=True)
        p = primitive_gset(lat, frac, nums, symprec=1e-3, fractional=True)
        assert g.law_violations() == [] and p.law_violations() == [], name
        assert g.complete and p.complete
        assert p.n_ops == p.point_group_order
        assert g.identity_key() == p.identity_key(), name
        assert g.number == p.number


def test_k1_identity_key_ignores_setting_and_order():
    pytest.importorskip("spglib")
    from akitsushima.symmetry.gset import structure_gset

    lat, frac, nums = _k1_structures()["ZincBlende"]
    g = structure_gset(lat, frac, nums, symprec=1e-3, fractional=True)
    # Origin shift by (1/4, 1/4, 1/4) exchanges the Wyckoff letters a <-> c
    # of the two species; a permutation of the atoms changes nothing.
    shifted = (np.array(frac) + 0.25)[::-1]
    h = structure_gset(lat, shifted, nums[::-1], symprec=1e-3, fractional=True)
    assert h.identity_key() == g.identity_key()
    assert h.wyckoff_key() != g.wyckoff_key()


def test_k1_incomplete_cell_is_flagged():
    pytest.importorskip("spglib")
    from akitsushima.symmetry.gset import structure_gset

    # fcc as a body-centred tetragonal cell: only 4/mmm survives as
    # integer matrices, the orbit-stabiliser law still holds in the cell.
    g = structure_gset(
        np.diag([1, 1, np.sqrt(2)]),
        [[0, 0, 0], [0.5, 0.5, 0.5]],
        [26, 26],
        fractional=True,
    )
    assert g.number == 225 and g.n_ops == 32 and not g.complete
    assert g.law_violations() == []


def test_k1_refuses_without_spglib(monkeypatch):
    from akitsushima.symmetry import gset

    monkeypatch.setitem(sys.modules, "spglib", None)
    with pytest.raises(ImportError, match="akitsushima\\[symmetry\\]"):
        gset.structure_gset(np.eye(3), [[0, 0, 0]], [1])


@pytest.mark.slow
def test_core_imports_without_spglib():
    code = (
        "import sys; sys.modules['spglib'] = None\n"
        "import akitsushima.symmetry as s\n"
        "from akitsushima.symmetry.patterns import burnside_count, symmetric_group\n"
        "assert burnside_count(symmetric_group(4), 2) == 5\n"
        "print('ok')\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().endswith("ok")


# ---------------------------------------------------------------------------
# K2 laws
# ---------------------------------------------------------------------------


def test_hnf_counts_are_sublattice_counts():
    # Number of sublattices of index n of Z^3 (OEIS A001001).
    assert [len(hnf_matrices(n)) for n in range(1, 9)] == [
        1,
        7,
        13,
        35,
        31,
        91,
        57,
        155,
    ]
    for n in (2, 4, 6):
        Ms = hnf_matrices(n)
        assert all(round(abs(np.linalg.det(M))) == n for M in Ms)
        # Distinct lattices: no two HNFs related by a unimodular matrix.
        for i, A in enumerate(Ms):
            for B in Ms[i + 1 :]:
                U = B @ np.linalg.inv(A)
                assert not np.allclose(U, np.rint(U)), (A, B)


def _ops_of(name):
    from akitsushima.symmetry.gset import primitive_gset

    lat, frac, nums = _k1_structures()[name]
    return primitive_gset(lat, frac, nums, symprec=1e-3, fractional=True)


def test_t_subgroups_lagrange_and_lattice():
    pytest.importorskip("spglib")
    from akitsushima.symmetry.subgroups import maximal, t_subgroups

    g = _ops_of("Wurtzite")  # 6mm, order 12
    subs = t_subgroups(g.rotations, g.translations)
    G = FactorGroup(g.rotations, g.translations)
    assert len(subs) == 16  # subgroups of C6v
    for s in subs:
        assert G.order % s.order == 0 and s.index == G.order // s.order
        assert G.closure(s.elements) == s.elements
    assert len({s.elements for s in subs}) == len(subs)
    # Maximal t-subgroups of P6_3mc: P6_3, P3m1, P31c and Cmc2_1 (three
    # orientations of the orthohexagonal mm2).
    named = t_subgroups(g.rotations, g.translations, lattice=g.lattice, identify=True)
    mx = maximal(named, G.order)
    assert sorted(s.number for s in mx) == [36, 36, 36, 156, 159, 173]


@pytest.mark.slow
def test_double_cosets_equal_split_orbits():
    pytest.importorskip("spglib")
    from akitsushima.symmetry.gset import structure_gset
    from akitsushima.symmetry.subgroups import t_subgroups, wyckoff_splitting

    # Every t-subgroup of HCP (P6_3/mmc, |P| = 24): the 2c orbit splits
    # into H-orbits whose sizes sum to 2 and whose number is |H\G/G_x|.
    lat, frac, nums = _k1_structures()["HCP"]
    g = structure_gset(lat, frac, nums, symprec=1e-3, fractional=True)
    subs = t_subgroups(g.rotations, g.translations)
    for s in subs:
        for sp in wyckoff_splitting(g, s.rotations, s.translations):
            assert sum(sp.child_sizes) == len(sp.parent_atoms)
            assert len(sp.child_orbits) == sp.double_cosets
    assert {
        len(wyckoff_splitting(g, s.rotations, s.translations)[0].child_orbits)
        for s in subs
    } == {1, 2}


def test_double_coset_count_small_group():
    # S3 as permutations of 3 points, H = K = a transposition subgroup:
    # |H\S3/K| = 2.
    perms = symmetric_group(3)
    idx = {p: i for i, p in enumerate(perms)}
    table = np.array(
        [[idx[tuple(a[b[i]] for i in range(3))] for b in perms] for a in perms]
    )
    H = [idx[(0, 1, 2)], idx[(1, 0, 2)]]
    assert double_coset_count(table, H, H) == 2
    assert double_coset_count(table, [idx[(0, 1, 2)]], H) == 3


@pytest.mark.slow
def test_k_subgroups_census():
    pytest.importorskip("spglib")
    from akitsushima.symmetry.subgroups import invariant_superlattices, k_subgroups

    def census(name, n):
        g = _ops_of(name)
        ks = k_subgroups(
            g.rotations, g.translations, n, lattice=g.lattice, identify=True
        )
        for k in ks:
            assert k.order == g.n_ops and k.index == n
        return len(invariant_superlattices(g.rotations, n)), Counter(
            k.number for k in ks
        )

    # Pm-3m: one cubic sublattice each of index 2 (F), 4 (I), 8 (2a P).
    assert census("SC", 2) == (1, {225: 2, 226: 2})
    assert census("SC", 4) == (1, {229: 8})
    # Im-3m, index 2: the CsCl-type orderings Pm-3m, Pn-3n, Pm-3n, Pn-3m;
    # index 4: the D0_3 / NaTl family Fm-3m, Fm-3c, Fd-3m, Fd-3c.
    assert census("BCC", 2) == (1, {221: 1, 222: 1, 223: 1, 224: 1})
    assert census("BCC", 4) == (1, {225: 2, 226: 2, 227: 2, 228: 2})
    g = _ops_of("SC")
    with pytest.raises(ValueError, match="lattice"):
        k_subgroups(g.rotations, g.translations, 2, identify=True)


# ---------------------------------------------------------------------------
# K3 laws
# ---------------------------------------------------------------------------


def _vacancy():
    from akitsushima.symmetry.fixtures import si_vacancy_cell

    lat, frac, nums = si_vacancy_cell()
    return lat, frac @ lat, nums


def _vacancy_orbits():
    return [tuple(o["atoms"]) for o in _load("k3_si_vacancy.json")["orbits"]]


def _refines(fine, coarse) -> bool:
    """Every block of ``fine`` lies inside one block of ``coarse``."""
    where = {a: k for k, blk in enumerate(coarse) for a in blk}
    return all(len({where[a] for a in blk}) == 1 for blk in fine)


def test_k3_monotone_and_orbits_inside_classes():
    lat, pos, nums = _vacancy()
    orbits = _vacancy_orbits()
    prev = None
    for r in (2.5, 4.0, 5.0, 6.0):
        part = class_partition(local_symmetry_classes(lat, pos, nums, r, 1e-6))
        assert _refines(orbits, part), r
        if prev is not None:
            assert _refines(part, prev), r
        prev = part


@pytest.mark.slow
def test_k3_tol_to_zero_gives_orbits_and_recovers_rattled():
    lat, pos, nums = _vacancy()
    orbits = sorted(_vacancy_orbits())
    for tol in (1e-4, 1e-6, 1e-9):
        part = class_partition(local_symmetry_classes(lat, pos, nums, 8.0, tol))
        assert part == orbits, tol
    # A rattled copy has no symmetry at a tight symprec, but its local
    # classes at a tolerance above the rattle are the ideal orbits.
    rng = np.random.default_rng(7)
    rattled = pos + rng.normal(scale=1e-3, size=pos.shape)
    part = class_partition(local_symmetry_classes(lat, rattled, nums, 8.0, 2e-2))
    assert part == orbits
    spglib = pytest.importorskip("spglib")
    from akitsushima.symmetry.gset import structure_gset

    assert structure_gset(lat, rattled, nums, symprec=1e-5).number == 1
    assert spglib  # used for the importorskip only


def test_k3_composition_of_morphisms_on_ideal_structure():
    lat, pos, nums = _vacancy()
    classes = local_symmetry_classes(lat, pos, nums, 4.0, 1e-6)
    big = max(classes, key=lambda c: c.size)
    members = big.members[:6]
    for i in members:
        for j in members:
            Qi, Qj = big.morphisms[i][0], big.morphisms[j][0]
            vi, _ = neighbour_cluster(lat, pos, nums, i, 4.0)
            vj, _ = neighbour_cluster(lat, pos, nums, j, 4.0)
            Q = Qj.T @ Qi  # i -> rep -> j
            img = vi @ Q.T
            d = np.linalg.norm(img[:, None, :] - vj[None, :, :], axis=2)
            assert np.max(np.min(d, axis=1)) < 1e-6
            assert np.allclose(Q @ Q.T, np.eye(3), atol=1e-10)


def test_k3_local_automorphisms_contain_site_group():
    spglib = pytest.importorskip("spglib")
    from akitsushima.symmetry.gset import structure_gset

    lat, pos, nums = _vacancy()
    g = structure_gset(lat, pos, nums)
    for o in g.orbits:
        i = o.representative
        orders = []
        for r in (2.5, 4.0, 6.0):
            vec, sp = neighbour_cluster(lat, pos, nums, i, r)
            orders.append(len(cluster_automorphisms(vec, sp, 1e-6)))
        assert all(k % o.site_symmetry_order == 0 for k in orders)
        assert orders == sorted(orders, reverse=True)  # non-increasing
    assert spglib


def test_k3_isometry_refuses_mismatch():
    rng = np.random.default_rng(3)
    v = rng.normal(size=(8, 3))
    sp = ["Si"] * 4 + ["Ge"] * 4
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    w = v @ Q.T
    hit = find_isometry(v, sp, w[::-1], sp[::-1], 1e-8)
    assert hit is not None and np.allclose(hit[0], Q, atol=1e-8)
    assert find_isometry(v, sp, w + 1e-3, sp, 1e-6) is None
    assert find_isometry(v, sp, w, sp[::-1], 1e-6) is None


def test_k3_planar_cluster_counts_reflection():
    # Graphene AA at a radius below the interlayer spacing: the cluster is
    # planar, and its in-plane reflection is a separate automorphism.
    lat = np.array([[1, 0, 0], [-0.5, np.sqrt(3) / 2, 0], [0, 0, 5.0]])
    frac = np.array([[1 / 3, 2 / 3, 0], [2 / 3, 1 / 3, 0]])
    vec, sp = neighbour_cluster(lat, frac @ lat, [6, 6], 0, 1.01)
    assert len(vec) == 9  # 3 at 1/sqrt(3) and 6 at 1
    assert len(cluster_automorphisms(vec, sp, 1e-8)) == 12  # -6m2


# ---------------------------------------------------------------------------
# K5 laws
# ---------------------------------------------------------------------------


def test_burnside_equals_explicit_orbits():
    tet = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    groups = {
        "S4": symmetric_group(4),
        "Td": point_cloud_permutations(tet),
        "D2d": point_cloud_permutations(
            [[0, 0, 0], [1, 0, 0], [0.5, 0.5, 0.5], [0.5, -0.5, 0.5]]
        ),
        "C1": [(0, 1, 2, 3)],
    }
    assert sorted(groups["Td"]) == sorted(groups["S4"])
    for name, perms in groups.items():
        for k in (1, 2, 3, 4):
            orbs = decoration_orbits(perms, k)
            assert len(orbs) == burnside_count(perms, k), (name, k)
            assert sum(o.size for o in orbs) == k**4
            by = {}
            for o in orbs:
                by.setdefault(o.composition, []).append(o.size)
            assert all(sum(s) == multinomial(c) for c, s in by.items())
            assert all(len(perms) % o.size == 0 for o in orbs)


# ---------------------------------------------------------------------------
# K3 across structures: the class library of ADR-0077 decision 4.
# ---------------------------------------------------------------------------


def _perfect_si(lat):
    from akitsushima import build as B

    a = float(np.linalg.norm(lat[0])) / 2.0
    s = B.supercell(B.bulk("diamond", "Si", a), matrix=[2, 2, 2])
    return np.asarray(s["lattice"]), np.asarray(s["positions"]), [14] * len(s["atom_types"])


@pytest.mark.parametrize("radius", [2.5, 4.0])
def test_k3_library_of_one_cell_gives_its_classes(radius):
    lat, pos, nums = _vacancy()
    lib = ClassLibrary(radius, 1e-6)
    ids = lib.add(lat, pos, nums)
    part = sorted(
        tuple(int(i) for i in np.flatnonzero(ids == k)) for k in range(len(lib))
    )
    assert part == class_partition(local_symmetry_classes(lat, pos, nums, radius, 1e-6))
    assert lib.covers(lat, pos, nums)
    assert len(lib) == len(part)


def test_k3_library_coverage_across_structures():
    lat, pos, nums = _vacancy()
    plat, ppos, pnums = _perfect_si(lat)
    # At 2.5 A (first shell) the vacancy cell has bulk atoms and the four
    # vacancy neighbours; the perfect cell has bulk atoms only.
    perfect = ClassLibrary(2.5, 1e-6)
    perfect.add(plat, ppos, pnums)
    assert len(perfect) == 1
    assert not perfect.covers(lat, pos, nums)
    vac = ClassLibrary(2.5, 1e-6)
    vac.add(lat, pos, nums)
    assert vac.covers(plat, ppos, pnums)
    # Isometries of the whole structure: a rotated, translated copy.
    rng = np.random.default_rng(3)
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    shift = rng.normal(size=3)
    assert vac.covers(lat @ Q.T, pos @ Q.T + shift, nums)
    # Species matter: one Si relabelled is not covered.
    other = list(nums)
    other[0] = 32
    assert not vac.covers(lat, pos, other)
    # classify without add leaves the library unchanged.
    n = len(perfect)
    ids = perfect.classify(lat, pos, nums)
    assert len(perfect) == n and np.sum(ids < 0) == 4
