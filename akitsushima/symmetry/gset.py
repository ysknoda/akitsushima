"""K1: a periodic structure as a G-set (ADR-0077 decision 5).

The space group G acts on the atoms of a cell modulo the cell's lattice,
so the finite group that is computed with is G / T_cell: one operation
(R, t) per rotation and per lattice translation of the primitive lattice
that is not a lattice vector of the cell.  For this action:

- a **Wyckoff orbit** is an orbit of atoms (a connected component of the
  action groupoid G x X);
- the **site-symmetry group** G_x of an atom is its stabiliser (the
  isotropy group); its order |G_x| is the number of operations of
  G / T_cell that fix the atom modulo the cell lattice, which is the
  order of the site's point group whatever the cell;
- the **orbit-stabiliser law** reads  size x |G_x| = n_ops  for every
  orbit, with n_ops = |G / T_cell| = |P| x (number of primitive cells),
  and in the primitive cell  n_o x |G_x| = |P|;
- the **orbit sizes sum to the number of atoms**.

Only operations whose rotation preserves the cell's lattice can be
written as integer matrices in the cell's basis, so a cell whose lattice
has lower symmetry than the crystal (a body-centred tetragonal cell of
an fcc crystal) carries a subgroup of G / T_cell.  ``GSet.complete``
says whether the cell carries the whole group; ``primitive_gset`` always
does.

Identity keys:

- ``wyckoff_key``: the space-group number and the sorted
  (species, Wyckoff letter) pairs.  Setting dependent: an origin shift
  of the Euclidean normaliser can exchange letters (spinel 8a / 8b).
- ``identity_key``: the space-group number and the sorted
  (species, orbit size per primitive cell, |G_x|) triples.  Built only
  from quantities that the normaliser and a change of setting preserve.
  Equal keys are necessary, not sufficient, for two structures to be the
  same crystal (free coordinates and lattice parameters are not in it).

spglib (optional extra ``symmetry``, ADR-0040) supplies the operations,
the Wyckoff letters and the site-symmetry symbols; the orbits, the
stabilisers and the laws are computed here from the atom permutations.
"""

import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from akitsushima.solvers.symmetry import (
    DEFAULT_SYMPREC,
    MAPPING_FACTOR,
    _atom_mapping,
    require_spglib,
)

__all__ = [
    "GSet",
    "WyckoffOrbit",
    "dataset_field",
    "primitive_gset",
    "species_numbers",
    "structure_gset",
]


def species_numbers(species: Sequence) -> np.ndarray:
    """One positive integer per distinct species label, in order of first
    appearance.  Integer labels (atomic numbers) are kept as they are."""
    labels = list(species)
    if all(isinstance(s, (int, np.integer)) for s in labels):
        return np.asarray(labels, dtype=np.int64)
    table = {s: i + 1 for i, s in enumerate(dict.fromkeys(str(s) for s in labels))}
    return np.array([table[str(s)] for s in labels], dtype=np.int64)


def dataset_field(ds, name):
    """A field of a spglib dataset (an object from spglib 2.5, a dict
    before)."""
    if isinstance(ds, dict):
        return ds[name]
    return getattr(ds, name)


@dataclass(frozen=True)
class WyckoffOrbit:
    """One Wyckoff orbit of a cell.

    atoms               : indices of the atoms of the orbit, ascending.
    species             : the species number of the orbit.
    wyckoff             : Wyckoff letter (spglib, standard setting).
    site_symmetry       : oriented site-symmetry symbol (spglib).
    site_symmetry_order : |G_x|, the order of the site's point group.
    n_cells             : primitive cells in the cell.
    """

    atoms: tuple[int, ...]
    species: int
    wyckoff: str
    site_symmetry: str
    site_symmetry_order: int
    n_cells: int

    @property
    def representative(self) -> int:
        return self.atoms[0]

    @property
    def size(self) -> int:
        """Number of atoms of the orbit in the cell."""
        return len(self.atoms)

    @property
    def size_primitive(self) -> int:
        """Number of atoms of the orbit per primitive cell (n_o)."""
        return self.size // self.n_cells


@dataclass
class GSet:
    """A periodic structure as a G-set (see the module docstring).

    rotations, translations : the operations of G / T_cell in the cell's
                              fractional basis, f' = R f + t.
    lattice                 : the cell's lattice vectors as rows [A].
    perm                    : (n_ops, N): operation k maps atom i onto
                              atom perm[k, i] modulo the cell lattice.
    point_group_order       : |P| of the crystal (from its primitive
                              cell), not of the cell's operations.
    """

    number: int
    international: str
    pointgroup: str
    n_atoms: int
    rotations: np.ndarray
    translations: np.ndarray
    perm: np.ndarray
    orbits: list[WyckoffOrbit]
    point_group_order: int
    symprec: float
    spglib_version: str = field(default="")
    lattice: np.ndarray | None = field(default=None)

    @property
    def n_ops(self) -> int:
        return len(self.rotations)

    @property
    def n_rotations(self) -> int:
        """Distinct rotations among the cell's operations."""
        return len({r.tobytes() for r in np.ascontiguousarray(self.rotations)})

    @property
    def n_cells(self) -> int:
        """Primitive cells in the cell (when the cell is complete)."""
        return self.n_ops // max(self.n_rotations, 1)

    @property
    def complete(self) -> bool:
        """True when the cell's lattice carries every rotation of the
        crystal's point group."""
        return self.n_rotations == self.point_group_order

    @property
    def orbit_sizes(self) -> list[int]:
        return sorted(o.size for o in self.orbits)

    @property
    def site_symmetries(self) -> list[str]:
        return sorted({o.site_symmetry for o in self.orbits})

    def orbit_of(self) -> np.ndarray:
        """(N,) index of each atom's orbit in ``orbits``."""
        out = np.empty(self.n_atoms, dtype=np.int64)
        for k, o in enumerate(self.orbits):
            out[list(o.atoms)] = k
        return out

    def wyckoff_key(self) -> tuple:
        return (
            self.number,
            tuple(sorted((o.species, o.wyckoff) for o in self.orbits)),
        )

    def identity_key(self) -> tuple:
        return (
            self.number,
            tuple(
                sorted(
                    (o.species, o.size_primitive, o.site_symmetry_order)
                    for o in self.orbits
                )
            ),
        )

    def law_violations(self) -> list[str]:
        """The K1 laws that fail (empty when all hold).

        - the orbits partition the atoms (sizes sum to N);
        - size x |G_x| = n_ops for every orbit (orbit-stabiliser in
          G / T_cell);
        - for a complete cell: n_o x |G_x| = |P| for every orbit.
        """
        bad = []
        atoms = sorted(a for o in self.orbits for a in o.atoms)
        if atoms != list(range(self.n_atoms)):
            bad.append(
                f"orbits do not partition the {self.n_atoms} atoms "
                f"(sizes sum to {len(atoms)})"
            )
        for o in self.orbits:
            if o.size * o.site_symmetry_order != self.n_ops:
                bad.append(
                    f"orbit of atom {o.representative}: size {o.size} x "
                    f"|G_x| {o.site_symmetry_order} != n_ops {self.n_ops}"
                )
            if self.complete and (
                o.size_primitive * o.site_symmetry_order != self.point_group_order
            ):
                bad.append(
                    f"orbit of atom {o.representative}: n_o "
                    f"{o.size_primitive} x |G_x| {o.site_symmetry_order} "
                    f"!= |P| {self.point_group_order}"
                )
        return bad

    def summary(self) -> dict:
        return {
            "number": self.number,
            "international": self.international,
            "pointgroup": self.pointgroup,
            "point_group_order": self.point_group_order,
            "n_atoms": self.n_atoms,
            "n_ops_in_cell": self.n_ops,
            "complete": self.complete,
            "orbits": [
                {
                    "atoms": list(o.atoms),
                    "species": o.species,
                    "wyckoff": o.wyckoff,
                    "site_symmetry": o.site_symmetry,
                    "site_symmetry_order": o.site_symmetry_order,
                    "size": o.size,
                    "size_primitive": o.size_primitive,
                }
                for o in self.orbits
            ],
        }


def _frac(lattice, positions, fractional: bool) -> np.ndarray:
    positions = np.asarray(positions, dtype=float).reshape(-1, 3)
    if fractional:
        return positions.copy()
    return positions @ np.linalg.inv(lattice)


def _dataset(spglib, cell, symprec):
    with warnings.catch_warnings():
        # spglib >= 2.5 warns about its old error handling on every call.
        warnings.simplefilter("ignore", DeprecationWarning)
        try:
            ds = spglib.get_symmetry_dataset(cell, symprec=symprec)
        except Exception as exc:  # SpglibError from 2.5 on
            raise ValueError(f"spglib failed on this cell: {exc}") from exc
    if ds is None:
        raise ValueError(f"spglib found no symmetry at symprec = {symprec} A.")
    return ds


def _point_group_order(spglib, cell, symprec) -> int:
    """|P|: distinct rotations of the spglib primitive cell, whose lattice
    always carries the whole point group."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        prim = spglib.standardize_cell(
            cell, to_primitive=True, no_idealize=True, symprec=symprec
        )
        sym = spglib.get_symmetry(prim, symprec=symprec)
    rots = np.asarray(sym["rotations"], dtype=np.int64)
    return len({r.tobytes() for r in np.ascontiguousarray(rots)})


def structure_gset(
    lattice,
    positions,
    species: Sequence,
    symprec: float = DEFAULT_SYMPREC,
    fractional: bool = False,
) -> GSet:
    """The G-set of a cell (K1).

    lattice   : (3, 3) lattice vectors as rows [A].
    positions : (N, 3) Cartesian [A], or fractional with ``fractional``.
    species   : N labels (atomic numbers or strings).
    """
    spglib = require_spglib()
    lattice = np.asarray(lattice, dtype=float)
    frac = _frac(lattice, positions, fractional)
    frac = frac - np.floor(frac)
    numbers = species_numbers(species)
    cell = (lattice, frac, numbers)
    ds = _dataset(spglib, cell, symprec)
    rots = np.asarray(dataset_field(ds, "rotations"), dtype=np.int64)
    trans = np.asarray(dataset_field(ds, "translations"), dtype=float)
    trans = trans - np.floor(trans + 1e-12)
    n_at = len(frac)
    tol = MAPPING_FACTOR * symprec
    perm = np.empty((len(rots), n_at), dtype=np.int64)
    for k in range(len(rots)):
        m = _atom_mapping(lattice, frac, numbers, rots[k], trans[k], tol)
        if m is None:
            raise ValueError(
                f"K1: spglib operation {k} does not map the atoms onto "
                f"themselves within {MAPPING_FACTOR:g} x symprec; tighten "
                "symprec or symmetrise the structure."
            )
        perm[k] = m[0]
    # Orbits: the connected components of the permutation action.
    seen = np.zeros(n_at, dtype=bool)
    groups = []
    for i in range(n_at):
        if seen[i]:
            continue
        members = np.unique(perm[:, i])
        seen[members] = True
        groups.append(tuple(int(a) for a in members))
    n_rot = len({r.tobytes() for r in np.ascontiguousarray(rots)})
    n_cells = len(rots) // n_rot
    wyck = list(dataset_field(ds, "wyckoffs"))
    site = list(dataset_field(ds, "site_symmetry_symbols"))
    orbits = [
        WyckoffOrbit(
            atoms=g,
            species=int(numbers[g[0]]),
            wyckoff=str(wyck[g[0]]),
            site_symmetry=str(site[g[0]]),
            site_symmetry_order=int(np.sum(perm[:, g[0]] == g[0])),
            n_cells=n_cells,
        )
        for g in groups
    ]
    return GSet(
        number=int(dataset_field(ds, "number")),
        international=str(dataset_field(ds, "international")),
        pointgroup=str(dataset_field(ds, "pointgroup")),
        n_atoms=n_at,
        rotations=rots,
        translations=trans,
        perm=perm,
        orbits=orbits,
        point_group_order=_point_group_order(spglib, cell, symprec),
        symprec=float(symprec),
        spglib_version=str(getattr(spglib, "__version__", "")),
        lattice=lattice,
    )


def primitive_gset(
    lattice,
    positions,
    species: Sequence,
    symprec: float = DEFAULT_SYMPREC,
    fractional: bool = False,
) -> GSet:
    """The G-set of the structure's primitive cell (spglib's, not
    idealised), where n_ops = |P| and n_o x |G_x| = |P|."""
    spglib = require_spglib()
    lattice = np.asarray(lattice, dtype=float)
    frac = _frac(lattice, positions, fractional)
    numbers = species_numbers(species)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        prim = spglib.standardize_cell(
            (lattice, frac - np.floor(frac), numbers),
            to_primitive=True,
            no_idealize=True,
            symprec=symprec,
        )
    if prim is None:
        raise ValueError(f"spglib found no primitive cell at symprec = {symprec} A.")
    plat, ppos, pnum = prim
    return structure_gset(plat, ppos, list(map(int, pnum)), symprec, fractional=True)
