"""K4: the law suite of ADR-0077 decision 1 (a1) and the declared laws of
decision 3 (a3).

A force field is a callable ``fn(lattice, positions, atom_types) -> (E
[eV], F [eV/A], S [eV/A^3])`` (stress compressive-positive, ADR-0001).
Each law below says how its output must transform; :func:`check_law`
measures how far one force field is from it on one structure, and
:func:`declare` says, from a force field's metadata alone, which laws
hold exactly, which approximately (with the tolerance and its reason)
and which do not apply.  A fit runs both (:func:`laws_report`) and
reports them side by side; a law declared exact that the check finds
violated is a bug in the force field or in its declaration (the a3
metric, which must be 0).

Laws (all on a randomly perturbed structure, never a symmetric one):

- ``translate`` / ``rotate`` / ``permute`` / ``rewrap`` / ``unimodular``:
  E invariant, F equivariant (F R^T under a rotation R, permuted under a
  permutation), S a rank-2 tensor (R S R^T), for a translation, a proper
  rotation, a permutation of the atoms, adding integer lattice vectors
  to positions, and the change of cell basis ``SHEAR`` (det +1);
- ``sequence``: identity, inverse and composition as consecutive calls
  on the same object (x, g x, h g x, x again) -- catches stale caches;
- ``fd_forces`` / ``fd_stress``: forces and stress against fourth-order
  differences of E;
- ``cutoff``: E and F continuous where a pair crosses each cutoff (a
  jump that does not shrink with the gap is a discontinuity);
- ``additive``: E(A + B) = E(A) + E(B), F likewise, for two fragments
  farther apart than the largest cutoff.

Detailed balance of the Monte Carlo moves is a law of a sampler, not of
a force field; it stays in ``tests/test_laws_mc.py`` (ADR-0077 decision
3, Q9).  numpy only: no spglib.
"""

from __future__ import annotations

import time
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

LAWS: tuple[str, ...] = (
    "translate",
    "rotate",
    "permute",
    "rewrap",
    "unimodular",
    "sequence",
    "fd_forces",
    "fd_stress",
    "cutoff",
    "additive",
)
EXACT, APPROXIMATE, NOT_APPLICABLE = "exact", "approximate", "not_applicable"

SHEAR = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]])  # det +1 change of basis

# Tolerances: (E per atom [eV], F [eV/A], S [eV/A^3]) of the invariance
# laws, and (position step [A], F rel. tol, strain step, S abs. tol) of
# the fourth-order differences.
TOL_EXACT = (1e-9, 1e-8, 1e-10)  # double-precision round-off
TOL_MESH = (1e-4, 1e-3, 1e-5)  # PPPM / ESM charge mesh
TOL_FLOAT32 = (2e-6, 1e-4, 1e-6)  # torch float32: 1 ulp of ~50 eV is 4e-6 eV
FD_EXACT = (1e-3, 1e-6, 1e-4, 1e-7)
FD_CURVED = (1e-4, 1e-6, 1e-5, 1e-7)  # MLIPs: strongly curved whitened energies
FD_MESH = (1e-3, 2e-4, 1e-4, 1e-6)  # PPPM forces are mesh forces
FD_FLOAT32 = (1e-2, 2e-3, 1e-3, 2e-5)  # wide steps against float32 round-off

LONG_RANGE = "long-range Coulomb: checked against the Madelung energy instead"
MESH = "charges on a mesh: invariance holds to the mesh accuracy"
PPPM_FORCES = "PPPM forces are mesh forces, not the derivative of the mesh energy"
FLOAT32 = "torch float32 arithmetic"
EXTENSIVE = "tabular model: E = N f(mean descriptor) is not a sum of site energies"
SLAB = "ESM: periodic in x, y only; z is fixed by the electrodes"


@dataclass(frozen=True)
class Declaration:
    """One law of one force field: ``status`` exact / approximate /
    not_applicable, the ``reason`` of anything but exact, and the
    tolerances the check uses (``tol``: E per atom, F, S; ``fd``: position
    step, F relative tolerance, strain step, S tolerance)."""

    status: str
    reason: str = ""
    tol: tuple[float, float, float] = TOL_EXACT
    fd: tuple[float, float, float, float] = FD_EXACT


@dataclass
class LawSet:
    """The declared laws of one force field.  ``slab``: periodic in x, y
    only (translations and re-wrapping stay in plane, rotations about z);
    ``cutoffs``: every radius where an interaction switches off [A]."""

    laws: dict[str, Declaration]
    slab: bool = False
    cutoffs: tuple[float, ...] = ()
    notes: dict[str, object] = field(default_factory=dict)


@dataclass
class LawResult:
    """The check of one law: ``passed`` (None when not applicable),
    ``ratio`` = the largest deviation over its tolerance (<= 1 passes)
    and a one-line ``detail``."""

    law: str
    status: str
    passed: bool | None
    ratio: float | None = None
    detail: str = ""


def declare(
    *,
    coulomb: str | None = None,
    float32: bool = False,
    curved: bool = False,
    extensive: bool = True,
    cutoffs: Sequence[float] = (),
) -> LawSet:
    """The declared laws of a force field from its metadata.

    ``coulomb``: None, or the long-range method of the run (``ewald``,
    ``pppm``, ``esm``); ``float32``: torch float32 energies (the NN
    models); ``curved``: an MLIP (shorter finite-difference steps);
    ``extensive`` False: a tabular model (E = N f(mean descriptor));
    ``cutoffs``: the switching-off radii.

    Ewald is exact (its sums are converged to ``accuracy``); PPPM and ESM
    put charges on a mesh, so their invariance laws are approximate.
    """
    base = Declaration(EXACT, fd=FD_CURVED if curved else FD_EXACT)
    laws = {law: base for law in LAWS}
    slab = False
    if float32:
        laws = {
            law: Declaration(APPROXIMATE, FLOAT32, TOL_FLOAT32, FD_FLOAT32)
            for law in LAWS
        }
    method = (coulomb or "").lower() or None
    if method in ("pppm", "esm"):
        for law in LAWS:
            laws[law] = Declaration(APPROXIMATE, MESH, TOL_MESH, FD_MESH)
        if method == "pppm":
            laws["fd_forces"] = Declaration(APPROXIMATE, PPPM_FORCES, TOL_MESH, FD_MESH)
    if method is not None:
        laws["cutoff"] = Declaration(NOT_APPLICABLE, LONG_RANGE)
        laws["additive"] = Declaration(NOT_APPLICABLE, LONG_RANGE)
    if method == "esm":
        slab = True
        laws["unimodular"] = Declaration(NOT_APPLICABLE, SLAB)
        laws["fd_stress"] = Declaration(NOT_APPLICABLE, SLAB)
    if not extensive:
        laws["additive"] = Declaration(NOT_APPLICABLE, EXTENSIVE)
    return LawSet(
        laws, slab=slab, cutoffs=tuple(sorted(set(float(c) for c in cutoffs)))
    )


# ------------------------------------------------------------- the checks
def _call(fn, lat, pos, types):
    E, F, S = fn(np.asarray(lat, float), np.asarray(pos, float), list(types))
    return float(E), np.asarray(F, float), np.asarray(S, float)


def _dev(tol, n, a, b, F_map=lambda F: F, S_map=lambda S: S):
    """Largest deviation over tolerance of b from the transformed a."""
    tE, tF, tS = tol
    return max(
        abs(a[0] - b[0]) / (tE * n),
        float(np.abs(F_map(a[1]) - b[1]).max(initial=0.0)) / tF,
        float(np.abs(S_map(a[2]) - b[2]).max(initial=0.0)) / tS,
    )


def rotation(rng, about_z=False):
    """A random proper rotation (about z only for a slab)."""
    if about_z:
        t = rng.uniform(0, 2 * np.pi)
        return np.array(
            [[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]]
        )
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    return q * np.sign(np.linalg.det(q))


def widths(lattice):
    """Perpendicular widths of a cell [A]."""
    lat = np.asarray(lattice, float)
    V = abs(np.linalg.det(lat))
    return np.array(
        [
            V / np.linalg.norm(np.cross(lat[(i + 1) % 3], lat[(i + 2) % 3]))
            for i in range(3)
        ]
    )


def host_cell(lattice, positions, atom_types, r_cut, slab=False):
    """Repeat a structure until both its cell and the sheared cell
    ``SHEAR @ cell`` are wider than 2 r_cut (minimum image), so that every
    law can be evaluated on it.  Returns (lattice, positions, types).

    The sheared cell (a1 + a2, a2, a3) has the widths of the original
    along a1 and a3; its width along a2, V / |a3 x (a1 + a2)|, grows only
    when a1 and a2 are both repeated, so a short one repeats both."""
    lat = np.asarray(lattice, float)
    pos = np.asarray(positions, float)
    n = np.ones(3, int)
    need = 2.0 * r_cut * (1 + 1e-9)
    for _ in range(256):
        big = n[:, None] * lat
        w, ws = widths(big), widths(SHEAR @ big)
        grow = {i for i in range(3) if w[i] <= need and not (slab and i == 2)}
        if ws[1] <= need:
            grow |= {0, 1}
        if not grow:
            break
        for i in grow:
            n[i] += 1
    else:
        raise ValueError(f"host_cell: no supercell up to {n} hosts r_cut = {r_cut} A")
    if (n == 1).all():
        return lat.copy(), pos.copy(), list(atom_types)
    shifts = np.array(list(np.ndindex(*n))) @ lat
    return (
        n[:, None] * lat,
        (pos[None, :, :] + shifts[:, None, :]).reshape(-1, 3),
        list(atom_types) * len(shifts),
    )


def check_law(fn, law, structure, lawset, seed=0):
    """Check one law of ``fn`` on ``structure`` = (lattice, positions,
    types), already hosting every cutoff (:func:`host_cell`); returns a
    :class:`LawResult`."""
    decl = lawset.laws[law]
    if decl.status == NOT_APPLICABLE:
        return LawResult(law, decl.status, None, detail=decl.reason)
    lat, pos, types = (
        np.asarray(structure[0], float),
        np.asarray(structure[1], float),
        list(structure[2]),
    )
    rng = np.random.default_rng(seed)
    slab, tol, N = lawset.slab, decl.tol, len(types)
    ref = _call(fn, lat, pos, types)
    ratio, detail = 0.0, ""

    if law == "translate":
        t = rng.uniform(-3, 3, 3)
        if slab:
            t[2] = 0.0
        ratio = _dev(tol, N, ref, _call(fn, lat, pos + t, types))

    elif law == "rotate":
        R = rotation(rng, about_z=slab)
        out = _call(fn, lat @ R.T, pos @ R.T, types)
        ratio = _dev(tol, N, ref, out, lambda F: F @ R.T, lambda S: R @ S @ R.T)

    elif law == "permute":
        p = rng.permutation(N)
        out = _call(fn, lat, pos[p], [types[i] for i in p])
        ratio = _dev(tol, N, ref, out, lambda F: F[p])

    elif law == "rewrap":
        n = rng.integers(-2, 3, size=(N, 3))
        if slab:
            n[:, 2] = 0
        ratio = _dev(tol, N, ref, _call(fn, lat, pos + n @ lat, types))

    elif law == "unimodular":
        ratio = _dev(tol, N, ref, _call(fn, SHEAR @ lat, pos, types))

    elif law == "sequence":
        R = rotation(rng, about_z=slab)
        t = rng.uniform(-2, 2, 3)
        if slab:
            t[2] = 0.0
        g = _call(fn, lat @ R.T, pos @ R.T, types)  # g x
        hg = _call(fn, lat @ R.T, pos @ R.T + t, types)  # h g x
        again = _call(fn, lat, pos, types)  # g^-1 h^-1 h g x = x
        # the same input twice must give the same output (round-off only)
        tight = (1e-12 * max(1.0, abs(ref[0]) / N), 1e-12, 1e-14)
        ratio = max(
            _dev(tol, N, ref, g, lambda F: F @ R.T, lambda S: R @ S @ R.T),
            _dev(tol, N, g, hg),
            _dev(tight, N, ref, again),
        )

    elif law == "fd_forces":
        h, tolf, _, _ = decl.fd
        for i in rng.choice(N, size=min(3, N), replace=False):
            for a in range(3):
                e = []
                for k in (2, 1, -1, -2):
                    p2 = pos.copy()
                    p2[i, a] += k * h
                    e.append(_call(fn, lat, p2, types)[0])
                fd = -(-e[0] + 8 * e[1] - 8 * e[2] + e[3]) / (12 * h)
                r = abs(fd - ref[1][i, a]) / (tolf * (1 + abs(fd)))
                if r > ratio:
                    ratio, detail = r, f"F[{i},{a}] {ref[1][i, a]:.10g} vs FD {fd:.10g}"

    elif law == "fd_stress":
        _, _, h, tols = decl.fd
        V = abs(np.linalg.det(lat))
        frac = pos @ np.linalg.inv(lat)
        for a, b in _components():
            e = []
            for k in (2, 1, -1, -2):
                T = np.eye(3)
                T[a, b] += k * h
                lt = lat @ T
                e.append(_call(fn, lt, frac @ lt, types)[0])
            fd = -(-e[0] + 8 * e[1] - 8 * e[2] + e[3]) / (12 * h) / V
            r = abs(fd - ref[2][a, b]) / (tols + 1e-6 * abs(fd))
            if r > ratio:
                ratio, detail = r, f"S[{a},{b}] {ref[2][a, b]:.6g} vs FD {fd:.6g}"

    elif law == "cutoff":
        species = sorted(set(types))
        pairs = [(x, y) for i, x in enumerate(species) for y in species[i:]]
        tE, tF, _ = tol
        for rc in lawset.cutoffs:
            L = 3.0 * rc + 2.0
            box = np.eye(3) * L
            d = rng.normal(size=3)
            if slab:
                d[2] = 0.0
            d /= np.linalg.norm(d)
            x0 = np.full(3, L / 2 - rc / 2)
            for x, y in pairs:

                def jump(delta):
                    a, b = (
                        _call(fn, box, np.array([x0, x0 + r * d]), [x, y])
                        for r in (rc - delta, rc + delta)
                    )
                    return abs(a[0] - b[0]), float(np.abs(a[1] - b[1]).max())

                # a continuous function's jump across rc +- delta shrinks
                # with delta; allow the float floor of the tolerances
                (e1, f1), (e2, f2) = jump(1e-6), jump(1e-8)
                r = max(e2 / max(2 * tE, e1 / 20), f2 / max(tF, f1 / 20))
                if r > ratio:
                    ratio, detail = (
                        r,
                        f"{x}-{y} at {rc:g} A: dE {e2:.3g} (gap 2e-8), {e1:.3g} (2e-6)",
                    )

    elif law == "additive":
        rc = max(lawset.cutoffs) if lawset.cutoffs else 0.0
        frag = np.argsort(np.linalg.norm(pos - pos[0], axis=1))[:5]
        A = pos[frag] - pos[frag].mean(axis=0)
        span = float(np.ptp(A, axis=0).max())
        L = 2 * (span + rc + 1.0) + 2.0
        box = np.eye(3) * L
        tA = [types[i] for i in frag]
        R = rotation(rng)
        B = A @ R.T + np.array([span + rc + 1.0, 0, 0])
        A, B = A + L / 4, B + L / 4
        eA, eB = _call(fn, box, A, tA), _call(fn, box, B, tA)
        eAB = _call(fn, box, np.vstack([A, B]), tA + tA)
        tE, tF, _ = tol
        n = 2 * len(tA)
        dE = eAB[0] - eA[0] - eB[0]
        ratio = max(
            abs(dE) / (tE * n),
            float(np.abs(eAB[1] - np.vstack([eA[1], eB[1]])).max()) / tF,
        )
        detail = f"E(A+B) - E(A) - E(B) = {dE:.3g} eV"

    else:
        raise ValueError(f"unknown law {law!r}")
    return LawResult(law, decl.status, bool(ratio <= 1.0), float(ratio), detail)


def _components():
    """All nine (a, b) components of the deformation gradient."""
    return [(a, b) for a in range(3) for b in range(3)]


def check_laws(
    fn, structure, lawset, seed=0, laws: Sequence[str] = LAWS
) -> list[LawResult]:
    """Check every law (seeded per law) on a structure that already hosts
    every cutoff."""
    return [
        check_law(fn, law, structure, lawset, seed=zlib.crc32(f"{seed}-{law}".encode()))
        for law in laws
    ]


def smallest(structures):
    """The structure with the fewest atoms, as (lattice, positions, types)."""
    s = min(structures, key=lambda s: len(s["atom_types"]))
    return (
        np.asarray(s["lattice"], float),
        np.asarray(s["positions"], float),
        list(s["atom_types"]),
    )


def laws_report(
    fn: Callable,
    structures,
    lawset: LawSet,
    *,
    check: bool = True,
    seed: int = 0,
    extra: dict | None = None,
) -> dict:
    """The ``laws`` block of a fit report: every law with its declaration
    and, when ``check``, the measurement on the smallest structure of the
    data (repeated to host the cutoffs).  ``violated_exact`` lists the
    laws declared exact that the check finds violated (must be empty);
    ``violated_approximate`` those outside their stated tolerance."""
    out = {
        "declared": {},
        "checked": bool(check),
        "violated_exact": [],
        "violated_approximate": [],
    }
    if lawset.slab:
        out["slab"] = True
    if lawset.cutoffs:
        out["cutoffs"] = list(lawset.cutoffs)
    out.update(lawset.notes)
    if extra:
        out.update(extra)
    results = {}
    if check:
        t0 = time.perf_counter()
        lat, pos, types = smallest(structures)
        host = host_cell(
            lat, pos, types, max(lawset.cutoffs, default=0.0), slab=lawset.slab
        )
        out["structure_atoms"] = len(host[2])
        results = {r.law: r for r in check_laws(fn, host, lawset, seed=seed)}
        out["seconds"] = round(time.perf_counter() - t0, 3)
    for law in LAWS:
        d = lawset.laws[law]
        row = {"status": d.status}
        if d.reason:
            row["reason"] = d.reason
        if d.status != NOT_APPLICABLE:
            row["tolerance"] = {"E_per_atom": d.tol[0], "F": d.tol[1], "S": d.tol[2]}
        r = results.get(law)
        if r is not None and r.passed is not None:
            row["passed"] = r.passed
            row["ratio"] = float(f"{r.ratio:.4g}")
            if r.detail:
                row["detail"] = r.detail
            if not r.passed:
                out[
                    "violated_exact" if d.status == EXACT else "violated_approximate"
                ].append(law)
        out["declared"][law] = row
    return out


def format_report(report: dict) -> list[str]:
    """The printed table of a ``laws`` block."""
    lines = ["  law          declared        check"]
    for law, row in report["declared"].items():
        if row["status"] == NOT_APPLICABLE:
            chk = "-"
        elif "passed" in row:
            chk = f"{'ok' if row['passed'] else 'VIOLATED'} ({row['ratio']:.2g} of tol)"
        else:
            chk = "not run"
        note = f"  [{row['reason']}]" if row.get("reason") else ""
        lines.append(f"  {law:<12} {row['status']:<15} {chk}{note}")
    if "seconds" in report:
        lines.append(
            f"  checked on {report['structure_atoms']} atoms in {report['seconds']:.1f} s"
        )
    return lines
