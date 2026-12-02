"""Climbing-Image Nudged Elastic Band (CI-NEB) reaction-path search.

References
----------
NEB              : Jonsson, Mills & Jacobsen, in *Classical and Quantum
                   Dynamics in Condensed Phase Simulations* (World
                   Scientific, 1998), p. 385
CI-NEB           : Henkelman, Uberuaga & Jonsson, JCP 113, 9901 (2000)
Improved tangent : Henkelman & Jonsson, JCP 113, 9978 (2000)
FIRE             : Bitzek et al., PRL 97, 170201 (2006)
SD / Quick-Min   : VTST Tools optimizer semantics (SDALPHA, TIMESTEP,
                   MAXMOVE), unit mass

The NEB force, the per-image optimisers, the unwrapped chain and the
endpoint checks are ported from yamatsumi (ADR-0062, ADR-0063).  The
module-level kernels carry the names of their yamatsumi counterparts
(``neb_forces._tangent_kernel`` -> :func:`tangent_vector`,
``neb_forces._neb_force_kernel`` -> :func:`neb_image_force`,
``optimizers.step_*`` -> :func:`step_sd` / :func:`step_quickmin` /
:func:`step_fire`).  Definitions that differ on purpose (ADR-0062):

* ``fmax`` / ``fmax_path`` compare the largest Cartesian force component
  max |F_i,alpha| (the akitsushima convention, as in ``relax``); yamatsumi
  compares the largest per-atom norm max_i |F_i|.
* Steps are counted from 0 (``ci_start_step: 0`` = yamatsumi
  ``--ci-start-iter 1``).
* Masks: akitsushima's ``fix_atoms`` is True for a frozen degree of
  freedom, yamatsumi's ``selective_dynamics`` True for a free one.  The
  kernels here take the *free* mask, as yamatsumi's do.
"""

import os
from collections.abc import Callable, Sequence

import numpy as np

from ..constants import K_B
from ..engine.neighborlist import neighbour_list_for, wrap_positions_into_cell
from ..fitting.force_fn import call_force_fn
from ..io.poscar import write_poscar
from ..utils.mpi import _mpi_allreduce_sum, _mpi_domain_split, _mpi_rank, local_only
from ..utils.optional_matplotlib import have_matplotlib, plt
from ..utils.timing import TimingCollector
from . import neb_profile as npr
from ._checkpoint import (
    check_settings,
    load_checkpoint,
    output_sizes,
    save_checkpoint,
    truncate_outputs,
)
from .tsa import DEFAULT_ZERO_MODE_TOL_MEV, TransitionStateAnalyser, harmonic_prefactor

__all__ = [
    "ImageOptimiserState",
    "NEBChain",
    "NEBOptimiser",
    "check_endpoint_consistency",
    "idpp_interpolate",
    "neb_image_force",
    "perturb_images",
    "step_fire",
    "step_quickmin",
    "step_sd",
    "tangent_vector",
    "unwrap_against",
]


def _package_version() -> str:
    from .. import __version__

    return __version__


OPTIMIZERS = ("fire_global", "fire", "quickmin", "sd")
HTST_FMAX_ADVICE = 1e-3  # eV/A; looser saddles bias the HTST prefactor (ADR-0065)

# Defaults (ADR-0062 decision 5).  yamatsumi's values are given where
# they differ.
DEFAULT_STEP_SIZE = 0.1  # A, per-atom norm (yamatsumi 0.05)
DEFAULT_SD_ALPHA = 0.01  # A^2/eV, VTST SDALPHA
DEFAULT_QUICKMIN_DT = 0.1  # unit mass, VTST TIMESTEP
DEFAULT_FIRE_DT = {"fire_global": (0.05, 0.5), "fire": (0.1, 1.0)}
DEFAULT_FIRE_N_MIN = 5
DEFAULT_FIRE_F_INC = 1.1
DEFAULT_FIRE_F_DEC = 0.5
DEFAULT_FIRE_ALPHA0 = 0.1
DEFAULT_FIRE_F_ALPHA = 0.99
_LATTICE_TOL = 1e-4  # A, endpoint lattice agreement (yamatsumi)


# ====================================================================== #
#  Kernels (ported from yamatsumi)                                         #
# ====================================================================== #


def tangent_vector(
    dR_plus: np.ndarray, dR_minus: np.ndarray, e_prev: float, e_i: float, e_next: float
) -> np.ndarray:
    """Improved tangent of one image (Henkelman & Jonsson, JCP 113, 9978
    (2000)), unit length.

    ``dR_plus = R_{i+1} - R_i`` and ``dR_minus = R_i - R_{i-1}`` (flat or
    any shape).  Uphill neighbour at a monotonic image, energy-weighted
    average at an extremum.  When both energy weights vanish (equal
    energies), the bisection tangent dR-/|dR-| + dR+/|dR+| of the same
    paper is used.  A zero vector is returned only when the image
    coincides with both neighbours.  Same as yamatsumi ``_tangent_kernel``.
    """
    if e_next > e_i > e_prev:
        t = dR_plus
    elif e_next < e_i < e_prev:
        t = dR_minus
    else:
        dE_plus = abs(e_next - e_i)
        dE_minus = abs(e_i - e_prev)
        w_max = max(dE_plus, dE_minus)
        w_min = min(dE_plus, dE_minus)
        if e_next > e_prev:
            t = dR_plus * w_max + dR_minus * w_min
        else:
            t = dR_plus * w_min + dR_minus * w_max
    norm = np.sqrt(np.sum(t * t))
    if norm <= 1e-15:
        n_plus = np.sqrt(np.sum(dR_plus * dR_plus))
        n_minus = np.sqrt(np.sum(dR_minus * dR_minus))
        t = np.zeros_like(dR_plus)
        if n_plus > 1e-15:
            t = t + dR_plus / n_plus
        if n_minus > 1e-15:
            t = t + dR_minus / n_minus
        norm = np.sqrt(np.sum(t * t))
    if norm > 1e-15:
        return t / norm
    return np.zeros_like(t)


def neb_image_force(
    F_true: np.ndarray,
    tangent: np.ndarray,
    dR_plus: np.ndarray,
    dR_minus: np.ndarray,
    k_spring: float,
    is_ci: bool,
) -> np.ndarray:
    """NEB force of one image.

    Climbing image: F - 2 (F.tau) tau, no spring.  Other images:
    F_perp + k (|dR+| - |dR-|) tau, with k in eV/A^2.  Same as yamatsumi
    ``_neb_force_kernel``.
    """
    proj = np.sum(F_true * tangent)
    if is_ci:
        return F_true - 2.0 * proj * tangent
    norm_plus = np.sqrt(np.sum(dR_plus * dR_plus))
    norm_minus = np.sqrt(np.sum(dR_minus * dR_minus))
    f_spring = tangent * (k_spring * (norm_plus - norm_minus))
    return (F_true - proj * tangent) + f_spring


def _max_atom_norm(v: np.ndarray) -> float:
    """Largest per-atom Euclidean norm of an (..., 3) array."""
    v3 = np.asarray(v, dtype=float).reshape(-1, 3)
    if v3.size == 0:
        return 0.0
    return float(np.sqrt(np.max(np.sum(v3 * v3, axis=1))))


def cap_displacement(dx: np.ndarray, step_size: float) -> tuple[np.ndarray, float]:
    """Scale *dx* so that no atom moves more than *step_size* [A].
    Returns the (possibly scaled) displacement and the factor applied."""
    d_max = _max_atom_norm(dx)
    if d_max > step_size:
        factor = step_size / d_max
        return dx * factor, factor
    return dx, 1.0


class ImageOptimiserState:
    """Per-image state of the Quick-Min and FIRE steppers (yamatsumi
    ``OptimizerState``).  Velocities are Cartesian with unit mass, so dt
    is dimensionless (the units of x = A, F = eV/A give v in sqrt(eV))."""

    def __init__(
        self,
        n_atoms: int,
        dt0: float = DEFAULT_FIRE_DT["fire"][0],
        dt_max: float = DEFAULT_FIRE_DT["fire"][1],
        n_min: int = DEFAULT_FIRE_N_MIN,
        f_inc: float = DEFAULT_FIRE_F_INC,
        f_dec: float = DEFAULT_FIRE_F_DEC,
        alpha0: float = DEFAULT_FIRE_ALPHA0,
        f_alpha: float = DEFAULT_FIRE_F_ALPHA,
        sd_alpha: float = DEFAULT_SD_ALPHA,
        quickmin_dt: float = DEFAULT_QUICKMIN_DT,
    ):
        self.n_atoms = int(n_atoms)
        self.dt0 = float(dt0)
        self.dt_max = float(dt_max)
        self.n_min = int(n_min)
        self.f_inc = float(f_inc)
        self.f_dec = float(f_dec)
        self.alpha0 = float(alpha0)
        self.f_alpha = float(f_alpha)
        self.sd_alpha = float(sd_alpha)
        self.quickmin_dt = float(quickmin_dt)
        self.full_reset()

    def full_reset(self) -> None:
        """Zero the velocity and restore dt, alpha and the counter (done on
        a climbing-image change)."""
        self.velocity = np.zeros((self.n_atoms, 3))
        self.dt = self.dt0
        self.alpha = self.alpha0
        self.n_pos = 0


def step_sd(
    pos: np.ndarray,
    force: np.ndarray,
    free: np.ndarray,
    state: ImageOptimiserState,
    step_size: float,
) -> np.ndarray:
    """Steepest descent: move ``sd_alpha * F`` with no atom moving more
    than *step_size*.  Returns the new (N, 3) Cartesian positions."""
    f = np.asarray(force, dtype=float) * free
    if _max_atom_norm(f) < 1e-10:
        return pos
    dx, _ = cap_displacement(f * state.sd_alpha, step_size)
    return pos + dx


def step_quickmin(
    pos: np.ndarray,
    force: np.ndarray,
    free: np.ndarray,
    state: ImageOptimiserState,
    step_size: float,
) -> np.ndarray:
    """Quick-Min: keep the velocity component along F while it points
    downhill, then v += F dt and move v dt.  When the move is capped, the
    stored velocity is scaled by the same factor."""
    f = (np.asarray(force, dtype=float) * free).ravel()
    if _max_atom_norm(f) < 1e-10:
        return pos
    v = (state.velocity * free).ravel()
    P = np.sum(v * f)
    F_norm2 = np.sum(f * f)
    if P > 0.0 and F_norm2 > 1e-20:
        v = f * (P / F_norm2)
    else:
        v = np.zeros_like(f)
    v = v + f * state.quickmin_dt
    dx, factor = cap_displacement(v * state.quickmin_dt, step_size)
    state.velocity = (v * factor).reshape(-1, 3) * free
    return pos + dx.reshape(-1, 3)


def step_fire(
    pos: np.ndarray,
    force: np.ndarray,
    free: np.ndarray,
    state: ImageOptimiserState,
    step_size: float,
) -> np.ndarray:
    """FIRE of one image (Bitzek et al. 2006, as in yamatsumi
    ``step_fire``): mixing and dt growth while P = F.v > 0, reset on
    P <= 0, then v += F dt and move v dt, capped at *step_size* per atom
    (the velocity itself is not capped).  The climbing image goes through
    the same kernel with its inverted force."""
    F = (np.asarray(force, dtype=float) * free).ravel()
    v = (state.velocity * free).ravel()
    F_norm = np.sqrt(np.sum(F * F))
    P = np.sum(F * v)
    if P > 0.0 and F_norm > 1e-20:
        v_norm = np.sqrt(np.sum(v * v))
        v = v * (1.0 - state.alpha) + F * (state.alpha * v_norm / F_norm)
        if state.n_pos > state.n_min:
            state.dt = min(state.dt * state.f_inc, state.dt_max)
            state.alpha = state.alpha * state.f_alpha
        state.n_pos += 1
    else:
        v = np.zeros_like(v)
        state.dt = state.dt * state.f_dec
        state.alpha = state.alpha0
        state.n_pos = 0
    v = v + F * state.dt
    v = (v.reshape(-1, 3) * free).ravel()
    dx, _ = cap_displacement(v * state.dt, step_size)
    state.velocity = v.reshape(-1, 3)
    return pos + dx.reshape(-1, 3)


_STEPPERS = {"sd": step_sd, "quickmin": step_quickmin, "fire": step_fire}


# ====================================================================== #
#  Coordinates and endpoint checks                                         #
# ====================================================================== #


def unwrap_against(
    ref: np.ndarray, pos: np.ndarray, lattice: np.ndarray
) -> tuple[np.ndarray, list[int]]:
    """Shift *pos* by whole lattice vectors onto the minimum-image path
    from *ref* (yamatsumi ADR 0001).

    The shift is the rounded fractional difference, per component.  Returns
    the unwrapped Cartesian positions and the 0-based indices of the atoms
    that moved.  Atoms that need no shift keep their coordinates bit for
    bit.
    """
    inv = np.linalg.inv(lattice)
    shift = np.round((pos - ref) @ inv)
    moved = sorted({int(a) for a in np.nonzero(np.any(shift != 0.0, axis=1))[0]})
    if not moved:
        return pos.copy(), []
    out = pos.copy()
    out[moved] = pos[moved] - shift[moved] @ lattice
    return out, moved


def check_endpoint_consistency(
    structures: Sequence[dict], labels: Sequence[str] | None = None
) -> None:
    """Raise ValueError unless every structure has the atom count, species
    order, lattice (1e-4 A per element) and ``fix_atoms`` of the first.

    *structures* are dicts with ``lattice``, ``atom_types`` and optionally
    ``fix_atoms`` (as returned by ``parse_poscar``).  Same checks as
    yamatsumi ``check_endpoint_consistency`` (ADR-0062 decision 13).
    """
    if labels is None:
        labels = [f"image {i}" for i in range(len(structures))]
    ref, ref_label = structures[0], labels[0]
    ref_types = list(ref["atom_types"])
    ref_fix = _fix_or_none(ref)
    for s, label in zip(structures[1:], labels[1:]):
        types = list(s["atom_types"])
        if len(types) != len(ref_types):
            raise ValueError(
                f"NEB endpoints: atom count mismatch: {ref_label}={len(ref_types)}, "
                f"{label}={len(types)}."
            )
        if types != ref_types:
            i = next(k for k, (a, b) in enumerate(zip(ref_types, types)) if a != b)
            raise ValueError(
                f"NEB endpoints: species order mismatch at atom {i + 1}: "
                f"{ref_label}={ref_types[i]}, {label}={types[i]}."
            )
        diff = np.abs(
            np.asarray(ref["lattice"], float) - np.asarray(s["lattice"], float)
        )
        if np.any(diff > _LATTICE_TOL):
            r, c = (int(x) for x in np.argwhere(diff > _LATTICE_TOL)[0])
            raise ValueError(
                f"NEB endpoints: lattice mismatch at row {r} col {c}: "
                f"{ref_label}={ref['lattice'][r][c]:.6f}, {label}={s['lattice'][r][c]:.6f} "
                f"(diff {diff[r][c]:.2e} A > {_LATTICE_TOL} A).  The NEB keeps one cell."
            )
        fix = _fix_or_none(s)
        if (ref_fix is None) != (fix is None):
            raise ValueError(
                f"NEB endpoints: Selective Dynamics on only one of {ref_label} / {label}."
            )
        if ref_fix is not None and not np.array_equal(ref_fix, fix):
            atom, comp = (int(x) for x in np.argwhere(ref_fix != fix)[0])
            raise ValueError(
                f"NEB endpoints: fix_atoms mismatch at atom {atom + 1}, component "
                f"{'xyz'[comp]}: {ref_label}={bool(ref_fix[atom, comp])}, "
                f"{label}={bool(fix[atom, comp])} (True = frozen)."
            )


def _fix_or_none(s: dict) -> np.ndarray | None:
    """``fix_atoms`` of a structure dict, None when no atom is frozen
    (parse_poscar gives all-False without Selective Dynamics)."""
    fix = s.get("fix_atoms")
    if fix is None:
        return None
    fix = np.asarray(fix, dtype=bool)
    return fix if fix.any() else None


# ====================================================================== #
#  Initial path: IDPP and perturbation (ported from yamatsumi)             #
# ====================================================================== #

_MIN_PAIR_DISTANCE = 1e-8  # A; closer distinct atoms are a duplicated-atom input error


def _pairwise_mic(
    pos: np.ndarray, lattice: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(N, N, 3) minimum-image displacements R_j - R_i and (N, N)
    distances, by fractional rounding (yamatsumi ``_pairwise_cartesian``)."""
    inv = np.linalg.inv(lattice)
    frac = pos @ inv
    d = frac[None, :, :] - frac[:, None, :]
    d -= np.round(d)
    cart = d @ lattice
    return cart, np.linalg.norm(cart, axis=2)


def _reject_coincident_atoms(
    label: str, dist: np.ndarray, off_diag: np.ndarray
) -> None:
    too_close = (dist < _MIN_PAIR_DISTANCE) & off_diag
    if np.any(too_close):
        i, j = (int(x) for x in np.argwhere(too_close)[0])
        raise ValueError(
            f"IDPP interpolation: atoms {i + 1} and {j + 1} of the {label} endpoint are "
            f"{dist[i, j]:.3e} A apart (a duplicated atom?).  IDPP weights pairs by "
            "1/d^4 and cannot use a zero separation; interpolation: linear is unaffected."
        )


def idpp_interpolate(
    pos_init: np.ndarray,
    pos_final: np.ndarray,
    lattice: np.ndarray,
    n_images: int,
    fix_atoms: np.ndarray | None = None,
    max_steps: int = 300,
    force_tol: float = 1e-3,
    step_size: float = 0.01,
) -> list[np.ndarray]:
    """Image-dependent pair potential path (Smidstrup et al., J. Chem.
    Phys. 140, 214106 (2014)) as yamatsumi builds it
    (``idpp_interpolate_images``): starting from the linear minimum-image
    path, each intermediate image is relaxed on its own by steepest
    descent (fixed step *step_size* [A] for the atom with the largest
    gradient) towards the linearly interpolated pair-distance matrix,
    weighted 1/D^4, until the largest per-atom gradient norm is below
    *force_tol*.  Endpoints are untouched; frozen components never move.
    Returns the full list of Cartesian images, endpoints included (the
    final one unwrapped against the initial one).
    """
    lattice = np.asarray(lattice, dtype=float)
    pos_init = np.asarray(pos_init, dtype=float)
    final_u, _ = unwrap_against(pos_init, np.asarray(pos_final, dtype=float), lattice)
    n = len(pos_init)
    free = (
        np.ones((n, 3))
        if fix_atoms is None
        else (~np.asarray(fix_atoms, bool)).astype(float)
    )
    off = ~np.eye(n, dtype=bool)
    _, d0 = _pairwise_mic(pos_init, lattice)
    _, d1 = _pairwise_mic(final_u, lattice)
    _reject_coincident_atoms("initial", d0, off)
    _reject_coincident_atoms("final", d1, off)

    images = [pos_init.copy()]
    for k in range(1, n_images + 1):
        t = k / (n_images + 1)
        target = d0 + t * (d1 - d0)
        w = np.zeros_like(target)
        w[off] = 1.0 / target[off] ** 4
        pos = pos_init + t * (final_u - pos_init)
        for _ in range(max_steps):
            cart, dist = _pairwise_mic(pos, lattice)
            unit = cart / (dist + np.eye(n))[:, :, None]
            coef = w * (dist - target)
            grad = -2.0 * np.einsum("ij,ijc->ic", coef, unit) * free
            g_max = float(np.max(np.linalg.norm(grad, axis=1)))
            if g_max < force_tol:
                break
            pos = pos - (step_size / g_max) * grad
        images.append(pos)
    images.append(final_u)
    return images


def perturb_images(
    images: list[np.ndarray],
    amplitude: float,
    seed: int,
    fix_atoms: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Displace the free components of every intermediate image by a
    random vector whose largest per-atom norm is *amplitude* [A],
    reproducibly for *seed* (yamatsumi ``perturb_images``, ADR 0019).
    Each atom gets a random direction and a length uniform in (0, 1]
    before the common rescaling; with no frozen component the mean is
    removed.  Endpoints are returned unchanged."""
    if amplitude <= 0.0:
        return [np.asarray(p, dtype=float).copy() for p in images]
    rng = np.random.default_rng(seed)
    n = len(images[0])
    free = (
        np.ones((n, 3))
        if fix_atoms is None
        else (~np.asarray(fix_atoms, bool)).astype(float)
    )
    out = [np.asarray(images[0], dtype=float).copy()]
    for img in images[1:-1]:
        d = rng.normal(size=(n, 3))
        norms = np.linalg.norm(d, axis=1)
        d *= (rng.uniform(0.0, 1.0, size=n) / np.where(norms > 0, norms, 1.0))[:, None]
        d = d * free
        if free.all():
            d -= d.mean(axis=0)
        largest = float(np.linalg.norm(d, axis=1).max())
        if largest > 0.0:
            d *= amplitude / largest
        out.append(np.asarray(img, dtype=float) + d)
    out.append(np.asarray(images[-1], dtype=float).copy())
    return out


# ====================================================================== #
#  Chain                                                                   #
# ====================================================================== #


class NEBChain:
    """
    Chain of images for the Nudged Elastic Band (NEB) method.

    Holds N_img intermediate images between two fixed endpoint structures,
    evaluates true forces on each image with the force function, and
    returns the NEB force of every intermediate image for NEBOptimiser.

    Parameters
    ----------
    images_pos  : list of (N_atoms, 3) Cartesian arrays [A], length
                  N_img + 2 (first = initial, last = final).
    lattice     : (3,3) lattice vectors [A], the same for all images.
    atom_types  : list of element symbols, length N_atoms.
    force_fn    : unified force callable from make_force_fn().
    k_spring    : spring constant [eV/A^2].  Default 5.0.
    climbing    : enable the climbing image (default True).
    r_cut       : NeighbourList cutoff [A].  Auto-detected from force_fn.r_cut.
    skin_width  : Verlet skin width [A].
    fix_atoms   : (N_atoms, 3) bool, True = frozen degree of freedom
                  (POSCAR Selective Dynamics ``F``).  Frozen components get
                  no force, no spring force and never move.

    Notes
    -----
    Coordinates are unwrapped (yamatsumi ADR 0001, ADR-0062 decision 8):
    every image is shifted by whole lattice vectors onto the minimum-image
    path from the image before it when the chain is built, and is never
    folded back into the cell afterwards.  Differences between adjacent
    images are therefore plain differences.  Only the copy handed to the
    force function is wrapped into the cell.  The lattice is the same for
    every image; variable-cell NEB is not supported.
    """

    def __init__(
        self,
        images_pos: list[np.ndarray],
        lattice: np.ndarray,
        atom_types: list,
        force_fn: Callable,
        k_spring: float = 5.0,
        climbing: bool = True,
        r_cut: float | None = None,
        skin_width: float = 0.5,
        fix_atoms: np.ndarray | None = None,
    ):

        if len(images_pos) < 3:
            raise ValueError(
                "NEBChain: need at least 3 images (init + 1 intermediate + final)."
            )

        self.lattice = np.array(lattice, dtype=float)
        self.atom_types = list(atom_types)
        self.force_fn = force_fn
        self.k_spring = float(k_spring)
        self.climbing = bool(climbing)
        self.N = len(atom_types)
        self.n_images = len(images_pos) - 2  # intermediate images only

        if fix_atoms is None:
            fix = np.zeros((self.N, 3), dtype=bool)
        else:
            fix = np.asarray(fix_atoms, dtype=bool)
            if fix.shape != (self.N, 3):
                raise ValueError(
                    f"NEBChain: fix_atoms has shape {fix.shape}, expected ({self.N}, 3)."
                )
        self.fix_atoms = fix
        self.free_mask = (~fix).astype(float)

        # Unwrap every image against the one before it.
        self.images = [np.array(images_pos[0], dtype=float)]
        self.unwrapped_atoms: list[tuple[int, list[int]]] = []
        for k in range(1, len(images_pos)):
            p, moved = unwrap_against(
                self.images[-1], np.array(images_pos[k], dtype=float), self.lattice
            )
            if moved:
                self.unwrapped_atoms.append((k, moved))
            self.images.append(p)

        rc = float(r_cut if r_cut is not None else getattr(force_fn, "r_cut", 10.0))
        self.r_cut = rc
        self._nls = [
            neighbour_list_for(force_fn, rc, skin_width) for _ in range(self.n_images)
        ]

        self.energies: list[float] = [0.0] * (self.n_images + 2)
        self.true_forces: list[np.ndarray] = [
            np.zeros((self.N, 3)) for _ in range(self.n_images)
        ]
        self.endpoint_forces: list[np.ndarray] = [np.zeros((self.N, 3))] * 2
        self.tangents: list[np.ndarray] = [
            np.zeros((self.N, 3)) for _ in range(self.n_images)
        ]
        self.neb_forces: np.ndarray = np.zeros((self.n_images, self.N, 3))
        self._ci_index: int = -1  # among intermediates (0-indexed)
        self.ci_active: bool = False
        self.tangent_fallbacks: set = set()  # images that used the bisection tangent

    # ------------------------------------------------------------------ #
    #  Factory: linear interpolation on the minimum-image path             #
    # ------------------------------------------------------------------ #

    @classmethod
    def linear_interpolation(
        cls,
        pos_init: np.ndarray,
        pos_final: np.ndarray,
        lattice: np.ndarray,
        atom_types: list,
        force_fn: Callable,
        n_images: int = 7,
        **kwargs,
    ) -> "NEBChain":
        """
        Build a NEBChain with linearly interpolated intermediate images.

        The final endpoint is first unwrapped against the initial one
        (whole lattice vectors), so the interpolation follows the
        minimum-image path and the last segment holds no lattice vector.

        Parameters
        ----------
        n_images : number of intermediate images (endpoints excluded).
        **kwargs : passed to NEBChain.__init__ (k_spring, climbing, r_cut,
                   fix_atoms, ...).
        """
        lattice = np.asarray(lattice, dtype=float)
        pos_init = np.asarray(pos_init, dtype=float)
        final_u, _ = unwrap_against(
            pos_init, np.asarray(pos_final, dtype=float), lattice
        )
        d_cart = final_u - pos_init

        images = [pos_init.copy()]
        for k in range(1, n_images + 1):
            t = k / (n_images + 1)
            images.append(pos_init + t * d_cart)
        images.append(np.asarray(pos_final, dtype=float).copy())

        return cls(images, lattice, atom_types, force_fn, **kwargs)

    @classmethod
    def from_endpoints(
        cls,
        pos_init: np.ndarray,
        pos_final: np.ndarray,
        lattice: np.ndarray,
        atom_types: list,
        force_fn: Callable,
        n_images: int = 5,
        interpolation: str = "linear",
        perturb: float = 0.0,
        seed: int = 0,
        idpp_max_steps: int = 300,
        idpp_tol: float = 1e-3,
        idpp_step: float = 0.01,
        **kwargs,
    ) -> "NEBChain":
        """
        Build a NEBChain from two endpoints with yamatsumi's initial-path
        options (ADR-0062 decisions 14 and 15).

        Parameters
        ----------
        interpolation : ``linear`` (minimum-image straight line) or
                        ``idpp`` (:func:`idpp_interpolate`).
        perturb       : largest per-atom displacement [A] of a seeded
                        random perturbation of the intermediate images
                        (:func:`perturb_images`); 0 = none.
        seed          : RNG seed of the perturbation.
        idpp_*        : IDPP steps, gradient tolerance and step length [A].
        **kwargs      : passed to NEBChain.__init__ (k_spring, climbing,
                        r_cut, fix_atoms, ...).
        """
        mode = str(interpolation).strip().lower()
        fix = kwargs.get("fix_atoms")
        if mode == "linear":
            chain = cls.linear_interpolation(
                pos_init,
                pos_final,
                lattice,
                atom_types,
                force_fn,
                n_images=n_images,
                **kwargs,
            )
            images = chain.images
        elif mode == "idpp":
            images = idpp_interpolate(
                pos_init,
                pos_final,
                lattice,
                n_images,
                fix_atoms=fix,
                max_steps=idpp_max_steps,
                force_tol=idpp_tol,
                step_size=idpp_step,
            )
        else:
            raise ValueError(
                f"NEBChain: interpolation must be 'linear' or 'idpp', got {interpolation!r}"
            )
        if perturb < 0.0:
            raise ValueError(f"NEBChain: perturb must be >= 0, got {perturb}")
        if mode == "linear" and perturb == 0.0:
            return chain
        images = perturb_images(images, perturb, seed, fix_atoms=fix)
        return cls(images, lattice, atom_types, force_fn, **kwargs)

    # ------------------------------------------------------------------ #
    #  Force evaluation                                                    #
    # ------------------------------------------------------------------ #

    def _wrapped(self, pos: np.ndarray) -> np.ndarray:
        return wrap_positions_into_cell(pos, self.lattice)

    def evaluate(self, ci_active: bool | None = None) -> np.ndarray:
        """
        Evaluate true forces on all images and return the NEB force array
        of shape (n_images, N_atoms, 3).

        Parameters
        ----------
        ci_active : whether the highest intermediate image climbs in this
                    evaluation.  Default: ``self.climbing``.

        Steps
        -----
        1. Energies and forces of both endpoints.
        2. Energies and forces of the intermediate images (MPI-split).
        3. Highest intermediate image = climbing-image candidate.
        4. Improved tangent of every image (bisection fallback).
        5. NEB force: climbing image F - 2(F.tau)tau; others
           F_perp + k(|dR+| - |dR-|) tau.  Frozen components are zeroed in
           the true force and again in the NEB force.
        """
        if ci_active is None:
            ci_active = self.climbing
        self.ci_active = bool(ci_active and self.climbing)
        all_pos = self.images  # length n_images + 2

        # Step 1: endpoints (their forces feed the S2 endpoint warning).
        e0, f0, _ = call_force_fn(
            self.force_fn,
            self.lattice,
            self._wrapped(all_pos[0]),
            self.atom_types,
            need_stress=False,
        )
        en, fn, _ = call_force_fn(
            self.force_fn,
            self.lattice,
            self._wrapped(all_pos[-1]),
            self.atom_types,
            need_stress=False,
        )
        self.energies[0] = float(e0)
        self.energies[-1] = float(en)
        self.endpoint_forces = [
            np.asarray(f0, float) * self.free_mask,
            np.asarray(fn, float) * self.free_mask,
        ]

        # Step 2: intermediate images. Each image's force evaluation
        # depends only on its own positions (the tangent/spring coupling
        # comes afterwards, from the collected energies/forces), so every
        # rank evaluates its own slice of images into zero-initialised
        # buffers and one SUM-allreduce assembles the replicated result
        # (each image contributes from exactly one rank).  local_only()
        # keeps each force_fn call on its own rank: the engines otherwise
        # Allreduce their internal sums over the global communicator and
        # would mix partial sums of different images.
        i_start, i_end = _mpi_domain_split(self.n_images)
        local_e = np.zeros(self.n_images)
        local_f = np.zeros((self.n_images, self.N, 3))
        with local_only():
            for k in range(i_start, i_end):
                pos_w = self._wrapped(all_pos[k + 1])
                nl = self._nls[k]
                nl.check_and_rebuild(self.lattice, pos_w)
                e, f, _ = call_force_fn(
                    self.force_fn,
                    self.lattice,
                    pos_w,
                    self.atom_types,
                    need_stress=False,
                    neigh_list=nl,
                )
                local_e[k] = float(e)
                local_f[k] = f

        all_e = _mpi_allreduce_sum(local_e)
        all_f = _mpi_allreduce_sum(local_f)
        for k in range(self.n_images):
            self.energies[k + 1] = float(all_e[k])
            self.true_forces[k] = all_f[k] * self.free_mask

        # Step 3: highest intermediate image.
        self._ci_index = int(np.argmax(self.energies[1:-1]))

        # Steps 4-5.
        free = self.free_mask.ravel()
        out = np.zeros((self.n_images, self.N, 3))
        for k in range(self.n_images):
            dR_plus = (all_pos[k + 2] - all_pos[k + 1]).ravel()
            dR_minus = (all_pos[k + 1] - all_pos[k]).ravel()
            e_prev, e_i, e_next = (
                self.energies[k],
                self.energies[k + 1],
                self.energies[k + 2],
            )
            tau = tangent_vector(dR_plus, dR_minus, e_prev, e_i, e_next)
            if e_prev == e_i == e_next:
                self.tangent_fallbacks.add(k)
            self.tangents[k] = tau.reshape(self.N, 3)
            is_ci = self.ci_active and k == self._ci_index
            f_eff = neb_image_force(
                self.true_forces[k].ravel(),
                tau,
                dR_plus,
                dR_minus,
                self.k_spring,
                is_ci,
            )
            # The spring term is geometric, so mask the NEB force again.
            out[k] = (f_eff * free).reshape(self.N, 3)
        self.neb_forces = out
        return out

    def residuals(self) -> tuple[float, float | None]:
        """(max |F_alpha| of the climbing image's NEB force, max over the
        other intermediate images or None if there are none), from the last
        evaluation.  Component maxima (ADR-0062 decision 6)."""
        comp = [float(np.max(np.abs(f))) if f.size else 0.0 for f in self.neb_forces]
        ci = self._ci_index
        others = [c for j, c in enumerate(comp) if j != ci]
        return comp[ci], (max(others) if others else None)

    # ------------------------------------------------------------------ #
    #  Accessors                                                           #
    # ------------------------------------------------------------------ #

    @property
    def climbing_image_index(self) -> int:
        """0-indexed position of the highest intermediate image (the
        climbing image when ``ci_active``)."""
        return self._ci_index

    @property
    def climbing_image_pos(self) -> np.ndarray:
        """Atomic positions of the current climbing image (unwrapped)."""
        return self.images[self._ci_index + 1].copy()

    @property
    def activation_energy(self) -> float:
        """Forward barrier Ea = E_TS - E_initial [eV]."""
        return float(self.energies[self._ci_index + 1] - self.energies[0])

    @property
    def reverse_barrier(self) -> float:
        """Reverse barrier Ea' = E_TS - E_final [eV]."""
        return float(self.energies[self._ci_index + 1] - self.energies[-1])

    def reaction_path(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Return (arc_lengths [A], energies [eV]) along the full path
        including both endpoint images.  The arc length is the cumulative
        3N-dimensional Cartesian distance between adjacent (unwrapped)
        images.
        """
        s = [0.0]
        for k in range(1, len(self.images)):
            dr = self.images[k] - self.images[k - 1]
            s.append(s[-1] + float(np.linalg.norm(dr)))
        return np.array(s), np.array(self.energies)


# ====================================================================== #
#  Optimiser                                                               #
# ====================================================================== #


class NEBOptimiser:
    """
    Optimiser for a NEBChain.

    Parameters
    ----------
    chain         : NEBChain instance.
    fmax          : tolerance [eV/A] of the climbing image, and of every
                    image while no image climbs; largest Cartesian
                    component of the NEB force (yamatsumi ``--force-tol``,
                    which uses the per-atom norm instead).
    max_steps     : maximum optimiser steps (yamatsumi ``--max-iter``).
    dt_start, dt_max : aliases of ``fire_dt0`` / ``fire_dt_max``.
    output_dir    : directory for neb.log, neb_path.csv, POSCAR_TS,
                    POSCAR_image_kkk and neb_profile.png.
    verbose       : print progress every ``print_every`` steps.
    print_every   : log interval (default 10).
    fmax_path     : tolerance [eV/A] of the images other than the climbing
                    image (yamatsumi ``--path-force-tol``); default ``fmax``.
    optimizer     : ``fire_global`` (one FIRE over the whole chain, the
                    default), or per image ``fire`` / ``quickmin`` / ``sd``
                    (yamatsumi ``--optimizer``).
    step_size     : largest per-atom displacement norm of one step [A]
                    (yamatsumi ``--step-size``).  Default 0.1.
    ci_start_step : first step (counted from 0) at which the highest image
                    climbs; 0 = from the start (yamatsumi
                    ``--ci-start-iter`` counts from 1).
    sd_alpha      : SD step per unit force [A^2/eV] (VTST SDALPHA).
    quickmin_dt   : Quick-Min time step, unit mass (VTST TIMESTEP).
    fire_dt0, fire_dt_max, fire_n_min, fire_f_inc, fire_f_dec,
    fire_alpha0, fire_f_alpha : FIRE constants.  dt is dimensionless
                    (unit mass).  dt0 / dt_max default to 0.05 / 0.5 for
                    ``fire_global`` and 0.1 / 1.0 for ``fire``.

    Examples
    --------
    >>> chain = NEBChain.linear_interpolation(
    ...     pos_init, pos_final, lattice, atom_types,
    ...     force_fn=make_force_fn(engine),
    ...     n_images=7, k_spring=5.0, climbing=True)
    >>> opt = NEBOptimiser(chain, fmax=0.05, max_steps=500)
    >>> result = opt.run()
    >>> print(f"Ea = {result['activation_energy']:.3f} eV")
    """

    def __init__(
        self,
        chain: NEBChain,
        fmax: float = 0.05,
        max_steps: int = 500,
        dt_start: float | None = None,
        dt_max: float | None = None,
        output_dir: str = ".",
        verbose: bool = True,
        print_every: int = 10,
        timing: bool = False,
        *,
        fmax_path: float | None = None,
        optimizer: str = "fire_global",
        step_size: float = DEFAULT_STEP_SIZE,
        ci_start_step: int = 0,
        sd_alpha: float = DEFAULT_SD_ALPHA,
        quickmin_dt: float = DEFAULT_QUICKMIN_DT,
        fire_dt0: float | None = None,
        fire_dt_max: float | None = None,
        fire_n_min: int = DEFAULT_FIRE_N_MIN,
        fire_f_inc: float = DEFAULT_FIRE_F_INC,
        fire_f_dec: float = DEFAULT_FIRE_F_DEC,
        fire_alpha0: float = DEFAULT_FIRE_ALPHA0,
        fire_f_alpha: float = DEFAULT_FIRE_F_ALPHA,
        intermediate_min_tol: float = 10.0,
        rate_estimate: str = "none",
        temperature: float = 300.0,
        attempt_freq: float = 1e13,
        verify_ts: bool = True,
        ts_atoms=None,
        ts_radius: float | None = None,
        ts_delta: float = 0.01,
        zero_mode_tol: float | None = None,
        masses: np.ndarray | None = None,
        max_walltime: float | None = None,
    ):

        rate_mode = str(rate_estimate).strip().lower()
        if rate_mode not in ("none", "arrhenius", "htst"):
            raise ValueError(
                "NEBOptimiser: rate_estimate must be 'none', 'arrhenius' or 'htst', "
                f"got {rate_estimate!r}"
            )
        if rate_mode == "arrhenius" and (temperature <= 0.0 or attempt_freq <= 0.0):
            raise ValueError(
                "NEBOptimiser: rate_estimate arrhenius needs temperature > 0 and "
                f"attempt_freq > 0 (got {temperature}, {attempt_freq})"
            )
        if rate_mode == "htst" and (temperature <= 0.0 or not verify_ts):
            raise ValueError(
                "NEBOptimiser: rate_estimate htst needs verify_ts (its saddle "
                f"frequencies) and temperature > 0 (got {temperature})"
            )
        if ts_delta <= 0.0:
            raise ValueError(f"NEBOptimiser: ts_delta must be positive, got {ts_delta}")
        # Check ts_atoms / ts_radius now, not after the NEB (yamatsumi does too).
        TransitionStateAnalyser(
            chain.lattice,
            chain.images[0],
            chain.atom_types,
            chain.force_fn,
            masses=masses,
            fix_atoms=chain.fix_atoms,
        ).select_atoms(ts_atoms, ts_radius)
        opt = str(optimizer).strip().lower()
        if opt not in OPTIMIZERS:
            raise ValueError(
                f"NEBOptimiser: optimizer must be one of {OPTIMIZERS}, got {optimizer!r}"
            )
        if fire_dt0 is not None and dt_start is not None and fire_dt0 != dt_start:
            raise ValueError(
                "NEBOptimiser: give fire_dt0 or its alias dt_start, not both."
            )
        if fire_dt_max is not None and dt_max is not None and fire_dt_max != dt_max:
            raise ValueError(
                "NEBOptimiser: give fire_dt_max or its alias dt_max, not both."
            )
        if step_size <= 0.0:
            raise ValueError(
                f"NEBOptimiser: step_size must be positive, got {step_size}"
            )
        if int(ci_start_step) < 0:
            raise ValueError(
                f"NEBOptimiser: ci_start_step must be >= 0, got {ci_start_step}"
            )

        self.chain = chain
        self.fmax = float(fmax)
        self.fmax_path = float(fmax if fmax_path is None else fmax_path)
        self.max_steps = int(max_steps)
        self.optimizer = opt
        self.step_size = float(step_size)
        self.ci_start_step = int(ci_start_step)
        dt0_def, dtmax_def = DEFAULT_FIRE_DT.get(opt, DEFAULT_FIRE_DT["fire"])
        dt0 = fire_dt0 if fire_dt0 is not None else dt_start
        dtm = fire_dt_max if fire_dt_max is not None else dt_max
        self.fire_dt0 = float(dt0 if dt0 is not None else dt0_def)
        self.fire_dt_max = float(dtm if dtm is not None else dtmax_def)
        self.fire_n_min = int(fire_n_min)
        self.fire_f_inc = float(fire_f_inc)
        self.fire_f_dec = float(fire_f_dec)
        self.fire_alpha0 = float(fire_alpha0)
        self.fire_f_alpha = float(fire_f_alpha)
        self.sd_alpha = float(sd_alpha)
        self.quickmin_dt = float(quickmin_dt)
        # Former attribute names, kept for callers that read them.
        self.dt_start = self.fire_dt0
        self.dt_max = self.fire_dt_max
        self.output_dir = output_dir
        self.verbose = verbose
        self.print_every = print_every
        self.intermediate_min_tol = float(intermediate_min_tol)
        self.rate_estimate = rate_mode
        self.temperature = float(temperature)
        self.attempt_freq = float(attempt_freq)
        self.verify_ts = bool(verify_ts)
        self.ts_atoms = ts_atoms
        self.ts_radius = ts_radius
        self.ts_delta = float(ts_delta)
        self.zero_mode_tol = (
            DEFAULT_ZERO_MODE_TOL_MEV if zero_mode_tol is None else float(zero_mode_tol)
        )
        self.masses = None if masses is None else np.asarray(masses, dtype=float)
        if max_walltime is not None and max_walltime <= 0.0:
            raise ValueError(
                f"NEBOptimiser: max_walltime must be positive, got {max_walltime}"
            )
        self.max_walltime = None if max_walltime is None else float(max_walltime)
        self._stop_reason = "max_steps"
        # Fingerprint of the path as built (interpolation, perturbation,
        # explicit images): a checkpoint of another initial path is refused.
        import hashlib

        self._initial_path_hash = hashlib.sha256(
            np.ascontiguousarray(np.array(chain.images)).tobytes()
        ).hexdigest()
        self._tc = TimingCollector(enabled=timing)

    # ------------------------------------------------------------------ #

    def _ci_on(self, step: int) -> bool:
        return self.chain.climbing and step >= self.ci_start_step

    def converged(self, ci_active: bool) -> tuple[bool, float, float | None]:
        """Convergence of the last evaluation (ADR-0062 decisions 6 and 10):
        the climbing image below ``fmax`` and the others below
        ``fmax_path``; with no image climbing, every image below ``fmax``."""
        f_ci, f_path = self.chain.residuals()
        other_tol = self.fmax_path if ci_active else self.fmax
        ok = f_ci < self.fmax and (f_path is None or f_path < other_tol)
        return ok, f_ci, f_path

    def _new_states(self) -> list[ImageOptimiserState]:
        return [
            ImageOptimiserState(
                self.chain.N,
                dt0=self.fire_dt0,
                dt_max=self.fire_dt_max,
                n_min=self.fire_n_min,
                f_inc=self.fire_f_inc,
                f_dec=self.fire_f_dec,
                alpha0=self.fire_alpha0,
                f_alpha=self.fire_f_alpha,
                sd_alpha=self.sd_alpha,
                quickmin_dt=self.quickmin_dt,
            )
            for _ in range(self.chain.n_images)
        ]

    def run(
        self,
        checkpoint: str | None = None,
        checkpoint_every: int = 10,
        checkpoint_meta: dict | None = None,
    ) -> dict:
        """
        Execute the CI-NEB optimisation loop.

        Each step: NEB forces of the current path, convergence check,
        climbing-image change check, optimiser update (the order of
        yamatsumi).  When the climbing image moves to another image, the
        per-image optimisers reset the old and the new climbing image;
        ``fire_global`` zeroes the whole velocity and restores dt and alpha.

        Stopping and resuming (ADR-0066)
        --------------------------------
        A file named ``STOP`` in ``output_dir`` (removed when seen), or
        ``max_walltime`` hours about to be exceeded, stops the run at a
        step boundary, unconverged (exit code 2).

        ``checkpoint`` : path of an ``.npz``.  Every ``checkpoint_every``
            steps, and when the run stops or converges, the unwrapped
            images, the optimiser state (global or per image), the
            climbing image, the next step and the length of ``neb.log``
            are written there.  If the file exists when the run starts,
            the run continues from it: ``neb.log`` is cut back to the
            checkpoint and appended to, the steps go on, ``max_steps``
            still bounds the total, and the continued path is the
            uninterrupted one bit for bit.  Settings that differ from the
            checkpoint's are refused.
        ``checkpoint_meta`` : extra items that must match on a restart
            (the CLI passes a hash of the potential).

        Returns
        -------
        dict with keys:

        ``converged``           bool
        ``n_steps``             int
        ``activation_energy``   float [eV]
        ``reverse_barrier``     float [eV]
        ``climbing_image_pos``  (N, 3) ndarray (unwrapped)
        ``climbing_image_index`` int (among intermediates, 0-indexed)
        ``ci_active``           bool, whether that image was climbing
        ``max_force_ci``        float [eV/A], max component
        ``max_force_path``      float or None [eV/A], max component
        ``optimizer``           str
        ``reaction_path``       (arc_lengths, energies) tuple of 1-D arrays
        ``chain``               NEBChain (updated in-place)
        ``timing``              dict
        """
        self._tc.start("total")  # timing
        import time as _time

        os.makedirs(self.output_dir, exist_ok=True)
        # Only rank 0 writes the real log file; every rank runs the same
        # optimiser on the MPI-replicated NEB forces.
        log_path = (
            os.path.join(self.output_dir, "neb.log") if _mpi_rank == 0 else os.devnull
        )

        chain = self.chain
        n_img = chain.n_images
        N = chain.N
        free = chain.free_mask
        free_chain = np.broadcast_to(free, (n_img, N, 3))

        # fire_global state
        dt = self.fire_dt0
        alpha = self.fire_alpha0
        n_pos = 0
        v = np.zeros((n_img, N, 3))
        # per-image states
        states = self._new_states()

        if self.verbose:
            print(
                f"\n  CI-NEB  ({n_img} intermediate images, "
                f"k_spring={chain.k_spring:.2f} eV/A^2, climbing={chain.climbing}, "
                f"ci_start_step={self.ci_start_step}, optimizer={self.optimizer})"
            )
            print(
                f"  tolerances: CI {self.fmax:g}, other images {self.fmax_path:g} eV/A "
                f"(max |F_alpha|, largest Cartesian component)"
            )
            print(
                f"  step_size {self.step_size:g} A per atom (norm); FIRE dt is "
                f"dimensionless (unit mass)"
            )
            for k, moved in chain.unwrapped_atoms:
                shown = ", ".join(str(a + 1) for a in moved[:20])
                more = " ..." if len(moved) > 20 else ""
                print(
                    f"  image {k} unwrapped by whole lattice vectors against image "
                    f"{k - 1} for atoms {shown}{more}"
                )

        ci_active = self._ci_on(0)
        prev_ci = None
        start_step = 0
        resumed = None
        if checkpoint and os.path.isfile(checkpoint):
            resumed = self._ck_restore(checkpoint, checkpoint_meta, states)
            start_step = resumed["next_step"]
            dt, alpha, n_pos = resumed["dt"], resumed["alpha"], resumed["n_pos"]
            v = resumed["v"]
            prev_ci = resumed["prev_ci"]
            ci_active = resumed["ci_active"]
            if _mpi_rank == 0:
                truncate_outputs({"log": log_path}, resumed["sizes"])
            if self.verbose:
                print(f"  Continuing from {checkpoint} at step {start_step}")
        neb_f = chain.evaluate(ci_active)
        if resumed is None:
            prev_ci = chain._ci_index if ci_active else None

        header = (
            f"{'Step':>6}  {'Ea(eV)':>10}  {'Fmax_CI(eV/A)':>13}  "
            f"{'Fmax_path(eV/A)':>15}  {'CI':>4}  {'climb':>5}  {'dt':>8}"
        )
        if self.verbose:
            print(f"\n  {header}\n  {'=' * len(header)}")

        t0 = _time.perf_counter()
        t_start = _time.monotonic()
        longest = 0.0
        converged = False
        step = start_step - 1
        f_ci = f_path = None
        self._stop_reason = "max_steps"

        def save(next_step: int, sizes: dict | None = None) -> None:
            if checkpoint:
                if sizes is None:
                    sizes = output_sizes({"log": log})
                self._ck_save(
                    checkpoint,
                    checkpoint_meta,
                    next_step,
                    dt,
                    alpha,
                    n_pos,
                    v,
                    states,
                    prev_ci,
                    ci_active,
                    sizes,
                )

        with open(log_path, "a" if resumed is not None else "w") as log:
            if resumed is None:
                log.write(
                    "# Fmax_CI / Fmax_path: largest Cartesian component |F_alpha| of "
                    "the NEB force; dt: FIRE time step, unit mass (dimensionless)\n"
                )
                log.write(header + "\n")

            for step in range(start_step, self.max_steps):
                t_step = _time.monotonic()
                self._tc.start("step")  # timing
                ok, f_ci, f_path = self.converged(ci_active)
                Ea = chain.activation_energy
                ci = chain._ci_index
                if self.optimizer == "fire_global":
                    dt_txt = f"{dt:8.4f}"
                elif self.optimizer == "fire":
                    dt_txt = f"{states[ci].dt:8.4f}"
                else:
                    dt_txt = f"{'-':>8}"
                fp_txt = f"{f_path:15.6f}" if f_path is not None else f"{'-':>15}"
                row = (
                    f"{step:6d}  {Ea:10.4f}  {f_ci:13.6f}  {fp_txt}  "
                    f"{ci:4d}  {str(ci_active)[0]:>5}  {dt_txt}"
                )
                # Log length before this step's row: a converged checkpoint
                # restarts at this step and writes the row again.
                row_start = output_sizes({"log": log}) if ok and checkpoint else None
                log.write(row + "\n")
                if self.verbose and step % self.print_every == 0:
                    print(f"  {row}")

                if ok:
                    if self.verbose:
                        elapsed = _time.perf_counter() - t0
                        print(f"\n  Converged at step {step}  ({elapsed:.1f} s)")
                        print(
                            f"  Fmax_CI = {f_ci:.4e} eV/A  Ea = {Ea:.4f} eV  "
                            f"Ea' = {chain.reverse_barrier:.4f} eV"
                        )
                    self._tc.stop("step")  # timing
                    converged = True
                    self._stop_reason = "converged"
                    save(step, row_start)  # a restart re-checks it, stops at once
                    break

                next_ci_active = self._ci_on(step + 1)
                if self.optimizer == "fire_global":
                    # ---- FIRE over the concatenated chain (velocity Verlet
                    # with direction mixing).
                    F_flat = (neb_f * free_chain).ravel()
                    v_flat = (v * free_chain).ravel()
                    P = float(np.dot(v_flat, F_flat))
                    f_norm = np.linalg.norm(F_flat) + 1e-16
                    v_norm = np.linalg.norm(v_flat)
                    v_flat = (1.0 - alpha) * v_flat + alpha * (v_norm / f_norm) * F_flat
                    if P > 0.0:
                        n_pos += 1
                        if n_pos > self.fire_n_min:
                            dt = min(dt * self.fire_f_inc, self.fire_dt_max)
                            alpha = alpha * self.fire_f_alpha
                    else:
                        n_pos = 0
                        v_flat[:] = 0.0
                        dt = dt * self.fire_f_dec
                        alpha = self.fire_alpha0
                    v_flat += 0.5 * dt * F_flat
                    dx, _ = cap_displacement(dt * v_flat, self.step_size)
                    dx3 = dx.reshape(n_img, N, 3) * free_chain
                    for k in range(n_img):
                        chain.images[k + 1] = chain.images[k + 1] + dx3[k]
                    neb_f = chain.evaluate(next_ci_active)
                    v = v_flat.reshape(n_img, N, 3) + 0.5 * dt * neb_f * free_chain
                else:
                    stepper = _STEPPERS[self.optimizer]
                    for k in range(n_img):
                        chain.images[k + 1] = stepper(
                            chain.images[k + 1],
                            neb_f[k],
                            free,
                            states[k],
                            self.step_size,
                        )
                    neb_f = chain.evaluate(next_ci_active)

                # Climbing-image change (yamatsumi neb_phase): reset.
                if next_ci_active:
                    new_ci = chain._ci_index
                    if prev_ci is not None and new_ci != prev_ci:
                        if self.optimizer == "fire_global":
                            v[:] = 0.0
                            dt, alpha, n_pos = self.fire_dt0, self.fire_alpha0, 0
                        else:
                            states[prev_ci].full_reset()
                            states[new_ci].full_reset()
                        log.write(
                            f"# step {step + 1}: climbing image {prev_ci} -> "
                            f"{new_ci}, optimiser state reset\n"
                        )
                    prev_ci = new_ci
                ci_active = next_ci_active
                self._tc.stop("step")  # timing (covers chain.evaluate)

                # Step boundary: STOP file / wall time, then the checkpoint.
                longest = max(longest, _time.monotonic() - t_step)
                last = step == self.max_steps - 1
                reason = self._check_stop(t_start, longest, last)
                if (
                    reason is not None
                    or last
                    or (checkpoint_every > 0 and (step + 1) % checkpoint_every == 0)
                ):
                    save(step + 1)
                if reason is not None:
                    self._stop_reason = reason
                    if self.verbose:
                        print(
                            f"\n  Stopping after step {step} ({reason}); "
                            + (
                                "continue with the checkpoint"
                                if checkpoint
                                else "no checkpoint was written"
                            )
                        )
                    break

            log.write(f"\nConverged: {converged}\n")
            if chain.tangent_fallbacks:
                log.write(
                    "# bisection tangent used (equal energies) for images "
                    + ", ".join(str(k) for k in sorted(chain.tangent_fallbacks))
                    + "\n"
                )

        # ---- Output -------------------------------------------------------
        if not converged:
            # The last step moved the images and evaluated them again: the
            # residuals and the step number of the record are those of the
            # path as it now stands, not of the check before the move.
            step += 1
            _, f_ci, f_path = self.converged(ci_active)
        if not converged and self.verbose:
            print(
                f"\n  CI-NEB: NOT CONVERGED after {self.max_steps} steps. "
                f"Fmax_CI = {f_ci:.4e} eV/A"
                + (f"  Fmax_path = {f_path:.4e} eV/A" if f_path is not None else "")
            )
        if chain.tangent_fallbacks and self.verbose:
            print(
                "  Note: images "
                + ", ".join(str(k) for k in sorted(chain.tangent_fallbacks))
                + " used the bisection tangent (equal energies with both neighbours)."
            )

        s_arr, e_arr = chain.reaction_path()
        record = self._build_record(converged, step, f_ci, f_path)
        if _mpi_rank == 0:
            self._save_path(s_arr, e_arr, record)
            self._save_geometry(record["geometry_file"])
            self._save_all_images()
            npr.write_neb_dat(
                os.path.join(self.output_dir, "neb.dat"),
                [row["distance_Ang"] for row in record["images"]],
                [row["dE_eV"] for row in record["images"]],
                [row["force_along_path"] for row in record["images"]],
            )
            npr.write_result_files(self.output_dir, record, _package_version())
            if self.verbose:
                for w in record["warnings"]:
                    print(f"  WARNING: {w}")
                r = record["rate"]
                if r and r["model"] == "arrhenius":
                    print(
                        f"  Arrhenius rate estimate: {r['rate_per_s']:.4e} 1/s  "
                        f"(T={r['temperature_K']:.1f} K, nu={r['attempt_freq_Hz']:.2e} Hz; "
                        "order of magnitude only)"
                    )
                elif r and r["model"] == "htst":
                    print(
                        f"  Harmonic TST rate: {r['rate_per_s']:.4e} 1/s  "
                        f"(T={r['temperature_K']:.1f} K, nu*={r['prefactor_Hz']:.4e} Hz)"
                    )
                print(
                    f"  Result     -> {os.path.join(self.output_dir, npr.RESULT_TXT)} "
                    "(and .json, neb.dat)"
                )
            if have_matplotlib():
                self._plot_path(s_arr, e_arr, record)

        self._tc.stop("total")  # timing
        _timing = self._tc.summary()
        if _timing.get("enabled") and _mpi_rank == 0:
            self._tc.print_summary(label="NEBOptimiser")

        return {
            **record,
            "exit_code": npr.exit_code(record),
            "converged": converged,
            # steps taken: the converged check at `step` took no move
            "n_steps": step + 1 if converged else step,
            "activation_energy": chain.activation_energy,
            "reverse_barrier": chain.reverse_barrier,
            "climbing_image_pos": chain.climbing_image_pos,
            "climbing_image_index": chain._ci_index,
            "ci_active": chain.ci_active,
            "max_force_ci": f_ci,
            "max_force_path": f_path,
            "optimizer": self.optimizer,
            "reaction_path": (s_arr, e_arr),
            "chain": chain,
            "timing": _timing,
        }

    # ------------------------------------------------------------------ #
    #  Output helpers                                                      #
    # ------------------------------------------------------------------ #

    # ------------------------------------------------------------------ #
    #  Stop and checkpoint (ADR-0066)                                      #
    # ------------------------------------------------------------------ #

    def _check_stop(self, t_start: float, longest: float, last: bool) -> str | None:
        """``stop_file`` or ``max_walltime``, decided on rank 0 and shared.

        On the last step the wall time is not checked (the loop ends
        anyway), but a STOP file is still consumed, so that it cannot stop
        the next, continued run after one step (yamatsumi)."""
        import time as _time

        code = 0.0
        if _mpi_rank == 0:
            stop = os.path.join(self.output_dir, "STOP")
            if os.path.exists(stop):
                os.remove(stop)
                code = 1.0
            elif self.max_walltime is not None and not last:
                if _time.monotonic() - t_start + longest > self.max_walltime * 3600.0:
                    code = 2.0
        code = float(np.asarray(_mpi_allreduce_sum(np.array([code])))[0])
        return {1: "stop_file", 2: "max_walltime"}.get(int(round(code)))

    def _ck_settings(self, extra: dict | None) -> dict:
        """What a restart must match (ADR-0062 decision 23)."""
        import hashlib

        chain = self.chain
        h = hashlib.sha256()
        for arr in (chain.lattice, chain.images[0], chain.images[-1], chain.fix_atoms):
            h.update(np.ascontiguousarray(arr).tobytes())
        settings = {
            "atom_types": list(chain.atom_types),
            "n_images": int(chain.n_images),
            "endpoints": h.hexdigest(),
            "optimizer": self.optimizer,
            "k_spring": float(chain.k_spring),
            "climbing": bool(chain.climbing),
            "initial_path": self._initial_path_hash,
        }
        settings.update(extra or {})
        return settings

    def _ck_save(
        self,
        path,
        extra,
        next_step,
        dt,
        alpha,
        n_pos,
        v,
        states,
        prev_ci,
        ci_active,
        sizes,
    ) -> None:
        chain = self.chain
        meta = {
            "format": 1,
            "next_step": int(next_step),
            "dt": float(dt),
            "alpha": float(alpha),
            "n_pos": int(n_pos),
            "prev_ci": -1 if prev_ci is None else int(prev_ci),
            "ci_active": bool(ci_active),
            "tangent_fallbacks": sorted(int(k) for k in chain.tangent_fallbacks),
            "sizes": sizes,
            "settings": self._ck_settings(extra),
        }
        arrays = {
            "images": np.array(chain.images),
            "v": np.asarray(v),
            "img_velocity": np.array([s.velocity for s in states]),
            "img_dt": np.array([s.dt for s in states]),
            "img_alpha": np.array([s.alpha for s in states]),
            "img_n_pos": np.array([s.n_pos for s in states]),
        }
        save_checkpoint(path, meta, arrays)

    def _ck_restore(self, path, extra, states) -> dict:
        """Load the checkpoint into the chain and *states*; return the
        scalars of the run loop."""
        meta, arr = load_checkpoint(path)
        check_settings(meta["settings"], self._ck_settings(extra), "NEBOptimiser", path)
        chain = self.chain
        chain.images = [p.copy() for p in arr["images"]]
        for k, s in enumerate(states):
            s.velocity = arr["img_velocity"][k].copy()
            s.dt = float(arr["img_dt"][k])
            s.alpha = float(arr["img_alpha"][k])
            s.n_pos = int(arr["img_n_pos"][k])
        chain.tangent_fallbacks = set(meta["tangent_fallbacks"])
        return {
            "next_step": int(meta["next_step"]),
            "dt": float(meta["dt"]),
            "alpha": float(meta["alpha"]),
            "n_pos": int(meta["n_pos"]),
            "v": arr["v"].copy(),
            "prev_ci": None if meta["prev_ci"] < 0 else int(meta["prev_ci"]),
            "ci_active": bool(meta["ci_active"]),
            "sizes": meta["sizes"],
        }

    def _fix_for_output(self) -> np.ndarray | None:
        return self.chain.fix_atoms if self.chain.fix_atoms.any() else None

    def _build_record(self, converged: bool, step: int, f_ci, f_path) -> dict:
        """The neb_result.json record of the path as it stands (ADR-0064)."""
        chain = self.chain
        endpoint_f = chain.endpoint_forces
        forces = [endpoint_f[0], *chain.true_forces, endpoint_f[1]]
        warnings = npr.intermediate_minimum_warnings(
            chain.energies, self.intermediate_min_tol
        ) + npr.endpoint_force_warnings(endpoint_f, self.fmax, chain.n_images + 1)
        rate = None
        if not converged:
            ts = npr.not_checked(f"path not converged ({self._stop_reason})")
        elif not self.verify_ts:
            ts = npr.not_checked("verify_ts: false", on_request=True)
        else:
            ts, rate, extra = self._verify_climbing_image()
            warnings += extra
        return npr.build_result(
            images=chain.images,
            energies=chain.energies,
            true_forces=forces,
            tangents=chain.tangents,
            free_mask=chain.free_mask,
            ci_index=chain._ci_index + 1,
            ci_active=chain.ci_active,
            converged=converged,
            stop_reason="converged" if converged else self._stop_reason,
            step=step,
            max_force_ci=f_ci,
            max_force_path=f_path,
            fmax=self.fmax,
            fmax_path=self.fmax_path,
            geometry_file="POSCAR_TS" if converged else "POSCAR_CI",
            ts_verification=ts,
            warnings=warnings,
            rate_estimate=self.rate_estimate,
            temperature=self.temperature,
            attempt_freq=self.attempt_freq,
            rate=rate,
        )

    def _verify_climbing_image(self) -> tuple[dict, dict | None, list[str]]:
        """TS verdict of the converged climbing image (ADR-0065) and, for
        ``rate_estimate: htst``, the Vineyard rate from the initial
        endpoint's Hessian over the same degrees of freedom."""
        chain = self.chain
        ci = chain._ci_index
        tsa = TransitionStateAnalyser(
            chain.lattice,
            chain.climbing_image_pos,
            chain.atom_types,
            chain.force_fn,
            masses=self.masses,
            fix_atoms=chain.fix_atoms,
        )
        tsa.verbose_hessian = self.verbose
        ts = tsa.verify(
            tangent=chain.tangents[ci],
            atoms=self.ts_atoms,
            radius=self.ts_radius,
            zero_mode_tol=self.zero_mode_tol,
            delta=self.ts_delta,
        )
        if _mpi_rank == 0:
            tsa.report(output_dir=self.output_dir)
        warnings: list[str] = []
        if ts["verdict"] == "failed":
            warnings.append(
                f"TS verification failed: {ts['n_imaginary']} imaginary modes (1 expected) "
                f"below -{self.zero_mode_tol:g} meV; the climbing image is not a "
                "first-order saddle."
            )
        rate = None
        if self.rate_estimate == "htst":
            if self.fmax > HTST_FMAX_ADVICE:
                # ADR-0065: SW Si vacancy, nu* = 8.12e13 Hz at fmax 0.01
                # against 7.44e13 converged (1e-3 and below agree to 0.3 %).
                warnings.append(
                    f"HTST prefactor from a saddle converged to fmax {self.fmax:g} eV/A: "
                    "the soft modes at the saddle make nu* sensitive to its geometry "
                    f"(about 9 % off at 0.01 in SW Si); use fmax <= {HTST_FMAX_ADVICE:g}."
                )
            if ts["verdict"] == "failed":
                warnings.append("HTST rate not computed: the saddle check failed.")
            else:
                is_tsa = TransitionStateAnalyser(
                    chain.lattice,
                    chain.images[0],
                    chain.atom_types,
                    chain.force_fn,
                    masses=self.masses,
                    fix_atoms=chain.fix_atoms,
                )
                is_tsa.verbose_hessian = self.verbose
                is_tsa.compute_hessian(delta=self.ts_delta, dofs=tsa._dofs)
                f_is = is_tsa.analyse_modes(zero_mode_tol=self.zero_mode_tol)[
                    "frequencies_meV"
                ]
                try:
                    nu, n_is, n_ts = harmonic_prefactor(
                        f_is, ts["frequencies"], self.zero_mode_tol
                    )
                except ValueError as exc:
                    warnings.append(f"HTST rate not computed: {exc}")
                else:
                    ea = chain.activation_energy
                    rate = dict(
                        model="htst",
                        prefactor_Hz=nu,
                        rate_per_s=float(nu * np.exp(-ea / (K_B * self.temperature))),
                        temperature_K=self.temperature,
                        n_modes_is=n_is,
                        n_modes_ts=n_ts,
                        partial=bool(ts["partial"]),
                    )
        return ts, rate, warnings

    def _save_path(self, s: np.ndarray, e: np.ndarray, record: dict) -> None:
        path = os.path.join(self.output_dir, "neb_path.csv")
        f_along = [row["force_along_path"] for row in record["images"]]
        with open(path, "w") as fh:
            fh.write(
                "image,arc_length_Ang,energy_eV,dE_eV,force_along_path_eV_per_Ang\n"
            )
            e0 = e[0]
            fh.writelines(
                f"{i},{si:.6f},{ei:.6f},{ei - e0:.6f},{fi:.6f}\n"
                for i, (si, ei, fi) in enumerate(zip(s, e, f_along))
            )
        if self.verbose:
            print(f"  NEB path   -> {path}")

    def _save_geometry(self, name: str) -> None:
        """POSCAR_TS for a converged path, POSCAR_CI otherwise; the other
        one is removed so a stale TS never sits beside a newer result
        (yamatsumi ADR 0015)."""
        chain = self.chain
        path = os.path.join(self.output_dir, name)
        label = (
            "Transition state"
            if name == "POSCAR_TS"
            else "Climbing image (not converged)"
        )
        write_poscar(
            path,
            chain.lattice,
            chain.climbing_image_pos,
            chain.atom_types,
            title=(
                f"{label}  CI={chain._ci_index}  Ea={chain.activation_energy:.4f} eV"
            ),
            fix_atoms=self._fix_for_output(),
        )
        other = os.path.join(
            self.output_dir, "POSCAR_CI" if name == "POSCAR_TS" else "POSCAR_TS"
        )
        if os.path.exists(other):
            os.remove(other)
        if self.verbose:
            print(f"  {name:10s} -> {path}")

    def _save_all_images(self) -> None:
        """Save every intermediate image as POSCAR_image_kkk (unwrapped)."""
        chain = self.chain
        for k in range(chain.n_images):
            p = os.path.join(self.output_dir, f"POSCAR_image_{k:03d}")
            write_poscar(
                p,
                chain.lattice,
                chain.images[k + 1],
                chain.atom_types,
                title=(f"NEB image {k}  E={chain.energies[k + 1]:.6f} eV"),
                fix_atoms=self._fix_for_output(),
            )

    def _plot_path(self, s: np.ndarray, e: np.ndarray, record: dict) -> None:
        chain = self.chain
        ci = chain._ci_index + 1  # index in full image list (incl. endpoints)
        fig, ax = plt.subplots(figsize=(7, 4))
        de = e - e[0]
        slopes = [-row["force_along_path"] for row in record["images"]]
        xs, ys = npr.hermite_curve(s, de, slopes)
        ax.plot(
            xs,
            ys,
            "-",
            color="steelblue",
            lw=1.5,
            label="Hermite spline (slope -F.tau)",
        )
        ax.plot(s, de, "o", color="steelblue", ms=6, label="NEB images")
        ax.plot(
            s[ci],
            de[ci],
            "*",
            color="crimson",
            ms=14,
            zorder=5,
            label=f"{'TS' if record['converged'] else 'CI'}  Ea={chain.activation_energy:.3f} eV",
        )
        ax.axhline(0.0, color="grey", lw=0.8, ls="--")
        ax.set_xlabel("Arc length [A]")
        ax.set_ylabel("delta_E [eV]")
        ax.set_title(
            "CI-NEB energy profile"
            + ("" if record["converged"] else "  (NOT CONVERGED)")
        )
        ax.legend()
        fig.tight_layout()
        path = os.path.join(self.output_dir, "neb_profile.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        if self.verbose:
            print(f"  NEB plot   -> {path}")
