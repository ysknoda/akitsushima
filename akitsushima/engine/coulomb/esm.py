"""Effective Screening Medium (ESM) electrostatics for slab geometries.

Reference
----------
M. Otani and O. Sugino, Phys. Rev. B 73, 115407 (2006).

Overview
---------
ESM replaces the standard 3-D periodic Ewald / PPPM long-range electrostatics
with a 2-D periodic + open-boundary treatment along z.  The slab is assumed
to lie in the xy plane with the z axis pointing out of the surface.

The Poisson equation is solved in the mixed representation:

    V(G||, z) = (2pi / G||) int rho(G||, z') G(G||, z, z'; BC) dz'

where G|| = |G_xy| and G is the 1-D Green function whose form depends on
the boundary condition (BC).

Three boundary conditions (BC)
--------------------------------
BC1  vacuum | slab | vacuum
     Both sides are vacuum (dielectric constant 1).
     Requires a charge-neutral slab (total charge = 0).

BC2  metal | slab | metal
     Both boundaries (z = +/- Lz/2) are grounded perfect metals
     (parallel-plate capacitor).  Supports charged slabs and an applied
     field (a bias between the plates).

BC3  vacuum | slab | metal
     The right boundary (z = +Lz/2) is a grounded perfect metal (back
     gate).  Supports charged slabs.

The names follow Otani & Sugino (2006) and Quantum ESPRESSO; before
2026-09-26 akitsushima had bc2 and bc3 the other way round.  The medium
starts at the cell boundary, z1 = Lz/2 in the paper's notation (ADR-0068).

Charge density representation
-------------------------------
Each point charge q_I at r_I is smeared with a normalised Gaussian of
width sigma (default 0.5 A):

    rho_I(r) = q_I / (sigma sqrt(2pi))^3 x exp(-|r-r_I|^2 / (2sigma^2))

After Fourier transform in x and y the density becomes separable:

    rho_I(G||, z) = q_I x exp(-G||^2 sigma^2/2) / (sigma sqrt(2pi))
                 x exp(-(z-z_I)^2/(2sigma^2)) x exp(-i G||.r||_I)

The in-plane phase is interpolated from an order-8 B-spline assignment on
a grid twice as fine as the G grid and a 2-D FFT, as in PPPM (ADR-0072:
O(N p^2 Nz) instead of O(N Nxy^2 Nz); within 2e-4 meV per ion and 5e-6
eV/A of the exact phase sum, which is kept as a test reference).

Numerical grid
---------------
xy plane  : regular N_gxy x N_gxy grid; default 'auto', dxy <= 1.0 sigma.
z axis    : uniform N_gz points covering [-Lz/2, +Lz/2); default 'auto',
            dz <= 0.20 sigma (ADR-0069; 64 and 256 before 0.4.0a19).

G|| = 0 is evaluated in closed form, and G|| != 0 carries the cusp
correction of _cusp_coeff, so that the z grid enters only beyond O(dz^2)
(ADR-0068: within 0.01 meV per ion of the paper's Appendix B Ewald sum at
n_grid_z 512, against 5-70 meV before).

Interface with other solvers
-----------------------------
ESMCalculator implements __call__(lattice, positions, atom_types)
-> (energy[eV], forces[eV/A], stress[eV/A^3])

It can therefore be used as force_fn for:
  GeometryOptimiser, NVTSimulation, NVESimulation, NPTSimulation,
  GCMCMDSimulation, NEBOptimiser, PhononCalculator, etc.

Additional helper methods
--------------------------
update_geometry(lattice, positions, atom_types)
    Rebuild the charge-density grid after insertion/deletion (GCMC).
get_potential_profile()
    Return the planar-averaged electrostatic potential V(z) [eV].
vacuum_levels()
    Planar-averaged potential at z = -Lz/2 and +Lz/2 [eV]: the vacuum
    level on a vacuum side, the electrode potential on a metal side.

Integration notes
------------------
* z-direction cell: for NPT simulations use fix_cell[2,:] = True.
* PhononCalculator: set supercell = [N, N, 1] to avoid compressing vacuum.
* GCMCMDSimulation: call esm.update_geometry() inside _accept_insertion /
  _accept_deletion (the default hook is automatic when force_fn is an
  ESMCalculator).
"""
import warnings
from typing import Optional, Tuple, Union

import numpy as np
from scipy.special import erf, erfc

from ...constants import K_E

# e^2/(4 pi eps0) in eV.A: the package's K_E, as Ewald / PPPM use, so the
# ESM and the other Coulomb methods share one constant (ADR-0067; it was a
# separate 14.3996455, and unused Hartree / bohr / e / eps0 copies sat here).
_ESM_EV_PER_E2_ANG = K_E


# ADR-0069: automatic grid.  The z-grid error goes as (dz / sigma)^4 q^2 /
# sigma (MgO slab, q = +-2, sigma 0.5: 0.13 meV per ion at dz = 0.25 sigma,
# 0.053 at 0.20, 1.7 at 0.47; sigma 0.25: 0.09 at 0.20), the in-plane one
# is below 0.01 meV per ion for dxy / sigma <= ~1.
AUTO_DZ_PER_SIGMA = 0.20
AUTO_DXY_PER_SIGMA = 1.0
WARN_DZ_PER_SIGMA = 0.5       # explicit grids: ~2 meV per ion beyond this
WARN_DXY_PER_SIGMA = 1.5
DRIFT_FACTOR = 1.25           # auto grid stretched past 1.25 x its target
MEMORY_WARN_BYTES = 2.0e9
_GRID_ARRAYS = 4              # complex (Nxy, Nxy, Nz) arrays alive at once


# ADR-0070: automatic sigma for point charges (ESMCoulomb), where the
# result does not depend on sigma.  With the auto grid the cost goes as
# ~sigma^-3 and the error drops with sigma (288 ions: 0.5 A 229 ms, +0.053
# meV/ion; 1.1 A 54 ms, +0.002), within two limits: the real-space reach
# 11 sigma below half the in-plane width, and the 4 sigma boundary margin.
AUTO_SIGMA_WIDTH_FRACTION = 0.9   # 11 sigma <= 0.9 x W/2: 10 % in-plane shrink
AUTO_SIGMA_GAP_FRACTION = 0.5     # 4 sigma <= half the vacuum gap
# ADR-0073: cap 1.25 A.  Since the B-spline grid side (ADR-0072) the
# real-space term dominates large cells at 1.5 A; 1.25 is never slower nor
# larger in memory than 1.5 on the measured slabs (10^3 to 3 x 10^4 ions).
AUTO_SIGMA_MAX = 1.25             # [A]
SIGMA_WARN_BELOW = 0.25           # [A], below: > 0.1 meV/ion possible
BOUNDARY_MARGIN_SIGMAS = 4.0
REAL_SPACE_SIGMAS = 11.0


class ESMBoundaryError(ValueError):
    """An atom within 4 sigma of the ESM boundary at +/- Lz/2 (ADR-0008).
    Monte Carlo moves treat it as an infinite energy, i.e. a rejected
    trial (ADR-0070); elsewhere it stops the run as before."""


def _inplane_widths(lattice) -> Tuple[float, float]:
    lattice = np.asarray(lattice, dtype=float)
    V = abs(np.linalg.det(lattice))
    return (V / np.linalg.norm(np.cross(lattice[1], lattice[2])),
            V / np.linalg.norm(np.cross(lattice[2], lattice[0])))


def resolve_esm_sigma(lattice, positions, sigma="auto", warn: bool = True) -> float:
    """The Gaussian width [A] for point-charge ESM (ADR-0070).

    ``'auto'``: min(0.9 W / 22, gap / 8, 1.25 A), with W the smaller
    in-plane width (the real-space complement reaches 11 sigma and must
    stay within half of it) and gap = Lz/2 - max |z| of the atoms, slab
    centred at fractional z = 0 (4 sigma of margin to the boundary may use
    half of it).  A number is used as given."""
    if not _is_auto(sigma):
        return float(sigma)
    lattice = np.asarray(lattice, dtype=float)
    W = min(_inplane_widths(lattice))
    Lz = float(lattice[2, 2])
    z = np.asarray(positions, dtype=float)[:, 2] if len(positions) else np.zeros(1)
    z = z - Lz * np.round(z / Lz)
    gap = 0.5 * Lz - float(np.max(np.abs(z)))
    s = min(AUTO_SIGMA_WIDTH_FRACTION * W / (2.0 * REAL_SPACE_SIGMAS),
            AUTO_SIGMA_GAP_FRACTION * gap / BOUNDARY_MARGIN_SIGMAS,
            AUTO_SIGMA_MAX)
    if s <= 0.0:
        raise ESMBoundaryError(
            f"ESM: no room for the Gaussians (vacuum gap {gap:.2f} A, in-plane "
            f"width {W:.2f} A); centre the slab at fractional z = 0.")
    if warn and s < SIGMA_WARN_BELOW:
        warnings.warn(
            f"ESM: sigma = auto gives {s:.3f} A (< {SIGMA_WARN_BELOW} A; limited by "
            f"the in-plane width {W:.2f} A or the vacuum gap {gap:.2f} A); the "
            f"energy may be off by more than 0.1 meV per ion.  Enlarge the "
            f"cell or the vacuum, or set sigma explicitly.",
            UserWarning, stacklevel=3)
    return float(s)


def _pairs_within(lattice, positions, r_max):
    """Pairs (i < j) closer than r_max under the lateral minimum image:
    (i, j, d = r_j - r_i, |d|) (ADR-0071).

    The package's cell-list NeighbourList is periodic along all three
    vectors; it is given a stand-in cell with the same a, b and c replaced
    by (0, 0, Zbox), Zbox = the slab's z extent + 2 r_max + 1, so that no
    pair closes through z (across the medium, which ESM's own c would
    allow: two ions 4 sigma from either boundary are 8 sigma < 11 sigma
    apart through it).  Requires r_max < half of each in-plane width, which
    the caller checks."""
    from ..neighborlist import NeighbourList
    lattice = np.asarray(lattice, dtype=float)
    pos = np.array(positions, dtype=float)
    pos[:, 2] -= float(np.min(pos[:, 2]))
    Zbox = float(np.max(pos[:, 2])) + 2.0 * r_max + 1.0
    cell = np.array([lattice[0], lattice[1], [0.0, 0.0, Zbox]])
    nl = NeighbourList(r_max, skin_width=0.0)
    nl.build(cell, pos)
    i, j, d, r = nl.get_pairs_arrays()
    m = r < r_max
    return (i[m].astype(np.intp), j[m].astype(np.intp), d[m], r[m])


def _is_auto(v) -> bool:
    return v is None or (isinstance(v, str) and v.strip().lower() == "auto")


def _inplane_length(lattice) -> float:
    lattice = np.asarray(lattice, dtype=float)
    return float(max(np.linalg.norm(lattice[0]), np.linalg.norm(lattice[1])))


def resolve_esm_grid(lattice, sigma, n_grid_xy="auto", n_grid_z="auto",
                     warn: bool = True) -> Tuple[int, int]:
    """(n_grid_xy, n_grid_z) for a cell (ADR-0069).

    ``'auto'`` (the default) takes the fewest points with
    dz = Lz / n_grid_z <= 0.20 sigma and dxy = max(|a|, |b|) / n_grid_xy
    <= 1.0 sigma (<= 0.1 meV per ion for q = +-2 and sigma >= 0.25 A
    against the closed form of ADR-0068), n_grid_xy rounded up to an FFT-friendly size.  An integer
    is used as given, with a warning when it is coarser than 0.5 sigma
    (z) or 1.5 sigma (xy).  Either way, a grid whose arrays would take
    more than 2 GB is warned about."""
    from scipy.fft import next_fast_len
    lattice = np.asarray(lattice, dtype=float)
    sigma = float(sigma)
    Lz = float(lattice[2, 2])
    Lxy = _inplane_length(lattice)
    if _is_auto(n_grid_xy):
        nxy = int(next_fast_len(int(np.ceil(Lxy / (AUTO_DXY_PER_SIGMA * sigma) - 1e-9))))
    else:
        nxy = int(n_grid_xy)
        if warn and Lxy / nxy > WARN_DXY_PER_SIGMA * sigma:
            warnings.warn(
                f"ESM: n_grid_xy = {nxy} gives dxy = {Lxy / nxy / sigma:.2f} sigma "
                f"(> {WARN_DXY_PER_SIGMA}); the energy may be off by meV per ion.  "
                f"Omit n_grid_xy (auto: dxy <= {AUTO_DXY_PER_SIGMA} sigma).",
                UserWarning, stacklevel=3)
    if _is_auto(n_grid_z):
        nz = int(np.ceil(Lz / (AUTO_DZ_PER_SIGMA * sigma) - 1e-9))
    else:
        nz = int(n_grid_z)
        if warn and Lz / nz > WARN_DZ_PER_SIGMA * sigma:
            warnings.warn(
                f"ESM: n_grid_z = {nz} gives dz = {Lz / nz / sigma:.2f} sigma "
                f"(> {WARN_DZ_PER_SIGMA}); the energy may be off by ~2 meV per ion "
                f"or more.  Omit n_grid_z (auto: dz <= {AUTO_DZ_PER_SIGMA} sigma).",
                UserWarning, stacklevel=3)
    mem = _GRID_ARRAYS * 16.0 * nxy * nxy * nz
    if warn and mem > MEMORY_WARN_BYTES:
        warnings.warn(
            f"ESM: the {nxy} x {nxy} x {nz} grid needs ~{mem / 1e9:.1f} GB.  "
            f"Set n_grid_xy / n_grid_z explicitly to trade accuracy for memory "
            f"(the z error grows as (dz / sigma)^4 at first).",
            UserWarning, stacklevel=3)
    return max(nxy, 2), max(nz, 2)


def _smooth_abs(u, s):
    """|u| convolved with a normalised Gaussian of standard deviation s,
    i.e. E|u + X| for X ~ N(0, s^2) (ADR-0068): the G|| = 0 Green
    function's |z - z'| seen by a Gaussian charge."""
    return (u * erf(u / (np.sqrt(2.0) * s))
            + s * np.sqrt(2.0 / np.pi) * np.exp(-0.5 * (u / s) ** 2))



# ADR-0072: in-plane charge assignment.  Each ion's in-plane structure
# factor exp(-i G.R) is interpolated from a B-spline assignment on a grid
# ASSIGN_OVERSAMPLE times finer than the G grid (as in PPPM / smooth PME),
# instead of being formed for every (ion, G): O(N p^2 Nz + Nxy^2 Nz log)
# in place of O(N Nxy^2 Nz) time and O(N Nxy^2) memory.  Against the exact
# structure factor (MgO slab, 72 ions, sigma 0.5, dxy 0.94 sigma): 1.6e-4
# meV per ion and 4e-6 eV/A at order 8 and 2x (p 6 2x: 5e-3 meV, 1.5e-4
# eV/A; p 8 1x: 2e-2 meV, 3e-3 eV/A).
ASSIGN_ORDER = 8
ASSIGN_OVERSAMPLE = 2
_ASSIGN_CHUNK_POINTS = 1 << 24    # fine-grid points per z chunk (memory)


def _bspline_weights(u, p):
    """Centred cardinal B-spline of order p at the p grid points around u.

    Returns i0 (N,) int, the first grid point, and w, dw (N, p): the
    weights M_p(u - (i0 + k)) (they sum to 1) and their derivatives with
    respect to u.  De Boor's recursion on unit-spaced points, as
    ``pppm._bspline_weights_all``; dM_p(t)/dt = M_{p-1}(t) - M_{p-1}(t-1).
    """
    u = np.asarray(u, dtype=float)
    n = len(u)
    i0 = np.floor(u).astype(np.int64) - p // 2 + 1
    t = (u - i0)[:, None] - np.arange(p)[None, :] + 0.5 * p
    zero = np.zeros((n, 1))
    W = np.where((t >= 0.0) & (t < 1.0), 1.0, 0.0)
    W_lower = W
    for r in range(2, p + 1):
        W_lower = W
        W_next = np.concatenate([W[:, 1:], zero], axis=1)
        W = np.maximum((t * W + (r - t) * W_next) / (r - 1), 0.0)
    dW = W_lower - np.concatenate([W_lower[:, 1:], zero], axis=1)
    return i0, W, dW


class _InplaneAssignment:
    """B-spline assignment of ions to the in-plane grid (ADR-0072).

    For an ion at fractional (u, v) of an Mx x My grid (Mx = os Nx),
    exp(-2 pi i (m u / Mx)) ~= D(m) sum_k M_p(u - k) exp(-2 pi i m k / Mx)
    with D(m) = 1 / sinc^p(pi m / Mx), for the G grid's |m| <= Nx / 2.
    So sum_I q_I exp(-i G.R_I) g(z - Z_I) is D(G) times the 2-D DFT of the
    assigned grid, and the energy keeps its form: the forces below are its
    exact derivatives, and its in-plane strain derivative is the old
    formula (the assigned grid and D depend on fractional coordinates and
    integers m only).  G = 0 is exact (the weights sum to 1).
    """

    def __init__(self, positions, Lx, Ly, Nx, Ny,
                 p=ASSIGN_ORDER, oversample=ASSIGN_OVERSAMPLE):
        from scipy import sparse

        N = len(positions)
        Mx, My = oversample * Nx, oversample * Ny
        self.Mx, self.My = Mx, My
        ix, wx, dwx = _bspline_weights((positions[:, 0] / Lx % 1.0) * Mx, p)
        iy, wy, dwy = _bspline_weights((positions[:, 1] / Ly % 1.0) * My, p)
        kx = (ix[:, None] + np.arange(p)) % Mx
        ky = (iy[:, None] + np.arange(p)) % My
        rows = (kx[:, :, None] * My + ky[:, None, :]).ravel()
        cols = np.repeat(np.arange(N), p * p)

        def matrix(a, b):
            vals = (a[:, :, None] * b[:, None, :]).ravel()
            return sparse.csr_matrix((vals, (rows, cols)), shape=(Mx * My, N))

        self.A = matrix(wx, wy)                     # (Mx My, N)
        self.Ax = matrix(dwx * (Mx / Lx), wy)       # d/dx [1/A]
        self.Ay = matrix(wx, dwy * (My / Ly))
        # the G grid's integer indices m (fftfreq order) and D(m)
        self.mx = np.rint(np.fft.fftfreq(Nx) * Nx).astype(np.int64)
        self.my = np.rint(np.fft.fftfreq(Ny) * Ny).astype(np.int64)

        def deconv(m, M):
            x = np.pi * m / M
            xs = np.where(m == 0, 1.0, x)
            return np.where(m == 0, 1.0, (xs / np.sin(xs)) ** p)

        self.D = deconv(self.mx, Mx)[:, None] * deconv(self.my, My)[None, :]
        pos_y = self.my >= 0
        self._pos = pos_y
        self._chunk = max(1, _ASSIGN_CHUNK_POINTS // (Mx * My))

    def structure_factor(self, X):
        """S(G, z) = sum_I X[I, z] exp(-i G.R_I) on the G grid,
        (Nx, Ny, Nz) complex, for X (N, Nz) real."""
        Nx, Ny, Nz = len(self.mx), len(self.my), X.shape[1]
        out = np.empty((Nx, Ny, Nz), dtype=complex)
        mxp = self.mx % self.Mx
        mxn = (-self.mx) % self.Mx
        pos = self._pos
        for z0 in range(0, Nz, self._chunk):
            z1 = min(Nz, z0 + self._chunk)
            Q = (self.A @ X[:, z0:z1]).reshape(self.Mx, self.My, z1 - z0)
            R = np.fft.rfft2(Q, axes=(0, 1))       # (Mx, My // 2 + 1, nz)
            out[:, pos, z0:z1] = R[mxp][:, self.my[pos]]
            out[:, ~pos, z0:z1] = np.conj(R[mxn][:, -self.my[~pos]])
        return out * self.D[:, :, None]

    def potential_at_ions(self, H, Y, dY):
        """For H (Nx, Ny, Nz) complex on the G grid, the real field
        phi(r, z) = Re sum_G D(G) H(G, z) exp(+i G.r) on the assignment
        grid, and per ion
            sum_z Y[I, z] d/dx phi(R_I, z), the same for y,
            sum_z dY[I, z] phi(R_I, z)
        (phi interpolated with the same B-spline weights)."""
        Nz = H.shape[2]
        N = Y.shape[0]
        Hd = 0.5 * self.D[:, :, None] * H
        mxp = self.mx % self.Mx
        mxn = (-self.mx) % self.Mx
        pos, neg = self.my >= 0, self.my <= 0
        Mxy = self.Mx * self.My
        out = np.zeros((N, 3))
        for z0 in range(0, Nz, self._chunk):
            z1 = min(Nz, z0 + self._chunk)
            # Hermitian half spectrum of (H + conj(H(-G))) / 2 on the fine grid
            Hh = np.zeros((self.Mx, self.My // 2 + 1, z1 - z0), dtype=complex)
            Hh[np.ix_(mxp, self.my[pos])] += Hd[:, pos, z0:z1]
            Hh[np.ix_(mxn, -self.my[neg])] += np.conj(Hd[:, neg, z0:z1])
            phi = np.fft.irfft2(Hh, s=(self.Mx, self.My), axes=(0, 1))
            phi = (phi * Mxy).reshape(Mxy, z1 - z0)
            out[:, 0] += np.sum(Y[:, z0:z1] * (self.Ax.T @ phi), axis=1)
            out[:, 1] += np.sum(Y[:, z0:z1] * (self.Ay.T @ phi), axis=1)
            out[:, 2] += np.sum(dY[:, z0:z1] * (self.A.T @ phi), axis=1)
        return out

class ESMCalculator:
    """
    Effective Screening Medium electrostatics for slab geometries.

    The slab must lie in the **xy plane** (z is the surface normal).
    Long-range Coulomb interactions are evaluated with 2-D periodicity
    in xy and the chosen open/metal boundary condition along z.

    Parameters
    ----------
    lattice    : (3,3) array [A].  Must be orthorhombic or at least have
                 the z-vector along Cartesian z: lattice[2] = [0, 0, Lz].
    positions  : (N,3) Cartesian coordinates [A].
    atom_types : list[str] of length N.
    charges    : dict {symbol: charge [e]} or (N,) array of charges.
    bc         : boundary condition -- ``'bc1'``, ``'bc2'``, or ``'bc3'``.

                 ``'bc1'`` vacuum | slab | vacuum  (neutral slab required)
                 ``'bc2'`` metal  | slab | metal   (both walls, field OK)
                 ``'bc3'`` vacuum | slab | metal   (right wall at +Lz/2)
                 -- the naming of Otani & Sugino (2006) and Quantum
                 ESPRESSO; swapped in akitsushima before 2026-09-26.

    sigma      : Gaussian smearing width [A].  Default 0.5.
    n_grid_xy  : grid points per in-plane direction, or ``'auto'``
                 (default; dxy <= 1.0 sigma, ADR-0069).
    n_grid_z   : z-grid points, or ``'auto'`` (default; dz <= 0.20 sigma).
                 Auto values are fixed from the first cell; only a change
                 of Lz (a different system: Lz never changes in an ESM run)
                 resolves them again.
    external_field : uniform external electric field along z [V/A].
                 Only meaningful for BC2 and BC3.  Default 0.0.
    r_cut      : stored as attribute for solver layer.  Does not affect
                 the ESM calculation itself.  Default 15.0.

    Example
    -------
    >>> esm = ESMCalculator(lattice, positions, atom_types,
    ...                     charges={'Na': +1., 'Cl': -1.},
    ...                     bc='bc1')
    >>> go  = GeometryOptimiser(lattice, positions, atom_types,
    ...                         force_fn=esm, relax_cell=False)
    >>> result = go.run()
    """

    kind = "esm"

    def __init__(self,
                 lattice: np.ndarray,
                 positions: np.ndarray,
                 atom_types: list,
                 charges: Union[dict, np.ndarray],
                 bc: str = 'bc1',
                 sigma: float = 0.5,
                 n_grid_xy: Union[int, str] = "auto",
                 n_grid_z: Union[int, str] = "auto",
                 external_field: float = 0.0,
                 r_cut: float = 15.0):

        if bc not in ('bc1', 'bc2', 'bc3'):
            raise ValueError(
                f"ESMCalculator: bc must be 'bc1', 'bc2', or 'bc3', got '{bc}'.")

        self.lattice = np.asarray(lattice, dtype=float).copy()
        self.positions = np.asarray(positions, dtype=float).copy()
        self.atom_types = list(atom_types)
        self.bc = bc
        # ADR-0003 T6 / ADR-0008: the names follow Otani & Sugino, PRB 73,
        # 115407 (2006) and Quantum ESPRESSO's esm_bc -- bc2 metal | slab |
        # metal, bc3 vacuum | slab | metal.  Until 2026-09-26 this class
        # had bc2 and bc3 the other way round.
        self._bc = {"bc1": "_vv", "bc2": "_mm", "bc3": "_vm"}[bc]
        if bc in ("bc2", "bc3"):
            warnings.warn(
                f"ESMCalculator: bc='{bc}' now means "
                + ("metal | slab | metal" if bc == "bc2" else "vacuum | slab | metal")
                + " (Otani-Sugino / Quantum ESPRESSO); before 2026-09-26 "
                "bc2 and bc3 were swapped in akitsushima.",
                UserWarning, stacklevel=2)
        self.sigma = float(sigma)
        self._grid_spec = (n_grid_xy, n_grid_z)
        self.external_field = float(external_field)
        self.r_cut = float(r_cut)

        self.N = len(atom_types)

        # Build charge array; also store original spec for re-resolution
        self._charges_orig = charges          # original dict or array (for GCMC re-use)
        self._charges = self._resolve_charges(charges, atom_types)

        # Validate lattice (z-vector must be along Cartesian z)
        self._validate_lattice(self.lattice)
        self._resolve_grid(self.lattice)

        # Cached results (filled by compute)
        self._V_z: Optional[np.ndarray] = None   # V(z) planar-averaged [eV]
        self._V_Gz: Optional[np.ndarray] = None   # V(G||, z) [eV.A]
        self._rho_Gz: Optional[np.ndarray] = None   # rho(G||, z) [e/A^3]

        # Pre-compute grid quantities
        self._setup_grids()

    # ------------------------------------------------------------------ #
    #  Setup                                                               #
    # ------------------------------------------------------------------ #

    def _resolve_grid(self, lattice, warn: bool = True) -> None:
        """Set n_grid_xy / n_grid_z from the spec and this cell (ADR-0069)."""
        self.n_grid_xy, self.n_grid_z = resolve_esm_grid(
            lattice, self.sigma, *self._grid_spec, warn=warn)
        self._grid_Lz = float(np.asarray(lattice, float)[2, 2])
        self._grid_drift_warned = False

    @property
    def grid_auto(self) -> Tuple[bool, bool]:
        """Whether (n_grid_xy, n_grid_z) were chosen automatically."""
        return _is_auto(self._grid_spec[0]), _is_auto(self._grid_spec[1])

    def grid_summary(self) -> str:
        """One line: the grid and its spacings in units of sigma."""
        ax, az = self.grid_auto
        Lxy = _inplane_length(self.lattice)
        return (f"n_grid_xy = {self.n_grid_xy}{' (auto)' if ax else ''}, "
                f"n_grid_z = {self.n_grid_z}{' (auto)' if az else ''}; "
                f"dxy = {Lxy / self.n_grid_xy / self.sigma:.3f} sigma, "
                f"dz = {float(self.lattice[2, 2]) / self.n_grid_z / self.sigma:.3f} sigma")

    def _check_grid(self, lattice) -> None:
        """Keep the grid for the run (ADR-0069, Q5): re-resolve only when
        Lz changed (a new system), and warn once when the cell stretched an
        auto in-plane spacing past 1.25 x its target."""
        Lz = float(lattice[2, 2])
        ax, az = self.grid_auto
        if (ax or az) and abs(Lz - self._grid_Lz) > 1e-9 * max(Lz, 1.0):
            self._resolve_grid(lattice)
            return
        if ax and not self._grid_drift_warned:
            dxy = _inplane_length(lattice) / self.n_grid_xy
            if dxy > DRIFT_FACTOR * AUTO_DXY_PER_SIGMA * self.sigma:
                self._grid_drift_warned = True
                warnings.warn(
                    f"ESM: the cell grew to dxy = {dxy / self.sigma:.2f} sigma on the "
                    f"n_grid_xy = {self.n_grid_xy} grid fixed at the start (target "
                    f"{AUTO_DXY_PER_SIGMA}); the grid is kept for the run.",
                    UserWarning, stacklevel=3)

    @staticmethod
    def _resolve_charges(charges, atom_types):
        if isinstance(charges, dict):
            try:
                return np.array([charges[a] for a in atom_types], dtype=float)
            except KeyError as e:
                raise ValueError(
                    f"ESMCalculator: no charge defined for element {e}. "
                    "Provide all elements in the charges dict.") from e
        else:
            arr = np.asarray(charges, dtype=float)
            if arr.shape != (len(atom_types),):
                raise ValueError(
                    f"ESMCalculator: charges array must have shape "
                    f"({len(atom_types)},), got {arr.shape}.")
            return arr

    @staticmethod
    def _validate_lattice(lattice):
        """
        Validate that the lattice is compatible with ESM (z-axis slab geometry).

        Requirements
        ------------
        1. The c-vector (lattice[2]) must be parallel to Cartesian z:
           lattice[2] = [0, 0, Lz].
        2. The a- and b-vectors must lie in the xy plane, i.e.
           lattice[0, 2] ~= 0 and lattice[1, 2] ~= 0.
        3. The a- and b-vectors must be orthogonal to each other (rectangular
           slab).  Oblique lattices (monoclinic / triclinic ab plane) are not
           supported because the 2-D FFT grid assumes a rectangular unit cell
           in xy.  An oblique lattice will cause incorrect phase factors.

        Raises
        ------
        ValueError
            For any of the three conditions above.
        """
        tol = 1e-4
        # 1. c-vector along z
        if abs(lattice[2, 0]) > tol or abs(lattice[2, 1]) > tol:
            raise ValueError(
                "ESMCalculator: the c-vector (lattice[2]) must be parallel "
                "to Cartesian z, i.e. lattice[2] = [0, 0, Lz].  "
                f"Got lattice[2] = {lattice[2]}.")
        # 2. a- and b-vectors lie in xy plane
        if abs(lattice[0, 2]) > tol:
            raise ValueError(
                "ESMCalculator: the a-vector (lattice[0]) must lie in the "
                "xy plane, i.e. lattice[0, 2] = 0.  "
                f"Got lattice[0] = {lattice[0]}.")
        if abs(lattice[1, 2]) > tol:
            raise ValueError(
                "ESMCalculator: the b-vector (lattice[1]) must lie in the "
                "xy plane, i.e. lattice[1, 2] = 0.  "
                f"Got lattice[1] = {lattice[1]}.")
        # 3. a x b (rectangular slab)
        a_vec = lattice[0, :2]
        b_vec = lattice[1, :2]
        a_norm = np.linalg.norm(a_vec)
        b_norm = np.linalg.norm(b_vec)
        if a_norm > 1e-12 and b_norm > 1e-12:
            cos_ab = float(np.dot(a_vec, b_vec) / (a_norm * b_norm))
            if abs(cos_ab) > tol:
                angle = float(np.degrees(np.arccos(np.clip(cos_ab, -1, 1))))
                raise ValueError(
                    "ESMCalculator: the a- and b-vectors must be orthogonal "
                    "(rectangular slab in xy).  Oblique lattices are not "
                    "supported because the 2-D FFT grid assumes a rectangular "
                    f"unit cell.  Current angle = {angle:.2f} deg.  "
                    "Use a rectangular supercell instead.")

    def _setup_grids(self):
        """Pre-compute FFT grids in xy and the uniform z grid."""
        latt = self.lattice
        Lx = np.linalg.norm(latt[0])     # [A]
        Ly = np.linalg.norm(latt[1])     # [A]
        Lz = float(latt[2, 2])           # [A]
        self._Lx = Lx
        self._Ly = Ly
        self._Lz = Lz

        Nx = self.n_grid_xy
        Ny = self.n_grid_xy
        Nz = self.n_grid_z

        # Real-space grids [A]
        self._dx = Lx / Nx
        self._dy = Ly / Ny
        self._dz = Lz / Nz
        self._z_grid = np.linspace(-Lz / 2, Lz / 2, Nz, endpoint=False)

        # Reciprocal-space G|| vectors [A^-1] using FFT frequencies
        gx = 2 * np.pi * np.fft.fftfreq(Nx, d=Lx / Nx)   # (Nx,)
        gy = 2 * np.pi * np.fft.fftfreq(Ny, d=Ly / Ny)   # (Ny,)
        GX, GY = np.meshgrid(gx, gy, indexing='ij')        # (Nx, Ny)
        self._Gpar = np.sqrt(GX**2 + GY**2)               # (Nx, Ny)
        self._GX = GX
        self._GY = GY

    # ------------------------------------------------------------------ #
    #  Main compute interface                                             #
    # ------------------------------------------------------------------ #

    def __call__(self,
                 lattice: np.ndarray,
                 positions: np.ndarray,
                 atom_types: list,
                 need_stress: bool = True,
                 ) -> Tuple[float, np.ndarray, np.ndarray]:
        """
        Compute ESM energy, forces, and stress.

        Parameters
        ----------
        lattice    : (3,3) [A]  -- updated lattice (must be same shape as init).
        positions  : (N,3) [A]  -- updated Cartesian positions.
        atom_types : list[str]  -- element symbols (charges resolved from init).

        Returns
        -------
        energy : float [eV]
        forces : (N,3) ndarray [eV/A]
        stress : (3,3) ndarray [eV/A^3]  -- xy components physically meaningful;
                                          z components set to 0 for BC1.
                 None with ``need_stress=False`` (ADR-0043): the stress
                 was 69 % of a bc2 call at 96x96x384.
        """
        lattice = np.asarray(lattice, dtype=float)
        # The xy grid takes x along a and y along b; a cell rotated about z
        # (still rectangular, so accepted) is computed in the frame where a
        # lies along +x and the results are rotated back (ADR-0077 a1: a
        # 30 deg turn of a slab changed E by 0.6 eV).
        theta = float(np.arctan2(lattice[0, 1], lattice[0, 0]))
        if abs(theta) > 1e-12:
            c, s = np.cos(theta), np.sin(theta)
            Rz = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])  # lab -> frame
            E, F, S = self.__call__(lattice @ Rz.T, np.asarray(positions, float) @ Rz.T,
                                    atom_types, need_stress)
            return E, F @ Rz, (None if S is None else Rz.T @ S @ Rz)
        positions = self._to_esm_frame(lattice, positions)

        # Update geometry (rebuilds grids if lattice changed)
        if not np.allclose(lattice, self.lattice):
            self._validate_lattice(lattice)
            self._check_grid(lattice)
            self.lattice = lattice.copy()
            self._setup_grids()

        # Detect geometry changes
        prev_types = self.atom_types
        prev_N = self.N

        self.positions = positions.copy()
        self.atom_types = list(atom_types)
        self.N = len(atom_types)

        # Re-resolve charges when atom_types or N changed (e.g. after GCMC)
        if list(atom_types) != prev_types or len(atom_types) != prev_N:
            self._charges = self._resolve_charges(
                self._charges_orig, atom_types)
        # We always use the per-atom charges array resolved at init unless
        # update_geometry is called explicitly.

        return self._compute_esm(lattice, positions, need_stress)

    def _to_esm_frame(self, lattice, positions):
        """Map z into [-Lz/2, Lz/2) (ADR-0008, decision 3).

        Solvers wrap fractional coordinates into [0, 1); ESM's grid and
        boundaries are centred on z = 0, as in Quantum ESPRESSO: the slab
        sits around fractional z = 0 and the medium starts at z = +/- Lz/2.
        z -> z - Lz round(z / Lz) moves each atom by a lattice vector, so
        forces are unchanged.  An atom closer than 4 sigma to a boundary
        is refused: its Gaussian would wrap across the medium, and near a
        metal the point-charge complement of its image would matter."""
        positions = np.asarray(positions, dtype=float).copy()
        Lz = float(lattice[2, 2])
        positions[:, 2] -= Lz * np.round(positions[:, 2] / Lz)
        margin = BOUNDARY_MARGIN_SIGMAS * self.sigma
        if positions.size and np.max(np.abs(positions[:, 2])) > Lz / 2 - margin:
            k = int(np.argmax(np.abs(positions[:, 2])))
            raise ESMBoundaryError(
                f"ESM: atom {k} is at z = {positions[k, 2]:+.3f} A, within "
                f"4 sigma = {margin:.2f} A of the boundary at +/- Lz/2 = "
                f"{Lz / 2:.2f} A.  Centre the slab at fractional z = 0 (the "
                f"medium starts at fractional z = 1/2) and keep a vacuum gap.")
        return positions

    def update_geometry(self,
                         lattice: np.ndarray,
                         positions: np.ndarray,
                         atom_types: list,
                         charges: Union[dict, np.ndarray, None] = None,
                         ) -> None:
        """
        Rebuild internal state after geometry change (e.g. GCMC insertion /
        deletion).

        Call this whenever the number of atoms or the lattice changes.

        Parameters
        ----------
        lattice    : (3,3) [A]
        positions  : (N,3) [A]
        atom_types : list[str]
        charges    : new charge specification (dict or array).  If None,
                     the original charge dict is re-applied to atom_types.
        """
        lattice = np.asarray(lattice, dtype=float)
        self._validate_lattice(lattice)
        self._check_grid(lattice)
        self.lattice = lattice.copy()
        self.positions = np.asarray(positions, dtype=float).copy()
        self.atom_types = list(atom_types)
        self.N = len(atom_types)
        self._setup_grids()
        if charges is not None:
            self._charges_orig = charges
            self._charges = self._resolve_charges(charges, atom_types)
        else:
            # Re-apply original charge spec (dict or array) to new atom_types
            self._charges = self._resolve_charges(self._charges_orig, atom_types)
        # Invalidate cached results
        self._V_z = self._V_Gz = self._rho_Gz = None

    # ------------------------------------------------------------------ #
    #  Core computation                                                    #
    # ------------------------------------------------------------------ #

    def _compute_esm(self,
                      lattice: np.ndarray,
                      positions: np.ndarray,
                      need_stress: bool = True,
                      ) -> Tuple[float, np.ndarray, np.ndarray]:
        """Main ESM pipeline: density -> potential -> energy/forces/stress."""
        if self._bc == "_vv":
            Q = float(np.sum(self._charges))
            if abs(Q) > 1e-6:
                # Otani & Sugino (2006) p. 4: bc1 holds for neutral systems
                # only; a net charge leaves a field at infinity and an
                # energy that grows with Lz (ADR-0068: was a warning).
                raise ValueError(
                    f"ESM bc1 (vacuum | slab | vacuum) needs a neutral cell; "
                    f"the net charge is {Q:+.6f} e.  Use bc2 or bc3 (an "
                    f"electrode carries the counter-charge).")

        Lz = self._Lz
        dz = self._dz
        z_g = self._z_grid        # (Nz,) uniform z grid [A]
        Gpar = self._Gpar          # (Nx, Ny) [A^-1]

        # -- 1. Build charge density rho(G||, z) ---------------
        rho_Gz = self._build_charge_density_2d(positions, self._charges)
        self._rho_Gz = rho_Gz      # (Nx, Ny, Nz) complex

        # -- 2. Solve Poisson equation: rho -> V(G||, z) -------
        V_Gz = self._solve_poisson_esm(rho_Gz, Gpar, z_g, dz, Lz)
        self._V_Gz = V_Gz          # (Nx, Ny, Nz) complex

        # -- 3. Planar-averaged V(z) ---------------------------
        self._V_z = V_Gz[0, 0, :].real   # G||=0 component [eV]

        # -- 4. Energy [eV] ------------------------------------
        energy = self._compute_energy(rho_Gz, V_Gz, dz)

        # -- 5. Forces [eV/A] ----------------------------------
        forces = self._compute_forces(positions, self._charges, V_Gz)

        # -- 6. Stress [eV/A^3] --------------------------------
        if not need_stress:
            return float(energy), forces, None
        stress = self._compute_stress(rho_Gz, V_Gz, Gpar,
                                       self._GX, self._GY,
                                       lattice, dz)

        return float(energy), forces, stress

    # ------------------------------------------------------------------ #
    #  Step 1: Build rho(G||, z)                                            #
    # ------------------------------------------------------------------ #

    def _z_gaussians(self, z_atoms):
        """g(z - Z_I) on the z grid, (N, Nz) [1/A], and d g / d Z_I."""
        sig = self.sigma
        dzm = self._z_grid[None, :] - np.asarray(z_atoms, float)[:, None]
        dzm -= self._Lz * np.round(dzm / self._Lz)       # minimum image
        g = np.exp(-0.5 * dzm**2 / sig**2) / (sig * np.sqrt(2.0 * np.pi))
        return g, g * dzm / sig**2

    def _build_charge_density_2d(self, positions, charges, keep=True):
        """rho(G||, z) [e/A^3], (Nx, Ny, Nz) complex: each ion a Gaussian of
        standard deviation sigma, its in-plane structure factor from the
        B-spline assignment of ADR-0072 (``_InplaneAssignment``)::

            rho(G, z) = (1 / A) exp(-G^2 sigma^2 / 2)
                        sum_I q_I exp(-i G.R_I) g(z - Z_I)

        The sign of the phase is the one ``np.fft.ifft2`` inverts to a
        density at R_I, not at its mirror image (see
        ``_charge_density_exact``).  With keep, the assignment is kept for
        ``_compute_forces``."""
        Nx = Ny = self.n_grid_xy
        Nz = self.n_grid_z
        q = np.asarray(charges, dtype=float)
        pos = np.asarray(positions, dtype=float)
        m = q != 0.0
        q, pos = q[m], pos[m]
        if keep:
            self._assign_mask = m
            self._assign = None
        if not m.any():
            return np.zeros((Nx, Ny, Nz), dtype=complex)
        g, _ = self._z_gaussians(pos[:, 2])
        asg = _InplaneAssignment(pos, self._Lx, self._Ly, Nx, Ny)
        if keep:
            self._assign = asg
        S = asg.structure_factor(q[:, None] * g)
        fform = np.exp(-0.5 * (self._GX**2 + self._GY**2) * self.sigma**2)
        return S * (fform / (self._Lx * self._Ly))[:, :, None]

    @staticmethod
    def _charge_density_exact(positions: np.ndarray,
                                  charges: np.ndarray,
                                  Nx: int,
                                  Ny: int,
                                  Nz: int,
                                  Lz: float,
                                  Lx: float,
                                  Ly: float,
                                  sigma: float,
                                  z_grid: np.ndarray,
                                  GX: np.ndarray,
                                  GY: np.ndarray,
                                  ) -> np.ndarray:
        """
        Compute rho(G||, z) by Gaussian-smearing each atom in z and
        accumulating the 2-D structure factor in the xy plane.

        The exact structure factor, O(N Nxy^2) in memory and O(N Nxy^2 Nz)
        in time: since ADR-0072 a reference for the tests only
        (``_build_charge_density_2d`` interpolates it).

        All atoms are processed simultaneously using NumPy broadcasting,
        eliminating the Python loop over atoms.

        Shapes used in the einsum / broadcast:
            phases  : (N, Nx, Ny)  phase factors exp(-i G|| . r||_I)
            gauss_z : (N, Nz)      Gaussian envelope in z
            fform   : (Nx, Ny)     G-space Gaussian form factor (shared)

        Bug-fix note: this must build the array that ``np.fft.ifft2``
        (used throughout this class to go from G-space back to real
        space; convention ``f(r) = sum_k F(k) exp(+i k.r)``) correctly
        inverts to a charge density peaked at each atom's *actual*
        position. For a point charge at r0, that requires
        ``F(k) = exp(-i k.r0)`` (so that ``ifft2`` reconstructs
        ``exp(+i k.(r-r0))``, which sums to a peak at ``r=r0``) -- i.e. a
        **negative** exponent here, not positive. An earlier version used
        ``exp(+i G.r)``, which ``ifft2`` inverts to a charge density
        peaked at the *mirrored* position ``(Lx-rx, Ly-ry)`` instead of
        ``(rx, ry)``. Verified directly: building the charge density for a
        single off-grid-node test charge and comparing
        ``Nx*Ny*ifft2(rho_Gz)`` against a direct (no-FFT) evaluation of
        the same Gaussian showed the array's peak at the exact mirrored
        grid coordinates, with the value at the true atomic position
        being ~1e-11 (noise floor), not the expected near-peak value.
        Because the energy only depends on isotropic |G|||-dependent
        quantities, this sign error is invisible in the total energy
        (mirroring the whole charge distribution leaves all pairwise
        distances, hence the energy, unchanged) -- it only corrupts
        direction-dependent quantities (forces, stress).

        Returns
        -------
        rho_Gz : (Nx, Ny, Nz) complex array [e/A^3]
        """
        sig2 = sigma**2
        norm_z = 1.0 / (sigma * np.sqrt(2.0 * np.pi))

        # Skip zero-charge atoms
        mask = charges != 0.0
        if not mask.any():
            return np.zeros((Nx, Ny, Nz), dtype=complex)

        q_masked = charges[mask]               # (N',)
        pos_masked = positions[mask]             # (N', 3)

        rx = pos_masked[:, 0]   # (N',)
        ry = pos_masked[:, 1]   # (N',)
        rz = pos_masked[:, 2]   # (N',)

        # 2-D phase factors: (N', Nx, Ny)
        # GX, GY: (Nx, Ny) -> broadcast with rx, ry: (N', 1, 1)
        phases = np.exp(-1j * (GX[None, :, :] * rx[:, None, None]
                               + GY[None, :, :] * ry[:, None, None]))  # (N', Nx, Ny)

        # G-space Gaussian form factor (same for all atoms): (Nx, Ny)
        Gpar2 = GX**2 + GY**2
        fform = np.exp(-0.5 * Gpar2 * sig2)    # (Nx, Ny)

        # z Gaussian: (N', Nz)
        dz_mat = z_grid[None, :] - rz[:, None]  # (N', Nz)
        # Minimum image in z
        dz_mat -= Lz * np.round(dz_mat / Lz)
        gauss_z = norm_z * np.exp(-0.5 * dz_mat**2 / sig2)   # (N', Nz)

        # Accumulate: rho(Gx, Gy, z) = sum_I q_I fform(Gx,Gy) phase_I(Gx,Gy) gauss_z_I(z)
        # Step 1: weighted phases (N', Nx, Ny)
        w_phases = q_masked[:, None, None] * phases   # (N', Nx, Ny)

        # Step 2: contract over atoms: (Nx, Ny, N') x (N', Nz) -> (Nx, Ny, Nz)
        wp_flat = w_phases.reshape(len(q_masked), Nx * Ny).T   # (Nx*Ny, N')
        rho_flat = wp_flat @ gauss_z                              # (Nx*Ny, Nz)
        rho_Gz = rho_flat.reshape(Nx, Ny, Nz)                  # (Nx, Ny, Nz)

        # Apply form factor (Nx, Ny, 1) * rho_Gz
        rho_Gz *= fform[:, :, None]

        # Normalise by 2D unit-cell area
        rho_Gz /= (Lx * Ly)

        return rho_Gz

    # ------------------------------------------------------------------ #
    #  Step 2: Solve Poisson equation                                     #
    # ------------------------------------------------------------------ #

    def _solve_poisson_esm(self, rho_Gz, Gpar, z_grid, dz, Lz):
        """Poisson for every G_par != 0 by the O(Nz) recursions of
        ``_esm_apply`` (ADR-0043); G_par = 0 as before.  The matrix path,
        ``_solve_poisson_esm_matrix``, builds an Nz x Nz kernel per
        distinct |G_par| and is kept as the reference."""
        Nx, Ny, Nz = rho_Gz.shape
        K = _ESM_EV_PER_E2_ANG
        g = np.array(Gpar, dtype=float).ravel()
        X = np.ascontiguousarray(rho_Gz.reshape(-1, Nz))
        Y = _esm_apply(g, np.asarray(z_grid, float), float(dz), float(Lz),
                       _BC_CODE[self._bc], X, False)
        on = g >= 1e-10
        two_pi_K = np.where(on, 2.0 * np.pi / np.where(on, g, 1.0) * K, 0.0)
        C = self._cusp_coeff(g)[0]
        V_Gz = ((two_pi_K * dz)[:, None] * Y
                - (two_pi_K * C)[:, None] * X).reshape(Nx, Ny, Nz)
        self._set_gpar0(V_Gz, z_grid)
        return V_Gz

    def _compute_stress(self, rho_Gz, V_Gz, Gpar, GX, GY, lattice, dz):
        """In-plane stress as ``_compute_stress_matrix`` (see there for the
        formula), with dG/d|G| applied by the O(Nz) recursions."""
        K = _ESM_EV_PER_E2_ANG
        area = self._Lx * self._Ly
        V = abs(np.linalg.det(lattice))
        Nz = rho_Gz.shape[2]
        V_ion = V_Gz.copy()
        V_ext0 = getattr(self, "_V_ext0", None)
        if V_ext0 is not None:
            V_ion[0, 0, :] -= V_ext0
        E_ion = 0.5 * area * float(np.sum((np.conj(rho_Gz) * V_ion).real)) * dz
        sig = self.sigma
        gp = Gpar.ravel()
        gx, gy = GX.ravel(), GY.ravel()
        rho = np.ascontiguousarray(rho_Gz.reshape(-1, Nz))
        Vf = V_ion.reshape(-1, Nz)
        k = np.array(gp, dtype=float)
        dGr = _esm_apply(k, np.asarray(self._z_grid, float), float(dz),
                         float(self._Lz), _BC_CODE[self._bc], rho, True)
        on = k >= 1e-10
        ks = np.where(on, k, 1.0)
        t1 = (np.conj(rho) * Vf).real.sum(axis=1) * (-1.0 / ks - 2.0 * ks * sig**2)
        dC = self._cusp_coeff(k)[1]
        t2 = ((np.conj(rho) * dGr).real.sum(axis=1) * dz
              - (np.abs(rho) ** 2).sum(axis=1) * dC) * K * (2.0 * np.pi / ks)
        w = np.where(on, 0.5 * area * dz * (t1 + t2) / ks, 0.0)
        S2 = np.zeros((2, 2))
        S2[0, 0] = np.sum(w * gx ** 2)
        S2[1, 1] = np.sum(w * gy ** 2)
        S2[0, 1] = S2[1, 0] = np.sum(w * gx * gy)
        stress = np.zeros((3, 3))
        stress[:2, :2] = (E_ion * np.eye(2) + S2) / V
        return stress

    def _solve_poisson_esm_matrix(self,
                            rho_Gz: np.ndarray,
                            Gpar: np.ndarray,
                            z_grid: np.ndarray,
                            dz: float,
                            Lz: float,
                            ) -> np.ndarray:
        """
        Solve the 2-D Poisson equation for each G|| component.

        V(G||, z) = (2pi/G||) int rho(G||, z') G(G||, z, z'; BC) dz'

        Performance
        -----------
        For each unique |G||| value the integral is written as a
        matrix--vector product:

            V_z = (2pi/G||) dz x G_mat @ rho_z

        where G_mat[iz, iz'] = G(G||, z[iz], z_grid[iz']; BC) is the
        (NzxNz) Green-function kernel.  This replaces the O(Nx.Ny.Nz^2)
        triple loop with O(N_unique.Nz^2) matrix products.

        G|| = 0 is the closed form of _set_gpar0 (ADR-0068).

        Returns
        -------
        V_Gz : (Nx, Ny, Nz) complex [eV]
        """
        Nx, Ny, Nz = rho_Gz.shape
        V_Gz = np.zeros((Nx, Ny, Nz), dtype=complex)
        bc = self._bc
        K = _ESM_EV_PER_E2_ANG
        Lz_h = Lz / 2.0

        # Pre-build Green-function kernel matrices for each unique |G|||,
        # exploiting the Hermitian symmetry of the FFT.
        gpar_flat = Gpar.ravel()                  # (Nx*Ny,)
        # Use relative-precision rounding so that uniqueness detection
        # remains stable when the cell is very large (large Gpar values)
        # or very small (near-zero Gpar values).
        _gpar_max = float(np.max(np.abs(gpar_flat)))
        if _gpar_max > 0.0:
            _scale = 10 ** (8 - int(np.floor(np.log10(_gpar_max))) - 1)
            _rounded = np.round(gpar_flat * _scale) / _scale
        else:
            _rounded = gpar_flat.copy()
        _, inv_idx = np.unique(_rounded, return_inverse=True)
        inv_idx = inv_idx.ravel()
        # Kernels at the group's mean |G|, not at the rounded key: a key
        # rounded to 8 digits moves in steps as the cell is strained
        # (ADR-0072; members of a group differ by rounding errors only).
        unique_gp = (np.bincount(inv_idx, weights=gpar_flat)
                     / np.bincount(inv_idx))

        # Cache: gp_value -> G_mat (Nz, Nz)
        kernel_cache: dict = {}

        for uid, gp in enumerate(unique_gp):
            if gp < 1e-10:
                continue
            # Build G_mat: rows=z (field), cols=z' (source)
            z_row = z_grid[:, None]           # (Nz, 1)
            z_col = z_grid[None, :]           # (1, Nz)
            G_mat = self._green_function_matrix(gp, z_row, z_col, bc, Lz_h)
            kernel_cache[uid] = G_mat

        # Apply kernel: for each unique G||, collect all (ix,iy) with that
        # value and apply one batched matrix product.
        for uid, gp in enumerate(unique_gp):
            if gp < 1e-10:
                continue
            G_mat = kernel_cache[uid]                      # (Nz, Nz)
            flat_idx = np.where(inv_idx == uid)[0]          # (N_same,)
            rho_batch = rho_Gz.reshape(-1, Nz)[flat_idx, :].T   # (Nz, N_same)
            prefactor = (2.0 * np.pi / gp) * dz * K
            C = self._cusp_coeff(np.array([gp]))[0][0]
            V_batch = (prefactor * (G_mat @ rho_batch)
                       - (2.0 * np.pi / gp) * K * C * rho_batch)
            V_Gz.reshape(-1, Nz)[flat_idx, :] = V_batch.T

        # G|| = 0: closed form (ADR-0068)
        self._set_gpar0(V_Gz, z_grid)
        return V_Gz

    @staticmethod
    def _green_function_matrix(Gpar: float,
                                z_row: np.ndarray,
                                z_col: np.ndarray,
                                bc: str,
                                Lz_half: float,
                                ) -> np.ndarray:
        """
        Build the (Nz, Nz) Green-function kernel matrix for a given G||.

        G_mat[iz, iz'] = G(G||, z[iz], z[iz']; BC)

        Parameters
        ----------
        Gpar    : G|| [A^-1]  (scalar, > 0)
        z_row   : (Nz, 1) field-point z coordinates [A]
        z_col   : (1, Nz) source-point z coordinates [A]
        bc      : internal code '_vv', '_mm' or '_vm' (bc1 / bc2 / bc3)
        Lz_half : Lz/2 [A]

        Returns
        -------
        G_mat : (Nz, Nz) float array
        """
        Lz = 2.0 * Lz_half
        absz = np.abs(z_row - z_col)        # (Nz, Nz)
        gpLz = Gpar * Lz

        if bc == '_vv':
            # Open boundaries: no images (Otani, Review of Polarography 64,
            # 79 (2018), eq. 5: G = (4 pi / 2 g) exp(-g |z - z'|)).  Bug-fix
            # note (E3): two negative image terms at Lz +/- (z + z') were
            # included -- the images of grounded walls, not of vacuum.
            G_mat = np.exp(-Gpar * absz)
        elif bc == '_vm':
            G_mat = (np.exp(-Gpar * absz)
                      - np.exp(-Gpar * (Lz - z_row - z_col)))
        elif bc == '_mm':
            # Grounded plates at z = +/- Lz/2 (image method):
            #   G = 2 sinh(g(Lz/2 - z_>)) sinh(g(Lz/2 + z_<)) / sinh(g Lz)
            #     = [cosh(g(Lz - |dz|)) - cosh(g(z + z'))] / sinh(g Lz),
            # written with every exponent <= 0 (|z + z'| <= Lz), and
            # -> exp(-g |dz|) as Lz -> infinity.  Bug-fix note (ADR-0003 T6,
            # E3): this used [exp(g(|dz| - 2Lz)) + exp(-g|dz|)] / (1 -
            # exp(-2 g Lz)) / g -- an extra 1/g on top of the 2 pi / g
            # prefactor, and without the z + z' (image) terms.
            zs = z_row + z_col
            G_mat = ((np.exp(-Gpar * absz) + np.exp(-Gpar * (2.0 * Lz - absz))
                      - np.exp(-Gpar * (Lz - zs)) - np.exp(-Gpar * (Lz + zs)))
                     / (1.0 - np.exp(-2.0 * gpLz)))
        else:
            raise ValueError(f"Unknown bc '{bc}'.")

        return G_mat

    def _v0_at(self, z: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """G|| = 0 (planar-averaged) potential [eV] at the points z [A]:
        (ions, applied field), in closed form (ADR-0068).

        Each ion is a Gaussian of standard deviation sigma; with the 1-D
        Green functions of Otani & Sugino (2006) for G|| = 0 (z1 = Lz/2,
        per unit area, times K / A)::

            bc1 vacuum|vacuum  G0 = -2 pi |z - z'|
            bc3 vacuum|metal   G0 = 4 pi (z1 - max(z, z'))
            bc2 metal|metal    G0 = 4 pi (z1 - z_>)(z1 + z_<) / (2 z1)

        |z - z'| becomes _smooth_abs and the linear terms are unchanged by
        the convolution.  bc1 is in the gauge V(-inf) + V(+inf) = 0 (the
        vacuum levels, +/- 2 pi K p / A for a dipole p per cell); bc2 and
        bc3 put V = 0 on the electrode(s) at z = +/- z1 (the paper's
        reference).  Bug-fix note: this was a numerical double
        integration of the grid density, whose integration constants were
        fixed at the last grid point Lz/2 - dz instead of the electrode at
        Lz/2 -- an energy offset first order in dz for a charged slab
        (-68 meV for one +2 ion in bc3 at n_grid_z 512), which entered
        GCMC insertion energies.

        The applied field adds -E z (bc2, zero at mid-cell, a bias E Lz
        between the plates) or -E (z - z1) (bc3); bc1 takes none."""
        z = np.asarray(z, dtype=float)
        q = np.asarray(self._charges, dtype=float)
        Z = np.asarray(self.positions, dtype=float)[:, 2]
        m = q != 0.0
        q, Z = q[m], Z[m]
        s = self.sigma
        z1 = 0.5 * self._Lz
        acc = np.zeros_like(z)
        for k in range(0, len(q), 1024):
            qc, Zc = q[k:k + 1024], Z[k:k + 1024]
            acc -= 2.0 * np.pi * (qc[:, None]
                                  * _smooth_abs(z[None, :] - Zc[:, None], s)).sum(axis=0)
        Q, P = float(q.sum()), float((q * Z).sum())
        if self._bc == "_vm":
            acc += 4.0 * np.pi * z1 * Q - 2.0 * np.pi * (z * Q + P)
        elif self._bc == "_mm":
            acc += 2.0 * np.pi * z1 * Q - 2.0 * np.pi * z * P / z1
        V_ion = _ESM_EV_PER_E2_ANG * acc / (self._Lx * self._Ly)
        E = self.external_field
        if self._bc == "_mm":
            V_ext = -E * z
        elif self._bc == "_vm":
            V_ext = -E * (z - z1)
        else:
            V_ext = np.zeros_like(z)
        return V_ion, V_ext

    def _set_gpar0(self, V_Gz: np.ndarray, z_grid: np.ndarray) -> None:
        """Fill V_Gz[0, 0, :] with the closed-form G|| = 0 potential and
        keep the applied field's part in self._V_ext0 (the energy counts
        it once, not halved like the ions' mutual term)."""
        V_ion, V_ext = self._v0_at(z_grid)
        V_Gz[0, 0, :] = V_ion + V_ext
        self._V_ext0 = V_ext

    def _cusp_coeff(self, k: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """C(G) = dz coth(G dz / 2) - 2 / G and dC/dG for |G| = k > 0
        (zero where k < 1e-10): the z-grid cusp correction (ADR-0068).

        The kernels' bulk term exp(-G |z - z'|) has a cusp at z = z'; on
        the uniform grid sum_j dz exp(-G |z_i - z_j|) rho_j exceeds the
        integral by C(G) rho(z_i) (Euler-Maclaurin: the kernel's slope
        jumps by -2 G there, the O(dz^2) term is G dz^2 / 6 rho, and for
        a constant rho the sum is exactly dz coth(G dz / 2)).  bc2's
        kernel has the same total jump, -2 G (its exp(-G (2 Lz - |u|))
        term and the 1 / (1 - exp(-2 G Lz)) factor cancel there), and the
        image terms are smooth.  So V(G, z) -= K (2 pi / G) C(G) rho(G, z):
        it removes the O(dz^2) error of each ion's own term and of pairs
        alike (MgO slab, 72 ions, n_grid_z 512: 0.76 meV per ion left by
        a self-term-only correction, 0.008 with this), and as a symmetric
        quadratic form it keeps the forces exact derivatives."""
        k = np.asarray(k, dtype=float)
        dz = self._dz
        on = k >= 1e-10
        ks = np.where(on, k, 1.0)
        x = ks * dz
        small = x < 1e-2
        xs = np.where(small, x, 1.0)
        xl = np.where(small, 1.0, x)
        # x coth(x / 2) - 2 and its series for small x (no cancellation)
        C_ser = dz * (xs / 6.0 - xs ** 3 / 360.0 + xs ** 5 / 15120.0)
        C_dir = dz / np.tanh(0.5 * xl) - 2.0 / (xl / dz)
        dC_ser = dz * dz * (1.0 / 6.0 - xs ** 2 / 120.0 + xs ** 4 / 3024.0)
        dC_dir = -0.5 * dz * dz / np.sinh(0.5 * xl) ** 2 + 2.0 / (xl / dz) ** 2
        C = np.where(on, np.where(small, C_ser, C_dir), 0.0)
        dC = np.where(on, np.where(small, dC_ser, dC_dir), 0.0)
        return C, dC

    # ------------------------------------------------------------------ #
    #  Step 3: Energy                                                     #
    # ------------------------------------------------------------------ #

    def _compute_energy(self,
                         rho_Gz: np.ndarray,
                         V_Gz: np.ndarray,
                         dz: float,
                         ) -> float:
        """
        Electrostatic energy E = (1/2) intint rho(r) V(r) d^3r

        In the G||-z representation (Parseval):
            E = (1/2) Lx Ly sum_{G||} int rho*(G||,z) V(G||,z) dz

        Self-energy of Gaussian charges is subtracted.

        Returns
        -------
        energy : float [eV]
        """
        Lx = self._Lx
        Ly = self._Ly
        area = Lx * Ly

        # Interaction energy (Parseval)
        integrand = (np.conj(rho_Gz) * V_Gz).real   # (Nx, Ny, Nz)
        E_int = 0.5 * area * float(np.sum(integrand)) * dz

        # Subtract the Gaussian self-energy E_self = K sum_I q_I^2 / (2 sqrt(pi)
        # sigma) of a normalised Gaussian with standard deviation sigma per
        # axis (_build_charge_density_2d).  Bug-fix note (ADR-0003 T6, E1):
        # it was also divided by the cell area Lx Ly, which has no place in
        # it (it made the term 1/area too small: ~8 eV per unit charge was
        # left in the energy of a 16 x 16 A cell).
        sig = self.sigma
        E_self = float(np.sum(self._charges**2)) / (
            2.0 * sig * np.sqrt(np.pi)) * _ESM_EV_PER_E2_ANG

        # (1/2) int rho V counted the applied field's potential with a
        # factor 1/2 as well; the interaction with an external potential
        # is int rho V_ext, so add the other half (ADR-0008).
        V_ext0 = getattr(self, "_V_ext0", None)
        if V_ext0 is not None:
            E_int += 0.5 * area * float(np.sum(rho_Gz[0, 0, :].real * V_ext0)) * dz

        return E_int - E_self

    # ------------------------------------------------------------------ #
    #  Step 4: Forces                                                     #
    # ------------------------------------------------------------------ #

    def _compute_forces(self, positions, charges, V_Gz):
        """Forces [eV/A], (N, 3): the exact gradient of the energy with the
        density of ``_build_charge_density_2d`` (its assignment kept)::

            F_I = -A dz sum_z sum_G Re[(d rho_I* / d R_I) V(G, z)]
                = -q_I dz sum_z grad[w_I(r) g(z - Z_I)] . phi(r, z)

        with phi(r, z) = Re sum_G f(G) D(G) V(G, z) exp(+i G.r) on the
        assignment grid and w_I the ion's B-spline weights (ADR-0072; the
        form of ``_forces_exact``, which is kept as the reference)."""
        N = len(charges)
        forces = np.zeros((N, 3))
        asg = self._assign
        if asg is None:
            return forces
        m = self._assign_mask
        q = np.asarray(charges, dtype=float)[m]
        g, dg = self._z_gaussians(np.asarray(positions, float)[m, 2])
        fform = np.exp(-0.5 * (self._GX**2 + self._GY**2) * self.sigma**2)
        out = asg.potential_at_ions(fform[:, :, None] * V_Gz, g, dg)
        forces[m] = -(q * self._dz)[:, None] * out
        return forces

    def _forces_exact(self,
                         positions: np.ndarray,
                         charges: np.ndarray,
                         V_Gz: np.ndarray,
                         Nx: int,
                         Ny: int,
                         Nz: int,
                         Lx: float,
                         Ly: float,
                         Lz: float,
                         GX: np.ndarray,
                         GY: np.ndarray,
                         ) -> np.ndarray:
        """
        Forces on atoms: F_I = -q_I grad V(r_I)

        Gradient in xy: via inverse FFT of iG_x V and iG_y V.
        Gradient in z : via central finite difference on V_Gz.

        The gradient fields are sampled at each atomic position using
        **trilinear interpolation** (8-point stencil) rather than
        nearest-neighbour snapping.  This ensures continuous forces as
        atoms move between grid cells, which is essential for stable MD.

        Bug-fix notes: (a) the z-index computed below (``fz``) hard-wraps
        via ``% Nz`` with no bounds check. If an atom's z ever leaves the
        padded ``[-Lz/2, +Lz/2)`` region (insufficient vacuum, a bad
        MD/relax step, a GCMC insertion placed too close to the boundary),
        the wrap silently aliases the interpolation stencil to the
        *opposite* side of an explicitly open/metal (non-periodic-in-z)
        boundary -- physically nonsensical for BC1/2/3. This is now
        checked explicitly and raises instead of silently aliasing.
        (b) ``V_Gz`` (and hence ``dV_d*_Gz``) is built by explicit
        ``exp(i*G.r)`` phase sums in :meth:`_build_charge_density_2d` /
        :meth:`_solve_poisson_esm`, never through an actual
        ``np.fft.fft2`` call -- it is an *unnormalised* forward-DFT-like
        quantity. ``np.fft.ifft2`` divides by ``Nx*Ny`` as part of its
        normal convention, which is only correct when its input truly came
        from an unnormalised ``fft2``; applied here it introduces a
        spurious extra ``1/(Nx*Ny)`` factor into every gradient component
        (x, y, *and* z, since all three go through the same ``ifft2`` to
        convert the xy G-space representation back to real space). An
        earlier version did not compensate for this: verified by finite
        difference that the analytic-to-numeric force ratio scaled as
        almost exactly ``1/(n_grid_xy**2)`` when ``n_grid_xy`` was varied
        (24 -> 48 -> 96 changed the ratio by almost exactly 4x each time),
        which is the signature of a missing ``Nx*Ny`` normalisation, not a
        discretisation/convergence artefact (the ratio was independent of
        the z-grid size ``n_grid_z``). Fixed by multiplying the ``ifft2``
        result by ``Nx*Ny`` below.

        Returns
        -------
        forces : (N, 3) [eV/A]

        Bug-fix note (Phase 5, vectorisation): this method used to loop
        over atoms one at a time in pure Python. There is no loop-carried
        dependency between atoms (each is an independent trilinear gather
        from the three precomputed gradient grids), so it is rewritten
        here as NumPy fancy-indexing over all atoms at once instead --
        the formulas themselves are unchanged, only replayed on arrays
        rather than scalars, and were confirmed to give bit-for-bit
        identical forces to the original per-atom loop on every existing
        ESM test structure.
        """
        # Energy-consistent forces (ADR-0008).  With E = (1/2) A sum_G int
        # rho* V dz and the atom's density rho_I(G, z) = (q_I / A) f(G)
        # exp(-i G.R_I) g(z - Z_I) as built in _build_charge_density_2d,
        #     F_I = -A sum_G int Re[(d rho_I* / d R_I) V] dz,
        # the Gaussian-weighted field at the atom: its own field cancels
        # exactly, and the z derivative is that of the sampled Gaussian, so
        # these are the gradient of the discretised energy.  Bug-fix note:
        # the field used to be interpolated trilinearly at the atom centre
        # from the total potential, own Gaussian included; that self-field
        # does not vanish on a grid, so the forces depended on the grid and
        # did not sum to zero (1.7 eV/A off in x for a +-1 quartet, 96 x 512
        # grid; only z-aligned pairs had been checked).
        dz = Lz / Nz
        sig = self.sigma
        z_g = self._z_grid
        Nxy = Nx * Ny
        Vg = V_Gz.reshape(Nxy, Nz)                                  # (G, z)
        fform = np.exp(-0.5 * (GX**2 + GY**2) * sig**2).reshape(Nxy)
        gx, gy = GX.reshape(Nxy), GY.reshape(Nxy)
        dzm = z_g[None, :] - positions[:, 2][:, None]               # (N, z)
        dzm -= Lz * np.round(dzm / Lz)
        g = np.exp(-0.5 * dzm**2 / sig**2) / (sig * np.sqrt(2.0 * np.pi))
        dg = g * dzm / sig**2                                       # d g / d Z
        W = dz * (g @ Vg.T)                                         # (N, G)
        U = dz * (dg @ Vg.T)
        ph = np.exp(1j * (positions[:, 0][:, None] * gx[None, :]
                          + positions[:, 1][:, None] * gy[None, :]))  # (N, G)
        a = fform[None, :] * ph
        forces = np.empty((len(charges), 3))
        forces[:, 0] = -charges * np.sum((1j * gx[None, :] * a * W).real, axis=1)
        forces[:, 1] = -charges * np.sum((1j * gy[None, :] * a * W).real, axis=1)
        forces[:, 2] = -charges * np.sum((a * U).real, axis=1)
        return forces

    # ------------------------------------------------------------------ #
    #  Step 5: Stress                                                     #
    # ------------------------------------------------------------------ #

    def _compute_stress_matrix(self,
                         rho_Gz: np.ndarray,
                         V_Gz: np.ndarray,
                         Gpar: np.ndarray,
                         GX: np.ndarray,
                         GY: np.ndarray,
                         lattice: np.ndarray,
                         dz: float,
                         ) -> np.ndarray:
        """
        In-plane stress, the strain derivative of this class's energy
        (ADR-0008); z rows and columns are zero (Lz places the boundaries,
        so the cell is not strained along z with ESM).

        Under an in-plane strain at fixed fractional coordinates G.R is
        unchanged; the density's 1/A factor and |G| (through the Gaussian
        form factor exp(-|G|^2 sigma^2 / 2) and the kernel) change::

            sigma_ab = (1/V) [E_ion delta_ab + sum_{G != 0} (G_a G_b / |G|)
                       (A/2) dz Re{rho* [(-1/|G| - 2 |G| sigma^2) V
                                         + K (2 pi / |G|) dz dG_bc/d|G| rho]}]

        E_ion excludes the applied field (its energy does not depend on A).
        Bug-fix note: this was a Maxwell-stress estimate, -(1/V) int
        dV/dr_a dV/dr_b / 4 pi, which does not match the Gaussian energy
        with its self terms removed (xx and yy off by 7x and 4x, xy of the
        wrong sign, on a +-1 quartet against a strain finite difference).
        """
        K = _ESM_EV_PER_E2_ANG
        area = self._Lx * self._Ly
        V = abs(np.linalg.det(lattice))
        Nz = rho_Gz.shape[2]
        V_ion = V_Gz.copy()
        V_ext0 = getattr(self, "_V_ext0", None)
        if V_ext0 is not None:
            V_ion[0, 0, :] -= V_ext0
        E_ion = 0.5 * area * float(np.sum((np.conj(rho_Gz) * V_ion).real)) * dz
        sig = self.sigma
        z = self._z_grid
        Lz_h = self._Lz / 2.0
        gp = Gpar.ravel()
        gx, gy = GX.ravel(), GY.ravel()
        rho = rho_Gz.reshape(-1, Nz)
        Vf = V_ion.reshape(-1, Nz)
        S2 = np.zeros((2, 2))
        _scale = 10 ** (8 - int(np.floor(np.log10(max(gp.max(), 1e-30)))) - 1)
        keys = np.round(gp * _scale) / _scale
        for key in np.unique(keys):
            idx = np.where(keys == key)[0]
            k = float(np.mean(gp[idx]))   # not the rounded key (ADR-0072)
            if k < 1e-10:
                continue
            dG = self._green_function_dmatrix(k, z[:, None], z[None, :],
                                              self._bc, Lz_h)
            r = rho[idx]                                      # (n, Nz)
            t1 = (np.conj(r) * Vf[idx]).real.sum(axis=1) * (-1.0 / k - 2.0 * k * sig**2)
            dC = self._cusp_coeff(np.array([k]))[1][0]
            t2 = ((np.conj(r) * (r @ dG.T)).real.sum(axis=1) * dz
                  - (np.abs(r) ** 2).sum(axis=1) * dC) * K * (2.0 * np.pi / k)
            w = 0.5 * area * dz * (t1 + t2) / k                # per G
            S2[0, 0] += np.sum(w * gx[idx] ** 2)
            S2[1, 1] += np.sum(w * gy[idx] ** 2)
            S2[0, 1] += np.sum(w * gx[idx] * gy[idx])
        S2[1, 0] = S2[0, 1]
        stress = np.zeros((3, 3))
        stress[:2, :2] = (E_ion * np.eye(2) + S2) / V
        return stress

    @staticmethod
    def _green_function_dmatrix(Gpar, z_row, z_col, bc, Lz_half):
        """d/dG|| of _green_function_matrix (same bc codes)."""
        Lz = 2.0 * Lz_half
        absz = np.abs(z_row - z_col)
        zs = z_row + z_col
        e1 = np.exp(-Gpar * absz)
        if bc == '_vv':
            return -absz * e1
        if bc == '_vm':
            e3 = np.exp(-Gpar * (Lz - zs))
            return -absz * e1 + (Lz - zs) * e3
        if bc == '_mm':
            e2 = np.exp(-Gpar * (2.0 * Lz - absz))
            e3 = np.exp(-Gpar * (Lz - zs))
            e4 = np.exp(-Gpar * (Lz + zs))
            N = e1 + e2 - e3 - e4
            dN = -absz * e1 - (2.0 * Lz - absz) * e2 + (Lz - zs) * e3 + (Lz + zs) * e4
            D = 1.0 - np.exp(-2.0 * Gpar * Lz)
            dD = 2.0 * Lz * np.exp(-2.0 * Gpar * Lz)
            return (dN * D - N * dD) / D**2
        raise ValueError(f"Unknown bc '{bc}'.")

    # ------------------------------------------------------------------ #
    #  Diagnostic / post-processing helpers                               #
    # ------------------------------------------------------------------ #

    def get_potential_profile(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return the planar-averaged electrostatic potential profile V(z).

        Returns
        -------
        z_grid : (Nz,) float [A]
        V_z    : (Nz,) float [eV]

        Raises
        ------
        RuntimeError  if called before the first ``__call__``.
        """
        if self._V_z is None:
            raise RuntimeError(
                "ESMCalculator.get_potential_profile(): call compute first.")
        return self._z_grid.copy(), self._V_z.copy()

    def macroscopic_average(self,
                             lambda_avg: Optional[float] = None,
                             ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute the macroscopic average of the planar-averaged potential Vbar(z).

        The macroscopic average removes rapid oscillations on the scale of
        the lattice period (Baldereschi et al., 1988) by convolving V(z)
        with a rectangular window of width ``lambda_avg``.

        Used for band alignment, work function, and interface dipole
        analysis.

        Parameters
        ----------
        lambda_avg : averaging window width [A].
                     Default: Lz / 4 (covers roughly one lattice period for
                     typical slab+vacuum geometries).

        Returns
        -------
        z_grid  : (Nz,) float [A]
        V_macro : (Nz,) float [eV]  -- macroscopically averaged potential.

        Raises
        ------
        RuntimeError  if called before the first ``__call__``.
        """
        if self._V_z is None:
            raise RuntimeError(
                "ESMCalculator.macroscopic_average(): call compute first.")

        z_g = self._z_grid
        V_z = self._V_z
        Nz = len(V_z)
        dz = self._dz
        Lz = self._Lz

        if lambda_avg is None:
            lambda_avg = Lz / 4.0

        # Window width in grid points (must be odd for symmetry)
        n_win = max(1, int(round(lambda_avg / dz)))
        if n_win % 2 == 0:
            n_win += 1

        # z is not periodic under ESM: pad with the edge values (the
        # potential is flat or linear in the medium-side vacuum) instead
        # of wrapping one boundary onto the other (ADR-0068: the FFT
        # convolution used here mixed the two vacuum levels, which differ
        # by the dipole step).
        n_win = min(n_win, 2 * (Nz // 2) - 1)
        half = n_win // 2
        V_pad = np.pad(V_z, half, mode="edge")
        V_macro = np.convolve(V_pad, np.full(n_win, 1.0 / n_win), mode="valid")
        return z_g.copy(), V_macro

    def charge_density_profile(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return the planar-averaged charge density profile rho_i(z).

        This is simply the G|| = 0 component of rho(G||, z), scaled by the
        2-D unit-cell area A = Lx x Ly.

        Returns
        -------
        z_grid : (Nz,) float [A]
        rho_z  : (Nz,) float [e/A]   -- charge per unit length along z.

        Raises
        ------
        RuntimeError  if called before the first ``__call__``.
        """
        if self._rho_Gz is None:
            raise RuntimeError(
                "ESMCalculator.charge_density_profile(): call compute first.")
        area = self._Lx * self._Ly
        rho_z = self._rho_Gz[0, 0, :].real * area   # [e/A] (charge per A)
        return self._z_grid.copy(), rho_z

    def vacuum_levels(self) -> Tuple[float, float]:
        """Planar-averaged potential [eV] at z = -Lz/2 and +Lz/2, in
        closed form (ADR-0068).

        On a vacuum side it is the vacuum level (the potential is flat
        beyond the slab with no applied field); on a metal side, the
        electrode potential (0, or -/+ E Lz / 2 for bc2 with a field E).
        bc1 is in the gauge where the two vacuum levels are +/- 2 pi K p / A
        (p the dipole per cell), so their difference is the dipole step and
        no dipole correction is needed (Otani & Sugino 2006, p. 4).  This
        replaces work_function(), which needs a Fermi level that point
        charges do not have, and surface_dipole_correction(), which
        corrected a periodic-image dipole that bc1 does not have.

        Raises
        ------
        RuntimeError  if called before the first ``__call__``.
        """
        if self._V_z is None:
            raise RuntimeError(
                "ESMCalculator.vacuum_levels(): call compute first.")
        h = 0.5 * self._Lz
        V_ion, V_ext = self._v0_at(np.array([-h, h]))
        V = V_ion + V_ext
        return float(V[0]), float(V[1])

    def electron_density_difference(self,
                                     ref_positions: np.ndarray,
                                     ref_charges: Union[dict, np.ndarray],
                                     ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute the differential planar-averaged charge-density delta_rho_i(z).

        Positive values indicate charge accumulation; negative values
        indicate charge depletion relative to the reference.

        Typical use: adsorption-induced charge transfer, interface dipole.

        Parameters
        ----------
        ref_positions : (N_ref, 3) reference atomic positions [A].
        ref_charges   : dict {symbol: charge} or (N_ref,) float array.

        Returns
        -------
        z_grid    : (Nz,) float [A]
        delta_rho : (Nz,) float [e/A]

        Raises
        ------
        RuntimeError  if called before the first ``__call__``.
        """
        if self._rho_Gz is None:
            raise RuntimeError(
                "ESMCalculator.electron_density_difference(): "
                "call compute (via __call__) first.")

        _, rho_slab = self.charge_density_profile()   # [e/A]

        # Resolve reference charges
        ref_pos = np.asarray(ref_positions, dtype=float)
        N_ref = len(ref_pos)
        if isinstance(ref_charges, np.ndarray):
            ref_q = np.asarray(ref_charges, dtype=float)
            if ref_q.shape != (N_ref,):
                raise ValueError(
                    f"electron_density_difference: ref_charges array must "
                    f"have shape ({N_ref},), got {ref_q.shape}.")
        else:
            # dict: determine types from order of keys repeated to fill N_ref
            key_cycle = list(ref_charges.keys())
            ref_types = [key_cycle[i % len(key_cycle)] for i in range(N_ref)]
            ref_q = self._resolve_charges(ref_charges, ref_types)

        # the planar average only (G|| = 0): sum_I q_I g(z - Z_I)
        g, _ = self._z_gaussians(ref_pos[:, 2])
        rho_ref = ref_q @ g                           # [e/A]

        return self._z_grid.copy(), (rho_slab - rho_ref)

    def print_summary(self) -> None:
        """Print a diagnostic summary of the last ESM computation."""
        if self._V_z is None:
            print("ESMCalculator: not yet computed.")
            return
        q_tot = float(np.sum(self._charges))
        z_g, V_z = self.get_potential_profile()
        _, V_mac = self.macroscopic_average()
        _, rho_z = self.charge_density_profile()
        print(f"\n  ESM Summary  (bc={self.bc})")
        print(f"    N atoms       = {self.N}")
        print(f"    Total charge  = {q_tot:+.3f} e")
        print(f"    Grid          = {self.grid_summary()}")
        print(f"    Lz            = {self._Lz:.2f} A  "
              f"  sigma = {self.sigma:.2f} A")
        print(f"    V(z) range    = [{V_z.min():.3f}, {V_z.max():.3f}] eV")
        print(f"    V_macro range = [{V_mac.min():.3f}, {V_mac.max():.3f}] eV")
        print(f"    rho_i(z) integral = {float(np.sum(rho_z) * self._dz):.3f} e/A^2")
        v_l, v_r = self.vacuum_levels()
        print(f"    V(-Lz/2), V(+Lz/2) = {v_l:.4f}, {v_r:.4f} eV")


# ---------------------------------------------------------------------------
#  Point-charge electrostatics with ESM boundary conditions (ADR-0008)
# ---------------------------------------------------------------------------

class ESMCoulomb:
    """
    Coulomb energy, forces and stress of POINT charges under ESM boundary
    conditions -- the ESM counterpart of ``ewald_sum`` / ``PPPMSolver``.

    ``ESMCalculator`` gives the interaction of Gaussian charges of width
    sigma (self terms removed).  The point-charge result adds the
    real-space complement, as in Ewald's split::

        E = E_ESM(sigma) + K sum_{i<j} q_i q_j erfc(r_ij / 2 sigma) / r_ij

    summed with the minimum image in x and y only (z is not periodic).
    erfc(r / 2 sigma) < 1e-7 beyond r = 11 sigma, so the pair sum is cut
    there, which must fit in the in-plane half-width.

    ``sigma='auto'`` (default, ADR-0070) takes min(0.9 W / 22, gap / 8,
    1.25 A; ADR-0073) from the first cell (``resolve_esm_sigma``) and keeps it, with
    the grid, for the run; a new Lz resolves both again.
    """

    kind = "esm"

    @property
    def grid(self):
        """(n_grid_xy, n_grid_z) in use, or None before the first call."""
        return None if self._esm is None else (self._esm.n_grid_xy, self._esm.n_grid_z)

    def __init__(self, bc="bc1", sigma="auto", n_grid_xy="auto", n_grid_z="auto",
                 external_field=0.0):
        # sigma: 'auto' (ADR-0070) or a width [A]; the point-charge result
        # does not depend on it, only cost and accuracy do.
        self.bc = bc
        self._sigma_spec = sigma if _is_auto(sigma) else float(sigma)
        self.sigma = None if _is_auto(sigma) else float(sigma)
        # 'auto' or an int; resolved from the first cell (ADR-0069)
        self.n_grid_xy = n_grid_xy if _is_auto(n_grid_xy) else int(n_grid_xy)
        self.n_grid_z = n_grid_z if _is_auto(n_grid_z) else int(n_grid_z)
        self.external_field = float(external_field)
        self.r_real = None if self.sigma is None else REAL_SPACE_SIGMAS * self.sigma
        self._esm = None

    def _calc(self, lattice, positions, atom_types, q):
        if (self._esm is not None and _is_auto(self._sigma_spec)
                and abs(float(lattice[2, 2]) - self._esm._grid_Lz)
                > 1e-9 * max(float(lattice[2, 2]), 1.0)):
            self._esm = None          # a new Lz is a new system (ADR-0069/0070)
        if self._esm is None:
            if _is_auto(self._sigma_spec):
                self.sigma = resolve_esm_sigma(lattice, positions)
                self.r_real = REAL_SPACE_SIGMAS * self.sigma
            self._esm = ESMCalculator(
                lattice, positions, atom_types, np.asarray(q, float), bc=self.bc,
                sigma=self.sigma, n_grid_xy=self.n_grid_xy,
                n_grid_z=self.n_grid_z, external_field=self.external_field)
            if any(self._esm.grid_auto) or _is_auto(self._sigma_spec):
                tag = " (auto)" if _is_auto(self._sigma_spec) else ""
                print(f"  ESM grid: sigma = {self.sigma:.3f} A{tag}, "
                      f"{self._esm.grid_summary()}")
        elif len(q) != self._esm.N or not np.allclose(q, self._esm._charges):
            self._esm.update_geometry(lattice, positions, atom_types,
                                      charges=np.asarray(q, float))
        return self._esm

    def compute(self, lattice, positions, atom_types, q, need_stress=True):
        """E [eV], F (N, 3) [eV/A], S (3, 3) [eV/A^3] (compressive-positive);
        S is None with ``need_stress=False`` (ADR-0043)."""
        lattice = np.asarray(lattice, float)
        q = np.asarray(q, float)
        esm = self._calc(lattice, positions, atom_types, q)
        E, F, S = esm(lattice, positions, atom_types, need_stress=need_stress)
        e2, f2, s2 = self._real_space(lattice, esm._to_esm_frame(lattice, positions), q)
        return E + e2, F + f2, (S + s2 if need_stress else None)

    def _real_space(self, lattice, pos, q):
        """The real-space complement K sum_{i<j} q_i q_j erfc(r / 2 sigma) / r
        over pairs closer than r_real = 11 sigma, lateral minimum image.

        Pairs come from the cell-list NeighbourList on a stand-in cell open
        along z (_pairs_within, ADR-0071), so memory and time grow with the
        number of pairs within r_real, not with N^2: all N (N - 1) / 2
        pairs were built and then cut (5.2 GB for 10^4 ions)."""
        N = len(pos)
        F = np.zeros((N, 3))
        S = np.zeros((3, 3))
        widths = _inplane_widths(lattice)
        if self.r_real >= min(widths) / 2:
            raise ValueError(
                f"ESMCoulomb: the real-space complement reaches 11 sigma = "
                f"{self.r_real:.2f} A, more than half the in-plane cell width "
                f"({min(widths) / 2:.2f} A); enlarge the cell in x/y or lower sigma.")
        if N < 2:
            return 0.0, F, S
        ii, jj, d, r = _pairs_within(lattice, pos, self.r_real)
        m = r > 1e-12
        ii, jj, d, r = ii[m], jj[m], d[m], r[m]
        qq = q[ii] * q[jj] * _ESM_EV_PER_E2_ANG
        a = 1.0 / (2.0 * self.sigma)
        e = qq * erfc(a * r) / r
        # dE/dr of erfc(a r) / r
        dedr = -qq * (erfc(a * r) / r**2
                      + 2.0 * a / np.sqrt(np.pi) * np.exp(-(a * r) ** 2) / r)
        f = (dedr / r)[:, None] * d          # force on i (d = r_j - r_i)
        for c in range(3):
            F[:, c] = (np.bincount(ii, weights=f[:, c], minlength=N)
                       - np.bincount(jj, weights=f[:, c], minlength=N))
        V = abs(np.linalg.det(lattice))
        S = -np.einsum("ma,mb->ab", f, d) / V
        return float(e.sum()), F, 0.5 * (S + S.T)


# ----------------------------------------------------------------------
#  O(Nz) application of the ESM Green functions (ADR-0043)
# ----------------------------------------------------------------------

_BC_CODE = {"_vv": 0, "_vm": 1, "_mm": 2}


def _esm_apply_py(gs, z, dz, Lz, bc, X, deriv):
    """Y[c] = G(g_c) X[c] (deriv: dG/dg X[c]) for every column c, on the
    uniform ascending grid z (z_0 = -Lz/2), without forming G.

    G is a sum of terms of two kinds (see _green_function_matrix):
    - exp(-g |z_i - z_j|): forward and backward recursions with the decay
      a = exp(-g dz) < 1 (and their (i - j)-weighted companions for d/dg);
    - exp(-g (s_i + t_j)) with s, t >= 0: rank-one (or triangular rank-one)
      products u_i sum_j w_j X_j.
    Every exponent is <= 0, so nothing overflows.  Columns with
    g < 1e-10 (G_par = 0) are left zero."""
    nc, nz = X.shape
    Y = np.zeros((nc, nz), dtype=np.complex128)
    for c in _prange(nc):
        g = gs[c]
        if g < 1e-10:
            continue
        x = X[c]
        a = np.exp(-g * dz)
        L = np.empty(nz, dtype=np.complex128)
        R = np.empty(nz, dtype=np.complex128)
        Mf = np.empty(nz, dtype=np.complex128)
        Mb = np.empty(nz, dtype=np.complex128)
        L[0] = x[0]
        Mf[0] = 0.0
        for i in range(1, nz):
            L[i] = x[i] + a * L[i - 1]
            Mf[i] = a * (Mf[i - 1] + L[i - 1])
        R[nz - 1] = 0.0
        Mb[nz - 1] = 0.0
        for i in range(nz - 2, -1, -1):
            R[i] = a * (x[i + 1] + R[i + 1])
            Mb[i] = a * (Mb[i + 1] + R[i + 1] + x[i + 1])
        if deriv:
            T1 = -dz * (Mf + Mb)
        else:
            T1 = L + R
        if bc == 0:
            Y[c] = T1
            continue
        h = 0.5 * Lz
        s = h - z                      # Lz/2 - z >= 0
        u = np.exp(-g * s)
        U = np.sum(u * x)
        if bc == 1:
            if deriv:
                Us = np.sum(s * u * x)
                Y[c] = T1 + s * u * U + u * Us
            else:
                Y[c] = T1 - u * U
            continue
        # bc == 2: grounded plates
        t = h + z                      # Lz/2 + z >= 0
        v = np.exp(-g * t)
        Vv = np.sum(v * x)
        sp = 3.0 * h - z               # 3 Lz/2 - z >= 0
        p = np.exp(-g * sp)
        # e2 = exp(-g (2 Lz - |z_i - z_j|)) = p_i v_j (j <= i), v_i p_j (j > i)
        cv = np.cumsum(v * x)          # sum_{j<=i} v_j x_j
        cp = np.cumsum((p * x)[::-1])[::-1]   # sum_{j>=i} p_j x_j
        cp_gt = np.empty(nz, dtype=np.complex128)
        cp_gt[: nz - 1] = cp[1:]
        cp_gt[nz - 1] = 0.0
        T4 = p * cv + v * cp_gt
        N = T1 + T4 - u * U - v * Vv
        D = 1.0 - np.exp(-2.0 * g * Lz)
        if not deriv:
            Y[c] = N / D
            continue
        T0 = L + R
        N0 = T0 + T4 - u * U - v * Vv
        cvt = np.cumsum(t * v * x)
        cps = np.cumsum((sp * p * x)[::-1])[::-1]
        cps_gt = np.empty(nz, dtype=np.complex128)
        cps_gt[: nz - 1] = cps[1:]
        cps_gt[nz - 1] = 0.0
        dT4 = -(sp * p * cv + p * cvt + t * v * cp_gt + v * cps_gt)
        Us = np.sum(s * u * x)
        Vt = np.sum(t * v * x)
        dN = T1 + dT4 + (s * u * U + u * Us) + (t * v * Vv + v * Vt)
        dD = 2.0 * Lz * np.exp(-2.0 * g * Lz)
        Y[c] = dN / D - N0 * dD / (D * D)
    return Y


try:
    import numba as _nb

    _prange = _nb.prange
    _esm_apply = _nb.njit(parallel=True, cache=True)(_esm_apply_py)
except ImportError:  # pragma: no cover - numba is a core dependency
    _prange = range
    _esm_apply = _esm_apply_py
