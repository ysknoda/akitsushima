"""Transition-state analysis: Hessian-based normal-mode analysis, the
transition-state verdict, IRC (Intrinsic Reaction Coordinate)
confirmation, and rate constants, starting from a CI-NEB climbing image.

The verdict, the zero-mode tolerance, the partial Hessian and the
eigenvector-tangent alignment are ported from yamatsumi (ADR-0062,
ADR-0065; yamatsumi ``phonon.py``, its ADRs 0006, 0014 and 0017).  A
classical force field gives the Hessian directly by central differences
of the forces; yamatsumi reads it from a VASP IBRION = 5 run.

References
----------
Eyring TST           : Eyring, J. Chem. Phys. 3, 107 (1935)
Harmonic TST (HTST)  : Vineyard, J. Phys. Chem. Solids 3, 121 (1957)
"""

import os
import warnings
from collections.abc import Callable, Sequence

import numpy as np

from ..constants import (
    ATOMIC_MASS,
    EV_ANG_TO_AMU_ANG_FS2,
    FREQ_RAD_FS_TO_WAVENUMBER_CM,
    K_B,
)
from ..engine.neighborlist import wrap_positions_into_cell
from ..fitting.force_fn import call_force_fn
from ..io.poscar import write_poscar
from ..utils.mpi import (
    _HAS_MPI,
    _mpi_allreduce_sum,
    _mpi_domain_split,
    _mpi_rank,
    _mpi_size,
    local_only,
)
from .geometry_optimiser import GeometryOptimiser

__all__ = [
    "CONSISTENT_PARTIAL",
    "FAILED",
    "NOT_CHECKED",
    "VERIFIED",
    "TransitionStateAnalyser",
    "harmonic_prefactor",
    "harmonic_tst_rate",
    "parse_atom_list",
]

# -- Physical constants (CODATA 2018) -------------------------------------
H_PLANCK_EV_S = 4.135667696e-15  # Planck constant [eV s]
HBAR_EV_S = 6.582119569e-16  # reduced Planck constant [eV s]

# Verdicts (yamatsumi ADR 0017)
VERIFIED = "verified"
CONSISTENT_PARTIAL = "consistent_partial"
FAILED = "failed"
NOT_CHECKED = "not_checked"

# |nu| at or below this [meV] is a zero (translational) mode, nu below
# minus this an imaginary one.  Calibrated on classical Hessians in
# ADR-0065 (yamatsumi's 1.0 meV was calibrated on VASP Si7).
DEFAULT_ZERO_MODE_TOL_MEV = 0.1


def _omega_to_mev(omega_rad_fs: np.ndarray) -> np.ndarray:
    """hbar * omega [meV] from omega [rad/fs]."""
    return omega_rad_fs * 1.0e15 * HBAR_EV_S * 1.0e3


def signed_frequencies(hessian: np.ndarray, masses: np.ndarray):
    """Eigen-decomposition of M^-1/2 H M^-1/2.

    *hessian* [eV/A^2] over n degrees of freedom, *masses* [amu] one per
    degree of freedom.  Returns (eigenvalues [eV/A^2/amu], eigenvectors
    of the mass-weighted matrix, signed hbar*omega [meV], signed
    wavenumbers [cm^-1]); imaginary modes are negative.  Same convention
    as yamatsumi ``hessian_frequencies_mev``.
    """
    inv = 1.0 / np.sqrt(np.asarray(masses, dtype=float))
    D = hessian * inv[:, None] * inv[None, :]
    D = 0.5 * (D + D.T)
    lam, vec = np.linalg.eigh(D)
    omega = np.sign(lam) * np.sqrt(np.abs(lam) * EV_ANG_TO_AMU_ANG_FS2)  # rad/fs
    return lam, vec, _omega_to_mev(omega), omega * FREQ_RAD_FS_TO_WAVENUMBER_CM


def parse_atom_list(spec) -> list[int]:
    """Atoms for a partial Hessian: ``'12,15-18'`` or a list of 1-based
    numbers (or of such strings) -> sorted 0-based indices."""
    if spec is None:
        return []
    parts = spec.split(",") if isinstance(spec, str) else [str(p) for p in spec]
    out: list[int] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        try:
            if "-" in part:
                lo, hi = (int(x) for x in part.split("-", 1))
                if hi < lo or lo < 1:
                    raise ValueError
                out.extend(range(lo - 1, hi))
            else:
                k = int(part)
                if k < 1:
                    raise ValueError
                out.append(k - 1)
        except ValueError:
            raise ValueError(
                f"ts_atoms: cannot read {part!r}; use 1-based atom numbers and ranges "
                "such as '12,15-18'."
            ) from None
    return sorted(set(out))


def harmonic_prefactor(
    freqs_is_mev: Sequence[float], freqs_ts_mev: Sequence[float], zero_mode_tol: float
) -> tuple[float, int, int]:
    """Vineyard prefactor nu* = prod nu_IS / prod' nu_TS [Hz] (Vineyard,
    J. Phys. Chem. Solids 3, 121 (1957)), from the signed hbar*omega [meV]
    of the initial state and of the saddle over the same degrees of
    freedom.  Zero modes (|nu| <= *zero_mode_tol*) are left out of both
    products and the imaginary mode out of the saddle's.  Ordinary
    frequencies nu = omega / 2 pi, not angular ones.

    Raises ValueError unless the initial state has no imaginary mode, the
    saddle exactly one, and the saddle one real mode fewer.  Returns
    (nu*, number of IS modes, number of TS modes) in the products.
    """
    real_is, real_ts = _real_modes(freqs_is_mev, freqs_ts_mev, zero_mode_tol)
    # nu [Hz] = E [eV] / h; log-sum avoids overflow over thousands of modes.
    log_ratio = np.sum(np.log(real_is)) - np.sum(np.log(real_ts))
    nu_star = float(np.exp(log_ratio) * 1.0e-3 / H_PLANCK_EV_S)
    return nu_star, len(real_is), len(real_ts)


def _real_modes(freqs_is_mev, freqs_ts_mev, zero_mode_tol):
    """Real non-zero hbar*omega [meV] of the initial state and of the
    saddle, after the checks of :func:`harmonic_prefactor`."""
    f_is = np.asarray(freqs_is_mev, dtype=float)
    f_ts = np.asarray(freqs_ts_mev, dtype=float)
    if np.any(f_is < -zero_mode_tol):
        raise ValueError(
            f"HTST: the initial state has {int(np.sum(f_is < -zero_mode_tol))} imaginary "
            "mode(s); it is not a minimum (relax the initial endpoint)."
        )
    n_imag_ts = int(np.sum(f_ts < -zero_mode_tol))
    if n_imag_ts != 1:
        raise ValueError(f"HTST: the saddle has {n_imag_ts} imaginary modes, not 1.")
    real_is = f_is[f_is > zero_mode_tol]
    real_ts = f_ts[f_ts > zero_mode_tol]
    if len(real_is) != len(real_ts) + 1:
        raise ValueError(
            f"HTST: {len(real_is)} real modes at the initial state and {len(real_ts)} at "
            "the saddle; they must differ by exactly one (check zero_mode_tol)."
        )
    return real_is, real_ts


def _log_q(e_mev: np.ndarray, kT: float, quantum: bool) -> np.ndarray:
    """ln q of harmonic oscillators of energy hbar*omega [meV] at kT [eV],
    measured from the bottom of the well: quantum q = 1/(2 sinh(x/2)),
    classical q = 1/x, with x = hbar*omega / kT."""
    x = np.asarray(e_mev, dtype=float) * 1.0e-3 / kT
    if not quantum:
        return -np.log(x)
    # 2 sinh(x/2) = exp(x/2) (1 - exp(-x)), stable for small and large x
    return -(0.5 * x + np.log(-np.expm1(-x)))


def harmonic_tst_rate(
    freqs_is_mev: Sequence[float],
    freqs_ts_mev: Sequence[float],
    Ea: float,
    T: float,
    zero_mode_tol: float,
    quantum: bool = True,
) -> dict:
    """Harmonic transition-state theory in the Eyring form (ADR-0067):

    .. math::

        k = \\frac{k_B T}{h} \\frac{\\prod' q_{TS}}{\\prod q_{IS}}
            \\exp\\!\\left(-\\frac{E_a}{k_B T}\\right)

    over the real non-zero modes (the saddle's imaginary mode and the zero
    modes left out), with quantum (``quantum=True``, zero-point energy
    included) or classical oscillator partition functions measured from
    the bottom of each well; *Ea* [eV] is the classical barrier.  The
    classical form equals the Vineyard rate nu* exp(-Ea/kB T) of
    :func:`harmonic_prefactor`.  Returns a dict with ``rate_per_s``,
    ``prefactor_Hz`` (rate x exp(Ea/kB T)), ``zpe_is_eV``, ``zpe_ts_eV``,
    ``n_modes_is``, ``n_modes_ts`` and ``quantum``.
    """
    if T <= 0.0:
        raise ValueError(f"harmonic_tst_rate: T must be positive (got {T}).")
    real_is, real_ts = _real_modes(freqs_is_mev, freqs_ts_mev, zero_mode_tol)
    kT = K_B * T
    log_ratio = np.sum(_log_q(real_ts, kT, quantum)) - np.sum(
        _log_q(real_is, kT, quantum)
    )
    log_pref = np.log(kT / H_PLANCK_EV_S) + log_ratio
    return dict(
        rate_per_s=float(np.exp(log_pref - Ea / kT)),
        prefactor_Hz=float(np.exp(log_pref)),
        zpe_is_eV=float(0.5e-3 * np.sum(real_is)),
        zpe_ts_eV=float(0.5e-3 * np.sum(real_ts)),
        n_modes_is=len(real_is),
        n_modes_ts=len(real_ts),
        quantum=bool(quantum),
    )


class TransitionStateAnalyser:
    """
    Confirm a transition state and compute reaction properties.

    Starting from the climbing-image structure produced by NEBOptimiser,
    this class:

    1. Computes the Hessian by central differences of the forces (2 force
       evaluations per displaced degree of freedom), over every free
       degree of freedom or over a chosen subset (partial Hessian).
    2. Analyses normal modes: signed frequencies (meV and cm^-1), the
       imaginary mode and the transition vector.
    3. Gives the verdict (:meth:`verify`): exactly one imaginary mode
       beyond the zero modes, ``verified`` for the full free Hessian and
       ``consistent_partial`` for a partial one.
    4. Follows the transition vector in +/-delta and relaxes with FIRE to
       confirm connectivity to the initial and final states (IRC).
    5. Computes the harmonic TST rate in the Eyring form with quantum or
       classical partition functions (:meth:`reaction_rate`,
       :func:`harmonic_tst_rate`); the classical form is the Vineyard rate
       (:func:`harmonic_prefactor`).

    Parameters
    ----------
    lattice    : (3,3) lattice vectors [A].
    positions  : (N_atoms, 3) atomic positions of the candidate TS [A]
                 (unwrapped coordinates are fine).
    atom_types : list of element symbols.
    force_fn   : unified force callable from make_force_fn().
    masses     : (N_atoms,) array of atomic masses [amu].
                 If None, ATOMIC_MASS is used to look up by element symbol.
    fix_atoms  : (N_atoms, 3) bool, True = frozen degree of freedom: it
                 is not displaced and not in the Hessian (as the NEB).

    Examples
    --------
    >>> analyser = TransitionStateAnalyser(
    ...     lattice    = lattice,
    ...     positions  = neb_result['climbing_image_pos'],
    ...     atom_types = atom_types,
    ...     force_fn   = make_force_fn(engine))
    >>> analyser.compute_hessian(delta=0.01)
    >>> modes = analyser.analyse_modes()
    >>> print(analyser.is_first_order_saddle())   # True -> valid TS
    >>> irc = analyser.run_irc()
    >>> pos_A, pos_B = irc['pos_forward'], irc['pos_backward']
    >>> k = analyser.reaction_rate(1000, initial_positions=pos_A)   # pos_A relaxed
    >>> print(f"k(1000 K) = {k:.3e} s^-1")
    """

    # verbose flag for compute_hessian
    verbose_hessian: bool = True

    def __init__(
        self,
        lattice: np.ndarray,
        positions: np.ndarray,
        atom_types: list,
        force_fn: Callable,
        masses: np.ndarray | None = None,
        fix_atoms: np.ndarray | None = None,
    ):

        self.lattice = np.array(lattice, dtype=float)
        self.positions = np.array(positions, dtype=float)
        self.atom_types = list(atom_types)
        self.force_fn = force_fn
        self.N = len(atom_types)

        if masses is not None:
            self.masses = np.asarray(masses, dtype=np.float64)
        else:
            self.masses = np.array([ATOMIC_MASS.get(a, 1.0) for a in atom_types])
        if fix_atoms is None:
            self.fix_atoms = np.zeros((self.N, 3), dtype=bool)
        else:
            self.fix_atoms = np.asarray(fix_atoms, dtype=bool)
            if self.fix_atoms.shape != (self.N, 3):
                raise ValueError(
                    f"TransitionStateAnalyser: fix_atoms has shape {self.fix_atoms.shape}, "
                    f"expected ({self.N}, 3)."
                )

        self._hessian: np.ndarray | None = None  # (n_dof, n_dof) eV/A^2
        self._dofs: np.ndarray | None = None  # flat indices atom*3 + c
        self._eigenvalues: np.ndarray | None = None
        self._eigenvectors: np.ndarray | None = None
        self._modes: dict | None = None

    # ------------------------------------------------------------------ #
    #  Degrees of freedom                                                  #
    # ------------------------------------------------------------------ #

    @property
    def free_atoms(self) -> np.ndarray:
        """0-based indices of atoms with at least one free component."""
        return np.nonzero(~self.fix_atoms.all(axis=1))[0]

    def select_atoms(self, atoms=None, radius: float | None = None) -> list[int] | None:
        """0-based atoms of a partial Hessian, or None for every free atom.

        *atoms*: 1-based list or ``'12,15-18'``; *radius* [A] adds every
        free atom within that minimum-image distance of a listed atom.
        A listed atom that is fully frozen is an error (it is not part of
        the saddle search).  Same rules as yamatsumi ``select_phonon_atoms``.
        """
        listed = parse_atom_list(atoms)
        if not listed:
            if radius is not None:
                raise ValueError("ts_radius needs ts_atoms to measure from.")
            return None
        free = ~self.fix_atoms.all(axis=1)
        for i in listed:
            if i >= self.N:
                raise ValueError(
                    f"ts_atoms: atom {i + 1} does not exist ({self.N} atoms)."
                )
            if not free[i]:
                raise ValueError(
                    f"ts_atoms: atom {i + 1} is frozen (fix_atoms), so it is not part of "
                    "the saddle search and cannot be displaced."
                )
        selected = set(listed)
        if radius is not None:
            inv = np.linalg.inv(self.lattice)
            frac = self.positions @ inv
            d = frac[None, :, :] - frac[listed][:, None, :]
            d -= np.round(d)
            dist = np.linalg.norm(d @ self.lattice, axis=2)
            near = np.nonzero((dist <= radius).any(axis=0) & free)[0]
            selected.update(int(i) for i in near)
        return sorted(selected)

    def _dof_indices(self, atoms: list[int] | None) -> np.ndarray:
        free = ~self.fix_atoms
        if atoms is not None:
            sel = np.zeros(self.N, dtype=bool)
            sel[atoms] = True
            free = free & sel[:, None]
        return np.nonzero(free.ravel())[0]

    # ------------------------------------------------------------------ #
    #  1. Hessian matrix by central differences                           #
    # ------------------------------------------------------------------ #

    def compute_hessian(
        self, delta: float = 0.01, dofs: np.ndarray | None = None
    ) -> np.ndarray:
        """
        Cartesian Hessian by central differences of the forces over the
        degrees of freedom *dofs* (flat indices atom*3 + c; default every
        free one), as a square matrix over those degrees of freedom:

        .. math::

            H_{ij} = -\\frac{F_i(\\mathbf{r}+\\delta\\hat{e}_j)
                             - F_i(\\mathbf{r}-\\delta\\hat{e}_j)}{2\\delta}

        Symmetrised.  Cost: 2 force evaluations per degree of freedom,
        split across MPI ranks (each column is an independent force call;
        ``local_only()`` keeps each call on its own rank, as in
        :meth:`PhononCalculator.compute_ifc`, so the engines' internal
        Allreduce does not mix different displaced structures).

        Parameters
        ----------
        delta : finite-difference displacement [A].  Default 0.01 A.
        dofs  : degrees of freedom to displace (and keep as rows).

        Returns
        -------
        H : (n_dof, n_dof) Hessian [eV/A^2]; (3N, 3N) when every degree of
            freedom is free and *dofs* is None.
        """
        dofs = self._dof_indices(None) if dofs is None else np.asarray(dofs, dtype=int)
        n = len(dofs)
        H_local = np.zeros((n, n))

        if self.verbose_hessian and _mpi_rank == 0:
            mpi_str = f", {_mpi_size} MPI ranks" if _HAS_MPI else ""
            print(
                f"  Computing Hessian over {n} degrees of freedom ({2 * n} force "
                f"evaluations, delta={delta} A{mpi_str}) ..."
            )

        i_start, i_end = _mpi_domain_split(n)
        with local_only():
            for col in range(i_start, i_end):
                atom_j, cart_j = divmod(int(dofs[col]), 3)
                pos_p = self.positions.copy()
                pos_p[atom_j, cart_j] += delta
                pos_m = self.positions.copy()
                pos_m[atom_j, cart_j] -= delta
                # The force function sees wrapped coordinates (the NEB hands
                # over an unwrapped climbing image); forces are periodic.
                _, F_p, _ = call_force_fn(
                    self.force_fn,
                    self.lattice,
                    wrap_positions_into_cell(pos_p, self.lattice),
                    self.atom_types,
                    need_stress=False,
                )
                _, F_m, _ = call_force_fn(
                    self.force_fn,
                    self.lattice,
                    wrap_positions_into_cell(pos_m, self.lattice),
                    self.atom_types,
                    need_stress=False,
                )
                H_local[:, col] = -(
                    np.asarray(F_p).ravel()[dofs] - np.asarray(F_m).ravel()[dofs]
                ) / (2.0 * delta)

        H = _mpi_allreduce_sum(H_local)
        H = 0.5 * (H + H.T)

        self._hessian = H
        self._dofs = dofs
        self._eigenvalues = None
        self._eigenvectors = None
        self._modes = None
        return H

    # ------------------------------------------------------------------ #
    #  2. Normal modes                                                     #
    # ------------------------------------------------------------------ #

    def analyse_modes(
        self,
        delta: float = 0.01,
        mass_weighted: bool = True,
        zero_mode_tol: float | None = None,
    ) -> dict:
        """
        Eigenvalues, signed frequencies and the transition vector.

        If the Hessian has not been computed yet, ``compute_hessian()``
        is called with *delta* over every free degree of freedom.

        Parameters
        ----------
        mass_weighted : diagonalise M^-1/2 H M^-1/2 (True, the physical
                        frequencies) or H itself with unit masses (False).
        zero_mode_tol : |nu| [meV] at or below which a mode is a zero mode;
                        modes below minus it are imaginary.  Default
                        DEFAULT_ZERO_MODE_TOL_MEV.  (Until 0.4.0a14 the
                        count used an eigenvalue threshold of -1e-3,
                        stated in eV/A^2 but applied to eV/A^2/amu.)

        Returns
        -------
        dict with keys ``eigenvalues`` (ascending), ``eigenvalues_raw``
        (of the Cartesian Hessian), ``frequencies_meV``, ``frequencies_cm``
        (imaginary negative), ``n_negative`` (imaginary modes),
        ``n_zero_modes``, ``zero_mode_tol_meV``, ``imag_freq_cm`` and
        ``imag_freq_meV`` (most negative mode), ``transition_vector``
        ((N, 3) unit Cartesian vector of the lowest mode, zero on frozen
        or undisplaced components), ``is_ts`` (exactly one imaginary mode)
        and ``dofs``.
        """
        if self._hessian is None:
            self.compute_hessian(delta=delta)
        tol = (
            DEFAULT_ZERO_MODE_TOL_MEV if zero_mode_tol is None else float(zero_mode_tol)
        )

        H = self._hessian
        dofs = self._dofs
        m_dof = self.masses[dofs // 3] if mass_weighted else np.ones(len(dofs))
        lam, vec, f_mev, f_cm = signed_frequencies(H, m_dof)
        eig_raw = np.linalg.eigvalsh(H)

        n_negative = int(np.sum(f_mev < -tol))
        n_zero = int(np.sum(np.abs(f_mev) <= tol))

        tv = vec[:, 0] / np.sqrt(m_dof)
        tv = tv / (np.linalg.norm(tv) + 1e-300)
        tv_cart = np.zeros(3 * self.N)
        tv_cart[dofs] = tv

        self._eigenvalues = lam
        self._eigenvectors = vec
        result = {
            "eigenvalues": lam,
            "eigenvalues_raw": eig_raw,
            "frequencies_meV": f_mev,
            "frequencies_cm": f_cm,
            "n_negative": n_negative,
            "n_zero_modes": n_zero,
            "zero_mode_tol_meV": tol,
            "imag_freq_cm": float(f_cm[0]),
            "imag_freq_meV": float(f_mev[0]),
            "transition_vector": tv_cart.reshape(self.N, 3),
            "is_ts": n_negative == 1,
            "dofs": dofs,
        }
        self._modes = result

        if self.verbose_hessian and _mpi_rank == 0:
            print(
                f"  Hessian modes: {n_negative} imaginary, {n_zero} zero "
                f"(|nu| <= {tol:g} meV); lowest nu = {f_mev[0]:.3f} meV "
                f"({f_cm[0]:.1f} cm^-1)  "
                f"{'[OK] 1st-order saddle' if n_negative == 1 else '[X] NOT a 1st-order saddle'}"
            )
        return result

    def is_first_order_saddle(
        self, delta: float = 0.01, zero_mode_tol: float | None = None
    ) -> bool:
        """True when exactly one mode lies below -*zero_mode_tol* [meV].

        Until 0.4.0a14 this took an eigenvalue ``threshold``; the count is
        now by frequency, as in :meth:`analyse_modes` (ADR-0065).
        """
        if self._modes is None:
            self.analyse_modes(delta=delta)
        tol = (
            DEFAULT_ZERO_MODE_TOL_MEV if zero_mode_tol is None else float(zero_mode_tol)
        )
        return int(np.sum(self._modes["frequencies_meV"] < -tol)) == 1

    # ------------------------------------------------------------------ #
    #  3. Verdict (ported from yamatsumi)                                   #
    # ------------------------------------------------------------------ #

    def verify(
        self,
        tangent: np.ndarray | None = None,
        atoms=None,
        radius: float | None = None,
        zero_mode_tol: float | None = None,
        delta: float = 0.01,
    ) -> dict:
        """
        Transition-state verdict of this structure (yamatsumi ADR 0017).

        The Hessian covers every free degree of freedom, or with *atoms* /
        *radius* the free components of those atoms only (partial
        Hessian).  Verdicts:

        * ``verified``: exactly one imaginary mode in the full free Hessian;
        * ``consistent_partial``: exactly one in a partial Hessian --
          consistent with, but by Cauchy interlacing not proof of, a
          first-order saddle;
        * ``failed``: any other count.

        With a *tangent* ((N, 3), e.g. the NEB tangent at the climbing
        image) the alignment |e_min . tau| / |tau| is reported, with e_min
        the lowest eigenvector of the Cartesian (not mass-weighted) Hessian
        and tau restricted to the same degrees of freedom (yamatsumi ADR
        0014): 1 means the unstable direction is the reaction coordinate.

        Returns a JSON-able dict with yamatsumi's keys where they exist.
        """
        tol = (
            DEFAULT_ZERO_MODE_TOL_MEV if zero_mode_tol is None else float(zero_mode_tol)
        )
        selected = self.select_atoms(atoms, radius)
        dofs = self._dof_indices(selected)
        if len(dofs) == 0:
            raise ValueError("verify: no free degree of freedom to displace.")
        self.compute_hessian(delta=delta, dofs=dofs)
        modes = self.analyse_modes(delta=delta, mass_weighted=True, zero_mode_tol=tol)

        n_free_atoms = len(self.free_atoms)
        displaced = sorted({int(d) // 3 for d in dofs})
        partial = selected is not None and len(displaced) < n_free_atoms
        n_imag = modes["n_negative"]
        if n_imag == 1:
            verdict = CONSISTENT_PARTIAL if partial else VERIFIED
        else:
            verdict = FAILED

        warn = []
        if not partial and not self.fix_atoms.any() and modes["n_zero_modes"] != 3:
            warn.append(
                f"Expected 3 translational zero modes for a full Hessian, found "
                f"{modes['n_zero_modes']} with zero_mode_tol {tol:g} meV.  The Hessian may "
                "be noisy or the tolerance unsuited to this system (6 is normal for a "
                "molecule in a box: its rotations are zero modes too); inspect the "
                "frequencies before trusting the imaginary-mode count."
            )

        alignment = None
        if tangent is not None and n_imag == 1:
            tan = np.asarray(tangent, dtype=float).ravel()[dofs]
            t_norm = np.linalg.norm(tan)
            if t_norm > 1e-12:
                lam_c, vec_c = np.linalg.eigh(self._hessian)
                unstable = vec_c[:, int(np.argmin(lam_c))]
                alignment = float(abs(np.dot(unstable, tan)) / t_norm)

        out = dict(
            verdict=verdict,
            verification_skipped=False,
            skip_reason=None,
            is_transition_state=verdict in (VERIFIED, CONSISTENT_PARTIAL),
            phonon_calculation_failed=False,
            n_imaginary=n_imag,
            n_zero_modes=modes["n_zero_modes"],
            zero_mode_tol_meV=tol,
            imag_freq_meV=modes["imag_freq_meV"],
            imag_freq_cm=modes["imag_freq_cm"],
            frequencies=[float(x) for x in modes["frequencies_meV"]],
            frequencies_cm=[float(x) for x in modes["frequencies_cm"]],
            eigenvector_tangent_alignment=alignment,
            partial=bool(partial),
            displaced_atoms=len(displaced),
            free_atoms=n_free_atoms,
            displaced_atom_numbers=[i + 1 for i in displaced] if partial else None,
            hessian_delta_A=float(delta),
            n_force_evaluations=2 * len(dofs),
            warnings=warn,
        )
        if self.verbose_hessian and _mpi_rank == 0:
            for w in warn:
                print(f"  WARNING: {w}")
            print(
                f"  TS verdict: {verdict}"
                + (
                    f"  (partial Hessian: {len(displaced)} of {n_free_atoms} free atoms)"
                    if partial
                    else ""
                )
                + (f"  alignment {alignment:.4f}" if alignment is not None else "")
            )
        return out

    # ------------------------------------------------------------------ #
    #  4. IRC confirmation                                                 #
    # ------------------------------------------------------------------ #

    def run_irc(
        self,
        irc_delta: float = 0.1,
        fmax: float = 0.05,
        max_steps: int = 500,
        skin_width: float = 0.5,
        output_dir: str | None = None,
        verbose: bool = True,
    ) -> dict:
        """
        Follow the transition vector (lowest mode) in +/-irc_delta and
        relax each displaced structure to a local minimum with FIRE,
        keeping ``fix_atoms`` frozen.

        This confirms that the TS connects the intended initial and final
        states (IRC = Intrinsic Reaction Coordinate).

        Parameters
        ----------
        irc_delta : displacement along the transition vector [A].
        fmax      : convergence criterion for FIRE relaxation [eV/A].
        max_steps : max FIRE steps for each side.
        output_dir: directory for POSCAR_IRC_forward, POSCAR_IRC_backward.
                    Defaults to current directory.
        verbose   : print FIRE progress.

        Returns
        -------
        dict with keys ``pos_forward``, ``pos_backward`` ((N, 3) relaxed
        structures along +/-TV), ``e_forward``, ``e_backward`` (their
        energies [eV]), and ``converged_forward``, ``converged_backward``
        (bool).
        """
        if self._modes is None:
            self.analyse_modes()

        odir = output_dir or "."
        os.makedirs(odir, exist_ok=True)

        tv = self._modes["transition_vector"]  # (N, 3) unit vector
        fix_all = getattr(self, "fix_atoms", None)
        fix = fix_all if fix_all is not None and fix_all.any() else None
        # fix_atoms is passed only when something is frozen, so the call is
        # the former one otherwise.
        fix_kw = {} if fix is None else {"fix_atoms": fix}

        results = {}
        for sign, label in [(+1.0, "forward"), (-1.0, "backward")]:
            pos_disp = self.positions + sign * irc_delta * tv

            if verbose:
                print(
                    f"\n  IRC {label}: FIRE relaxation from +/-{irc_delta:.3f} A "
                    f"displacement ..."
                )

            go = GeometryOptimiser(
                lattice=self.lattice,
                positions=pos_disp,
                atom_types=self.atom_types,
                force_fn=self.force_fn,
                fmax=fmax,
                max_steps=max_steps,
                skin_width=skin_width,
                output_dir=os.path.join(odir, f"irc_{label}"),
                verbose=verbose,
                **fix_kw,
            )
            res = go.run()

            out_path = os.path.join(odir, f"POSCAR_IRC_{label}")
            write_poscar(
                out_path,
                self.lattice,
                res["positions"],
                self.atom_types,
                title=(
                    f"IRC {label}  "
                    f"E={res['energy']:.6f} eV  "
                    f"converged={res['converged']}"
                ),
                fix_atoms=fix,
            )
            print(
                f"  IRC {label:8s} -> {out_path}  "
                f"E={res['energy']:.4f} eV  "
                f"converged={res['converged']}"
            )
            results[label] = res

        return {
            "pos_forward": results["forward"]["positions"],
            "pos_backward": results["backward"]["positions"],
            "e_forward": results["forward"]["energy"],
            "e_backward": results["backward"]["energy"],
            "converged_forward": results["forward"]["converged"],
            "converged_backward": results["backward"]["converged"],
        }

    # ------------------------------------------------------------------ #
    #  5. Eyring TST reaction rate constant                               #
    # ------------------------------------------------------------------ #

    def reaction_rate(
        self,
        T: float,
        E_init: float | None = None,
        Ea: float | None = None,
        delta_hess: float = 0.01,
        wigner: bool = False,
        *,
        initial_positions: np.ndarray | None = None,
        zero_mode_tol: float | None = None,
        quantum: bool = True,
    ) -> float:
        """
        Eyring rate with harmonic partition functions (ADR-0067):

        .. math::

            k(T) = \\kappa \\frac{k_B T}{h}
                   \\frac{\\prod' q_{TS}}{\\prod q_{IS}}
                   \\exp\\!\\left(-\\frac{E_a}{k_B T}\\right)

        q = 1/(2 sinh(h nu / 2 k_B T)) per real mode (``quantum=True``,
        zero-point energies included) or k_B T / h nu (classical, which is
        the Vineyard rate of ``neb``'s ``rate_estimate: htst``); the
        saddle's imaginary mode and the zero modes are left out.  The
        initial state's Hessian is computed at *initial_positions* over the
        same degrees of freedom as the saddle's.  Until 0.4.0a16 this
        method set Q_TS/Q_IS = 1.

        Parameters
        ----------
        T       : temperature [K].
        E_init  : energy of the initial state [eV]; default: evaluated at
                  *initial_positions*.
        Ea      : activation energy [eV]; overrides E_init.
        delta_hess : finite-difference delta of both Hessians [A].
        wigner  : first-order Wigner tunnelling factor
                  kappa = 1 + (h nu_imag / k_B T)^2 / 24 (default False).
        initial_positions : (N, 3) relaxed initial state (required).
        zero_mode_tol : zero-mode tolerance [meV] (default 0.1).
        quantum : quantum (True) or classical (False) oscillators.

        Returns
        -------
        k : float [s^-1]; the details are in ``self.last_rate``.
        """
        if initial_positions is None:
            raise ValueError(
                "reaction_rate: the partition-function ratio needs the initial state; "
                "pass initial_positions= (a relaxed minimum, e.g. an IRC end).  "
                "Q_TS/Q_IS = 1 is no longer assumed (ADR-0067)."
            )
        tol = (
            DEFAULT_ZERO_MODE_TOL_MEV if zero_mode_tol is None else float(zero_mode_tol)
        )
        if self._modes is None:
            self.analyse_modes(delta=delta_hess, zero_mode_tol=tol)

        init = TransitionStateAnalyser(
            self.lattice,
            initial_positions,
            self.atom_types,
            self.force_fn,
            masses=self.masses,
            fix_atoms=getattr(self, "fix_atoms", None),
        )
        init.verbose_hessian = self.verbose_hessian
        init.compute_hessian(delta=delta_hess, dofs=self._dofs)
        f_is = init.analyse_modes(zero_mode_tol=tol)["frequencies_meV"]
        f_ts = self._modes["frequencies_meV"]

        if Ea is None:
            E_ts, _, _ = self.force_fn(
                self.lattice,
                wrap_positions_into_cell(self.positions, self.lattice),
                self.atom_types,
            )
            if E_init is None:
                E_init, _, _ = self.force_fn(
                    self.lattice,
                    wrap_positions_into_cell(
                        np.asarray(initial_positions, float), self.lattice
                    ),
                    self.atom_types,
                )
            Ea = float(E_ts) - float(E_init)

        if Ea < 0.0:
            warnings.warn(
                f"reaction_rate: Ea={Ea:.4f} eV < 0  "
                f"(initial state is higher in energy than TS?)",
                UserWarning,
            )

        kT = K_B * T  # eV
        rate = harmonic_tst_rate(f_is, f_ts, Ea, T, tol, quantum=quantum)
        classical = harmonic_tst_rate(f_is, f_ts, Ea, T, tol, quantum=False)

        kappa = 1.0
        nu_imag_eV = abs(f_ts[0]) * 1.0e-3
        if wigner:
            kappa = 1.0 + (1.0 / 24.0) * (nu_imag_eV / kT) ** 2
        k_tst = kappa * rate["rate_per_s"]

        self.last_rate = dict(
            rate,
            Ea_eV=float(Ea),
            temperature_K=float(T),
            kappa_wigner=float(kappa),
            rate_with_kappa=float(k_tst),
            classical_rate_per_s=classical["rate_per_s"],
            vineyard_prefactor_Hz=classical["prefactor_Hz"],
        )
        if self.verbose_hessian and _mpi_rank == 0:
            print(
                f"  Harmonic TST ({'quantum' if quantum else 'classical'} oscillators)  "
                f"T={T:.0f} K  Ea={Ea:.4f} eV  k(T) = {k_tst:.4e} s^-1"
                + (f"  (kappa_Wigner={kappa:.4f})" if wigner else "")
                + f"\n  classical limit (Vineyard): nu* = {classical['prefactor_Hz']:.4e} Hz, "
                f"k = {classical['rate_per_s']:.4e} s^-1"
            )
        return float(k_tst)

    # ------------------------------------------------------------------ #
    #  Summary report                                                      #
    # ------------------------------------------------------------------ #

    def report(self, output_dir: str = ".", delta: float = 0.01) -> dict:
        """
        Write ts_modes.csv (mode, eigenvalue of the Cartesian Hessian,
        frequency in meV and cm^-1) and transition_vector.csv.

        Returns the mode dict of :meth:`analyse_modes`.
        """
        if self._hessian is None:
            self.compute_hessian(delta=delta)
        modes = self._modes if self._modes is not None else self.analyse_modes()

        os.makedirs(output_dir, exist_ok=True)
        csv_path = os.path.join(output_dir, "ts_modes.csv")
        with open(csv_path, "w") as fh:
            fh.write("mode,eigenvalue_eV_Ang2,frequency_meV,frequency_cm-1\n")
            fh.writelines(
                f"{i},{ev:.6e},{f_mev:.6f},{nu:.4f}\n"
                for i, (ev, f_mev, nu) in enumerate(
                    zip(
                        modes["eigenvalues_raw"],
                        modes["frequencies_meV"],
                        modes["frequencies_cm"],
                    )
                )
            )
        print(f"  Mode CSV   -> {csv_path}")

        tv_path = os.path.join(output_dir, "transition_vector.csv")
        tv = modes["transition_vector"]
        with open(tv_path, "w") as fh:
            fh.write("atom,species,tv_x,tv_y,tv_z\n")
            fh.writelines(
                f"{i},{sp},{row[0]:.6f},{row[1]:.6f},{row[2]:.6f}\n"
                for i, (sp, row) in enumerate(zip(self.atom_types, tv))
            )
        print(f"  TV CSV     -> {tv_path}")

        return modes
