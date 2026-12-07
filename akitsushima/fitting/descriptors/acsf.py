"""Atom-centred symmetry functions (ACSF) with analytic derivatives with
respect to atomic positions and to the cell (ADR-0004, decision 4).

Functions (J. Behler, J. Chem. Phys. 134, 074106 (2011), eqs. 4 and 8,
cosine cutoff eq. 2)::

    fc(r)   = 0.5 [cos(pi r / r_c) + 1]                  r < r_c, else 0

    G2_i    = sum_{j != i}  exp(-eta (r_ij - r_s)^2) fc(r_ij)

    G4_i    = 2^(1-zeta) sum_{j<k; j,k != i} (1 + lambda cos theta_ijk)^zeta
              exp(-eta (r_ij^2 + r_ik^2 + r_jk^2)) fc(r_ij) fc(r_ik) fc(r_jk)

    G5_i    = 2^(1-zeta) sum_{j<k; j,k != i} (1 + lambda cos theta_ijk)^zeta
              exp(-eta (r_ij^2 + r_ik^2)) fc(r_ij) fc(r_ik)

G5 (Behler 2011, eq. 9) drops the r_jk terms.  It matters when r_c is
chosen short: in diamond Si with r_c = 3.771 A (Stillinger-Weber's own
range a*sigma) two neighbours of an atom are 3.84 A apart, so fc(r_jk) = 0
removes almost every bonded triplet from G4 and only G5 carries the bond
angles.

G2 is resolved by the neighbour's species, G4 and G5 by the unordered
species pair of the two neighbours.  Each unordered neighbour pair (j, k) is
counted once; Behler's sum over all j, k != i counts it twice, a factor 2
convention.  Neighbours include every periodic image within r_c, so cells
smaller than 2 r_c are handled.  Species axes follow atomic number
(Z order).

Structure descriptor for the tabular models
-------------------------------------------
``structure_table()`` returns, with N atoms and species blocks in Z order,

    d          : (n_sp * Dc,)  per-species block s holds
                 (1/N) sum_{i of species s} G_i, so d is intensive and
                 sum_s blocks = mean_i G_i
    X_F        : (N, 3, D)     X_F[j, a] = -dd/dr_{j,a}
    X_S        : (3, 3, D)     X_S[a, b] = -(1/V) dd/dT_{ab}, with
                 lattice' = lattice @ T and positions' = frac @ lattice'
                 (ADR-0001)

which is exactly the E/F/S row convention of ``load_mlip_csv``: for
E/N = f(d), F_{j,a} = N grad f . X_F[j,a] and
sigma_{ab} = N grad f . X_S[a,b] (compressive-positive).
"""

import json
import math
from collections.abc import Sequence

import numpy as np

from ...constants import ATOMIC_MASS
from ...utils.jit import _HAS_NUMBA, _numba, _numba_njit, _numba_par

__all__ = ["ACSF", "ATOMIC_NUMBER", "AtomicJacobian", "sort_species"]

# Largest zeta that angular_kernel="auto" puts on the moment tensors
# (ADR-0038): the tensors of rank n have (n+1)(n+2)/2 components, so their
# cost grows with zeta while the pair loop's does not.  Measured on 4096
# GeSn atoms, one thread: tensors up to zeta 6 are faster than the pair
# loop at r_c 5 and 7 A, zeta 8 is slower at r_c 5 A and even at 7 A.
MOMENT_ZETA_MAX = 6

# ATOMIC_MASS is listed H, He, Li, ... in atomic-number order (Z = 1..86).
ATOMIC_NUMBER = {el: z for z, el in enumerate(ATOMIC_MASS, start=1)}
assert (
    ATOMIC_NUMBER["Si"],
    ATOMIC_NUMBER["Ge"],
    ATOMIC_NUMBER["Sn"],
    ATOMIC_NUMBER["Rn"],
) == (14, 32, 50, 86)


def sort_species(species: Sequence[str]) -> list:
    """Unique species ordered by atomic number."""
    uniq = sorted(set(species), key=lambda el: ATOMIC_NUMBER.get(el, 10_000))
    unknown = [el for el in uniq if el not in ATOMIC_NUMBER]
    if unknown:
        raise ValueError(f"sort_species: unknown element(s) {unknown}.")
    return uniq


# ---------------------------------------------------------------------------
#  Neighbour list (all periodic images within r_c)
# ---------------------------------------------------------------------------


# No fastmath here: the displacement (r_j + shift) - r_i and its square
# are evaluated in exactly the order the former dense search used, so the
# neighbour vectors -- and every descriptor built on them -- are bitwise
# unchanged (ADR-0025).
if _HAS_NUMBA:
    _njit_exact_par = _numba.njit(cache=True, parallel=True)
    _prange = _numba.prange
else:
    _njit_exact_par = _numba_njit
    _prange = range


@_njit_exact_par
def _cell_scan(pos_w, b, start, order, shift_cart, n_img, nc, m, r_cut,
               ptr, nbj, key, vec, fill):
    """One pass of the cell-list search.  ``fill`` False: count the
    entries of each atom into ptr[i + 1].  True: write them at ptr[i]...
    Each atom touches only its own slots, so atoms run in parallel."""
    N = pos_w.shape[0]
    rc2 = r_cut * r_cut
    S = shift_cart.shape[0]
    w1 = 2 * n_img[1] + 1
    w2 = 2 * n_img[2] + 1
    for i in _prange(N):
        e = ptr[i] if fill else 0
        for d0 in range(-m[0], m[0] + 1):
            u0 = b[i, 0] + d0
            s0 = u0 // nc[0]
            c0 = u0 - s0 * nc[0]
            for d1 in range(-m[1], m[1] + 1):
                u1 = b[i, 1] + d1
                s1 = u1 // nc[1]
                c1 = u1 - s1 * nc[1]
                for d2 in range(-m[2], m[2] + 1):
                    u2 = b[i, 2] + d2
                    s2 = u2 // nc[2]
                    c2 = u2 - s2 * nc[2]
                    sidx = ((s0 + n_img[0]) * w1 + (s1 + n_img[1])) * w2 \
                        + (s2 + n_img[2])
                    q = (c0 * nc[1] + c1) * nc[2] + c2
                    for t in range(start[q], start[q + 1]):
                        j = order[t]
                        dx = (pos_w[j, 0] + shift_cart[sidx, 0]) - pos_w[i, 0]
                        dy = (pos_w[j, 1] + shift_cart[sidx, 1]) - pos_w[i, 1]
                        dz = (pos_w[j, 2] + shift_cart[sidx, 2]) - pos_w[i, 2]
                        r2 = dx * dx + dy * dy + dz * dz
                        if r2 < rc2 and r2 > 1e-20:
                            if fill:
                                nbj[e] = j
                                key[e] = j * S + sidx
                                vec[e, 0] = dx
                                vec[e, 1] = dy
                                vec[e, 2] = dz
                            e += 1
        if fill:
            # the dense search's order: neighbour index, then image
            a = ptr[i]
            if e - a > 1:
                o = np.argsort(key[a:e]) + a
                nbj[a:e] = nbj[o].copy()
                vec[a:e] = vec[o].copy()
        else:
            ptr[i + 1] = e


def _neighbours(lattice, positions, r_cut):
    """CSR neighbour list: for atom i, entries ptr[i]:ptr[i+1] give the
    neighbour atom index and the vector r_j + shift - r_i (|.| < r_cut).

    A cell list over every periodic image, O(N) in time and memory
    (ADR-0025; it replaced a dense (N, N, images, 3) search that made
    cells above ~2000 atoms impractical).  Cells thinner than r_cut are
    handled by scanning more than one image of the bins.  Per atom the
    entries come sorted by neighbour index, then by image in the order
    of ``shifts`` below."""
    lattice = np.asarray(lattice, dtype=np.float64)
    pos = np.asarray(positions, dtype=np.float64)
    N = len(pos)
    vol = abs(np.linalg.det(lattice))
    n_img, nc, m = [], [], []
    for k in range(3):
        cross = np.cross(lattice[(k + 1) % 3], lattice[(k + 2) % 3])
        width = vol / np.linalg.norm(cross)  # perpendicular width
        n_img.append(math.ceil(r_cut / width))
        nc.append(max(1, int(width / r_cut)))  # bins at least r_cut wide
        # A vector shorter than r_cut changes fractional coordinate k by
        # less than r_cut / width, i.e. by at most m bins.
        m.append(math.ceil(r_cut * nc[-1] / width))
    rng = [np.arange(-n, n + 1) for n in n_img]
    shifts = np.array(np.meshgrid(*rng, indexing="ij")).reshape(3, -1).T
    shift_cart = np.ascontiguousarray(shifts @ lattice)  # (S, 3)
    # Wrap into the cell so that the image range above is sufficient.
    # The vectors are between wrapped positions; the displacement of an
    # atom moves its wrapped copy identically, so derivatives w.r.t. r_j
    # are unaffected by the wrap.
    frac = pos @ np.linalg.inv(lattice)
    frac_w = frac - np.floor(frac)
    pos_w = np.ascontiguousarray(frac_w @ lattice)
    nc_a = np.array(nc, dtype=np.int64)
    # frac_w can round to exactly 1.0; clip keeps such an atom in the last bin
    b = np.clip((frac_w * nc_a).astype(np.int64), 0, nc_a - 1)
    flat = (b[:, 0] * nc[1] + b[:, 1]) * nc[2] + b[:, 2]
    order = np.argsort(flat, kind="stable").astype(np.int64)
    start = np.zeros(nc[0] * nc[1] * nc[2] + 1, dtype=np.int64)
    np.add.at(start, flat + 1, 1)
    start = np.cumsum(start)
    args = (pos_w, np.ascontiguousarray(b), start, order, shift_cart,
            np.array(n_img, dtype=np.int64), nc_a,
            np.array(m, dtype=np.int64), float(r_cut))
    ptr = np.zeros(N + 1, dtype=np.int64)
    dummy_i = np.zeros(0, dtype=np.int64)
    _cell_scan(*args, ptr, dummy_i, dummy_i, np.zeros((0, 3)), False)
    ptr = np.cumsum(ptr)
    M = int(ptr[-1])
    nbj = np.empty(M, dtype=np.int64)
    key = np.empty(M, dtype=np.int64)
    vec = np.empty((M, 3), dtype=np.float64)
    _cell_scan(*args, ptr, nbj, key, vec, True)
    return ptr, nbj, vec


# ---------------------------------------------------------------------------
#  Kernels
# ---------------------------------------------------------------------------


@_numba_njit
def _fcut(r, pi_rc, r_off, r_on):
    """Cutoff factor and its r-derivative: the cosine cutoff fc(r) times,
    when r_on > 0, the inner switch s(r) = 0 (r <= r_off), 1 (r >= r_on),
    t^3 (10 - 15 t + 6 t^2) between, t = (r - r_off) / (r_on - r_off)
    (C2; ADR-0014: pairs closer than r_off are invisible to the model)."""
    fc = 0.5 * (math.cos(pi_rc * r) + 1.0)
    dfc = -0.5 * pi_rc * math.sin(pi_rc * r)
    if r_on <= 0.0 or r >= r_on:
        return fc, dfc
    if r <= r_off:
        return 0.0, 0.0
    w = r_on - r_off
    t = (r - r_off) / w
    sw = t * t * t * (10.0 - 15.0 * t + 6.0 * t * t)
    dsw = 30.0 * t * t * (1.0 - t) * (1.0 - t) / w
    return fc * sw, dfc * sw + fc * dsw


def _acsf_kernel(
    ptr,
    nbj,
    vec,
    sp,
    n_sp,
    r_cut,
    g2_eta,
    g2_rs,
    g4_eta,
    g4_zeta,
    g4_lam,
    g4_jk,
    pair_index,
    Dc,
    want_deriv,
    r_off,
    r_on,
    moments=None,
):
    """
    Returns G (N, Dc) and dGdv (M, 3, Dc): for neighbour entry m of atom
    i (ptr[i] <= m < ptr[i+1]), dGdv[m, a, c] = dG_{i,c} / dv_{m,a}, the
    derivative with respect to the entry's vector v_m = r_j + shift - r_i.
    Every position and cell derivative follows from these (see
    :func:`_aggregate` and :func:`_contract`).

    The per-term constants of the angular functions are prepared here
    and the work is done by :func:`_acsf_kernel_impl` (ADR-0030): one
    exponential per distinct (eta, G4/G5) pair, 2^(1-zeta) once per term,
    and integer zeta raised by multiplication.

    ``moments`` (optional, bool per angular term): the terms marked True
    -- G5 with integer zeta -- are computed from Cartesian moment tensors
    by :func:`_g5_moments_impl` (ADR-0038) and skipped by the pair loop,
    which is not entered at all when no term is left for it.  Without
    it every angular term goes through the pair loop, as before.
    """
    g4_eta = np.asarray(g4_eta, dtype=np.float64)
    g4_zeta = np.asarray(g4_zeta, dtype=np.float64)
    g4_jk = np.asarray(g4_jk, dtype=np.float64)
    n4 = g4_eta.shape[0]
    if moments is None:
        mom = np.zeros(n4, dtype=np.bool_)
    else:
        mom = np.asarray(moments, dtype=np.bool_).reshape(n4)
    g4_do = ~mom
    combos = []
    g4_e = np.zeros(n4, dtype=np.int64)
    for q in range(n4):
        if not g4_do[q]:
            continue
        key = (float(g4_eta[q]), bool(g4_jk[q] > 0.5))
        if key not in combos:
            combos.append(key)
        g4_e[q] = combos.index(key)
    exp_eta = np.array([c[0] for c in combos], dtype=np.float64)
    exp_jk = np.array([c[1] for c in combos], dtype=np.bool_)
    g4_K = 2.0 ** (1.0 - g4_zeta)
    # zeta - 1 as an int where zeta is integral (zeta >= 1 is enforced by
    # ACSF), else -1: the general power is kept for such terms
    integral = g4_zeta == np.round(g4_zeta)
    g4_zm1 = np.where(integral, np.round(g4_zeta) - 1.0, -1.0).astype(np.int64)
    has_g4 = bool(np.any((g4_jk > 0.5) & g4_do))
    g4_lam = np.asarray(g4_lam, dtype=np.float64)
    G, dGdv = _acsf_kernel_impl(
        ptr, nbj, vec, sp, n_sp, r_cut, g2_eta, g2_rs, g4_zeta,
        g4_lam, g4_jk, g4_e, g4_K, g4_zm1,
        exp_eta, exp_jk, has_g4, g4_do, bool(np.any(g4_do)), pair_index,
        Dc, want_deriv, r_off, r_on,
    )
    if np.any(mom):
        _g5_moments(ptr, nbj, vec, sp, n_sp, r_cut, g4_eta, g4_zeta, g4_lam,
                    mom, pair_index, n_sp * g2_eta.shape[0], G, dGdv,
                    want_deriv, r_off, r_on)
    return G, dGdv


def _moment_components(L):
    """Symmetric components of the Cartesian tensors of rank 0..L.

    Rank n has (n+1)(n+2)/2 components u_x^a u_y^b u_z^c, a+b+c = n,
    each standing for n!/(a! b! c!) equal entries of the full tensor;
    components of rank n are rows rank_ptr[n]:rank_ptr[n+1].
    """
    ca, cb, cc, mult, rank_ptr = [], [], [], [], [0]
    for n in range(L + 1):
        for a in range(n, -1, -1):
            for b in range(n - a, -1, -1):
                c = n - a - b
                ca.append(a)
                cb.append(b)
                cc.append(c)
                mult.append(math.factorial(n)
                            // (math.factorial(a) * math.factorial(b)
                                * math.factorial(c)))
        rank_ptr.append(len(ca))
    as_int = lambda x: np.array(x, dtype=np.int64)
    return (as_int(ca), as_int(cb), as_int(cc),
            np.array(mult, dtype=np.float64), as_int(rank_ptr))


def _g5_moments(ptr, nbj, vec, sp, n_sp, r_cut, g4_eta, g4_zeta, g4_lam,
                mom, pair_index, off4, G, dGdv, want_deriv, r_off, r_on):
    """Add the G5 terms marked in ``mom`` (integer zeta) to G and dGdv,
    computed from moment tensors (ADR-0038).

    With w_j = exp(-eta r_j^2) fc(r_j) and T_n^b = sum_{j of species b}
    w_j u_j^(x)n, a G5 term is 2^(1-zeta) sum_n C(zeta, n) lambda^n
    D_n^{bc}, with D_n^{bc} = T_n^b : T_n^c for b != c and
    (T_n^b : T_n^b - sum_{j of b} w_j^2) / 2 for b = c -- the pair sum
    of the pair loop, regrouped so that the cost is linear in the number
    of neighbours.
    """
    q_idx = np.nonzero(mom)[0]
    zetas = np.round(g4_zeta[q_idx]).astype(np.int64)
    L = int(zetas.max())
    etas = sorted({float(g4_eta[q]) for q in q_idx})
    m_eta = np.array(etas, dtype=np.float64)
    t_e = np.array([etas.index(float(g4_eta[q])) for q in q_idx], dtype=np.int64)
    t_coef = np.zeros((q_idx.shape[0], L + 1))
    for t, q in enumerate(q_idx):
        z = int(zetas[t])
        for n in range(z + 1):
            t_coef[t, n] = 2.0 ** (1 - z) * math.comb(z, n) * g4_lam[q] ** n
    ca, cb, cc, mult, rank_ptr = _moment_components(L)
    _g5_moments_impl(ptr, nbj, vec, sp, n_sp, r_cut, r_off, r_on, m_eta,
                     q_idx.astype(np.int64), t_e, zetas, t_coef,
                     t_coef.sum(axis=1), ca, cb, cc, mult, rank_ptr, L,
                     pair_index, g4_eta.shape[0], off4, G, dGdv, want_deriv)


@_numba_par
def _g5_moments_impl(ptr, nbj, vec, sp, n_sp, r_cut, r_off, r_on, m_eta,
                     t_q, t_e, t_z, t_coef, t_csum, ca, cb, cc, mult,
                     rank_ptr, L, pair_index, n4, off4, G, dGdv, want_deriv):
    """The kernel of :func:`_g5_moments`.  Per atom: accumulate T_n^b for
    every distinct eta and neighbour species, contract them into D_n^{bc}
    and G; then, per neighbour entry m of species s, the derivative

        d(T_n^s : T_n^y)/dv_m = w' t u + (w / r)(grad_u t - n t u)

    with t = u^(x)n : T_n^y, grad_u t its gradient in u at fixed T, and
    w' = dw/dr; for y = s the j = k term adds - w w' u.  A term of
    zeta z uses the ranks n <= z only (its coefficients above are 0)."""
    N = ptr.shape[0] - 1
    n_e = m_eta.shape[0]
    C = ca.shape[0]
    n_t = t_q.shape[0]
    n_pairs = (n_sp * (n_sp + 1)) // 2
    pi_rc = math.pi / r_cut
    for i in _prange(N):
        s0 = ptr[i]
        s1 = ptr[i + 1]
        T = np.zeros((n_e, n_sp, C))
        S2 = np.zeros((n_e, n_sp))
        px = np.empty(L + 1)
        py = np.empty(L + 1)
        pz = np.empty(L + 1)
        mono = np.empty(C)
        for m in range(s0, s1):
            vx = vec[m, 0]
            vy = vec[m, 1]
            vz = vec[m, 2]
            r = math.sqrt(vx * vx + vy * vy + vz * vz)
            fc, dfc = _fcut(r, pi_rc, r_off, r_on)
            if fc == 0.0:
                continue
            ux = vx / r
            uy = vy / r
            uz = vz / r
            px[0] = 1.0
            py[0] = 1.0
            pz[0] = 1.0
            for k in range(1, L + 1):
                px[k] = px[k - 1] * ux
                py[k] = py[k - 1] * uy
                pz[k] = pz[k - 1] * uz
            for k in range(C):
                mono[k] = px[ca[k]] * py[cb[k]] * pz[cc[k]]
            s = sp[nbj[m]]
            for e in range(n_e):
                w = math.exp(-m_eta[e] * r * r) * fc
                S2[e, s] += w * w
                for k in range(C):
                    T[e, s, k] += w * mono[k]
        # D[e, p, n] for every species pair p = (b <= c)
        D = np.zeros((n_e, n_pairs, L + 1))
        for e in range(n_e):
            for b in range(n_sp):
                for c in range(b, n_sp):
                    p = pair_index[b, c]
                    for n in range(L + 1):
                        acc = 0.0
                        for k in range(rank_ptr[n], rank_ptr[n + 1]):
                            acc += mult[k] * T[e, b, k] * T[e, c, k]
                        if b == c:
                            acc = 0.5 * (acc - S2[e, b])
                        D[e, p, n] = acc
        for t in range(n_t):
            e = t_e[t]
            for p in range(n_pairs):
                val = 0.0
                for n in range(t_z[t] + 1):
                    val += t_coef[t, n] * D[e, p, n]
                G[i, off4 + p * n4 + t_q[t]] += val
        if not want_deriv:
            continue
        dmx = np.empty(C)
        dmy = np.empty(C)
        dmz = np.empty(C)
        A = np.empty((n_sp, L + 1, 3))
        for m in range(s0, s1):
            vx = vec[m, 0]
            vy = vec[m, 1]
            vz = vec[m, 2]
            r = math.sqrt(vx * vx + vy * vy + vz * vz)
            fc, dfc = _fcut(r, pi_rc, r_off, r_on)
            if fc == 0.0 and dfc == 0.0:
                continue
            ux = vx / r
            uy = vy / r
            uz = vz / r
            px[0] = 1.0
            py[0] = 1.0
            pz[0] = 1.0
            for k in range(1, L + 1):
                px[k] = px[k - 1] * ux
                py[k] = py[k - 1] * uy
                pz[k] = pz[k - 1] * uz
            for k in range(C):
                a = ca[k]
                b = cb[k]
                c = cc[k]
                mono[k] = px[a] * py[b] * pz[c]
                dmx[k] = a * px[a - 1] * py[b] * pz[c] if a > 0 else 0.0
                dmy[k] = b * px[a] * py[b - 1] * pz[c] if b > 0 else 0.0
                dmz[k] = c * px[a] * py[b] * pz[c - 1] if c > 0 else 0.0
            s = sp[nbj[m]]
            for e in range(n_e):
                ex = math.exp(-m_eta[e] * r * r)
                w = ex * fc
                wp = ex * (dfc - 2.0 * m_eta[e] * r * fc)
                wr = w / r
                for y in range(n_sp):
                    for n in range(L + 1):
                        tv = 0.0
                        gx = 0.0
                        gy = 0.0
                        gz = 0.0
                        for k in range(rank_ptr[n], rank_ptr[n + 1]):
                            cT = mult[k] * T[e, y, k]
                            tv += cT * mono[k]
                            gx += cT * dmx[k]
                            gy += cT * dmy[k]
                            gz += cT * dmz[k]
                        A[y, n, 0] = wp * tv * ux + wr * (gx - n * tv * ux)
                        A[y, n, 1] = wp * tv * uy + wr * (gy - n * tv * uy)
                        A[y, n, 2] = wp * tv * uz + wr * (gz - n * tv * uz)
                wwp = w * wp
                for t in range(n_t):
                    if t_e[t] != e:
                        continue
                    csum = t_csum[t]
                    for y in range(n_sp):
                        ch = off4 + pair_index[s, y] * n4 + t_q[t]
                        dx = 0.0
                        dy = 0.0
                        dz = 0.0
                        for n in range(t_z[t] + 1):
                            cf = t_coef[t, n]
                            dx += cf * A[y, n, 0]
                            dy += cf * A[y, n, 1]
                            dz += cf * A[y, n, 2]
                        if y == s:
                            dx -= csum * wwp * ux
                            dy -= csum * wwp * uy
                            dz -= csum * wwp * uz
                        dGdv[m, 0, ch] += dx
                        dGdv[m, 1, ch] += dy
                        dGdv[m, 2, ch] += dz


@_numba_njit
def _pow_int(x, n):
    """x**n for an integer n >= 0 by repeated squaring."""
    out = 1.0
    while n > 0:
        if n & 1:
            out *= x
        x *= x
        n >>= 1
    return out


@_numba_par
def _acsf_kernel_impl(
    ptr,
    nbj,
    vec,
    sp,
    n_sp,
    r_cut,
    g2_eta,
    g2_rs,
    g4_zeta,
    g4_lam,
    g4_jk,
    g4_e,
    g4_K,
    g4_zm1,
    exp_eta,
    exp_jk,
    has_g4,
    g4_do,
    any_pair,
    pair_index,
    Dc,
    want_deriv,
    r_off,
    r_on,
):
    """The kernel of :func:`_acsf_kernel`.  Per atom, the distance and
    cutoff factor of every neighbour entry are computed once (in the G2
    loop) and reused by every angular pair the entry belongs to."""
    N = ptr.shape[0] - 1
    n2 = g2_eta.shape[0]
    n4 = g4_zeta.shape[0]
    n_exp = exp_eta.shape[0]
    M_all = vec.shape[0]
    G = np.zeros((N, Dc))
    M = M_all if want_deriv else 1
    dGdv = np.zeros((M, 3, Dc))
    # per entry: |v|, fc and dfc/dr (entries of atom i are written by
    # the iteration of atom i only)
    r_m = np.empty(M_all)
    fc_m = np.empty(M_all)
    dfc_m = np.empty(M_all)
    pi_rc = math.pi / r_cut
    off4 = n_sp * n2
    # atoms are independent: atom i writes only G[i] and its own entries
    for i in _prange(N):
        s0 = ptr[i]
        s1 = ptr[i + 1]
        E = np.empty(n_exp)
        # ---- G2 ----
        for m in range(s0, s1):
            j = nbj[m]
            vx = vec[m, 0]
            vy = vec[m, 1]
            vz = vec[m, 2]
            r = math.sqrt(vx * vx + vy * vy + vz * vz)
            fc, dfc = _fcut(r, pi_rc, r_off, r_on)
            r_m[m] = r
            fc_m[m] = fc
            dfc_m[m] = dfc
            for q in range(n2):
                ch = sp[j] * n2 + q
                x = r - g2_rs[q]
                e = math.exp(-g2_eta[q] * x * x)
                G[i, ch] += e * fc
                if want_deriv:
                    dgdr = e * (dfc - 2.0 * g2_eta[q] * x * fc)
                    dGdv[m, 0, ch] += dgdr * vx / r
                    dGdv[m, 1, ch] += dgdr * vy / r
                    dGdv[m, 2, ch] += dgdr * vz / r
        # ---- angular: G4 (jk = 1) and G5 (jk = 0) ----
        # (terms with g4_do False are computed by _g5_moments_impl)
        if not any_pair:
            continue
        for m in range(s0, s1):
            j = nbj[m]
            ax = vec[m, 0]
            ay = vec[m, 1]
            az = vec[m, 2]
            ra = r_m[m]
            fa = fc_m[m]
            dfa = dfc_m[m]
            for n in range(m + 1, s1):
                k = nbj[n]
                bx = vec[n, 0]
                by = vec[n, 1]
                bz = vec[n, 2]
                cx = bx - ax
                cy = by - ay
                cz = bz - az
                rc_ = math.sqrt(cx * cx + cy * cy + cz * cz)
                if rc_ < 1e-10:
                    continue
                in_jk = rc_ < r_cut
                rb = r_m[n]
                fb = fc_m[n]
                dfb = dfc_m[n]
                if has_g4 and in_jk:
                    fcc, dfcc = _fcut(rc_, pi_rc, r_off, r_on)
                else:
                    fcc = 0.0
                    dfcc = 0.0
                ab = ax * bx + ay * by + az * bz
                cos_t = ab / (ra * rb)
                # dcos/da, dcos/db
                ia = 1.0 / (ra * rb)
                dca_x = bx * ia - cos_t * ax / (ra * ra)
                dca_y = by * ia - cos_t * ay / (ra * ra)
                dca_z = bz * ia - cos_t * az / (ra * ra)
                dcb_x = ax * ia - cos_t * bx / (rb * rb)
                dcb_y = ay * ia - cos_t * by / (rb * rb)
                dcb_z = az * ia - cos_t * bz / (rb * rb)
                pidx = pair_index[sp[j], sp[k]]
                # one exponential per distinct (eta, G4/G5)
                r5 = ra * ra + rb * rb
                r4 = r5 + rc_ * rc_
                for u in range(n_exp):
                    if exp_jk[u]:
                        E[u] = math.exp(-exp_eta[u] * r4) if in_jk else 0.0
                    else:
                        E[u] = math.exp(-exp_eta[u] * r5)
                F4 = fa * fb * fcc
                F5 = fa * fb
                for q in range(n4):
                    if not g4_do[q]:
                        continue
                    jk = g4_jk[q]
                    if jk > 0.5:
                        # G4: fc(r_ij) fc(r_ik) fc(r_jk), c = b - a
                        if not in_jk:
                            continue
                        F = F4
                        t1 = dfa * fb * fcc / ra
                        t2 = fa * dfb * fcc / rb
                        t3 = fa * fb * dfcc / rc_
                    else:
                        # G5: fc(r_ij) fc(r_ik) only, no r_jk term
                        F = F5
                        t1 = dfa * fb / ra
                        t2 = fa * dfb / rb
                        t3 = 0.0
                    lam = g4_lam[q]
                    ch = off4 + pidx * n4 + q
                    base_c = 1.0 + lam * cos_t
                    if base_c <= 0.0:
                        continue
                    zm1 = g4_zm1[q]
                    if zm1 >= 0:
                        Pm1 = _pow_int(base_c, zm1)
                    else:
                        Pm1 = base_c ** (g4_zeta[q] - 1.0)
                    P = Pm1 * base_c
                    Ee = E[g4_e[q]]
                    K = g4_K[q]
                    G[i, ch] += K * P * Ee * F
                    if not want_deriv:
                        continue
                    eta = exp_eta[g4_e[q]]
                    dFa_x = t1 * ax - t3 * cx
                    dFa_y = t1 * ay - t3 * cy
                    dFa_z = t1 * az - t3 * cz
                    dFb_x = t2 * bx + t3 * cx
                    dFb_y = t2 * by + t3 * cy
                    dFb_z = t2 * bz + t3 * cz
                    dP = K * g4_zeta[q] * Pm1 * lam * Ee * F
                    KPE = K * P * Ee
                    # d(exp)/da = -2 eta E (a - jk c), d/db = -2 eta E (b + jk c)
                    dGdv[m, 0, ch] += dP * dca_x + KPE * (
                        -2.0 * eta * (ax - jk * cx) * F + dFa_x
                    )
                    dGdv[m, 1, ch] += dP * dca_y + KPE * (
                        -2.0 * eta * (ay - jk * cy) * F + dFa_y
                    )
                    dGdv[m, 2, ch] += dP * dca_z + KPE * (
                        -2.0 * eta * (az - jk * cz) * F + dFa_z
                    )
                    dGdv[n, 0, ch] += dP * dcb_x + KPE * (
                        -2.0 * eta * (bx + jk * cx) * F + dFb_x
                    )
                    dGdv[n, 1, ch] += dP * dcb_y + KPE * (
                        -2.0 * eta * (by + jk * cy) * F + dFb_y
                    )
                    dGdv[n, 2, ch] += dP * dcb_z + KPE * (
                        -2.0 * eta * (bz + jk * cz) * F + dFb_z
                    )
    return G, dGdv


@_numba_njit
def _aggregate(ptr, nbj, vec, sp, dGdv, n_sp):
    """
    Structure-level sums of the entry derivatives, each atom's features
    placed in its species block (width n_sp * Dc):

        dS[j, a] = sum_i dG_i/dr_{j,a}      Wv[a, b] = sum_i dG_i/dT_{ab}

    with dG_i/dr_j = sum_{m of i -> j} dGdv[m] - [i == j] sum_{m of i}
    dGdv[m], and dG_i/dT_ab = sum_{m of i} v_{m,a} dGdv[m, b].
    """
    N = ptr.shape[0] - 1
    Dc = dGdv.shape[2]
    dS = np.zeros((N, 3, n_sp * Dc))
    Wv = np.zeros((3, 3, n_sp * Dc))
    for i in range(N):
        base = sp[i] * Dc
        for m in range(ptr[i], ptr[i + 1]):
            j = nbj[m]
            for a in range(3):
                for c in range(Dc):
                    g = dGdv[m, a, c]
                    dS[j, a, base + c] += g
                    dS[i, a, base + c] -= g
                    for b in range(3):
                        Wv[b, a, base + c] += vec[m, b] * g
    return dS, Wv


@_numba_njit
def _contract(ptr, nbj, vec, dGdv, g):
    """
    Forces and virial of E = sum_i eps_i(G_i) given g[i] = d eps_i/dG_i:

        F_j = -sum_i g_i . dG_i/dr_j        W_ab = sum_i g_i . dG_i/dT_ab

    (stress = -W / V, compressive-positive).
    """
    N = ptr.shape[0] - 1
    Dc = dGdv.shape[2]
    F = np.zeros((N, 3))
    W = np.zeros((3, 3))
    for i in range(N):
        for m in range(ptr[i], ptr[i + 1]):
            j = nbj[m]
            for a in range(3):
                c = 0.0
                for k in range(Dc):
                    c += dGdv[m, a, k] * g[i, k]
                F[j, a] -= c
                F[i, a] += c
                for b in range(3):
                    W[b, a] += vec[m, b] * c
    return F, W


# ---------------------------------------------------------------------------


class AtomicJacobian:
    """
    Per-atom ACSF vectors of one structure and their derivatives, stored
    per neighbour entry (see :func:`_acsf_kernel`):

    sp (N,) species index; G (N, Dc); ptr (N+1,), nbj (M,), vec (M, 3):
    the CSR neighbour list (entry m belongs to atom ``centre[m]``);
    dGdv (M, 3, Dc); volume [A^3].
    """

    def __init__(self, sp, G, ptr, nbj, vec, dGdv, volume):
        self.sp, self.G, self.ptr, self.nbj = sp, G, ptr, nbj
        self.vec, self.dGdv, self.volume = vec, dGdv, float(volume)

    @property
    def centre(self) -> np.ndarray:
        return np.repeat(np.arange(len(self.sp)), np.diff(self.ptr))

    def forces_and_stress(self, g):
        """Forces (N, 3) and stress (3, 3) [compressive-positive, ADR-0001]
        of E = sum_i eps_i(G_i), from g[i] = d eps_i / dG_i."""
        F, W = _contract(
            self.ptr, self.nbj, self.vec, self.dGdv, np.ascontiguousarray(g)
        )
        S = -W / self.volume
        return F, 0.5 * (S + S.T)


class ACSF:
    """
    Behler-Parrinello symmetry functions G2 (radial), G4 and G5 (angular).

    Parameters
    ----------
    species : element symbols; stored in atomic-number order.
    r_cut   : cutoff radius [A] of the cosine cutoff function.
    g2      : list of (eta [1/A^2], r_s [A]) pairs.
    g4, g5  : lists of (eta [1/A^2], zeta, lambda) triples, lambda = +1 or
              -1, zeta >= 1.
    inner_cutoff : optional (r_off, r_on) [A].  Every cutoff factor fc(r)
              is multiplied by a C2 switch that is 0 for r <= r_off and 1
              for r >= r_on, so closer pairs (and triplets containing
              them) do not enter G.  A pair baseline (fitting.physics)
              then describes the short range alone (ADR-0014).
    angular_kernel : how the angular terms are computed (ADR-0038); the
              descriptor is the same to rounding, and the choice is not
              part of :meth:`config`.
              ``"auto"`` (default): G5 terms with integer zeta up to
              ``MOMENT_ZETA_MAX`` (6) from Cartesian moment tensors (cost
              linear in the neighbours), G4, larger and non-integer zeta
              by the pair loop;
              ``"pairs"``: every angular term by the pair loop (ADR-0030);
              ``"moments"``: every angular term from the tensors, with no
              cap on zeta; G4 or a non-integer zeta raise.

    Feature layout of one atom (Dc columns): G2 blocks for each neighbour
    species (Z order) x each (eta, r_s); then angular blocks for each
    unordered neighbour species pair (Z order, b <= c) x each G4 then each
    G5 (eta, zeta, lambda).
    """

    def __init__(self, species, r_cut, g2=(), g4=(), g5=(), inner_cutoff=None,
                 angular_kernel="auto"):
        self.species = sort_species(species)
        self.r_cut = float(r_cut)
        # (r_off, r_on): pairs closer than r_off do not enter G (ADR-0014)
        if inner_cutoff is not None:
            r_off, r_on = (float(x) for x in inner_cutoff)
            if not 0.0 <= r_off < r_on < self.r_cut:
                raise ValueError(
                    f"ACSF: inner_cutoff needs 0 <= r_off < r_on < r_cut, "
                    f"got {inner_cutoff} with r_cut {self.r_cut}.")
            inner_cutoff = [r_off, r_on]
        self.inner_cutoff = inner_cutoff
        self.g2 = [(float(e), float(rs)) for e, rs in g2]
        self.g4 = [(float(e), float(z), float(l)) for e, z, l in g4]
        self.g5 = [(float(e), float(z), float(l)) for e, z, l in g5]
        for _, z, lam in self.g4 + self.g5:
            if z < 1.0 or lam not in (1.0, -1.0):
                raise ValueError("ACSF: G4/G5 need zeta >= 1 and lambda = +/-1.")
        if not (self.g2 or self.g4 or self.g5):
            raise ValueError("ACSF: give at least one G2, G4 or G5 function.")
        self.angular_kernel = angular_kernel
        self._moment_terms()  # validates angular_kernel
        n = len(self.species)
        self._pairs = [(b, c) for b in range(n) for c in range(b, n)]
        self._pair_index = np.zeros((n, n), dtype=np.int64)
        for p, (b, c) in enumerate(self._pairs):
            self._pair_index[b, c] = self._pair_index[c, b] = p

    # ------------------------------------------------------------------
    @classmethod
    def from_grid(cls, species, r_cut, g2=None, g4=None, g5=None, inner_cutoff=None,
                  angular_kernel="auto"):
        """
        Build from YAML-style grids: ``g2 = {eta: [...], rs: [...]}`` and
        ``g4`` / ``g5 = {eta: [...], zeta: [...], lambda: [...]}``
        (Cartesian products).
        """
        g2l = [(e, r) for e in g2["eta"] for r in g2.get("rs", [0.0])] if g2 else []

        def _ang(g):
            if not g:
                return []
            return [
                (e, z, l)
                for e in g["eta"]
                for z in g["zeta"]
                for l in g.get("lambda", [-1, 1])
            ]

        return cls(species, r_cut, g2l, _ang(g4), _ang(g5), inner_cutoff,
                   angular_kernel)

    def config(self) -> dict:
        return {
            "type": "acsf",
            "species": self.species,
            "r_cut": self.r_cut,
            "g2": self.g2,
            "g4": self.g4,
            "g5": self.g5,
            **({"inner_cutoff": self.inner_cutoff} if self.inner_cutoff else {}),
        }

    def to_json(self) -> str:
        return json.dumps(self.config())

    @classmethod
    def from_config(cls, cfg, angular_kernel="auto"):
        if isinstance(cfg, str):
            cfg = json.loads(cfg)
        if cfg.get("type", "acsf") != "acsf":
            raise ValueError(f"ACSF.from_config: type {cfg.get('type')!r}.")
        return cls(
            cfg["species"],
            cfg["r_cut"],
            cfg["g2"],
            cfg["g4"],
            cfg.get("g5", []),
            cfg.get("inner_cutoff"),
            angular_kernel,
        )

    def _moment_terms(self) -> np.ndarray:
        """Bool per angular term (order of :attr:`_angular`): True where
        the term is computed from moment tensors (ADR-0038)."""
        mode = self.angular_kernel
        if mode not in ("auto", "pairs", "moments"):
            raise ValueError(
                f"ACSF: angular_kernel must be 'auto', 'pairs' or 'moments', "
                f"got {mode!r}.")
        ok = np.array([jk < 0.5 and z == round(z)
                       for _, z, _, jk in self._angular], dtype=bool)
        if mode == "auto":
            ok &= np.array([z <= MOMENT_ZETA_MAX for _, z, _, _ in self._angular],
                           dtype=bool)
        if mode == "moments" and not ok.all():
            raise ValueError(
                "ACSF: angular_kernel='moments' needs every angular term to "
                "be G5 with integer zeta; use 'auto' for G4 or non-integer "
                "zeta.")
        if mode == "pairs":
            return np.zeros(len(ok), dtype=bool)
        return ok

    @property
    def _angular(self):
        """G4 then G5 as (eta, zeta, lambda, jk) with jk = 1 for G4."""
        return [t + (1.0,) for t in self.g4] + [t + (0.0,) for t in self.g5]

    @property
    def n_per_atom(self) -> int:
        n = len(self.species)
        return n * len(self.g2) + len(self._pairs) * len(self._angular)

    def angular_rank(self) -> tuple:
        """(declared, independent) angular columns per atom.

        Within one (eta, G4 / G5) group every term shares the radial
        factor, so the columns are exactly linearly dependent whenever
        the (1 + lambda cos)^zeta span fewer functions than there are
        terms -- e.g. zeta {1, 2, 4} x lambda +-1 spans 5 of 6, because
        G(1,+) - G(1,-) = G(2,+) - G(2,-) (ADR-0077 a2).
        """
        from ...symmetry.basis_counts import angular_span_rank

        groups = {}
        for eta, zeta, lam, jk in self._angular:
            groups.setdefault((eta, jk), []).append((zeta, lam))
        n = len(self._pairs)
        declared = n * len(self._angular)
        return declared, n * sum(angular_span_rank(v) for v in groups.values())

    @property
    def n_features(self) -> int:
        """Width of the structure descriptor d."""
        return len(self.species) * self.n_per_atom

    def feature_names(self) -> list:
        sp = self.species
        per = [
            f"g2_{sp[b]}_eta{e:g}_rs{r:g}" for b in range(len(sp)) for e, r in self.g2
        ] + [
            f"g{4 if jk else 5}_{sp[b]}-{sp[c]}_eta{e:g}_zeta{z:g}_lam{l:+g}"
            for b, c in self._pairs
            for e, z, l, jk in self._angular
        ]
        return [f"{s}:{name}" for s in sp for name in per]

    def radial_groups(self, per_atom: bool = True) -> list:
        """
        G2 channels that differ only in r_s: one (indices, r_s) pair per
        (neighbour species, eta) -- and per central species block for the
        structure descriptor (``per_atom=False``) -- with the channels
        sorted by r_s.  Groups of one channel are left out.  Used by the
        ELM option ``w_correlation: radial``
        (ADR-0013).
        """
        n2 = len(self.g2)
        etas = sorted({e for e, _ in self.g2})
        per = []
        for b in range(len(self.species)):
            for eta in etas:
                q = [k for k, (e, _) in enumerate(self.g2) if e == eta]
                if len(q) < 2:
                    continue
                rs = np.array([self.g2[k][1] for k in q])
                o = np.argsort(rs, kind="stable")
                per.append((b * n2 + np.array(q)[o], rs[o]))
        if per_atom:
            return per
        Dc = self.n_per_atom
        return [(s * Dc + idx, rs) for s in range(len(self.species)) for idx, rs in per]

    # ------------------------------------------------------------------
    def _run(self, lattice, positions, atom_types, want_deriv):
        missing = set(atom_types) - set(self.species)
        if missing:
            raise ValueError(
                f"ACSF: element(s) {sorted(missing)} not in the "
                f"descriptor's species {self.species}."
            )
        sp = np.array([self.species.index(t) for t in atom_types], dtype=np.int64)
        ptr, nbj, vec = _neighbours(lattice, positions, self.r_cut)
        vec = np.ascontiguousarray(vec)
        g2 = np.array(self.g2, dtype=np.float64).reshape(-1, 2)
        g4 = np.array(self._angular, dtype=np.float64).reshape(-1, 4)
        mom = self._moment_terms()
        G, dGdv = _acsf_kernel(
            ptr,
            nbj,
            vec,
            sp,
            len(self.species),
            self.r_cut,
            np.ascontiguousarray(g2[:, 0]),
            np.ascontiguousarray(g2[:, 1]),
            np.ascontiguousarray(g4[:, 0]),
            np.ascontiguousarray(g4[:, 1]),
            np.ascontiguousarray(g4[:, 2]),
            np.ascontiguousarray(g4[:, 3]),
            self._pair_index,
            self.n_per_atom,
            want_deriv,
            *(self.inner_cutoff or (0.0, 0.0)),
            # passed only when used, so that a kernel with the former
            # signature (tests/acsf_reference_kernel.py) can stand in
            **({"moments": mom} if mom.any() else {}),
        )
        return sp, ptr, nbj, vec, G, dGdv

    def atomic(self, lattice, positions, atom_types) -> np.ndarray:
        """Per-atom descriptors G (N, n_per_atom)."""
        return self._run(lattice, positions, atom_types, False)[4]

    def atomic_jacobian(self, lattice, positions, atom_types) -> "AtomicJacobian":
        """Per-atom descriptors with their derivatives (ADR-0005)."""
        lattice = np.asarray(lattice, dtype=np.float64)
        sp, ptr, nbj, vec, G, dGdv = self._run(lattice, positions, atom_types, True)
        return AtomicJacobian(sp, G, ptr, nbj, vec, dGdv, abs(np.linalg.det(lattice)))

    def structure(self, lattice, positions, atom_types) -> np.ndarray:
        """Structure descriptor d (n_features,) -- see the module docstring."""
        sp, *_, G, _ = self._run(lattice, positions, atom_types, False)
        return self._blocks(G, sp)

    def _blocks(self, G, sp):
        N, Dc = G.shape
        d = np.zeros(len(self.species) * Dc)
        for s in range(len(self.species)):
            d[s * Dc : (s + 1) * Dc] = G[sp == s].sum(axis=0)
        return d / N

    def structure_table(self, lattice, positions, atom_types):
        """(d, X_F, X_S) in the E/F/S row convention of load_mlip_csv."""
        J = self.atomic_jacobian(lattice, positions, atom_types)
        N = len(J.sp)
        dS, Wv = _aggregate(J.ptr, J.nbj, J.vec, J.sp, J.dGdv, len(self.species))
        return self._blocks(J.G, J.sp), -dS / N, -Wv / (N * J.volume)

    # ------------------------------------------------------------------
    def table_rows(
        self,
        lattice,
        positions,
        atom_types,
        energy,
        forces=None,
        stress=None,
        r0=1.0,
        eps0=0.01,
    ):
        """
        Rows of one structure in the load_mlip_csv layout.

        energy : total energy [eV]; forces (N, 3) [eV/A]; stress (3, 3)
        [eV/A^3], compressive-positive.  Unit weights: E -> N, F -> r0,
        S -> eps0 * V (csv_io's convention).

        Returns (targets, labels, weights, X).
        """
        d, XF, XS = self.structure_table(lattice, positions, atom_types)
        N = len(atom_types)
        V = abs(np.linalg.det(np.asarray(lattice, dtype=np.float64)))
        y, lab, w, X = [energy / N], ["E"], [float(N)], [d]
        if forces is not None:
            F = np.asarray(forces, dtype=np.float64)
            for i in range(N):
                for a in range(3):
                    y.append(F[i, a])
                    lab.append("F")
                    w.append(r0)
                    X.append(XF[i, a])
        if stress is not None:
            S = np.asarray(stress, dtype=np.float64)
            for a, b in ((0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1)):
                y.append(S[a, b])
                lab.append("S")
                w.append(eps0 * V)
                X.append(0.5 * (XS[a, b] + XS[b, a]))
        return (np.array(y), np.array(lab), np.array(w), np.array(X))


def build_table(
    structures,
    descriptor: "ACSF",
    r0: float = 1.0,
    eps0: float = 0.01,
    verbose: bool = False,
):
    """
    Training table from a list of structure dicts (``lattice``,
    ``positions``, ``atom_types``, ``ref_energy`` [eV/atom], optional
    ``ref_forces`` (N, 3), ``ref_stress`` (3, 3)) -- the dicts produced by
    the classical ``fit`` loader.  Returns (targets, labels, weights, X).
    """
    parts = []
    for k, s in enumerate(structures):
        N = len(s["atom_types"])
        parts.append(
            descriptor.table_rows(
                s["lattice"],
                s["positions"],
                s["atom_types"],
                energy=float(s["ref_energy"]) * N,
                forces=s.get("ref_forces"),
                stress=s.get("ref_stress"),
                r0=r0,
                eps0=eps0,
            )
        )
        if verbose and (k + 1) % 100 == 0:
            print(f"  descriptors: {k + 1}/{len(structures)} structures")
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(4))


def write_table_csv(
    path, targets, labels, weights, X, columns: Sequence[str] | None = None
) -> None:
    """Write a table in the load_mlip_csv layout.

    17 significant digits: float64 values read back bit for bit.  With 12
    (the former format) an ELM retrained from the table differed by up to
    2e-4 in its predictions on the GeSn data (rounding of 5e-12 amplified
    by the ill-conditioned solve), so the written table did not reproduce
    the model it came from."""
    names = (
        list(columns) if columns is not None else [f"f{j}" for j in range(X.shape[1])]
    )
    with open(path, "w") as fh:
        fh.write("target,label,weight," + ",".join(names) + "\n")
        fh.writelines(
            f"{y:.17g},{l},{w:.17g}," + ",".join(f"{v:.17g}" for v in x) + "\n"
            for y, l, w, x in zip(targets, labels, weights, X)
        )
