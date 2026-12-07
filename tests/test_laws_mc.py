"""a1: detailed balance of the grand-canonical moves (ADR-0077 decision 1).

pi(x) P(x->y) = pi(y) P(y->x) is checked exactly, move by move: the random
stream is replaced by a stub that fixes every proposal (the inserted
site, the atom chosen for deletion, the lambda step) and the uniform
number of the Metropolis test, and the acceptance probability of the code
is measured by bisection on that number.  For a pair of reverse moves the
ratio of the two acceptances must equal

    pi(y) q(y->x) / (pi(x) q(x->y)),

with the muVT weight of Frenkel & Smit eq. 5.6.8 (``mu`` the full chemical
potential) and, for CFCMC, the lambda bias w of ADR-0009.  Biased
proposals change q: an energy-biased deletion picks atom k with
probability w_k instead of 1 / (N + 1), and a cavity-biased insertion
proposes site r with the probability that r has the lowest energy of the
probes.  Anneal / basin hopping is not a sampler (adaptive step,
ADR-0077 Q2) and is not tested here.
"""

import copy
import itertools
from math import comb, factorial

import numpy as np
import pytest

from akitsushima.engine import LennardJonesPotential, PotentialEngine
from akitsushima.fitting import make_force_fn
from akitsushima.solvers.gcmc import CFCMCSimulation, GCMCMDSimulation

L_BOX = 15.0
X0 = np.array([[3.0, 3.0, 3.0], [6.6, 3.4, 3.2], [4.6, 6.4, 3.8]])  # Ar, ~3.8 A apart
SITES = np.array([[5.0, 4.4, 6.9], [9.0, 9.0, 9.0], [4.7, 4.3, 3.2]]) / L_BOX  # frac


class StubRNG:
    """Deterministic stand-in for numpy's Generator: each method returns
    the next value queued for it."""

    def __init__(self, random=(), uniform=(), choice=()):
        self.q = {
            "random": list(random),
            "uniform": list(uniform),
            "choice": list(choice),
        }

    def random(self, size=None):
        return self.q["random"].pop(0)

    def uniform(self, lo=0.0, hi=1.0, size=None):
        return (
            np.array(self.q["uniform"].pop(0))
            if size is not None
            else self.q["uniform"].pop(0)
        )

    def choice(self, a, p=None):
        return self.q["choice"].pop(0)

    def standard_normal(self, size=None):
        return np.zeros(size)


def _fn():
    eng = PotentialEngine().add(
        LennardJonesPotential(
            {frozenset({"Ar"}): {"epsilon": 0.0103, "sigma": 3.405}},
            r_cut=6.0,
            shift=True,
        )
    )
    return make_force_fn(eng)


def _sim(cls, pos, tmp_path, **kw):
    return cls(
        np.eye(3) * L_BOX,
        pos,
        ["Ar"] * len(pos),
        _fn(),
        temperature=120.0,
        mu=-0.2,
        species="Ar",
        mass=39.948,
        timestep=1.0,
        n_cycles=1,
        md_steps_per_cycle=1,
        gcmc_attempts_per_cycle=1,
        seed=1,
        verbose=False,
        output_dir=str(tmp_path),
        **kw,
    )


class _LogProbe:
    """A uniform number whose log records the Metropolis threshold: the code
    accepts iff ``ln_acc >= 0 or np.log(u) < ln_acc``, so np.log(probe)
    returns an object whose ``<`` stores ln_acc and rejects."""

    def __init__(self):
        self.ln_acc = 0.0  # stays 0 (acc = 1) when the test short-circuits

    def log(self):
        probe = self

        class _Cmp:
            def __lt__(self, other):
                probe.ln_acc = float(other)
                return False

        return _Cmp()


def _acceptance(make, run, accepted=None):
    """ln of the acceptance probability of one move, min(0, ln_acc)."""
    probe = _LogProbe()
    run(make(), probe)
    return min(0.0, probe.ln_acc)


def _energy(pos):
    return _fn()(np.eye(3) * L_BOX, pos, ["Ar"] * len(pos))[0]


# ----------------------------------------------------------------- GCMC
def _gcmc_pair(tmp_path, site, **kw):
    """(make_x, make_y, insert(u), delete(u)) for inserting at ``site``
    into X0 and deleting that atom again; the move draw u_move picks
    insertion (0) or deletion (just above ins_del_ratio / 2)."""
    base_x = _sim(GCMCMDSimulation, X0, tmp_path, **kw)
    y = np.vstack([X0, site @ (np.eye(3) * L_BOX)])
    base_y = _sim(GCMCMDSimulation, y, tmp_path, **kw)
    p_id = base_x.ins_del_ratio / 2
    k = len(y) - 1
    return base_x, base_y, p_id, k


@pytest.mark.parametrize("bias_del", [False, True])
@pytest.mark.parametrize("s", range(len(SITES)))
def test_gcmc_insertion_deletion_detailed_balance(tmp_path, s, bias_del):
    site = SITES[s]
    bx, by, p_id, k = _gcmc_pair(tmp_path, site, energy_bias_del=bias_del)
    N = len(X0)

    def ins(sim, u):
        sim.rng = StubRNG(random=[0.0, u], uniform=[site])
        sim._gcmc_cycle()

    def dele(sim, u):
        sim.rng = StubRNG(random=[p_id * 1.5, u], choice=[k])
        sim._gcmc_cycle()

    a_ins = _acceptance(lambda: copy.deepcopy(bx), ins, lambda s_: s_.N == N + 1)
    a_del = _acceptance(lambda: copy.deepcopy(by), dele, lambda s_: s_.N == N)

    beta, V, lam3 = bx._beta, L_BOX**3, bx._lambda_dB**3
    y = np.vstack([X0, site * L_BOX])
    dU = _energy(y) - _energy(X0)
    ln_target = np.log(V / (lam3 * (N + 1))) + beta * (bx.mu - dU)  # uniform q both ways
    if bias_del:
        # q_del(y->x) = w_k with w_i ~ exp(+beta u_i), u_i the local energy
        u = np.array([by._local_energy_of_atom(i) for i in range(N + 1)])
        w = np.exp(beta * (u - u.max()))
        ln_target += np.log((N + 1) * w[k] / w.sum())
    assert a_ins - a_del == pytest.approx(ln_target, abs=1e-9)


def _multisets(n, M):
    """(counts, multinomial probability) of n uniform draws from M sites."""
    for counts in itertools.product(range(n + 1), repeat=M):
        if sum(counts) == n:
            yield counts, factorial(n) / np.prod([factorial(c) for c in counts]) / M**n


@pytest.mark.parametrize("bias_del", [False, True])
def test_gcmc_cavity_bias_detailed_balance(tmp_path, bias_del):
    """Rosenbluth insertion: n uniform probes, probe i picked with
    probability w_i / W; its reverse deletion draws n - 1 probes and
    weighs the atom's own position against them.  On a discrete set of M
    sites both fluxes are exact sums over probe multisets:

        forward  = sum_S P(S) (c_r(S) w_r / W(S)) acc_ins(S)
        reverse  = q_del sum_T P(T) acc_del(T)

    and detailed balance requires forward / reverse to equal the uniform
    moves' (1 / M) acc_ins / (q_del acc_del), whose own balance is checked
    above.  (Before 0.4.0a28 the lowest-energy probe was taken and the
    deletion had no Rosenbluth weight: forward flux 27 % too high.)"""
    M, N = len(SITES), len(X0)
    kw = dict(energy_bias_del=bias_del)
    cx = _sim(GCMCMDSimulation, X0, tmp_path, cavity_bias=True, **kw)
    ux = _sim(GCMCMDSimulation, X0, tmp_path, **kw)
    n = cx._n_probe(N)
    E = np.array([cx._probe_energy(s_ @ (np.eye(3) * L_BOX)) for s_ in SITES])
    lw = -cx._beta * (E - E.min())  # ln w, kept in logs (overlap sites underflow)
    for r in range(M):
        y = np.vstack([X0, SITES[r] * L_BOX])
        cy = _sim(GCMCMDSimulation, y, tmp_path, cavity_bias=True, **kw)
        uy = _sim(GCMCMDSimulation, y, tmp_path, **kw)
        p_id = cx.ins_del_ratio / 2

        def ins(probes=None, idx=None):
            def run(sim, u):
                uni = [SITES[r]] if probes is None else [SITES[0], probes]
                sim.rng = StubRNG(random=[0.0, u], uniform=uni,
                                  choice=[] if idx is None else [idx])
                sim._gcmc_cycle()
            return run

        def dele(probes=None):
            def run(sim, u):
                sim.rng = StubRNG(random=[p_id * 1.5, u], choice=[N],
                                  uniform=[] if probes is None else [probes])
                sim._gcmc_cycle()
            return run

        ln_uni = (_acceptance(lambda: copy.deepcopy(ux), ins())
                  - _acceptance(lambda: copy.deepcopy(uy), dele()) - np.log(M))
        ln_fwd = -np.inf
        for counts, p_set in _multisets(n, M):
            if counts[r] == 0:
                continue
            probes = np.repeat(SITES, counts, axis=0)
            c = np.array(counts, float)
            ln_pick = np.log(c[r]) + lw[r] - np.logaddexp.reduce(np.log(c[c > 0]) + lw[c > 0])
            first = int(np.sum(counts[:r]))
            ln_acc = _acceptance(lambda: copy.deepcopy(cx), ins(probes, first))
            ln_fwd = np.logaddexp(ln_fwd, np.log(p_set) + ln_pick + ln_acc)
        ln_rev = -np.inf
        for counts, p_set in _multisets(n - 1, M):
            probes = np.repeat(SITES, counts, axis=0)
            ln_acc = _acceptance(lambda: copy.deepcopy(cy), dele(probes))
            ln_rev = np.logaddexp(ln_rev, np.log(p_set) + ln_acc)
        assert ln_fwd - ln_rev == pytest.approx(ln_uni, abs=1e-9), f"site {r}"


# ---------------------------------------------------------------- CFCMC
def _cf(tmp_path, pos, lam, w):
    """CFCMC state: pos[:-1] whole, pos[-1] the fractional atom (the
    constructor appends the fractional row itself; it is moved there)."""
    sim = _sim(CFCMCSimulation, pos[:-1], tmp_path, adapt_weights=False)
    assert len(sim.positions) == len(pos)
    sim.positions[-1] = pos[-1]
    sim._w = np.array(w, float)
    sim._lam = lam
    sim._E0 = sim._eval(pos[:-1], ["Ar"] * (len(pos) - 1))
    sim._E1 = sim._eval(pos, ["Ar"] * len(pos))
    return sim


W = [0.3, -0.2, 0.5, 0.1, -0.4, 0.2, 0.0, 0.35, -0.15, 0.25]


def test_cfcmc_lambda_move_detailed_balance(tmp_path):
    s = _cf(tmp_path, X0, 0.3, W)
    t = _cf(tmp_path, X0, 0.47, W)

    def step(d):
        def run(sim, u):
            sim.rng = StubRNG(random=[u], uniform=[d])
            sim._lambda_move()

        return run

    a_f = _acceptance(
        lambda: copy.deepcopy(s), step(0.17), lambda m: m._lam == pytest.approx(0.47)
    )
    a_r = _acceptance(
        lambda: copy.deepcopy(t), step(-0.17), lambda m: m._lam == pytest.approx(0.3)
    )
    beta = s._beta
    ln_t = (
        -beta * (s._U_at(0.47, s._E0, s._E1) - s._U_at(0.3, s._E0, s._E1))
        + W[s._bin(0.47)]
        - W[s._bin(0.3)]
    )
    assert a_f - a_r == pytest.approx(ln_t, abs=1e-9)


@pytest.mark.parametrize("s", range(len(SITES)))
def test_cfcmc_insertion_deletion_detailed_balance(tmp_path, s):
    """x: X0 with its last atom fractional at lambda 0.9; a step of +0.25
    makes it whole and puts a new fractional atom at the site with lambda
    0.15.  The reverse step -0.25 from y removes the new atom and makes the
    old one (index 2, one of the N + 1 whole atoms of y) fractional again."""
    site = SITES[s] * L_BOX
    x = _cf(tmp_path, X0, 0.9, W)
    ypos = np.vstack([X0, site])
    y = _cf(tmp_path, ypos, 0.15, W)
    n_x = len(X0) - 1  # whole atoms in x

    def ins(sim, u):
        sim.rng = StubRNG(random=[u], uniform=[0.25, SITES[s]])
        sim._lambda_move()

    def dele(sim, u):
        sim.rng = StubRNG(random=[u], uniform=[-0.25], choice=[len(X0) - 1])
        sim._lambda_move()

    a_i = _acceptance(lambda: copy.deepcopy(x), ins, lambda m: m.N == y.N)
    a_d = _acceptance(lambda: copy.deepcopy(y), dele, lambda m: m.N == x.N)
    beta, V, lam3 = x._beta, L_BOX**3, x._lambda_dB**3
    U_x = x._U_at(0.9, x._E0, x._E1)
    U_y = y._U_at(0.15, y._E0, y._E1)
    # pi(N whole, lambda) ~ e^{beta mu N} / (Lambda^3N N!) e^{-beta U + w};
    # q(x->y) = q(d) / V, q(y->x) = q(-d) / (N + 1) (the old atom among
    # y's N + 1 whole ones); the labels of the fractional atom cancel.
    target = (
        V
        / (lam3 * (n_x + 1))
        * np.exp(beta * x.mu)
        * np.exp(-beta * (U_y - U_x) + W[y._bin(0.15)] - W[x._bin(0.9)])
    )
    assert a_i - a_d == pytest.approx(np.log(target), abs=1e-9)
