"""Physical constants (CODATA 2018 / exact SI) and the harmonic TST rate
in the Eyring form (ADR-0067)."""

import argparse

import numpy as np
import pytest
import yaml
from test_neb_core import _mb_endpoints, mb_force_fn, mb_saddle

from akitsushima import constants as C
from akitsushima.solvers.tsa import (
    H_PLANCK_EV_S,
    TransitionStateAnalyser,
    harmonic_prefactor,
    harmonic_tst_rate,
)

E = 1.602176634e-19  # C, exact (2019 SI)
KB = 1.380649e-23  # J/K, exact
AMU = 1.66053906660e-27  # kg, CODATA 2018


# ===========================================================================
# Constants
# ===========================================================================


def test_constants_follow_the_exact_si_values():
    assert C.ELECTRON_CHARGE == E
    assert C.EV_PER_JOULE * E == pytest.approx(1.0, rel=1e-16)
    assert C.K_B == pytest.approx(KB / E, rel=1e-15)
    assert C.K_B == pytest.approx(8.617333262e-5, rel=2e-11)  # CODATA 2018, 10 digits
    assert C.K_E == pytest.approx(8.9875517923e9 * E / 1e-10, rel=1e-15)
    assert C.K_E == pytest.approx(14.3996454784, rel=1e-11)
    assert C.EV_ANG_TO_AMU_ANG_FS2 == pytest.approx(E / 1e-10 / AMU * 1e-20, rel=1e-15)
    assert C.EV_ANG3_TO_GPA == pytest.approx(160.2176634, rel=1e-15)
    assert C.VASP_KB_TO_EV_ANG3 == pytest.approx(1.0 / 1602.176634, rel=1e-15)


def test_modules_share_the_same_constants():
    from akitsushima.engine.coulomb import esm
    from akitsushima.solvers import bte, dielectric, nemd, phonon, thermal_conductivity

    assert esm._ESM_EV_PER_E2_ANG == C.K_E
    assert thermal_conductivity._EV_ANG_K_FS_TO_W_MK == pytest.approx(
        nemd._EV_ANG_K_FS_TO_W_MK, rel=1e-15
    )
    assert phonon._KB_EV == pytest.approx(C.K_B, rel=1e-15)
    assert dielectric._E_C == C.ELECTRON_CHARGE
    assert bte._EV == C.ELECTRON_CHARGE and bte._AMU == C.AMU_KG


def test_frequencies_and_rates_now_match_yamatsumi_to_round_off():
    pytest.importorskip("yamatsumi")
    from yamatsumi.kinetics import arrhenius_rate as y_arrhenius
    from yamatsumi.phonon import hessian_frequencies_mev

    from akitsushima.solvers.neb_profile import arrhenius_rate
    from akitsushima.solvers.tsa import signed_frequencies

    rng = np.random.default_rng(2)
    a = rng.normal(size=(9, 9))
    H = a + a.T
    m = np.repeat([28.0855, 1.008, 72.63], 3)
    # was 2e-10 with the 9-digit e (ADR-0065)
    np.testing.assert_allclose(
        signed_frequencies(H, m)[2], hessian_frequencies_mev(H, m), rtol=1e-12
    )
    # yamatsumi truncates k_B to 8.617333262e-5 (1.7e-11 low): 19 kT here
    assert arrhenius_rate(0.5, 300.0, 1e13) == pytest.approx(
        y_arrhenius(0.5, 300.0, 1e13), rel=5e-10
    )


# ===========================================================================
# Harmonic TST in the Eyring form
# ===========================================================================


def test_classical_form_is_the_vineyard_rate():
    rng = np.random.default_rng(1)
    f_is = np.concatenate([[0.0, 0.0, 0.0], rng.uniform(5, 60, 30)])
    f_ts = np.concatenate([[-20.0, 0.0, 0.0, 0.0], rng.uniform(5, 60, 29)])
    for T in (100.0, 300.0, 1200.0):
        r = harmonic_tst_rate(f_is, f_ts, 0.7, T, 0.1, quantum=False)
        nu = harmonic_prefactor(f_is, f_ts, 0.1)[0]
        assert r["prefactor_Hz"] == pytest.approx(nu, rel=1e-12)
        assert r["rate_per_s"] == pytest.approx(
            nu * np.exp(-0.7 / (C.K_B * T)), rel=1e-12
        )


def test_quantum_rate_one_mode_analytic_and_limits():
    """IS modes (a, b), saddle (imaginary, b): k = kT/h / q(a) e^{-Ea/kT},
    q(a) = 1 / (2 sinh(a / 2kT))."""
    a, b, Ea = 30.0, 12.0, 0.5  # meV, meV, eV
    for T in (50.0, 300.0, 2000.0):
        kT = C.K_B * T
        r = harmonic_tst_rate([a, b], [-40.0, b], Ea, T, 0.1, quantum=True)
        ref = kT / H_PLANCK_EV_S * 2 * np.sinh(a * 1e-3 / (2 * kT)) * np.exp(-Ea / kT)
        assert r["rate_per_s"] == pytest.approx(ref, rel=1e-12)
        assert r["zpe_is_eV"] == pytest.approx((a + b) * 0.5e-3)
    # High T: quantum -> classical, correction (x^2 / 24) with x = a / kT.
    T = 1.0e5
    q = harmonic_tst_rate([a, b], [-40.0, b], Ea, T, 0.1)["rate_per_s"]
    c = harmonic_tst_rate([a, b], [-40.0, b], Ea, T, 0.1, quantum=False)["rate_per_s"]
    x = a * 1e-3 / (C.K_B * T)
    assert q / c == pytest.approx(1 + x * x / 24, rel=1e-6)
    # Low T: the barrier is lowered by the zero-point energy the IS mode loses.
    T = 20.0
    kT = C.K_B * T
    q = harmonic_tst_rate([a, b], [-40.0, b], Ea, T, 0.1)["rate_per_s"]
    assert q == pytest.approx(
        kT / H_PLANCK_EV_S * np.exp(-(Ea - a * 0.5e-3) / kT), rel=1e-6
    )


def test_reaction_rate_on_muller_brown_matches_neb_htst(tmp_path):
    from akitsushima.solvers.neb import NEBChain, NEBOptimiser

    lat, a, b, fix = _mb_endpoints()
    chain = NEBChain.from_endpoints(
        a, b, lat, ["H"], mb_force_fn, n_images=5, r_cut=1.0, fix_atoms=fix
    )
    res = NEBOptimiser(
        chain,
        fmax=1e-6,
        max_steps=5000,
        verbose=False,
        output_dir=str(tmp_path),
        optimizer="fire",
        step_size=0.05,
        rate_estimate="htst",
        temperature=500.0,
        masses=np.array([1.008]),
    ).run()
    tsa = TransitionStateAnalyser(
        lat,
        res["climbing_image_pos"],
        ["H"],
        mb_force_fn,
        masses=np.array([1.008]),
        fix_atoms=fix,
    )
    tsa.verbose_hessian = False
    with pytest.raises(ValueError, match="initial_positions"):
        tsa.reaction_rate(500.0, Ea=0.4)
    k_cl = tsa.reaction_rate(500.0, initial_positions=a, quantum=False)
    assert tsa.last_rate["Ea_eV"] == pytest.approx(res["activation_energy"], abs=1e-9)
    assert k_cl == pytest.approx(res["rate"]["rate_per_s"], rel=1e-9)
    assert tsa.last_rate["vineyard_prefactor_Hz"] == pytest.approx(
        res["rate"]["prefactor_Hz"], rel=1e-9
    )
    k_q = tsa.reaction_rate(500.0, initial_positions=a)
    assert tsa.last_rate["quantum"] and k_q != pytest.approx(k_cl, rel=1e-3)
    k_w = tsa.reaction_rate(500.0, initial_positions=a, wigner=True)
    assert tsa.last_rate["kappa_wigner"] > 1.0
    assert k_w == pytest.approx(k_q * tsa.last_rate["kappa_wigner"], rel=1e-12)


def test_tsa_cli_rate_from_irc_and_refused_e_init(tmp_path, capsys):
    from akitsushima.cli.cmd_tsa import cmd_tsa
    from akitsushima.io.poscar import write_poscar

    (xs, ys), _ = mb_saddle()
    lat, a, _, fix = _mb_endpoints()
    write_poscar(
        str(tmp_path / "TS"), lat, np.array([[xs, ys, 10.0]]), ["H"], fix_atoms=fix
    )
    write_poscar(str(tmp_path / "IS"), lat, a, ["H"], fix_atoms=fix)

    def run(**tsa_cfg):
        cfg = {
            "structure": {"poscar": str(tmp_path / "TS")},
            "potential": {
                "type": "LJ",
                "species": ["H"],
                "params": {"epsilon": 0.01, "sigma": 1.0},
                "r_cut": 2.0,
            },
            "tsa": {"output_dir": str(tmp_path / "out"), "verbose": False, **tsa_cfg},
        }
        p = tmp_path / "tsa.yaml"
        p.write_text(yaml.safe_dump(cfg))
        return cmd_tsa(argparse.Namespace(yaml=str(p), quiet=True))

    import akitsushima.cli.cmd_tsa as mod

    orig = mod._build_force_fn_from_yaml
    mod._build_force_fn_from_yaml = lambda cfg: (mb_force_fn, 1.0, None, None)
    try:
        assert run(run_irc=False, E_init=-4.0) == 1
        assert "poscar_initial" in capsys.readouterr().out
        assert (
            run(
                run_irc=False,
                poscar_initial=str(tmp_path / "IS"),
                temperature=500.0,
                delta=1e-4,
            )
            == 0
        )
        out = capsys.readouterr().out
        assert "k (harmonic TST)" in out and "classical limit" in out
    finally:
        mod._build_force_fn_from_yaml = orig
