"""ADR-0061 (ADR-0046 stage S5): two-phonon DOS and atomic displacement
parameters U_ij in `phonon`."""

import contextlib
import io
import json
import os
import sys

import numpy as np
import pytest
import yaml

sys.path.insert(0, os.path.dirname(__file__))

from akitsushima.cli.templates import _DUMP_MAP
from akitsushima.solvers.config_bridge import _build_force_fn_from_yaml
from akitsushima.solvers.phonon import PhononCalculator

A_SI = 5.432


def _si_prim():
    lat = 0.5 * A_SI * np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], float)
    pos = np.array([[0, 0, 0], [0.25, 0.25, 0.25]]) @ lat
    return lat, pos, ["Si", "Si"]


@pytest.fixture(scope="module")
def si():
    fn = _build_force_fn_from_yaml(yaml.safe_load(_DUMP_MAP["qha"])["potential"])[0]
    lat, pos, types = _si_prim()
    pc = PhononCalculator(lat, pos, types, fn, supercell=4)
    with contextlib.redirect_stdout(io.StringIO()):
        pc.compute_ifc(verbose=False)
    return pc


def _mesh_freqs(pc, m):
    _, q, _ = pc._gamma_mesh(m)
    return np.array(
        [
            pc._eig_to_freq(np.sort(np.linalg.eigvalsh(pc.build_dynamical_matrix(x))))
            for x in q
        ]
    )


@pytest.mark.slow
def test_two_phonon_dos_against_a_direct_sum(si):
    """Overtone, combination and difference columns against a brute-force
    sum over (q, nu, nu') with the same weights; the T = 0 integral counts
    every pair of non-acoustic-at-Gamma modes once."""
    m, T, s = 3, 300.0, 8.0
    r = si.two_phonon_dos(
        q_mesh=m, temperature=T, smearing=s, n_points=400, difference=True
    )
    f = _mesh_freqs(si, m)
    x = r["frequencies_cm"]
    kT_cm = 0.6950348 * T  # k_B in cm^-1 / K
    n = np.where(f > 0.03, 1.0 / np.expm1(np.maximum(f, 1e-9) / kT_cm), 0.0)
    ok = f > 1e-3 * 33.35640951981521
    g = lambda c: np.exp(-0.5 * ((x - c) / s) ** 2) / (s * np.sqrt(2 * np.pi) * len(f))
    ov, co, di = np.zeros_like(x), np.zeros_like(x), np.zeros_like(x)
    for iq in range(len(f)):
        for a in range(6):
            for b in range(a, 6):
                if not (ok[iq, a] and ok[iq, b]):
                    continue
                w = (n[iq, a] + 1) * (n[iq, b] + 1)
                if a == b:
                    ov += w * g(2 * f[iq, a])
                else:
                    co += w * g(f[iq, a] + f[iq, b])
                    lo, hi = sorted((f[iq, a], f[iq, b]))
                    nl, nh = (
                        (n[iq, a], n[iq, b])
                        if f[iq, a] <= f[iq, b]
                        else (n[iq, b], n[iq, a])
                    )
                    di += nl * (nh + 1) * g(hi - lo)
    assert np.allclose(r["overtone"], ov, rtol=1e-4, atol=1e-12)
    assert np.allclose(r["combination"], co, rtol=1e-4, atol=1e-12)
    assert np.allclose(r["difference"], di, rtol=1e-4, atol=1e-12)
    assert np.allclose(r["total"], ov + co)
    r0 = si.two_phonon_dos(q_mesh=m, temperature=0.0, smearing=s, n_points=2000)
    n_pairs = sum(int(k * (k + 1) // 2) for k in ok.sum(axis=1))
    integral = np.trapezoid(r0["total"], r0["frequencies_cm"])
    assert integral == pytest.approx(n_pairs / len(f), rel=1e-3)


@pytest.mark.slow
def test_adp_classical_and_quantum_limits(si):
    """Diamond: U isotropic and equal on both atoms; U(T) -> kT / (M w^2)
    sums, linear in T at high T; U(0) > 0 (zero point)."""
    r = si.thermal_displacements([0.0, 1500.0, 3000.0], q_mesh=4, check_mesh=False)
    U = r["U_A2"]
    for it in range(3):
        for k in range(2):
            assert np.allclose(U[it, k], U[it, k, 0, 0] * np.eye(3), atol=1e-12)
        assert U[it, 0, 0, 0] == pytest.approx(U[it, 1, 0, 0], rel=1e-10)
    assert r["U_iso_A2"][0, 0] > 0
    u = r["U_iso_A2"][:, 0]
    assert (u[2] - u[1]) / 1500.0 == pytest.approx(u[2] / 3000.0, rel=0.02)
    assert r["B_A2"][1, 0] == pytest.approx(8 * np.pi**2 * u[1])


@pytest.mark.slow
def test_adp_matches_phonopy(si):
    """Oracle: phonopy's thermal displacement matrices from the same force
    constants (same supercell, displacement and force function), on the
    same Gamma-centred mesh."""
    phonopy = pytest.importorskip("phonopy")
    from phonopy.structure.atoms import PhonopyAtoms

    lat, pos, types = _si_prim()
    unit = PhonopyAtoms(
        symbols=types, cell=lat, scaled_positions=pos @ np.linalg.inv(lat)
    )
    phn = phonopy.Phonopy(
        unit, supercell_matrix=np.diag([4, 4, 4]), primitive_matrix=None
    )
    phn.generate_displacements(distance=0.01)
    phn.forces = np.array(
        [
            si.force_fn(np.array(c.cell), np.array(c.positions), list(c.symbols))[1]
            for c in phn.supercells_with_displacements
        ]
    )
    phn.produce_force_constants()
    phn.run_mesh(
        [6, 6, 6], is_gamma_center=True, with_eigenvectors=True, is_mesh_symmetry=False
    )
    phn.run_thermal_displacement_matrices(temperatures=[0.0, 300.0], freq_min=1e-3)
    ref = phn.thermal_displacement_matrices.thermal_displacement_matrices
    r = si.thermal_displacements([0.0, 300.0], q_mesh=6, check_mesh=False)
    assert np.allclose(r["U_A2"], np.real(ref), rtol=2e-4, atol=1e-8)


@pytest.mark.slow
def test_phonon_cli_two_phonon_and_adp(tmp_path, monkeypatch):
    """phonon with two_phonon_dos and adp: files, JSON, and the half-mesh
    warning on a coarse mesh."""
    from test_cli_smoke import _ns

    from akitsushima.cli.cmd_phonon import cmd_phonon
    from akitsushima.io.poscar import write_poscar

    monkeypatch.chdir(tmp_path)
    lat, pos, types = _si_prim()
    write_poscar(str(tmp_path / "POSCAR"), lat, pos, types)
    cfg = yaml.safe_load(_DUMP_MAP["phonon"])
    ph = cfg["phonon"]
    for k in ("band_structure", "dos", "thermal", "free_energy", "debye_temperature"):
        ph.pop(k, None)
    ph.update(
        supercell=4,
        verbose=False,
        two_phonon_dos={"q_mesh": 4, "difference": True},
        adp={"q_mesh": 2, "temperatures": [300.0]},
    )
    (tmp_path / "p.yaml").write_text(yaml.safe_dump(cfg))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert cmd_phonon(_ns(tmp_path / "p.yaml")) == 0
    out = tmp_path / ph.get("output_dir", "phonon_output")
    d = np.loadtxt(out / "two_phonon_dos.dat")
    assert d.shape[1] == 5 and d[:, 1].max() > 0
    a = np.loadtxt(out / "adp.dat", usecols=(0, 1, 3, 4, 5, 9, 10))
    assert a.shape == (2, 7) and np.all(a[:, 2] > 0)
    j = json.loads((out / "phonon_results.json").read_text())
    assert j["adp"]["mesh_warning"] and j["adp"]["half_mesh"] == [1, 1, 1]
    assert "WARNING: U_iso changes" in buf.getvalue()
    assert j["two_phonon_dos"]["columns"] == [
        "total",
        "overtone",
        "combination",
        "difference",
    ]
    ph["adp"] = {"mesh": 4}
    (tmp_path / "p.yaml").write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="unknown keys"):
        with contextlib.redirect_stdout(io.StringIO()):
            cmd_phonon(_ns(tmp_path / "p.yaml"))
