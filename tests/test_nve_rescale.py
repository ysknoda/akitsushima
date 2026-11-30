"""ADR-0056: velocity rescaling during the equilibration of an NVE run."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from akitsushima.solvers.config_bridge import _build_force_fn_from_yaml
from akitsushima.solvers.molecular_dynamics import NVESimulation

# Tersoff Si(C) / T3 (PRB 38, 9902 (1988), lambda3 = 0), as the qha template
_SI = {
    "type": "Tersoff",
    "species": ["Si"],
    "params": {
        "A": 1830.8,
        "B": 471.18,
        "lambda1": 2.4799,
        "lambda2": 1.7322,
        "lambda3": 0.0,
        "beta": 1.1e-6,
        "n": 0.78734,
        "c": 100390.0,
        "d": 16.217,
        "h": -0.59825,
        "R": 2.85,
        "D": 0.15,
    },
}
_DIA = np.array(
    [
        [0, 0, 0],
        [0, 0.5, 0.5],
        [0.5, 0, 0.5],
        [0.5, 0.5, 0],
        [0.25, 0.25, 0.25],
        [0.25, 0.75, 0.75],
        [0.75, 0.25, 0.75],
        [0.75, 0.75, 0.25],
    ]
)


def _si64():
    cells = np.array([[i, j, k] for i in range(2) for j in range(2) for k in range(2)])
    lat_u = np.eye(3) * 5.432
    cart = (_DIA[None] + cells[:, None]).reshape(-1, 3) @ lat_u
    return lat_u * 2, cart, ["Si"] * len(cart)


def _run(tmp_path, tag, seed=5, **kw):
    fn, r_cut, _, _ = _build_force_fn_from_yaml(_SI)
    lat, pos, types = _si64()
    sim = NVESimulation(
        lat,
        pos,
        types,
        force_fn=fn,
        r_cut=r_cut,
        timestep=1.0,
        temperature=300.0,
        traj_every=10**6,
        thermo_every=10**6,
        output_dir=str(tmp_path / tag),
        seed=seed,
        verbose=False,
        **kw,
    )
    return sim.run()


@pytest.mark.slow
def test_nve_from_a_minimum_starts_production_at_the_target(tmp_path):
    """From the perfect crystal, equipartition halves T (~150 K) without
    rescaling.  With velocity_rescale_steps = equil_steps the production T is
    set by the potential energy at the release, which still carries the
    coherent oscillation of the start (64 atoms, weakly anharmonic: measured
    247-321 K over seeds), so the mean of three seeds is tested."""
    plain = _run(tmp_path, "plain", n_steps=1000, equil_steps=500)
    assert plain["T_mean"] < 200.0
    t = []
    for seed in (5, 6, 7):
        r = _run(tmp_path, f"resc{seed}", n_steps=1000, equil_steps=500,
                 velocity_rescale_steps=500, seed=seed)
        assert r["T_mean"] > 200.0
        assert abs(r["e_tot_drift"]) < 0.064  # production only (re-referenced)
        t.append(r["T_mean"])
    assert np.mean(t) == pytest.approx(300.0, rel=0.15)


def test_nve_rescale_arguments_are_checked(tmp_path):
    fn, r_cut, _, _ = _build_force_fn_from_yaml(_SI)
    lat, pos, types = _si64()
    common = dict(
        force_fn=fn, r_cut=r_cut, n_steps=1, output_dir=str(tmp_path), verbose=False
    )
    with pytest.raises(ValueError, match="velocity_rescale_steps must be >= 0"):
        NVESimulation(lat, pos, types, velocity_rescale_steps=-1, **common)
    with pytest.raises(ValueError, match="must be > 0"):
        NVESimulation(
            lat,
            pos,
            types,
            velocity_rescale_steps=5,
            temperature=0.0,
            equil_steps=5,
            **common,
        )
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        sim = NVESimulation(
            lat, pos, types, velocity_rescale_steps=5, equil_steps=2, **common
        )
        sim.run()
    assert any("exceeds equil_steps" in str(x.message) for x in w)
    assert sim._ck_settings()["velocity_rescale_steps"] == 5
