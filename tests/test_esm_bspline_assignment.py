"""ESM grid side (ADR-0072): the energy is a smooth function of the cell,
and the in-plane charge assignment."""

import contextlib
import io

import numpy as np
import pytest
from test_esm_paper_reference import mgo_slab

from akitsushima.engine.coulomb.esm import ESMCoulomb

pytestmark = pytest.mark.filterwarnings("ignore:ESM:UserWarning")


def _grid_side(lat, pos, q, bc="bc1", sigma=0.5, nxy=27, nz=300):
    """Energy and stress of ESMCoulomb without its real-space complement."""
    c = ESMCoulomb(bc, sigma, nxy, nz)
    with contextlib.redirect_stdout(io.StringIO()):
        E, F, S = c.compute(lat, pos, ["X"] * len(q), q)
    Er, Fr, Sr = c._real_space(lat, pos, q)
    return E - Er, F - Fr, S - Sr


@pytest.mark.parametrize("bc", ["bc1", "bc3"])
def test_stress_matches_a_small_strain_difference(bc):
    """|G| used to be rounded to 8 significant digits, so the energy moved
    in steps of ~2e-5 eV as the cell was strained: a strain difference with
    h = 1e-4 was off by 1.9e-5 eV/A^3 (|S| = 0.13)."""
    lat, pos, q = mgo_slab(n=3)
    _, _, S = _grid_side(lat, pos, q, bc)
    V = abs(np.linalg.det(lat))
    h = 1e-4
    for a in (0, 1):
        T = np.eye(3)
        T[a, a] += h
        ep = _grid_side(lat @ T, pos @ T, q, bc)[0]
        T[a, a] -= 2 * h
        em = _grid_side(lat @ T, pos @ T, q, bc)[0]
        assert S[a, a] == pytest.approx(-(ep - em) / (2 * h) / V, abs=1e-7)
