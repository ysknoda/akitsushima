"""a3: declared laws per fit (ADR-0077 decision 3).

- ``host_cell`` repeats a structure until it and its sheared copy host the
  cutoff (the laws need both);
- ``laws_report`` declares every law and checks it; a law declared exact
  that fails is listed in ``violated_exact`` (the a3 metric, must be 0);
- ``fit`` and ``mlip`` write the block into fitted_potential.json /
  mlip_summary.json, exit with status 2 on an exact violation (the model
  is kept), and skip it with ``--no-check-laws`` / ``check_laws: false``;
- a Delta model names its baseline and its learned part.
"""

import json

import numpy as np
import pytest
from conftest import fcc_al_dict, randomly_perturbed

from akitsushima.symmetry import laws


def _lj_fn(r_cut=6.0):
    from akitsushima.engine import LennardJonesPotential, PotentialEngine

    eng = PotentialEngine().add(
        LennardJonesPotential(
            {frozenset({"Al"}): {"epsilon": 0.4, "sigma": 2.5}}, r_cut=r_cut, shift=True
        )
    )
    return eng.compute


def test_host_cell_hosts_the_cutoff_in_both_cells():
    """fcc Al (4 atoms, a = 4.05 A), r_cut 6 A: widths > 12 A in the cell
    and in SHEAR @ cell, whose a2 width is n1 n2 a / sqrt(n1^2 + n2^2)."""
    d = fcc_al_dict()
    lat, pos, types = laws.host_cell(d["lattice"], d["positions"], d["atom_types"], 6.0)
    assert laws.widths(lat).min() > 12.0
    assert laws.widths(laws.SHEAR @ lat).min() > 12.0
    # n = (5, 5, 3): 5 * 4.05 / sqrt(2) = 14.3 A, 3 * 4.05 = 12.15 A
    assert len(types) == 4 * 5 * 5 * 3
    # a cell that already hosts it is returned as it is
    lat2, pos2, _ = laws.host_cell(lat, pos, types, 6.0)
    assert len(pos2) == len(pos) and np.allclose(lat2, lat)


def test_report_of_an_exact_force_field_is_clean_and_json():
    d = randomly_perturbed(fcc_al_dict(), magnitude=0.05, seed=1)
    lawset = laws.declare(cutoffs=[6.0])
    rep = laws.laws_report(_lj_fn(), [d], lawset)
    assert rep["violated_exact"] == [] and rep["violated_approximate"] == []
    assert all(rep["declared"][law]["passed"] for law in laws.LAWS)
    assert rep["structure_atoms"] == 300 and rep["seconds"] > 0
    json.dumps(rep)
    assert any("ok" in line for line in laws.format_report(rep))


def test_a_broken_force_field_is_reported():
    """E depends on absolute x (a position-dependent field), forces its
    exact derivative: translation and re-wrapping must fail, the finite
    differences must pass."""
    base = _lj_fn()

    def broken(lat, pos, types):
        E, F, S = base(lat, pos, types)
        F = F.copy()
        F[:, 0] -= 0.01
        return E + 0.01 * pos[:, 0].sum(), F, S

    d = randomly_perturbed(fcc_al_dict(), magnitude=0.05, seed=1)
    rep = laws.laws_report(broken, [d], laws.declare(cutoffs=[6.0]))
    assert {"translate", "rewrap", "sequence"} <= set(rep["violated_exact"])
    assert rep["declared"]["fd_forces"]["passed"]
    assert rep["declared"]["permute"]["passed"]


def test_declared_without_a_check():
    rep = laws.laws_report(
        None, [], laws.declare(coulomb="pppm", cutoffs=[5.0]), check=False
    )
    assert rep["checked"] is False and "seconds" not in rep
    assert rep["declared"]["cutoff"]["status"] == laws.NOT_APPLICABLE
    assert rep["declared"]["fd_forces"]["reason"] == laws.PPPM_FORCES
    assert "passed" not in rep["declared"]["translate"]


def test_mlip_coulomb_delta_declares_long_range_and_names_the_split():
    """ADR-0075 model: the point-charge baseline is long-ranged (cutoff and
    additivity not applicable); pppm at run time makes the rest approximate."""
    from test_mlip_coulomb_delta import CH, RC, _acsf, _data

    from akitsushima.fitting.mlip_engine import MLIPForceField
    from akitsushima.fitting.models.atomic import AtomicELMModel
    from akitsushima.fitting.physics import coulomb_baseline

    m = AtomicELMModel(
        n_hidden=20,
        reg=1e-6,
        verbose=False,
        baseline=coulomb_baseline(["Mg", "O"], CH, 0.5, RC),
    ).fit(_data(4, 0), _acsf())
    ls = MLIPForceField(m).declared_laws()
    assert ls.laws["cutoff"].status == ls.laws["additive"].status == laws.NOT_APPLICABLE
    assert ls.laws["translate"].status == laws.EXACT
    delta = ls.notes["delta"]
    assert delta["baseline"]["coulomb"]["method"] == "ewald"
    assert delta["baseline"]["coulomb"]["charges"] == CH
    # species by atomic number (O 8, Mg 12)
    assert delta["learned"]["r_cut"] == RC and delta["learned"]["species"] == [
        "O",
        "Mg",
    ]
    ls_p = MLIPForceField(m, coulomb_method="pppm").declared_laws()
    assert ls_p.laws["translate"].status == laws.APPROXIMATE
    assert ls_p.notes["delta"]["baseline"]["coulomb"]["method"] == "pppm"


# ------------------------------------------------------------------ CLI
def _fit_args(csv, out, **kw):
    import argparse

    a = dict(
        potential="lj",
        config=None,
        write_config=None,
        training_csv=str(csv),
        output_dir=str(out),
        r_cut=None,
        r0=None,
        eps0=None,
        use_de=False,
        no_forces=False,
        no_stress=False,
        quiet=True,
        no_check_laws=False,
    )
    a.update(kw)
    return argparse.Namespace(**a)


@pytest.mark.slow
def test_cli_fit_writes_the_laws_block_and_exit_status(
    tmp_path, monkeypatch, small_cell_ok
):
    from test_cli_smoke import _write_lj_training_set

    from akitsushima.cli.cmd_fit import cmd_fit

    csv = _write_lj_training_set(tmp_path)
    assert cmd_fit(_fit_args(csv, tmp_path / "a")) == 0
    fitted = json.loads((tmp_path / "a" / "fitted_potential.json").read_text())
    block = fitted["laws"]
    assert block["potential"] == "lj" and block["violated_exact"] == []
    assert all(block["declared"][law]["passed"] for law in laws.LAWS)

    assert cmd_fit(_fit_args(csv, tmp_path / "b", no_check_laws=True)) == 0
    assert "laws" not in json.loads(
        (tmp_path / "b" / "fitted_potential.json").read_text()
    )

    def fail(fn, law, structure, lawset, seed=0):
        return laws.LawResult(law, laws.EXACT, law != "translate", 2.0, "forced")

    monkeypatch.setattr(laws, "check_law", fail)
    assert cmd_fit(_fit_args(csv, tmp_path / "c")) == 2
    fitted = json.loads((tmp_path / "c" / "fitted_potential.json").read_text())
    assert fitted["laws"]["violated_exact"] == ["translate"]


@pytest.mark.slow
def test_cli_mlip_delta_model_reports_laws_and_split(tmp_path, monkeypatch):
    import yaml
    from test_cli_smoke import _ns
    from test_mlip_chain_rule import _sw_si_structures
    from test_mlip_physics import _write_layout_b

    from akitsushima.cli.parser import _DISPATCH

    monkeypatch.chdir(tmp_path)
    _write_layout_b(tmp_path / "train", _sw_si_structures(12, 1))
    ml = {
        "output_dir": "out",
        "form": "atom_centred",
        "model": "qelm",
        "descriptor": {
            "type": "acsf",
            "r_cut": 3.771,
            "g2": {"eta": [4.0], "rs": [2.2, 2.6, 3.0]},
            "g5": {"eta": [0.05], "zeta": [1, 3, 5], "lambda": [-1, 1]},
        },
        "r0": 0.1,
        "eps0": 0.01,
        "n_hidden": 16,
        "baseline": {"type": "zbl", "r_inner": 1.0, "r_outer": 2.0},
    }
    doc = {
        "structure": {"training_csv": "train/structures.csv"},
        "potential": {"species": ["Si"]},
        "mlip": ml,
    }
    (tmp_path / "mlip.yaml").write_text(yaml.safe_dump(doc))
    assert _DISPATCH["mlip"](_ns(tmp_path / "mlip.yaml")) == 0
    block = json.loads((tmp_path / "out" / "mlip_summary.json").read_text())["laws"]
    assert block["violated_exact"] == [] and block["model"] == "AtomicQELMModel"
    assert block["cutoffs"] == [2.0, 3.771]
    assert block["delta"]["baseline"]["terms"][0]["type"] == "zbl"
    assert block["delta"]["learned"]["descriptor"] == "acsf"

    ml["check_laws"] = False
    ml["output_dir"] = "out2"
    (tmp_path / "mlip.yaml").write_text(yaml.safe_dump(doc))
    assert _DISPATCH["mlip"](_ns(tmp_path / "mlip.yaml")) == 0
    assert "laws" not in json.loads(
        (tmp_path / "out2" / "mlip_summary.json").read_text()
    )
