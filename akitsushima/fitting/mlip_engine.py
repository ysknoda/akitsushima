"""A trained MLIP as a solver force function (ADR-0004 decision 6;
every solver: ADR-0007).

YAML::

    potential:
      type: MLIP
      model: path/to/model.npz      # or .pt for NNModel

The model file carries its descriptor configuration (in-package ACSF) and
element list, so nothing else is needed and the descriptor at inference is
the one used in training.  For a structure with N atoms, descriptor d and
its derivative rows X_F = -dd/dr, X_S = -(1/V) dd/dT, and a model
E/N = f(d)::

    E     = N f(d)
    F_j   = N X_F[j] . grad f(d)
    sigma = N X_S . grad f(d)          (compressive-positive, ADR-0001)

An atom-centred model (ADR-0005; the file records ``atom_centred``) is
evaluated as E = sum_i eps_s(i)(G_i) from the per-atom ACSF vectors, with
forces and stress contracted from their Jacobians.
"""

import os
import threading

import numpy as np

from .descriptors import descriptor_from_config

__all__ = ["MLIPForceField", "load_mlip_model"]


def load_mlip_model(path: str):
    """Load an ELM / QELM / NN / linear model file by content."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"MLIP model file not found: '{path}'")
    if path.endswith(".pt"):
        from ..utils.optional_torch import torch

        if torch.load(path, map_location="cpu", weights_only=False).get(
            "atom_centred", False
        ):
            from .models.atomic_nn import AtomicNNModel

            return AtomicNNModel.load(path)
        from .models.nn import NNModel

        return NNModel.load(path)
    with np.load(path) as z:
        keys = set(z.files)
        cls = str(z["model_class"]) if "model_class" in keys else ""
    if cls in ("AtomicELMModel", "AtomicQELMModel", "AtomicLinearModel"):
        from .models import atomic

        return getattr(atomic, cls).load(path)
    if cls == "AtomicELMEnsemble":  # ADR-0033
        from .models.ensemble import AtomicELMEnsemble

        return AtomicELMEnsemble.load(path)
    if "model_str" in keys:
        raise ValueError(
            f"'{path}' is a LightGBM model file; LightGBM was removed from "
            f"akitsushima (ADR-0012: trees give no conservative force).")
    if cls == "LinearModel":
        from .models.linear import LinearModel

        return LinearModel.load(path)
    if cls == "QuantizedELMModel":
        from .models.quantized_elm import QuantizedELMModel

        return QuantizedELMModel.load(path)
    from .models.elm import ELMModel

    return ELMModel.load(path)


class MLIPForceField:
    """
    Force function ``fn(lattice, positions, atom_types, neigh_list=None)
    -> (energy, forces, stress)`` around a chain-rule / linear model
    trained on in-package descriptors.
    """

    uses_neighbour_list = False  # own ACSF neighbour search (ADR-0024)

    kind = "mlip"

    def __init__(self, model, coulomb_method=None, esm=None, charges=None):
        name = type(model).__name__
        if getattr(model, "row_independent", True):
            raise ValueError(
                f"MLIP engine: this {name} was trained row-independently "
                f"(row_independent=True, or a file written before 0.2.0a3). "
                f"Its force rows are not derivatives of its energy, so it is "
                f"not a force field.  Retrain with the chain rule "
                f"(the default)."
            )
        if not getattr(model, "descriptor_config", ""):
            raise ValueError(
                f"MLIP engine: this {name} was trained on descriptors from an "
                f"external CSV; akitsushima cannot recompute them for a new "
                f"structure.  Train on in-package descriptors (mlip: "
                f"descriptor: ...) to use it as an engine "
                f"(external descriptors at inference: docs/adr/0010 item 9)."
            )
        self.model = model
        # ensemble (ADR-0033): the mean is the force field; the members'
        # spread of the last call is kept per thread for uncertainty()
        self.is_ensemble = hasattr(model, "member_energies_and_gradients")
        self._last = threading.local()
        self.descriptor = descriptor_from_config(model.descriptor_config)
        self.r_cut = float(self.descriptor.r_cut)
        self.atom_centred = bool(getattr(model, "atom_centred", False))
        from .physics import physics_from_config

        # fixed pair baseline added to the learned part (ADR-0014)
        self.baseline = physics_from_config(
            getattr(model, "physics_config", ""))[0]
        if self.baseline is not None and self.baseline.r_max > self.r_cut:
            raise ValueError(
                f"MLIP engine: the baseline's r_outer ({self.baseline.r_max} "
                f"A) exceeds the descriptor cutoff ({self.r_cut} A).")
        self._set_coulomb(coulomb_method, esm, charges)

    # -- fixed-charge Coulomb (ADR-0075) ---------------------------------
    def _set_coulomb(self, coulomb_method, esm, charges):
        """The point-charge term of a Delta-learned model, under the run's
        boundary conditions: ewald (default, the training data's) | pppm |
        esm.  A model trained on total energies takes none (ADR-0008 /
        ADR-0010 Q21)."""
        cb = self.baseline.coulomb if self.baseline is not None else None
        self.coulomb, self.esm, self.charges, self._esm_obj = None, None, None, None
        if cb is None:
            if coulomb_method or esm or charges:
                raise ValueError(
                    "MLIP engine: this model was trained on total energies, which "
                    "already contain the electrostatics; it takes no coulomb_method "
                    "/ charges / esm (ADR-0008).  A model trained with "
                    "mlip.coulomb_baseline (fixed charges, Delta-learned; ADR-0075) "
                    "takes them.")
            return
        if not self.atom_centred:
            raise ValueError("MLIP engine: a Coulomb baseline needs an atom-centred "
                             "model (ADR-0075 Q5).")
        if charges is not None:
            given = {str(k): float(v) for k, v in dict(charges).items()}
            want = cb["charges"]
            if any(abs(given.get(k, np.nan) - v) > 1e-12 for k, v in want.items()) or (
                    set(given) - set(want)):
                raise ValueError(
                    f"MLIP engine: charges {given} differ from the model's {want}; "
                    "the charges are part of the model (ADR-0075 Q10).")
        method = str(coulomb_method or "ewald").lower()
        if method not in ("ewald", "pppm", "esm"):
            raise ValueError(f"MLIP engine: coulomb_method must be ewald | pppm | esm, "
                             f"got {coulomb_method!r}.")
        if esm and method != "esm":
            raise ValueError("MLIP engine: esm settings given but coulomb_method is "
                             f"{method}.")
        self.coulomb = method
        self.charges = dict(cb["charges"])
        if method == "esm":
            from ..engine.potential_engine import make_esm_coulomb

            self.esm = dict(esm or {})
            self._esm_obj = make_esm_coulomb(self.esm)

    def _point_coulomb(self, lattice, positions, atom_types, need_stress=True):
        from ..engine.potential_engine import coulomb_term

        q = self.baseline.charges_of(atom_types)
        return coulomb_term(np.asarray(lattice, float), np.asarray(positions, float),
                            list(atom_types), q, r_cut=self.baseline.coulomb["r_cut"],
                            coulomb_method=self.coulomb, esm=self._esm_obj,
                            need_stress=need_stress)

    @classmethod
    def from_file(cls, path: str, **coulomb) -> "MLIPForceField":
        """``coulomb``: coulomb_method / esm / charges for a model with a
        Coulomb baseline (ADR-0075)."""
        return cls(load_mlip_model(path), **coulomb)

    @property
    def species(self) -> list:
        """Elements the model was trained on."""
        return list(self.descriptor.species)

    @property
    def per_atom_energy(self) -> bool:
        """True when the model is a sum of site energies (atom-centred):
        it then supports a changing atom count (gcmc) and the exact heat
        flux (kappa).  A tabular model's E = N f(d) has no site split."""
        return self.atom_centred

    def site_terms(self, lattice, positions, atom_types):
        """Per-atom energies and per-neighbour gradients (ADR-0007)."""
        if not self.atom_centred:
            raise ValueError(
                "MLIP engine: a tabular model (E = N f(d) of a structure "
                "descriptor) has no per-atom energies; the exact heat flux "
                "and a changing atom count need an atom-centred model "
                "(mlip.form: atom_centred).")
        if self.coulomb is not None:
            raise ValueError(
                "MLIP engine: a model with a Coulomb baseline has no local site "
                "terms (the point-charge sum is long-ranged); the heat flux and "
                "gcmc with it are not supported yet (ADR-0075 Q7).")
        from ..engine.site_terms import SiteTerms
        J = self.descriptor.atomic_jacobian(lattice, positions, atom_types)
        eps, g = self.model.atomic_energy_and_gradient(J.G, J.sp)
        centre = J.centre
        dUdv = np.einsum("mak,mk->ma", J.dGdv, g[centre])
        if self.baseline is not None:
            *_, e_b, d_b = self.baseline.from_entries(
                J.sp, centre, J.nbj, J.vec, J.volume)
            eps, dUdv = eps + e_b, dUdv + d_b
        return SiteTerms(np.asarray(eps, float), centre, J.nbj.astype(np.int64),
                         np.asarray(J.vec, float), dUdv)

    # -- declared laws (ADR-0077 a3) -------------------------------------
    def declared_laws(self):
        """The laws this force field declares (``symmetry.laws.LawSet``),
        from the model class's ``law_traits``, the run's Coulomb method
        and its cutoffs (descriptor r_cut, baseline r_outer)."""
        from ..symmetry.laws import declare

        traits = dict(getattr(self.model, "law_traits", {}))
        if getattr(self.model, "use_float32", False):
            traits["float32"] = True
        cutoffs = [self.r_cut]
        if self.baseline is not None and self.baseline.terms:
            cutoffs.append(self.baseline.r_max)
        ls = declare(coulomb=self.coulomb, cutoffs=cutoffs, **traits)
        ls.notes["model"] = type(self.model).__name__
        delta = self.delta_split()
        if delta is not None:
            ls.notes["delta"] = delta
        return ls

    def delta_split(self):
        """Which interaction sits in the fixed baseline and which in the
        learned part of a Delta model (None without a baseline)."""
        if self.baseline is None:
            return None
        b = self.baseline
        base = {"terms": [
            {k: v for k, v in t.items() if k in ("type", "r_inner", "r_outer", "sigma")}
            for t in b.terms]}
        if b.terms:
            base["r_outer"] = b.r_max
        if b.coulomb is not None:
            base["coulomb"] = {"charges": b.coulomb["charges"],
                               "sigma_q": b.coulomb["sigma_q"], "method": self.coulomb}
        d = self.descriptor
        learned = {"descriptor": "acsf", "r_cut": self.r_cut, "species": list(d.species)}
        n = getattr(d, "n_features", None)
        if n:
            learned["n_features"] = int(n)
        return {"baseline": base, "learned": learned}

    def uncertainty(self):
        """Spread of the ensemble members at this thread's last call:
        {"sigma_E": eV/atom, "sigma_F_max": eV/A, "sigma_S": GPa}, or
        None for a single model or before the first call (ADR-0033)."""
        state = getattr(self._last, "state", None)
        if not self.is_ensemble or state is None:
            return None
        return _ensemble_spread(*state)

    def __call__(self, lattice, positions, atom_types, neigh_list=None):
        if self.atom_centred:
            if self.is_ensemble:
                self._last.state = None  # drop the previous Jacobian first
            J = self.descriptor.atomic_jacobian(lattice, positions, atom_types)
            if self.is_ensemble:
                eps_m, g_m = self.model.member_energies_and_gradients(J.G, J.sp)
                eps, g = eps_m.mean(axis=0), g_m.mean(axis=0)
                self._last.state = (J, eps_m, g_m)
            else:
                eps, g = self.model.atomic_energy_and_gradient(J.G, J.sp)
            forces, stress = J.forces_and_stress(g)
            energy = float(eps.sum())
            if self.baseline is not None:
                Eb, Fb, Sb, _, _ = self.baseline.from_entries(
                    J.sp, J.centre, J.nbj, J.vec, J.volume)
                energy, forces, stress = energy + Eb, forces + Fb, stress + Sb
            if self.coulomb is not None:
                Ec, Fc, Sc = self._point_coulomb(lattice, positions, atom_types)
                energy, forces, stress = energy + Ec, forces + Fc, stress + Sc
            return energy, forces, stress
        d, XF, XS = self.descriptor.structure_table(lattice, positions, atom_types)
        N = len(atom_types)
        f, g = self.model.energy_and_gradient(d)
        energy = N * f
        forces = N * (XF @ g)
        stress = N * (XS @ g)
        stress = 0.5 * (stress + stress.T)
        if self.baseline is not None:
            Eb, Fb, Sb = self.baseline.compute(lattice, positions, atom_types)
            energy, forces, stress = energy + Eb, forces + Fb, stress + Sb
        return float(energy), forces, stress


def _ensemble_spread(J, eps_m, g_m) -> dict:
    """sigma_E [eV/atom], sigma_F_max [eV/A], sigma_S [GPa] of the members
    (sample standard deviations, ddof = 1; ADR-0033 decision 5)."""
    from ..constants import EV_ANG3_TO_GPA

    n_atoms = eps_m.shape[1]
    e_m = eps_m.sum(axis=1) / n_atoms
    fs = [J.forces_and_stress(np.ascontiguousarray(g)) for g in g_m]
    F_m = np.array([f for f, _ in fs])
    S_m = np.array([s for _, s in fs])
    dev = F_m - F_m.mean(axis=0)
    per_atom = np.sqrt(np.sum(dev * dev, axis=(0, 2)) / (len(F_m) - 1))
    return {
        "sigma_E": float(np.std(e_m, ddof=1)),
        "sigma_F_max": float(per_atom.max()),
        "sigma_S": float(np.std(S_m, axis=0, ddof=1).max() * EV_ANG3_TO_GPA),
    }


def check_mlip_for_solver(force_fn, solver, *, need_site_energies=False,
                          species=(), refuse=None):
    """Refuse, at construction, an MLIP a solver cannot use (ADR-0007).

    No-op for any other force function.  ``refuse``: a reason this solver
    takes no MLIP at all.  ``need_site_energies``: the solver needs a sum of
    site energies (a changing atom count, or the exact heat flux), which a
    tabular model does not have.  ``species``: elements the solver will
    place, which must be among the model's.
    """
    if getattr(force_fn, "kind", None) != "mlip":
        return
    if refuse:
        raise ValueError(f"{solver}: an MLIP cannot drive it -- {refuse}")
    if need_site_energies and not getattr(force_fn, "per_atom_energy", False):
        raise ValueError(
            f"{solver}: needs a sum of per-atom energies (it changes the atom "
            f"count or needs the exact heat flux); this tabular MLIP (E = N "
            f"f(d) of a structure descriptor) has none.  Train an atom-centred "
            f"model (mlip.form: atom_centred).")
    missing = sorted(set(species) - set(force_fn.species))
    if missing:
        raise ValueError(
            f"{solver}: element(s) {missing} are not among the MLIP's "
            f"trained elements {force_fn.species}.")
