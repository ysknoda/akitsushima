"""CLI entry point: argument parsing and sub-command dispatch."""
import argparse

from ..fitting import registry
from ..fitting.driver import LOCAL_METHOD_OPTIONS
from .cmd_active import cmd_active
from .cmd_anneal import cmd_anneal
from .cmd_build import cmd_build
from .cmd_dataset import cmd_dataset
from .cmd_dielectric import cmd_dielectric
from .cmd_elastic import cmd_elastic
from .cmd_esm import cmd_esm
from .cmd_fit import cmd_fit
from .cmd_gcmc import cmd_gcmc
from .cmd_gruneisen import cmd_gruneisen
from .cmd_kappa import cmd_kappa
from .cmd_md import cmd_md
from .cmd_mdspec import cmd_mdspec
from .cmd_mlip import cmd_mlip
from .cmd_neb import cmd_neb
from .cmd_nemd import cmd_nemd
from .cmd_bte import cmd_bte
from .cmd_osmc import cmd_osmc
from .cmd_phonon import cmd_phonon
from .cmd_piezo import cmd_piezo
from .cmd_qha import cmd_qha
from .cmd_raman import cmd_raman
from .cmd_relax import cmd_relax
from .cmd_tsa import cmd_tsa
from .templates import _DUMP_MAP

__all__ = ["build_parser", "main"]

# Bug-fix note (F1, consolidation): the original also dispatched a
# separate "fitpot" sub-command here, backed by an implementation that
# never actually worked (see cmd_fit.py's module docstring for why) --
# removed per the project decision to fit every classical potential type
# (LJ/Morse/BornMayer/Buckingham/SW/Tersoff) through this single "fit"
# command instead of two overlapping, confusingly-similar ones.
_DISPATCH = {
    "relax":   cmd_relax,
    "md":      cmd_md,
    "mdspec":  cmd_mdspec,
    "gcmc":    cmd_gcmc,
    "neb":     cmd_neb,
    "tsa":     cmd_tsa,
    "osmc":    cmd_osmc,
    "esm":     cmd_esm,
    "phonon":  cmd_phonon,
    "kappa":   cmd_kappa,
    "elastic": cmd_elastic,
    "gruneisen": cmd_gruneisen,
    "qha":     cmd_qha,
    "dielectric": cmd_dielectric,
    "raman":   cmd_raman,
    "piezo":   cmd_piezo,
    "nemd":    cmd_nemd,
    "bte":     cmd_bte,
    "mlip":    cmd_mlip,
    "fit":     cmd_fit,
    "dataset": cmd_dataset,
    "anneal":  cmd_anneal,
    "build":   cmd_build,
    "active":  cmd_active,
}


def build_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="akitsushima",
        description=(
            "akitsushima  --  classical / ML force-field simulation toolkit\n\n"
            "All sub-commands read a single YAML input file (except 'fit',\n"
            "which reads a training CSV + JSON/YAML fitting config).\n"
            "Generate a YAML template with:  akitsushima --dump-default <task>\n\n"
            "Tasks\n"
            "-----\n"
            "  relax     Geometry optimisation  (FIRE / L-BFGS / SD)\n"
            "  md        Molecular dynamics     (NVT / NVE / NPT)\n"
            "  gcmc      Grand-Canonical MD     (muVT)\n"
            "  neb       Climbing-Image NEB transition-state search\n"
            "  tsa       Transition State Analysis (Hessian / IRC / TST rate)\n"
            "  osmc      CFCMC grand-canonical MC/MD (fractional atom)\n"
            "  esm       Effective Screening Medium\n"
            "  phonon    Phonon band structure, DOS, Debye T, free energy\n"
            "  kappa     Thermal conductivity (Green-Kubo + Slack-Debye)\n"
            "  elastic   Elastic tensor, B/G/E/nu (Voigt/Reuss/Hill), Debye T\n"
            "  gruneisen Mode Grueneisen parameters (+-dV force constants)\n"
            "  qha       Quasi-harmonic thermal expansion, B(T), Cp\n"
            "  dielectric Static dielectric tensor, LO-TO, IR modes (Born charges)\n"
            "  raman     Raman spectra: activity, polarisation geometries, powder\n"
            "  mdspec    MD spectra: permittivity eps(omega) from M(t) (FDT), optics\n"
            "  piezo     Relaxed-ion piezoelectric e, d and coupling k\n"
            "  nemd      Non-equilibrium MD: T profile, local heat flux, Kapitza\n"
            "  bte       Lattice thermal conductivity from fc3 (RTA, phonon BTE)\n"
            "  mlip      Fit a machine-learning potential (ELM/QELM/NN/linear)\n"
            "  fit       Fit a classical potential "
            "(LJ/Morse/BornMayer/Buckingham/SW/Tersoff)\n"
            "  dataset   Training set (fit / mlip layout) from VASP runs\n\n"
            "Examples\n"
            "--------\n"
            "  akitsushima --dump-default nvt    > md_nvt.yaml\n"
            "  akitsushima md     md_nvt.yaml\n"
            "  akitsushima --dump-default relax  > relax.yaml\n"
            "  akitsushima relax  relax.yaml\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    root.add_argument(
        "--dump-default", metavar="TASK",
        help=("Print a default YAML template for TASK and exit.\n"
              "TASK: relax | md | nvt | nve | npt | gcmc | neb | tsa | osmc"
              " | esm | phonon | kappa | elastic | gruneisen | qha | dielectric | raman | mdspec | piezo | mlip | dataset | anneal | build | active"))
    root.add_argument("--version", action="store_true",
                      help="Print version and exit.")

    sub = root.add_subparsers(dest="command", metavar="COMMAND")

    def _add(name, help_):
        p = sub.add_parser(name, help=help_)
        p.add_argument("yaml", metavar="INPUT.yaml")
        p.add_argument("--quiet", "-q", action="store_true")
        return p

    _add("relax",  "Geometry optimisation (FIRE / L-BFGS / SD)")
    _add("md",     "Molecular dynamics (NVT / NVE / NPT)")
    _add("gcmc",   "Grand-Canonical Monte Carlo MD (muVT)")
    _add("neb",    "Climbing-Image NEB transition-state search")
    _add("tsa",    "Transition State Analysis (Hessian / IRC / TST rate)")
    _add("osmc",   "CFCMC grand-canonical MC/MD (fractional atom)")
    _add("esm",    "Effective Screening Medium")
    _add("phonon", "Phonon band structure, DOS, Debye temperature, free energy")
    _add("kappa",  "Thermal conductivity (Green-Kubo + optional Slack-Debye)")
    _add("elastic", "Elastic tensor, polycrystalline moduli, Debye temperature")
    _add("gruneisen", "Mode Grueneisen parameters from +-dV force constants")
    _add("qha",    "Quasi-harmonic thermal expansion, bulk modulus, Cp")
    _add("dielectric", "Static dielectric tensor, LO-TO splitting, IR modes")
    _add("raman",  "Raman spectra in the harmonic approximation (ADR-0049)")
    p_mds = sub.add_parser(
        "mdspec", help="Spectra from MD trajectories: eps(omega), VDOS, SED, Raman (ADR-0051)")
    p_mds.add_argument("yaml", metavar="INPUT.yaml", nargs="?",
                       help="mdspec input (not with --raman-shift)")
    p_mds.add_argument("--quiet", "-q", action="store_true")
    p_mds.add_argument("--raman-shift", nargs="+", metavar="RESULTS.json",
                       help="collect the raman entries of mdspec results at several "
                            "temperatures: f0(T), FWHM(T) and their fits (ADR-0057)")
    p_mds.add_argument("--out", default="raman_shift",
                       help="with --raman-shift: output directory (default raman_shift)")
    p_mds.add_argument("--prefix", default="raman_shift",
                       help="with --raman-shift: output file prefix")
    p_mds.add_argument("--check", action="store_true",
                       help="diagnose the runs (equilibration, drift, statistics); "
                            "exit 1 if any item is WARN")
    p_mds.add_argument("--energy", nargs="+", metavar="FILE",
                       help="with --check: OSZICAR or thermo.log files for the energy drift")
    p_mds.add_argument("--target", type=float, default=0.02,
                       help="with --check: target relative error of eps_s (default 0.02)")
    p_mds.add_argument("--convert-nozuchi", action="store_true",
                       help="print the akitsushima YAML of a nozuchi input file and exit")
    _add("piezo",  "Relaxed-ion piezoelectric tensors e, d and coupling k")
    _add("nemd",   "Non-equilibrium MD with Langevin heat baths (kappa, Kapitza)")
    _add("bte",    "Lattice thermal conductivity from third-order force constants (RTA)")
    p_mlip = _add("mlip", "Fit a machine-learning potential (ELM/QELM/NN/linear)")
    p_mlip.add_argument("--no-check-laws", action="store_true",
                        help="skip the law check of the fitted model (mlip.check_laws: "
                             "false; ADR-0077 a3)")
    _add("dataset", "Training set (fit / mlip layout) from VASP vasprun.xml / OUTCAR")
    _add("anneal", "Global structure search: MD-quench annealing or basin hopping")
    _add("build",  "Build a structure: bulk / supercell / alloy / vacancy / slab (ADR-0035)")
    _add("active", "Active learning driven by the ensemble uncertainty (ADR-0037)")

    p_fit = sub.add_parser(
        "fit", help="Fit a classical potential "
                    "(LJ/Morse/BornMayer/Buckingham/SW/Tersoff)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        # Listed from the table fit_potential itself enforces, so the help
        # cannot drift from what is accepted.
        epilog=("optimisation (config file keys):\n"
                "  use_de: true|false         global Differential Evolution first\n"
                "                             (de_maxiter, de_popsize); --write-config\n"
                "                             templates set true for sw only\n"
                "  local_method: NAME         bounded local refinement, always run:\n"
                "                             " + ", ".join(LOCAL_METHOD_OPTIONS) + "\n"
                "                             (default Nelder-Mead; case-insensitive)\n"
                "  BFGS, CG, Newton-CG, trust-*, dogleg and Powell are refused: they\n"
                "  ignore bounds, need an analytic gradient (fit supplies none), or\n"
                "  (Powell, with bounds) returned worse points than they had found."))
    # Bug-fix note (F3): the original restricted --potential to
    # choices=["buckingham"] at the argparse level, rejecting
    # lj/morse/bornmayer/sw/tersoff before cmd_fit ever ran, even though
    # _build_param_set has always supported all six.
    #
    # Consolidation note (Phase 1, potential registry): choices are now
    # derived from fitting.registry.names() instead of a hardcoded list,
    # so a newly-registered potential (see registry.py's module
    # docstring) automatically appears here with no parser.py edit.
    p_fit.add_argument("--potential",    "-p", default=None,
                        choices=registry.names())
    p_fit.add_argument("--config",       "-c", metavar="FILE")
    p_fit.add_argument("--write-config",       metavar="FILE")
    p_fit.add_argument("--template",           metavar="NAME",
                        help="with --write-config: a named variant of the "
                             "potential's template (tersoff: records, "
                             "tersoff1989)")
    p_fit.add_argument("--training-csv", "-d", metavar="CSV")
    p_fit.add_argument("--output-dir",   "-o", metavar="DIR")
    p_fit.add_argument("--r-cut",        type=float, metavar="A")
    p_fit.add_argument("--r0",           type=float, metavar="A")
    p_fit.add_argument("--eps0",         type=float, metavar="STRAIN")
    p_fit.add_argument("--use-de",       action="store_true",
                        help="run Differential Evolution before the local "
                             "refinement (same as use_de: true)")
    p_fit.add_argument("--no-forces",    action="store_true")
    p_fit.add_argument("--no-stress",    action="store_true")
    p_fit.add_argument("--no-check-laws", action="store_true",
                        help="skip the law check of the fitted potential "
                             "(check_laws: false; ADR-0077 a3)")
    p_fit.add_argument("--quiet", "-q",  action="store_true")

    return root


def main() -> int:
    parser = build_parser()
    args   = parser.parse_args()

    if getattr(args, "version", False):
        from .. import __version__
        print(f"akitsushima {__version__}")
        return 0

    if getattr(args, "dump_default", None):
        key  = args.dump_default.lower()
        tmpl = _DUMP_MAP.get(key)
        if tmpl is None:
            print(f"ERROR: Unknown task '{key}'. "
                  f"Choose from: {list(_DUMP_MAP)}")
            return 1
        print(tmpl, end="")
        return 0

    if not args.command:
        parser.print_help()
        return 0

    handler = _DISPATCH.get(args.command)
    if handler is None:
        print(f"ERROR: Unknown command '{args.command}'.")
        return 1
    try:
        return handler(args)
    except ValueError as exc:
        # Configuration errors raised past the command's own checks (e.g.
        # an MLIP a solver cannot use, ADR-0007) end as a message, not a
        # traceback.
        print(f"ERROR: {exc}")
        return 1
