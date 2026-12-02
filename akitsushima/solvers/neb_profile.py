"""Energy profile, result record and rate estimate of a CI-NEB run.

Ported from yamatsumi (ADR-0062, ADR-0064): ``profile.py`` (path
coordinate, force along the path, Hermite spline, neb.dat),
``kinetics.py`` (Arrhenius estimate) and ``results.py`` / the result
builder of ``phases/common.py``.

The reaction coordinate s is the cumulative 3N-dimensional Cartesian
distance between adjacent (unwrapped) images [A].  The curve through the
image energies is a cubic Hermite spline whose slope at each image is
dE/ds = -F.tau, as in the VTST script nebspline.pl; neb.dat has the column
layout of nebbarrier.pl:

    image  distance  energy-relative-to-image-0  force-along-path  image

printed "%3i %12.6f %12.6f %12.6f %3i".  F.tau is the true force (frozen
components left out) projected on the NEB tangent at intermediate images
and on the one-sided direction to (from) the neighbour at the endpoints.
"""

import json
import math
import os
from collections.abc import Sequence
from datetime import datetime

import numpy as np

from ..constants import K_B

__all__ = [
    "EXIT_ERROR",
    "EXIT_OK",
    "EXIT_TS_FAILED",
    "EXIT_UNCONVERGED",
    "arrhenius_rate",
    "build_result",
    "endpoint_force_warnings",
    "exit_code",
    "forces_along_path",
    "format_result_text",
    "hermite_curve",
    "intermediate_minimum_warnings",
    "write_neb_dat",
    "write_result_files",
]

# Exit codes of `akitsushima neb` (yamatsumi ADR 0015).
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_UNCONVERGED = 2
EXIT_TS_FAILED = 3

RESULT_JSON = "neb_result.json"
RESULT_TXT = "neb_result.txt"
RESULT_FORMAT = 1
SPLINE_REPORT_TOL_EV = 1e-3  # yamatsumi phases/common.py

# TS verdicts (yamatsumi ADR 0017); the check itself comes with S3.
VERIFIED = "verified"
CONSISTENT_PARTIAL = "consistent_partial"
FAILED = "failed"
NOT_CHECKED = "not_checked"
_PASSED = {VERIFIED, CONSISTENT_PARTIAL}


# ---------------------------------------------------------------------- #
#  Profile                                                                #
# ---------------------------------------------------------------------- #


def path_coordinates(images: Sequence[np.ndarray]) -> np.ndarray:
    """Cumulative 3N-dimensional Cartesian distance of every image from
    image 0 [A] (unwrapped coordinates, plain differences)."""
    flat = [np.asarray(p, dtype=float).ravel() for p in images]
    steps = [0.0] + [
        float(np.linalg.norm(flat[i] - flat[i - 1])) for i in range(1, len(flat))
    ]
    return np.cumsum(steps)


def forces_along_path(
    images: Sequence[np.ndarray],
    true_forces: Sequence[np.ndarray],
    tangents: Sequence[np.ndarray],
    free_mask: np.ndarray | None = None,
) -> list[float]:
    """F.tau of every image [eV/A], endpoints included.

    *images* and *true_forces* cover the whole chain; *tangents* the
    intermediate images.  Same as yamatsumi ``forces_along_path``.
    """
    n = len(images)
    flat = [np.asarray(p, dtype=float).ravel() for p in images]
    mask = (
        np.ones(flat[0].shape)
        if free_mask is None
        else np.asarray(free_mask, dtype=float).ravel()
    )

    def unit(v):
        norm = np.linalg.norm(v)
        return v / norm if norm > 1e-15 else np.zeros_like(v)

    out = []
    for i, f in enumerate(true_forces):
        force = np.asarray(f, dtype=float).ravel() * mask
        if i == 0:
            tau = unit(flat[1] - flat[0])
        elif i == n - 1:
            tau = unit(flat[-1] - flat[-2])
        else:
            tau = np.asarray(tangents[i - 1], dtype=float).ravel()
        out.append(float(np.dot(force, tau)))
    return out


def hermite_curve(
    s: Sequence[float],
    e: Sequence[float],
    slope: Sequence[float],
    points_per_segment: int = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """Piecewise cubic Hermite interpolation through (s, e) with derivative
    *slope* at every node; zero-length segments are skipped.  Same as
    yamatsumi ``hermite_curve``."""
    xs: list[float] = []
    ys: list[float] = []
    t = np.linspace(0.0, 1.0, points_per_segment)
    h00 = 2 * t**3 - 3 * t**2 + 1
    h10 = t**3 - 2 * t**2 + t
    h01 = -2 * t**3 + 3 * t**2
    h11 = t**3 - t**2
    for i in range(len(s) - 1):
        h = s[i + 1] - s[i]
        if h <= 1e-12:
            continue
        seg_t = t if not xs else t[1:]
        k = slice(None) if not xs else slice(1, None)
        xs.extend(s[i] + h * seg_t)
        ys.extend(
            (h00 * e[i] + h10 * h * slope[i] + h01 * e[i + 1] + h11 * h * slope[i + 1])[
                k
            ]
        )
    return np.asarray(xs), np.asarray(ys)


def write_neb_dat(
    path: str, s: Sequence[float], e_rel: Sequence[float], f_along: Sequence[float]
) -> None:
    """neb.dat in the VTST nebbarrier.pl layout (no header).  The last
    column, yamatsumi's image directory name, is the image index here."""
    with open(path, "w") as fh:
        fh.writelines(
            f"{i:3d} {si:12.6f} {ei:12.6f} {fi:12.6f} {i:3d}\n"
            for i, (si, ei, fi) in enumerate(zip(s, e_rel, f_along))
        )


# ---------------------------------------------------------------------- #
#  Kinetics                                                               #
# ---------------------------------------------------------------------- #


def compute_barriers(energies: Sequence[float], ci_index: int) -> tuple[float, float]:
    """Forward and backward barriers [eV]; *ci_index* in the full chain."""
    return energies[ci_index] - energies[0], energies[ci_index] - energies[-1]


def arrhenius_rate(
    barrier_ev: float, temperature_k: float, attempt_freq_hz: float
) -> float:
    """k = nu exp(-Ea / kB T) [1/s]: an order-of-magnitude estimate from
    the barrier and an assumed attempt frequency, not transition-state
    theory.  Same as yamatsumi ``arrhenius_rate``."""
    if temperature_k <= 0.0:
        raise ValueError(
            f"arrhenius_rate: temperature must be positive (got {temperature_k})."
        )
    if attempt_freq_hz <= 0.0:
        raise ValueError(
            f"arrhenius_rate: attempt_freq must be positive (got {attempt_freq_hz})."
        )
    return attempt_freq_hz * math.exp(-barrier_ev / (K_B * temperature_k))


# ---------------------------------------------------------------------- #
#  Warnings                                                               #
# ---------------------------------------------------------------------- #


def intermediate_minimum_warnings(
    energies: Sequence[float], tol_mev: float
) -> list[str]:
    """An intermediate image lower than both neighbours by more than
    *tol_mev* (yamatsumi ``intermediate_minimum_warnings``)."""
    out = []
    for i in range(1, len(energies) - 1):
        depth = min(energies[i - 1], energies[i + 1]) - energies[i]
        if depth > tol_mev / 1000.0:
            out.append(
                f"Image {i} lies {depth * 1000:.1f} meV below both neighbours "
                f"(intermediate_min_tol {tol_mev:g} meV): the path has an intermediate "
                "minimum, and the barrier may belong to two separate steps."
            )
    return out


def endpoint_force_warnings(
    endpoint_forces: Sequence[np.ndarray], fmax: float, n_last: int
) -> list[str]:
    """An endpoint relaxed less tightly than ``fmax`` (largest component
    on its free components; yamatsumi uses the per-atom norm)."""
    out = []
    for idx, f in zip((0, n_last), endpoint_forces):
        fm = float(np.max(np.abs(f))) if np.size(f) else 0.0
        if fm > fmax:
            out.append(
                f"Endpoint image {idx} has max |F_alpha| = {fm:.4f} eV/A on its free "
                f"components, above fmax {fmax:g}: the path cannot be converged more "
                "tightly than its endpoints are relaxed."
            )
    return out


# ---------------------------------------------------------------------- #
#  Result record                                                          #
# ---------------------------------------------------------------------- #


def not_checked(reason: str, on_request: bool = False) -> dict:
    """TS-verification entry of a run without a check."""
    return dict(
        verdict=NOT_CHECKED,
        verification_skipped=True,
        skip_reason=reason,
        skipped_on_request=bool(on_request),
    )


def build_result(
    *,
    images: Sequence[np.ndarray],
    energies: Sequence[float],
    true_forces: Sequence[np.ndarray],
    tangents: Sequence[np.ndarray],
    free_mask: np.ndarray | None,
    ci_index: int,
    ci_active: bool,
    converged: bool,
    stop_reason: str,
    step: int,
    max_force_ci: float | None,
    max_force_path: float | None,
    fmax: float,
    fmax_path: float,
    geometry_file: str,
    ts_verification: dict,
    warnings: Sequence[str] = (),
    rate_estimate: str = "none",
    temperature: float = 300.0,
    attempt_freq: float = 1e13,
    rate: dict | None = None,
) -> dict:
    """The record written to neb_result.json / .txt.  *ci_index* counts
    the full chain (0 = initial endpoint), as yamatsumi's.  *rate* is a
    precomputed rate entry (HTST, ADR-0065); otherwise ``arrhenius`` is
    computed here."""
    energies = [float(e) for e in energies]
    fwd, bwd = compute_barriers(energies, ci_index)
    s = path_coordinates(images)
    f_along = forces_along_path(images, true_forces, tangents, free_mask)
    e_rel = [e - energies[0] for e in energies]
    xs, ys = hermite_curve(s, e_rel, [-f for f in f_along])
    spline_max = spline_at = None
    if len(ys):
        k = int(np.argmax(ys))
        spline_max, spline_at = float(ys[k]), float(xs[k])
    barriers = dict(
        forward_eV=fwd,
        backward_eV=bwd,
        spline_max_eV=spline_max,
        spline_max_distance=spline_at,
        spline_max_reported=(
            spline_max is not None and abs(spline_max - fwd) > SPLINE_REPORT_TOL_EV
        ),
    )
    if rate is None and rate_estimate == "arrhenius":
        rate = dict(
            model="arrhenius",
            rate_per_s=arrhenius_rate(fwd, temperature, attempt_freq),
            temperature_K=float(temperature),
            attempt_freq_Hz=float(attempt_freq),
        )
    rows = [
        dict(
            image=i,
            E_eV=e,
            dE_eV=e - energies[0],
            distance_Ang=float(s[i]),
            force_along_path=f_along[i],
        )
        for i, e in enumerate(energies)
    ]
    return dict(
        converged=bool(converged),
        stop_reason=stop_reason,
        convergence=dict(
            step=int(step),
            max_force_ci=max_force_ci,
            max_force_path=max_force_path,
            fmax=float(fmax),
            fmax_path=float(fmax_path),
            force_definition="max_component",
        ),
        geometry_file=geometry_file,
        ci_index=int(ci_index),
        ci_active=bool(ci_active),
        barriers=barriers,
        rate=rate,
        images=rows,
        warnings=list(warnings),
        ts_verification=dict(ts_verification),
    )


def exit_code(result: dict) -> int:
    """0 / 2 / 3 from a result record (errors exit 1 before one exists)."""
    if not result["converged"]:
        return EXIT_UNCONVERGED
    ts = result["ts_verification"]
    if ts["verdict"] in _PASSED or ts["verdict"] == NOT_CHECKED:
        return EXIT_OK
    return EXIT_TS_FAILED


def _f(x, fmt):
    return "n/a" if x is None else format(x, fmt)


def format_result_text(r: dict) -> str:
    """neb_result.txt, with yamatsumi's labels where they apply."""
    conv = r["convergence"]
    out = ["CI-NEB Calculation Result", "=" * 50, ""]
    out.append(f"Converged                    : {r['converged']}")
    out.append(f"Stop reason                  : {r['stop_reason']}")
    out.append(f"Last step                    : {conv['step']}  (counted from 0)")
    out.append(
        f"Residual max|F_alpha| CI     : {_f(conv['max_force_ci'], '.5f')} eV/A  "
        f"(threshold fmax {conv['fmax']:g})"
    )
    out.append(
        f"Residual max|F_alpha| others : {_f(conv['max_force_path'], '.5f')} eV/A  "
        f"(threshold fmax_path {conv['fmax_path']:g})"
    )
    out.append(
        "  (largest Cartesian component of the NEB force; yamatsumi uses the "
        "per-atom norm)"
    )
    out.append(f"Geometry file                : {r['geometry_file']}")
    out.append(
        f"Transition-state image index : {r['ci_index']}  (0 = initial endpoint)"
        + ("" if r["ci_active"] else "  [not climbing]")
    )
    out.append("")
    b = r["barriers"]
    out.append(f"Forward  activation barrier  : {b['forward_eV']:.6f} eV")
    out.append(f"Backward activation barrier  : {b['backward_eV']:.6f} eV")
    if b.get("spline_max_reported"):
        out.append(
            f"Spline maximum               : {b['spline_max_eV']:.6f} eV at "
            f"{b['spline_max_distance']:.4f} A (differs from the CI by more than "
            "1 meV)"
        )
    rate = r.get("rate")
    if rate and rate.get("model") == "arrhenius":
        out.append(
            f"Arrhenius rate estimate      : {rate['rate_per_s']:.6e} 1/s  "
            f"(T={rate['temperature_K']:.1f} K, nu={rate['attempt_freq_Hz']:.3e} Hz, "
            "order-of-magnitude only, not rigorous TST)"
        )
    if rate and rate.get("model") == "htst":
        out.append(
            f"Harmonic TST rate (Vineyard) : {rate['rate_per_s']:.6e} 1/s  "
            f"(T={rate['temperature_K']:.1f} K, nu*={rate['prefactor_Hz']:.4e} Hz, "
            f"{rate['n_modes_is']} / {rate['n_modes_ts']} modes"
            + (", partial Hessian" if rate.get("partial") else "")
            + ")"
        )
    out.append("")
    out.append("Energy profile along reaction path:")
    for row in r["images"]:
        out.append(
            f"  {row['image']:3d}  E = {row['E_eV']:.6f} eV  dE = {row['dE_eV']:+.6f} eV"
            f"  s = {row['distance_Ang']:9.4f} A  "
            f"F.tau = {row['force_along_path']:+.5f} eV/A"
        )
    if r.get("warnings"):
        out.append("")
        out.append("Warnings:")
        out.extend(f"  - {w}" for w in r["warnings"])
    ts = r["ts_verification"]
    out.append("")
    if ts.get("verification_skipped"):
        out.append(f"Transition-state verification: SKIPPED ({ts.get('skip_reason')})")
        out.append(f"  TS verdict                  : {ts['verdict']}")
        return "\n".join(out) + "\n"
    tol = ts["zero_mode_tol_meV"]
    out.append(
        f"Transition-state verification (finite-difference Hessian, "
        f"delta {ts['hessian_delta_A']:g} A):"
    )
    out.append(f"  TS verdict                  : {ts['verdict']}")
    out.append(
        f"  Displaced atoms             : {ts['displaced_atoms']} of "
        f"{ts['free_atoms']} free"
        + ("  (partial Hessian)" if ts.get("partial") else "")
    )
    out.append(f"  Imaginary frequencies found : {ts['n_imaginary']}")
    out.append(f"  Zero modes (|nu| <= {tol:g} meV): {ts['n_zero_modes']}")
    out.append(
        f"  Lowest frequency            : {ts['imag_freq_meV']:.4f} meV "
        f"({ts['imag_freq_cm']:.2f} cm^-1)"
    )
    al = ts.get("eigenvector_tangent_alignment")
    out.append(
        "  Eigenvector-tangent alignment: "
        + ("n/a" if al is None else f"{al:.4f}  (1.0 = along the NEB tangent)")
    )
    for w in ts.get("warnings") or []:
        out.append(f"  - {w}")
    return "\n".join(out) + "\n"


def write_result_files(output_dir: str, result: dict, version: str) -> None:
    """neb_result.json and neb_result.txt."""
    record = dict(result)
    record.setdefault("format", RESULT_FORMAT)
    record.setdefault("akitsushima_version", version)
    record.setdefault("written", datetime.now().isoformat(timespec="seconds"))
    tmp = os.path.join(output_dir, RESULT_JSON + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(record, fh, indent=1)
    os.replace(tmp, os.path.join(output_dir, RESULT_JSON))
    with open(os.path.join(output_dir, RESULT_TXT), "w") as fh:
        fh.write(format_result_text(record))
