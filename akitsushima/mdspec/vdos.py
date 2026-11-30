"""Vibrational spectra from atomic velocities (ADR-0055): the common Welch
estimator of |FFT v|^2 used by the VDOS, the SED and
``DiffusionAnalyzer.compute_vacf_dos``, and the expected-periodogram line
model used for the harmonic overlay and the SED peak fits.

Estimator (Welch, IEEE Trans. Audio Electroacoust. 15, 70 (1967)): the
series is cut into segments of L frames that overlap by half; each segment,
tapered by a window w_t, gives the two-sided density

    S(f_k) = dt |sum_t w_t x_t exp(-2 pi i k t / L)|^2 / sum_t w_t^2,

whose sum over k times df = 1 / (L dt) is the w^2-weighted mean of |x|^2
(Parseval).  The one-sided density is S(f) + S(-f) for 0 < f < f_N (twice
S(f) for a real series).  Averaging |FFT v|^2 is the Wiener-Khinchin
equivalent of transforming the velocity autocorrelation (ADR-0050
decision 12), without its truncation of the lag.

Line model: a damped line of area A, centre f0 and full width at half
maximum G (all in THz) has the one-sided spectral density A Lorentz(f; f0,
G) for G << f0, i.e. the autocorrelation C(tau) = A cos(2 pi f0 tau)
exp(-pi G |tau|).  Its expected Welch estimate at the bin frequencies is

    E[S(f_k)] = fold_k dt sum_{|tau| < L} C(tau) u(|tau|) exp(-2 pi i f_k tau),
    u(tau) = sum_t w_t w_{t+tau} / sum_t w_t^2,

exact for the discrete, finite segment (window leakage and aliasing
included).  Fitting this model instead of a bare Lorentzian removes the
broadening by the segment length from the fitted width.
"""

from __future__ import annotations

import numpy as np
from scipy.fft import fft, rfft
from scipy.signal import windows as _windows

from .constants import AMU, ANGSTROM, EV, FS, KB

WINDOWS = ("hann", "boxcar")
# kinetic energy of 1 amu A^2 / fs^2 [eV]
AMU_A2_FS2_EV = AMU * ANGSTROM**2 / FS**2 / EV
KB_EV = KB / EV
# automatic segment: the run gives this many half-overlapping segments
AUTO_SEGMENTS = 8
MIN_SEGMENT = 16


def taper(name: str, n: int) -> np.ndarray:
    """Segment window of n frames (periodic Hann, or boxcar)."""
    if name == "hann":
        return _windows.hann(n, sym=False)
    if name in ("boxcar", "none"):
        return np.ones(n)
    raise ValueError(f"window must be one of {WINDOWS}, got {name!r}")


def segment_length(n_frames: int, dt_fs: float, segment_ps="auto") -> int:
    """Frames per Welch segment: `segment_ps` [ps], or 'auto' = about
    AUTO_SEGMENTS half-overlapping segments over n_frames frames."""
    if segment_ps == "auto":
        n = 2 * int(n_frames) // (AUTO_SEGMENTS + 1)
    else:
        n = round(float(segment_ps) * 1000.0 / dt_fs)
    if n < MIN_SEGMENT:
        raise ValueError(
            f"a Welch segment of {n} frames is too short (at least {MIN_SEGMENT}; "
            f"{n_frames} frames of {dt_fs:g} fs available)"
        )
    if n > n_frames:
        raise ValueError(
            f"segment_ps gives {n} frames per segment, more than the {n_frames} frames of the run"
        )
    return n


def lag_product(w: np.ndarray) -> np.ndarray:
    """u(tau) = sum_t w_t w_{t+tau} / sum_t w_t^2 for tau = 0..L-1."""
    n = len(w)
    full = np.correlate(w, w, mode="full")[n - 1 :]
    return full / full[0]


def fold_factor(n: int) -> np.ndarray:
    """Weights turning the two-sided bins 0..n//2 into the one-sided density."""
    k = np.arange(n // 2 + 1)
    out = np.full(len(k), 2.0)
    out[0] = 1.0
    if n % 2 == 0:
        out[-1] = 1.0
    return out


def bin_freq_thz(n: int, dt_fs: float) -> np.ndarray:
    """Bin frequencies 0..f_N [THz] of an n-frame segment."""
    return np.arange(n // 2 + 1) / (n * dt_fs * 1e-3)


def lines_density(f0, gamma, area, dt_fs: float, u: np.ndarray) -> np.ndarray:
    """Expected one-sided Welch density [area / THz] at the bin frequencies
    0..f_N of a sum of damped lines (see the module docstring).

    f0, gamma (FWHM), area: arrays of equal length [THz, THz, -]; gamma = 0
    is an undamped line (the harmonic overlay).
    """
    n = len(u)
    tau_ps = np.arange(n) * dt_fs * 1e-3
    f0, gamma, area = (np.atleast_1d(np.asarray(x, float)) for x in (f0, gamma, area))
    c = np.zeros(n)
    for f, g, a in zip(f0, gamma, area):  # sum of cosines before the one FFT
        c += a * np.cos(2.0 * np.pi * f * tau_ps) * np.exp(-np.pi * g * tau_ps)
    c *= u
    # symmetric extension of length 2n: rfft at even index 2k = c0 + 2 sum c_tau cos(2 pi k tau / n)
    s = np.concatenate([c, [0.0], c[:0:-1]])
    e = rfft(s).real[0 : 2 * (n // 2) + 1 : 2]
    return e * dt_fs * 1e-3 * fold_factor(n)


class Welch:
    """Streaming Welch average of one-sided densities, reduced to groups.

    push() takes frames (k, C) of C channels (real or complex); every full
    segment is tapered, transformed, folded and handed to `reduce`, which
    maps the per-channel one-sided |X|^2 (n_bins, C) to groups (n_bins, G).
    end_run() drops the incomplete segment: segments never cross the end
    of a run.  `correct` (n_bins,) divides the densities (the response of
    finite-difference velocities).
    """

    def __init__(self, n: int, reduce, window: str = "hann", correct=None, detrend=False):
        self.n, self.hop = int(n), max(1, int(n) // 2)
        self.w = taper(window, self.n)
        self.window = window
        self.reduce = reduce
        self.correct = correct
        self.detrend = bool(detrend)  # subtract each segment's mean (ADR-0058: alpha)
        self.buf = None
        self.sum = self.sumsq = None
        self.n_seg = 0

    def push(self, x: np.ndarray) -> None:
        x = np.asarray(x)
        if not len(x):
            return
        self.buf = x if self.buf is None else np.concatenate([self.buf, x])
        while len(self.buf) >= self.n:
            self._segment(self.buf[: self.n])
            self.buf = self.buf[self.hop :]

    def end_run(self) -> None:
        self.buf = None

    def _segment(self, seg: np.ndarray) -> None:
        n = self.n
        if self.detrend:
            seg = seg - seg.mean(axis=0)
        xw = seg * self.w.reshape((n,) + (1,) * (seg.ndim - 1))
        if np.iscomplexobj(seg):
            spec = np.abs(fft(xw, axis=0)) ** 2
            k = np.arange(n // 2 + 1)
            p = spec[k] + spec[(-k) % n]
            p[0] = spec[0]
            if n % 2 == 0:
                p[-1] = spec[n // 2]
        else:
            p = np.abs(rfft(xw, axis=0)) ** 2 * fold_factor(n).reshape(
                (-1,) + (1,) * (seg.ndim - 1)
            )
        g = np.asarray(self.reduce(p), float)
        if self.correct is not None:
            g = g / self.correct.reshape((-1,) + (1,) * (g.ndim - 1))
        if self.sum is None:
            self.sum, self.sumsq = np.zeros_like(g), np.zeros_like(g)
        self.sum += g
        self.sumsq += g * g
        self.n_seg += 1

    def result(self, dt_fs: float):
        """(freq_THz, mean density, standard error) per group, density per THz
        in the channel units squared; the error is the segment scatter / sqrt(n_seg)
        (half-overlapping Hann segments are mildly correlated, so it is a lower bound)."""
        if not self.n_seg:
            raise ValueError(
                f"no complete Welch segment of {self.n} frames: the run is shorter "
                "(lower segment_ps)"
            )
        scale = dt_fs * 1e-3 / np.sum(self.w**2)
        mean = self.sum / self.n_seg
        if self.n_seg > 1:
            var = (
                np.maximum(self.sumsq / self.n_seg - mean**2, 0.0)
                * self.n_seg
                / (self.n_seg - 1)
            )
            err = np.sqrt(var / self.n_seg) * scale
        else:
            err = np.full_like(mean, np.nan)
        return bin_freq_thz(self.n, dt_fs), mean * scale, err

    def resolution_thz(self, dt_fs: float) -> float:
        """Bin spacing 1 / (L dt) [THz]."""
        return 1.0 / (self.n * dt_fs * 1e-3)


def fd_response(n: int, dt_fs: float) -> np.ndarray:
    """Power response sinc^2(pi f dt) of forward-difference velocities at the
    bins 0..f_N of an n-frame segment (finite at the Nyquist frequency:
    (2/pi)^2 = 0.405)."""
    x = np.pi * bin_freq_thz(n, dt_fs) * dt_fs * 1e-3
    return np.sinc(x / np.pi) ** 2


def welch_vdos(
    vel: np.ndarray, dt_fs: float, masses=None, n_seg_frames=None, window="hann"
):
    """Mass-weighted VDOS of an in-memory velocity series (n_frames, N, 3) [A/fs].

    Returns (freq_THz, dos, err) with dos normalised to 3N (the integral over
    0..f_N); masses None weighs every atom equally.  Used by
    DiffusionAnalyzer.compute_vacf_dos (ADR-0050 decision 13).
    """
    vel = np.asarray(vel, float)
    nf, n_atoms, _ = vel.shape
    m = np.ones(n_atoms) if masses is None else np.asarray(masses, float)
    n = n_seg_frames or segment_length(nf, dt_fs)
    wl = Welch(n, lambda p: np.einsum("fna,n->f", p, m)[:, None], window)
    wl.push(vel)
    f, d, e = wl.result(dt_fs)
    norm = 3 * n_atoms / (np.sum(d[:, 0]) * (f[1] - f[0]))
    return f, d[:, 0] * norm, e[:, 0] * norm
