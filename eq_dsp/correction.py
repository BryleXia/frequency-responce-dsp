"""Boost ceilings, explicit L/R balance trim, target curves, and EQ correction."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from eq_dsp.smoothing import smooth_oct


def physical_boost_ceiling(
    freq: np.ndarray, points: list[tuple[float, float]], cap: float
) -> np.ndarray:
    """Frequency-dependent boost ceiling from (Hz, dB) control points.

    Interpolated in log frequency; flat at the first/last value outside the
    control range.  Used to stop the correction from demanding output where
    the driver physically cannot deliver it.
    """
    ctl_freq = np.asarray([p[0] for p in points], dtype=float)
    ctl_gain = np.asarray([p[1] for p in points], dtype=float)
    if np.any(np.diff(ctl_freq) <= 0):
        raise ValueError("Boost-ceiling control points must be sorted by frequency.")
    ceiling = np.interp(np.log10(freq), np.log10(ctl_freq), ctl_gain)
    return np.clip(ceiling, 0.0, cap)


def consistency_boost_ceiling(
    spread: np.ndarray, cap: float, tolerance: float = 1.0, slope: float = 1.5
) -> np.ndarray:
    """Boost ceiling driven by inter-position spread from :func:`position_spread`.

    Spread up to *tolerance* dB costs nothing; every further dB of spread
    removes *slope* dB of the available boost.
    """
    return np.clip(cap - slope * np.maximum(0.0, spread - tolerance), 0.0, cap)


def interference_veto_ceiling(
    freq: np.ndarray,
    sum_gain: np.ndarray,
    cap: float,
    *,
    veto_db: float = -2.0,
    f_max: float = 250.0,
) -> np.ndarray:
    """Boost ceiling that forbids boost where L and R measurably cancel.

    ``sum_gain`` is a measured L+R-together response minus the incoherent
    power sum of the two individual channel averages.  Where ``sum_gain``
    falls below ``veto_db`` and frequency is below ``f_max``, boost is dropped
    to zero.  Cuts are untouched.
    """
    ceiling = np.full(len(freq), float(cap))
    vetoed = (sum_gain < veto_db) & (freq < f_max)
    ceiling[vetoed] = 0.0
    return ceiling


# Band over which the stereo image is worth protecting, and where the trim
# fades out.
LR_BALANCE_BAND = (40.0, 6000.0)
LR_BALANCE_FADE_TO = 10000.0

# Ceiling on how far the unclamped channel may be pulled down to match the
# clamped one.
LR_BALANCE_MAX = 6.0

# Deliberately coarser than the correction's own smoothing: the ear integrates
# level across a critical band, so a narrow high-Q room notch in one channel
# should not notch the healthy channel too.
LR_BALANCE_SMOOTHING = 1 / 3


def lr_balance_trim(
    freq: np.ndarray,
    pred_l: np.ndarray,
    pred_r: np.ndarray,
    *,
    max_trim_db: float = LR_BALANCE_MAX,
    band: tuple[float, float] = LR_BALANCE_BAND,
    fade_to: float = LR_BALANCE_FADE_TO,
    smoothing: float = LR_BALANCE_SMOOTHING,
) -> tuple[np.ndarray, np.ndarray]:
    """Cut-only trims that pull the louder channel down to match the quieter one.

    ``pred_l`` / ``pred_r`` are the predicted post-EQ responses.  Returns
    ``(trim_l, trim_r)`` in dB, both non-negative; at most one is non-zero at
    any frequency.
    """
    f = np.asarray(freq, dtype=float)
    l = np.asarray(pred_l, dtype=float)
    r = np.asarray(pred_r, dtype=float)
    if not (len(f) == len(l) == len(r)):
        raise ValueError("freq, pred_l and pred_r must all have the same length.")
    if max_trim_db < 0:
        raise ValueError(f"max_trim_db must be >= 0, got {max_trim_db}.")
    lo, hi = band
    if not 0.0 < lo < hi:
        raise ValueError(f"band must be increasing and positive, got {band}.")
    if fade_to < hi:
        raise ValueError(
            f"fade_to ({fade_to}) must be at or above the band's top edge ({hi})."
        )

    div = np.clip(smooth_oct(f, l - r, smoothing), -max_trim_db, max_trim_db)

    window = np.zeros_like(f)
    window[(f >= lo) & (f <= hi)] = 1.0
    if fade_to > hi:
        ramp = (f > hi) & (f <= fade_to)
        window[ramp] = 1.0 - (f[ramp] - hi) / (fade_to - hi)
    div = div * window

    return np.maximum(div, 0.0), np.maximum(-div, 0.0)


def lr_divergence_table(
    freq: np.ndarray,
    l_minus_r: np.ndarray,
    *,
    centres: list[float] | None = None,
) -> list[tuple[float, float]]:
    """Per-third-octave ``(centre_hz, mean L-R dB)`` rows, for reporting."""
    f = np.asarray(freq, dtype=float)
    d = np.asarray(l_minus_r, dtype=float)
    if len(f) != len(d):
        raise ValueError("freq and l_minus_r must have the same length.")
    if centres is None:
        centres = [
            63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800,
            1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300,
        ]
    rows: list[tuple[float, float]] = []
    for fc in centres:
        m = (f >= fc / 2 ** (1 / 6)) & (f <= fc * 2 ** (1 / 6))
        if not np.any(m):
            continue
        rows.append((float(fc), float(np.mean(d[m]))))
    return rows


def shelf_db(
    freq: np.ndarray, fc: float, gain_db: float, q: float, fs: int = 48000
) -> np.ndarray:
    """Exact low-shelf magnitude response in dB, based on the audio EQ cookbook."""
    a = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * fc / fs
    alpha = np.sin(w0) / (2 * q)
    cos_w0 = np.cos(w0)
    sq = 2 * np.sqrt(a) * alpha
    b0 = a * ((a + 1) - (a - 1) * cos_w0 + sq)
    b1 = 2 * a * ((a - 1) - (a + 1) * cos_w0)
    b2 = a * ((a + 1) - (a - 1) * cos_w0 - sq)
    a0 = (a + 1) + (a - 1) * cos_w0 + sq
    a1 = -2 * ((a - 1) + (a + 1) * cos_w0)
    a2 = (a + 1) + (a - 1) * cos_w0 - sq
    w = 2 * np.pi * freq / fs
    z = np.exp(1j * w)
    h = (b0 + b1 * z**-1 + b2 * z**-2) / (a0 + a1 * z**-1 + a2 * z**-2)
    return 20 * np.log10(np.maximum(np.abs(h), 1e-10))


def harman_nearfield_target(freq: np.ndarray, ref_level: float) -> np.ndarray:
    low_shelf = shelf_db(freq, fc=105, gain_db=3.0, q=0.65)
    hf_rolloff = np.where(freq > 1000, -0.5 * np.log2(freq / 1000), 0.0)
    return ref_level + low_shelf + hf_rolloff


def compute_correction(
    freq: np.ndarray,
    raw_spl: np.ndarray,
    target: np.ndarray,
    *,
    smoothing: float | Callable[[np.ndarray, np.ndarray], np.ndarray] = 1 / 6,
    mid_band: tuple[float, float] = (200.0, 8000.0),
    level_offset: float | None = None,
    bass_taper: tuple[float, float] = (20.0, 65.0),
    hf_taper: tuple[float, float] = (18000.0, 20000.0),
    clip: tuple[float, float] = (-18.0, 9.0),
    boost_ceiling: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Full-resolution correction curve shared by the room scripts.

    Pipeline: fractional-octave smooth (fixed or frequency-dependent) →
    ``target - smoothed`` → remove a level offset → taper the unreliable bass
    and ultrasonic regions to zero → clamp to a safe gain window.
    """
    if callable(smoothing):
        smoothed = smoothing(freq, raw_spl)
    else:
        smoothed = smooth_oct(freq, raw_spl, smoothing)
    correction = target - smoothed

    if level_offset is None:
        lo, hi = mid_band
        mid_mask = (freq >= lo) & (freq <= hi)
        if not np.any(mid_mask):
            raise ValueError(
                f"No frequency points inside the mid-band {mid_band} Hz used for "
                f"level normalization (data spans {freq.min():.0f}–{freq.max():.0f} Hz)."
            )
        level_offset = float(np.mean(correction[mid_mask]))
    correction = correction - level_offset

    f_lo, f_hi = bass_taper
    if f_hi > f_lo:
        bass_mask = (freq >= f_lo) & (freq <= f_hi)
        correction[bass_mask] *= (freq[bass_mask] - f_lo) / (f_hi - f_lo)
    correction[freq < f_lo] = 0.0

    h_lo, h_hi = hf_taper
    taper_mask = (freq >= h_lo) & (freq <= h_hi)
    correction[taper_mask] *= 1 - (freq[taper_mask] - h_lo) / (h_hi - h_lo)
    correction[freq > h_hi] = 0.0

    upper: float | np.ndarray = clip[1]
    if boost_ceiling is not None:
        if len(boost_ceiling) != len(freq):
            raise ValueError("boost_ceiling must have the same length as freq.")
        upper = np.minimum(clip[1], boost_ceiling)
    correction = np.clip(correction, clip[0], upper)
    return correction, level_offset
