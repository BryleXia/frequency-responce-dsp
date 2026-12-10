"""Spectral averaging, fractional-octave smoothing, spread, and statistics."""

from __future__ import annotations

import numpy as np


def energy_average(spl_list: list[np.ndarray]) -> np.ndarray:
    if not spl_list:
        raise ValueError("Cannot average an empty measurement list.")
    stack = np.vstack(spl_list)
    return 10 * np.log10(np.mean(10 ** (stack / 10), axis=0))


def smooth_oct(
    freq: np.ndarray,
    spl: np.ndarray,
    fraction: float = 1 / 6,
) -> np.ndarray:
    """Fractional-octave smoothing that adapts to the data's frequency spacing.

    Works correctly on any resolution — 48 PPO, 96 PPO, 384 PPO, or raw
    linearly-spaced FFT data.  The window width in *points* is derived from
    the actual local density of frequency points so that the smoothing
    bandwidth is always *fraction* octaves regardless of grid type.

    Edge effects are suppressed by reflect-padding the SPL array before
    convolution, then trimming back to the original length.
    """
    if len(freq) != len(spl):
        raise ValueError("freq and spl must have the same length.")
    if len(spl) < 4:
        return spl.copy()
    if np.any(freq <= 0):
        raise ValueError("All frequencies must be positive for octave smoothing.")

    log_freq = np.log2(freq)
    log_diffs = np.diff(log_freq)

    median_log_step = float(np.median(log_diffs))
    if median_log_step <= 0:
        raise ValueError("Frequencies must be strictly increasing.")
    ppo = 1.0 / median_log_step
    n_points = max(4, int(round(ppo * fraction)))

    n_points = min(n_points, len(spl))
    if n_points < 2:
        return spl.copy()

    # Reflect-pad to eliminate edge attenuation, then convolve, then trim.
    # mode="full" with an explicit start index avoids numpy's even/odd
    # centering ambiguity in mode="same".
    pad = n_points // 2
    padded = np.pad(spl, pad, mode="reflect")
    window = np.hanning(n_points)
    window /= window.sum()
    full_conv = np.convolve(padded, window, mode="full")
    return full_conv[n_points - 1 : n_points - 1 + len(spl)]


def variable_smooth_oct(
    freq: np.ndarray,
    spl: np.ndarray,
    nodes: list[tuple[float, float]],
) -> np.ndarray:
    """Fractional-octave smoothing whose bandwidth varies with frequency.

    *nodes* is ``[(Hz, fraction), ...]`` sorted by frequency.  The fraction is
    log-interpolated against log-frequency between nodes and held flat outside
    the node range.  Implemented by smoothing once at each distinct fraction
    with :func:`smooth_oct` and blending the results per point, so every
    constituent curve is a genuine fixed-bandwidth smoothing result.
    """
    if len(freq) != len(spl):
        raise ValueError("freq and spl must have the same length.")
    if not nodes:
        raise ValueError("nodes must contain at least one (Hz, fraction) pair.")
    node_freq = [float(f) for f, _ in nodes]
    node_frac = [float(x) for _, x in nodes]
    if any(f <= 0 for f in node_freq) or any(x <= 0 for x in node_frac):
        raise ValueError("Node frequencies and fractions must be positive.")
    if len(node_freq) > 1 and any(
        b <= a for a, b in zip(node_freq, node_freq[1:])
    ):
        raise ValueError("Nodes must be sorted by strictly increasing frequency.")

    fractions = sorted(set(node_frac))
    if len(fractions) == 1:
        return smooth_oct(freq, spl, fractions[0])

    smoothed = {x: smooth_oct(freq, spl, x) for x in fractions}
    log_target = np.interp(
        np.log10(freq), np.log10(node_freq), np.log10(node_frac)
    )
    log_avail = np.log10(fractions)
    idx = np.clip(np.searchsorted(log_avail, log_target), 1, len(log_avail) - 1)
    lo_val = log_avail[idx - 1]
    hi_val = log_avail[idx]
    weight = np.clip((log_target - lo_val) / (hi_val - lo_val), 0.0, 1.0)
    stack = np.vstack([smoothed[x] for x in fractions])
    lo_curve = stack[idx - 1, np.arange(len(freq))]
    hi_curve = stack[idx, np.arange(len(freq))]
    return lo_curve * (1.0 - weight) + hi_curve * weight


def estimate_ppo(freq: np.ndarray) -> float:
    """Estimate the median points-per-octave of a frequency grid."""
    log_diffs = np.diff(np.log2(freq))
    return 1.0 / float(np.median(log_diffs))


def position_spread(
    spl_list: list[np.ndarray],
    freq: np.ndarray,
    smoothing: float = 1 / 6,
    spread_smoothing: float = 1 / 3,
) -> np.ndarray:
    """Per-frequency standard deviation across several mic positions (dB).

    Each measurement is smoothed on its own first (so the spread reflects
    genuine position-to-position differences rather than measurement noise),
    then the standard deviation across positions is itself smoothed a little
    wider so the curve derived from it doesn't wobble point to point.
    """
    if len(spl_list) < 2:
        return np.zeros_like(freq)
    per_position = np.vstack([smooth_oct(freq, spl, smoothing) for spl in spl_list])
    return smooth_oct(freq, per_position.std(axis=0), spread_smoothing)


def incoherent_sum_db(spl_a: np.ndarray, spl_b: np.ndarray) -> np.ndarray:
    """Power sum of two SPL curves (dB) — the level two uncorrelated sources produce."""
    return 10 * np.log10(
        10 ** (np.asarray(spl_a) / 10) + 10 ** (np.asarray(spl_b) / 10)
    )


def log_interp(
    freq: np.ndarray, src_freq: np.ndarray, src_value: np.ndarray
) -> np.ndarray:
    if np.any(freq <= 0) or np.any(src_freq <= 0):
        raise ValueError("Log interpolation requires positive frequencies.")
    return np.interp(np.log10(freq), np.log10(src_freq), src_value)


def residual_stats(
    signal: np.ndarray, reference: np.ndarray, mask: np.ndarray
) -> tuple[float, float]:
    if not np.any(mask):
        raise ValueError("Statistics mask selected no frequency points.")
    residual = signal[mask] - reference[mask]
    return float(np.sqrt(np.mean(residual**2))), float(np.max(np.abs(residual)))
