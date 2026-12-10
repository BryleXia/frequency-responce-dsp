"""REW text export parsing, grid validation, file discovery, and GraphicEQ I/O."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np


# --- Input contract ----------------------------------------------------------
# The pipeline accepts exactly one input format: REW's default text export —
# unsmoothed, full-resolution linear FFT-bin grid starting at the first bin
# (~0.37 Hz).  Fractional-octave (ppo) exports are rejected: raw resolution
# is the measurement's ground truth, and the per-octave resample below is
# this pipeline's job, done once, deterministically, onto a 96-ppo log grid
# anchored at the first data point at or above 20 Hz — the same bin REW's
# own ppo export anchors to.
MIN_HZ = 20.0            # sub-audio bins in default exports are noise
CANON_PPO = 96           # canonical grid: 96 points per octave
MIN_SPAN_HZ = 5000.0     # guards against non-frequency-response exports
MIN_PTS_PER_OCT = 8      # guards against too-coarse source grids
GRID_MATCH_ATOL = 1e-3   # anchor-reconstruction drift, physically meaningless

RewParser = Callable[[Path], tuple[np.ndarray, np.ndarray]]


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Expected a file, got: {path}")


def require_files(paths: list[Path]) -> None:
    missing = [path for path in paths if not path.exists()]
    if missing:
        joined = "\n  ".join(str(path) for path in missing)
        raise FileNotFoundError(f"Missing required files:\n  {joined}")


def grids_match(
    freq_a: np.ndarray, freq_b: np.ndarray, *, atol: float = GRID_MATCH_ATOL
) -> bool:
    """Return True when two frequency grids have identical length and match within *atol*."""
    return len(freq_a) == len(freq_b) and bool(
        np.allclose(freq_a, freq_b, rtol=0, atol=atol)
    )


def assert_grids_match(
    freq_a: np.ndarray,
    freq_b: np.ndarray,
    message: str,
    *,
    atol: float = GRID_MATCH_ATOL,
) -> None:
    """Raise ValueError(*message*) if two frequency grids do not match."""
    if not grids_match(freq_a, freq_b, atol=atol):
        raise ValueError(message)


def read_rew_columns(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read raw (freq, spl) columns from a REW text export without canonicalising.

    Skips variable-length comment banners, column headers, and blank lines;
    tolerates non-UTF-8 (e.g. GBK) Chinese headers.  Shared by strict
    :func:`parse_rew`, legacy compatibility shims, and diagnostic tools.
    """
    require_file(path)
    freqs: list[float] = []
    spls: list[float] = []
    with path.open(encoding="utf-8", errors="replace") as fp:
        for line in fp:
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                freq_val = float(parts[0])
                spl_val = float(parts[1])
            except ValueError:
                continue
            freqs.append(freq_val)
            spls.append(spl_val)

    if not freqs:
        raise ValueError(f"Could not parse REW frequency/SPL data from {path}")

    freq = np.asarray(freqs, dtype=float)
    spl = np.asarray(spls, dtype=float)
    if not np.all(np.isfinite(freq)) or not np.all(np.isfinite(spl)):
        raise ValueError(f"REW file contains non-finite values: {path}")
    if np.any(freq <= 0):
        raise ValueError(f"REW file contains non-positive frequencies: {path}")
    return freq, spl


def _canonicalize(
    freq: np.ndarray, spl: np.ndarray, path: Path
) -> tuple[np.ndarray, np.ndarray]:
    """Normalise a parsed REW grid (see the constants block for the contract).

    Only raw-resolution (linear FFT-bin) exports are accepted.  Fractional-
    octave exports are rejected outright — they are already-downsampled data,
    and the resample onto the 96-ppo grid is this pipeline's job, not REW's.
    The 96-ppo target grid is anchored at the first data point at or above
    20 Hz quantised to the source grid's step — REW anchors its own ppo
    exports to the same FFT bin, so the resampled grid lands on the same
    points REW's native 96-ppo export used.  The ceil rule for the grid end
    reproduces REW's behaviour of including the first ppo point at or beyond
    the data's end.
    """
    keep = freq >= MIN_HZ
    freq, spl = freq[keep], spl[keep]
    if len(freq) == 0:
        raise ValueError(f"No data at or above {MIN_HZ:.0f} Hz in {path}")
    if freq[-1] < MIN_SPAN_HZ:
        raise ValueError(
            f"{path.name}: data stops at {freq[-1]:.0f} Hz — expected a "
            f"full-range frequency-response export (reached {MIN_SPAN_HZ:.0f} Hz)"
        )
    if np.any(np.diff(freq) <= 0):
        raise ValueError(f"{path.name}: frequencies must be strictly increasing")

    log_diffs = np.diff(np.log2(freq))
    med = float(np.median(log_diffs))
    spread = float(np.max(np.abs(log_diffs - med))) / med
    if spread < 1e-4:
        ppo = 1.0 / med
        raise ValueError(
            f"{path.name}: this is a fractional-octave export ({ppo:.0f} ppo). "
            f"The pipeline only accepts REW's default export — raw resolution, "
            f"no smoothing (see README). Re-export with 'use native "
            f"resolution' and smoothing set to None."
        )

    # Irregular/linear source grid: check it is dense enough to resample.
    # The last edge reaches freq[-1] so the partial top octave is covered too.
    n_octs = int(np.floor(np.log2(freq[-1] / MIN_HZ)))
    edges = np.append(np.log2(MIN_HZ) + np.arange(n_octs + 1), np.log2(freq[-1]))
    counts, _ = np.histogram(np.log2(freq), bins=edges)
    if counts.size and counts.min() < MIN_PTS_PER_OCT:
        raise ValueError(
            f"{path.name}: source grid has fewer than {MIN_PTS_PER_OCT} points "
            f"per octave somewhere below {freq[-1]:.0f} Hz — export the "
            f"full-resolution measurement"
        )

    # Anchor reconstruction: the file's 6-decimal rounding puts ~1e-6 of
    # noise in every diff, and a median-step anchor drifts 55× that — which
    # the log grid then amplifies a thousandfold by 20 kHz.  On a uniform
    # grid the end-to-end span cancels the endpoint rounding, giving a step
    # accurate to ~1e-11.
    diffs = np.diff(freq)
    med_step = float(np.median(diffs))
    if float(np.max(np.abs(diffs - med_step))) < 0.01 * med_step:
        step = (freq[-1] - freq[0]) / (len(freq) - 1)
    else:
        step = med_step
    anchor = round(freq[0] / step) * step
    if anchor <= 0:
        raise ValueError(
            f"{path.name}: source grid too irregular to anchor a "
            f"{CANON_PPO}-ppo resample (first point {freq[0]:.3g} Hz, "
            f"median step {step:.3g} Hz)"
        )
    n = int(np.ceil(np.log2(freq[-1] / anchor) * CANON_PPO)) + 1
    grid = anchor * 2.0 ** (np.arange(n) / CANON_PPO)
    return grid, np.interp(np.log2(grid), np.log2(freq), spl)


def parse_rew(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse a REW text export into canonicalised 96-ppo (freq, spl) arrays.

    Only default exports (raw resolution, no smoothing) are accepted.
    """
    freq, spl = read_rew_columns(path)
    return _canonicalize(freq, spl, path)


def load_measurements(
    paths: list[Path], *, parser: RewParser | None = None
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Load and grid-verify a batch of REW measurement files."""
    require_files(paths)
    parse_fn = parser or parse_rew
    freq: np.ndarray | None = None
    spls: list[np.ndarray] = []
    for path in paths:
        current_freq, spl = parse_fn(path)
        if freq is None:
            freq = current_freq
        else:
            assert_grids_match(
                current_freq,
                freq,
                f"Frequency grid mismatch in {path} — all files in one batch "
                f"must share export settings (range and resolution)",
            )
        spls.append(spl)

    if freq is None or not spls:
        raise ValueError("No measurements were loaded.")
    return freq, spls


def discover_channel_files(
    data_dir: Path,
    channels: tuple[str, ...] = ("L", "R"),
    *,
    warn_on_axis_mix: bool = True,
) -> dict[str, list[Path]]:
    """Discover per-channel REW measurement files matching ``'<ch> *.txt'``."""
    result: dict[str, list[Path]] = {}
    for ch in channels:
        pat = f"{ch} *.txt"
        found = sorted(data_dir.glob(pat))
        if not found:
            raise FileNotFoundError(
                f"No {ch}-channel files matching '{pat}' in {data_dir}"
            )
        if warn_on_axis_mix:
            on_axis = [f for f in found if "90" not in f.stem]
            if on_axis and len(on_axis) != len(found):
                print(
                    f"  WARNING: {data_dir} mixes {len(on_axis)} on-axis file(s) (no '90' "
                    f"in the name) with {len(found) - len(on_axis)} listening-position "
                    f"file(s) for {ch}; they will all be averaged together. "
                    "eq_make expects listening-position (90-degree) measurements only."
                )
        result[ch] = found
    return result


def parse_graphic_eq(path: Path) -> tuple[np.ndarray, np.ndarray]:
    require_file(path)
    text = path.read_text(encoding="utf-8").strip()
    line = ""
    for candidate in text.splitlines():
        if candidate.strip().lower().startswith("graphiceq:"):
            line = candidate.strip()[len("graphiceq:") :].strip()
            break
    if not line and text.lower().startswith("graphiceq:"):
        line = text[len("graphiceq:") :].strip()
    if not line:
        raise ValueError(f"GraphicEQ line not found in {path}")

    freqs: list[float] = []
    gains: list[float] = []
    for pair in line.split(";"):
        parts = pair.strip().split()
        if not parts:
            continue
        if len(parts) < 2:
            raise ValueError(f"Invalid GraphicEQ pair in {path}: {pair!r}")
        freqs.append(float(parts[0]))
        gains.append(float(parts[1]))

    if not freqs:
        raise ValueError(f"GraphicEQ file contained no bands: {path}")
    freq_arr = np.asarray(freqs, dtype=float)
    gain_arr = np.asarray(gains, dtype=float)
    if np.any(freq_arr <= 0):
        raise ValueError(f"GraphicEQ frequencies must be positive: {path}")
    if np.any(np.diff(freq_arr) < 0):
        raise ValueError(f"GraphicEQ frequencies must be sorted: {path}")

    if np.any(np.diff(freq_arr) == 0):
        unique_freqs: list[float] = []
        unique_gains: list[float] = []
        for freq, gain in zip(freq_arr, gain_arr):
            if unique_freqs and freq == unique_freqs[-1]:
                unique_gains[-1] = float(gain)
            else:
                unique_freqs.append(float(freq))
                unique_gains.append(float(gain))
        freq_arr = np.asarray(unique_freqs, dtype=float)
        gain_arr = np.asarray(unique_gains, dtype=float)

    return freq_arr, gain_arr


def _format_band_freq(freq: float) -> str:
    """Band frequency with up to 2 decimals, trailing zeros trimmed.

    APO accepts decimal frequencies; dense band tables need them, otherwise
    adjacent points below ~50 Hz collide when rounded to integers
    (20.14 and 20.43 would both become "20").
    """
    return f"{freq:.2f}".rstrip("0").rstrip(".") or "0"


def write_graphic_eq(
    path: Path,
    out_freq: np.ndarray,
    out_gain: np.ndarray,
    preamp: float | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    parts = "; ".join(
        f"{_format_band_freq(freq)} {gain:.2f}"
        for freq, gain in zip(out_freq, out_gain)
    )
    with path.open("w", encoding="utf-8") as fp:
        if preamp is not None:
            fp.write(f"Preamp: {preamp:.1f} dB\n")
        fp.write(f"GraphicEQ: {parts}\n")
