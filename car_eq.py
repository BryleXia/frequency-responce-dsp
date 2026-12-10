"""
car_eq.py - Shared EQ generator for in-car measurement sets.

Treats the six measurements in a car folder as one shared 90-degree cabin
response, energy-averages them, and computes a single GraphicEQ file using
the official Audiofrog target curve (audiofrog_target_curve.csv at the project
root; a built-in approximation is used when the file is absent).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from eq_dsp import (
    RewParser,
    consistency_boost_ceiling,
    energy_average,
    load_measurements,
    log_interp,
    position_spread,
    save_fig as save_common_fig,
    setup_freq_axis,
    shelf_db,
    variable_smooth_oct,
    write_graphic_eq as write_graphic_eq_file,
)


BASE = Path(__file__).resolve().parent
OUTPUT_DIR = BASE / "output"
TARGET_CSV = BASE / "audiofrog_target_curve.csv"

# Bass preference trim on the target curve (2026-09-01 user decision):
# fc must stay low (safe range 55-85 Hz) or the shelf tail digs 125-315 Hz
# below the midrange — the "hole in the bass" the user ruled out.
BASS_TRIM_DB = -5.0
BASS_TRIM_FC_HZ = 75.0
BASS_TRIM_Q = 0.65

# Car correction constraints (independent of the room pipeline).
CAR_BOOST_CAP = 9.0
CAR_CUT_FLOOR = -18.0
CAR_SPREAD_TOLERANCE = 1.0
CAR_SPREAD_SLOPE = 1.5
CAR_BASS_TAPER = (20.0, 65.0)
CAR_HF_NO_BOOST_HZ = 15000.0
CAR_HF_TAPER_END_HZ = 20000.0
CAR_SMOOTH_NODES: list[tuple[float, float]] = [(2000.0, 1 / 6), (8000.0, 1 / 4)]

# Fixed 127 integer frequencies matching Wavelet head units (graphic_eq_grid_ref.txt).
GRAPHICEQ_FREQS = np.array(
    [
        20, 21, 22, 23, 24, 26, 27, 29, 30, 32,
        34, 36, 38, 40, 43, 45, 48, 50, 53, 56,
        59, 63, 66, 70, 74, 78, 83, 87, 92, 97,
        103, 109, 115, 121, 128, 136, 143, 151, 160, 169,
        178, 188, 199, 210, 222, 235, 248, 262, 277, 292,
        309, 326, 345, 364, 385, 406, 429, 453, 479, 506,
        534, 565, 596, 630, 665, 703, 743, 784, 829, 875,
        924, 977, 1032, 1090, 1151, 1216, 1284, 1357, 1433, 1514,
        1599, 1689, 1784, 1885, 1991, 2103, 2221, 2347, 2479, 2618,
        2766, 2921, 3086, 3260, 3443, 3637, 3842, 4058, 4287, 4528,
        4783, 5052, 5337, 5637, 5955, 6290, 6644, 7018, 7414, 7831,
        8272, 8738, 9230, 9749, 10298, 10878, 11490, 12137, 12821, 13543,
        14305, 15110, 15961, 16860, 17809, 18812, 19871,
    ],
    dtype=float,
)


def _resolve_path(raw: str | Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else BASE / p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a shared car EQ from L+R measurements."
    )
    parser.add_argument(
        "--car",
        required=True,
        help="Car folder name under the project root (e.g. MyCar).",
    )
    parser.add_argument(
        "--slug",
        default=None,
        help="Output filename prefix (default: same as --car).",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=6,
        help="Max number of measurement files to use (default: 6).",
    )
    parser.add_argument(
        "--bass-trim",
        type=float,
        default=-BASS_TRIM_DB,
        help="Bass shelf trim on the target curve, in dB down (default: %(default)g; 0 disables).",
    )
    parser.add_argument(
        "--bass-trim-fc",
        type=float,
        default=BASS_TRIM_FC_HZ,
        help="Corner frequency of the bass trim shelf, Hz (default: %(default)g; safe range 55-85).",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory (default: output).",
    )
    return parser.parse_args(argv)


def build_measurement_files(data_dir: Path, car_name: str, n: int = 6) -> list[Path]:
    matches = sorted(data_dir.glob(f"L+R {car_name}-*.txt"))
    if not matches:
        raise FileNotFoundError(
            f"No measurement files matching 'L+R {car_name}-*.txt' found in {data_dir}\n"
            f"Expected files like: L+R {car_name}-1.txt, L+R {car_name}-2.txt, ..."
        )
    return matches[:n]


def _parse_target_csv_text(text: str) -> tuple[np.ndarray, np.ndarray]:
    freqs: list[float] = []
    gains: list[float] = []
    reader = csv.reader(line for line in text.splitlines() if line.strip())
    for row in reader:
        if len(row) < 2:
            continue
        try:
            freqs.append(float(row[0]))
            gains.append(float(row[1]))
        except ValueError:
            continue
    if not freqs:
        raise ValueError("Audiofrog target CSV did not contain any numeric data.")
    return np.asarray(freqs), np.asarray(gains)


def _read_target_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    return _parse_target_csv_text(path.read_text(encoding="utf-8"))


def _build_audiofrog_fallback() -> tuple[np.ndarray, np.ndarray]:
    """Build an Audiofrog-style target curve without external data."""
    freq = np.logspace(np.log10(20), np.log10(20000), 220)
    low_shelf = shelf_db(freq, fc=105, gain_db=9.0, q=0.65)
    hf_rolloff = np.where(freq > 1000, -1.0 * np.log2(freq / 1000), 0.0)
    target = low_shelf + hf_rolloff
    target -= float(np.interp(1000.0, freq, target))
    return freq, target


def load_audiofrog_target_csv() -> tuple[np.ndarray, np.ndarray]:
    if TARGET_CSV.exists():
        return _read_target_csv(TARGET_CSV)
    return _build_audiofrog_fallback()


def apply_bass_trim(
    freq: np.ndarray,
    target_db: np.ndarray,
    trim_db: float | None = None,
    trim_fc: float | None = None,
) -> np.ndarray:
    """User-preference bass trim: a negative low-shelf on the target."""
    if trim_db is None:
        trim_db = BASS_TRIM_DB
    if trim_fc is None:
        trim_fc = BASS_TRIM_FC_HZ
    if trim_db == 0:
        return target_db
    return target_db + shelf_db(freq, fc=trim_fc, gain_db=trim_db, q=BASS_TRIM_Q)


def build_audiofrog_target(
    freq: np.ndarray,
    ref_level: float,
    trim_db: float | None = None,
    trim_fc: float | None = None,
) -> np.ndarray:
    target_freq, target_db = load_audiofrog_target_csv()
    target_1k = float(np.interp(1000.0, target_freq, target_db))
    rel = np.interp(freq, target_freq, target_db) - target_1k
    return ref_level + apply_bass_trim(freq, rel, trim_db=trim_db, trim_fc=trim_fc)


def variable_smooth(freq: np.ndarray, spl: np.ndarray) -> np.ndarray:
    """Frequency-dependent smoothing: 1/6 oct up to 2 kHz, widening to 1/4 oct by 8 kHz."""
    return variable_smooth_oct(freq, spl, CAR_SMOOTH_NODES)


def make_shared_eq(
    freq: np.ndarray,
    raw_spl: np.ndarray,
    target: np.ndarray,
    boost_ceiling: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a single shared 127-band GraphicEQ curve for car head units."""
    smoothed = variable_smooth(freq, raw_spl)
    correction = target - smoothed

    mid_mask = (freq >= 200) & (freq <= 8000)
    correction -= float(np.mean(correction[mid_mask]))

    f_lo, f_hi = CAR_BASS_TAPER
    bass_mask = (freq >= f_lo) & (freq <= f_hi)
    bass_shape = (freq[bass_mask] - f_lo) / (f_hi - f_lo)
    bass_corr = correction[bass_mask]
    correction[bass_mask] = np.where(bass_corr > 0, bass_corr * bass_shape, bass_corr)
    correction[freq < f_lo] = 0.0

    # User directive: hearing protection & driver limit — never boost >= 15 kHz.
    hf_mask = freq >= CAR_HF_NO_BOOST_HZ
    correction[hf_mask] = np.minimum(correction[hf_mask], 0.0)
    taper_mask = (freq >= CAR_HF_NO_BOOST_HZ) & (freq <= CAR_HF_TAPER_END_HZ)
    if np.any(taper_mask):
        span = CAR_HF_TAPER_END_HZ - CAR_HF_NO_BOOST_HZ
        correction[taper_mask] *= 1.0 - (freq[taper_mask] - CAR_HF_NO_BOOST_HZ) / span
    correction[freq > CAR_HF_TAPER_END_HZ] = 0.0

    if len(boost_ceiling) != len(freq):
        raise ValueError("boost_ceiling must have the same length as freq.")
    upper = np.minimum(CAR_BOOST_CAP, boost_ceiling)
    correction = np.clip(correction, CAR_CUT_FLOOR, upper)
    eq_gain = np.interp(np.log10(GRAPHICEQ_FREQS), np.log10(freq), correction)
    return GRAPHICEQ_FREQS, eq_gain


def write_graphic_eq(
    path: Path, out_freq: np.ndarray, out_gain: np.ndarray
) -> None:
    write_graphic_eq_file(path, out_freq, out_gain)
    print(f"  Written: {path}  ({len(out_freq)} bands)")


def save_fig(fig: plt.Figure, name: str, *, output_dir: Path = OUTPUT_DIR) -> None:
    save_common_fig(fig, output_dir, name)


def plot_car_figures(
    freq: np.ndarray,
    raw_sm: np.ndarray,
    corrected: np.ndarray,
    target: np.ndarray,
    residual: np.ndarray,
    *,
    slug: str,
    bass_trim: float,
    bass_trim_fc: float,
    output_dir: Path,
) -> None:
    plot_name = slug.upper()

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(freq, raw_sm, label="Raw measurement (avg + variable smooth)", linewidth=1.4, alpha=0.65)
    ax.plot(freq, corrected, label="After EQ (predicted)", linewidth=2.0)
    target_label = "Target (Audiofrog)"
    if bass_trim:
        target_label = f"Target (Audiofrog, bass -{bass_trim:g} dB @ {bass_trim_fc:g} Hz)"
    ax.plot(freq, target, label=target_label, linewidth=1.5, linestyle="--", color="red")
    ax.set_title(f"{plot_name} 90° L+R Shared EQ")
    setup_freq_axis(ax)
    save_fig(fig, f"{slug}_before_after.png", output_dir=output_dir)

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.axhline(0, color="red", linewidth=1, linestyle="--", label="Target")
    ax.axhspan(-3, 3, color="green", alpha=0.08, label="±3 dB zone")
    ax.plot(freq, residual, label="Residual after EQ", linewidth=1.5)
    ax.set_ylim(-15, 15)
    ax.set_title(f"{plot_name} EQ Residual vs Audiofrog Target")
    setup_freq_axis(ax, ylabel="Deviation from target (dB)")
    save_fig(fig, f"{slug}_residual.png", output_dir=output_dir)


def run_car_eq(
    *,
    car_name: str,
    slug: str | None = None,
    n: int = 6,
    bass_trim: float = -BASS_TRIM_DB,
    bass_trim_fc: float = BASS_TRIM_FC_HZ,
    output_dir: Path = OUTPUT_DIR,
    parser: RewParser | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    effective_slug = slug or car_name
    data_dir = BASE / car_name
    paths = build_measurement_files(data_dir, car_name, n)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {car_name} L+R measurements...")
    freq, spl_list = load_measurements(paths, parser=parser)

    raw_avg = energy_average(spl_list)
    raw_sm = variable_smooth(freq, raw_avg)
    ref_1k = float(raw_sm[np.argmin(np.abs(freq - 1000))])
    target = build_audiofrog_target(
        freq, ref_1k, trim_db=-bass_trim, trim_fc=bass_trim_fc
    )

    print(f"  Averaged {len(paths)} files")
    print(f"  1 kHz anchor: {ref_1k:.1f} dB")
    print("  Target: Audiofrog official target curve, normalized to the 1 kHz anchor")
    if bass_trim:
        print(f"  Bass trim: -{bass_trim:g} dB shelf @ {bass_trim_fc:g} Hz (user preference layer)")

    spread = position_spread(spl_list, freq)
    ceiling = consistency_boost_ceiling(
        spread,
        cap=CAR_BOOST_CAP,
        tolerance=CAR_SPREAD_TOLERANCE,
        slope=CAR_SPREAD_SLOPE,
    )
    eq_freq, eq_gain = make_shared_eq(
        freq.copy(), raw_avg.copy(), target.copy(), ceiling
    )

    ceiling_on_grid = np.interp(np.log10(GRAPHICEQ_FREQS), np.log10(freq), ceiling)
    ceiling_bites = int(np.sum((eq_gain > 0) & (eq_gain >= ceiling_on_grid - 0.05)))
    print(
        f"  Boost ceiling: spread median {np.median(spread):.1f} dB, "
        f"ceiling range [{ceiling.min():.1f}, {ceiling.max():.1f}] dB, "
        f"limiting at {ceiling_bites} of {len(GRAPHICEQ_FREQS)} bands"
    )

    write_graphic_eq(output_dir / f"{effective_slug}_shared_eq.txt", eq_freq, eq_gain)

    gain_full = log_interp(freq, eq_freq, eq_gain)
    corrected = raw_sm + gain_full
    residual = corrected - target
    mask = (freq >= 100) & (freq <= 10000)
    rms = float(np.sqrt(np.mean(residual[mask] ** 2)))
    peak = float(np.max(np.abs(residual[mask])))
    print(f"  Residual vs target (100 Hz-10 kHz): RMS={rms:.2f} dB, peak={peak:.1f} dB")

    plot_car_figures(
        freq,
        raw_sm,
        corrected,
        target,
        residual,
        slug=effective_slug,
        bass_trim=bass_trim,
        bass_trim_fc=bass_trim_fc,
        output_dir=output_dir,
    )
    print(f"\nAll outputs saved to: {output_dir}")
    print("Done.")
    return eq_freq, eq_gain


def main(argv: list[str] | None = None, *, parser: RewParser | None = None) -> None:
    args = parse_args(argv)
    out_dir = _resolve_path(args.out_dir) if args.out_dir else OUTPUT_DIR
    run_car_eq(
        car_name=args.car,
        slug=args.slug,
        n=args.n,
        bass_trim=args.bass_trim,
        bass_trim_fc=args.bass_trim_fc,
        output_dir=out_dir,
        parser=parser,
    )


if __name__ == "__main__":
    main()
