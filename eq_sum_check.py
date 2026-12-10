"""
eq_sum_check.py — L+R sum-response diagnostics and veto.

Reads individual L/R sweeps (default: ``原始数据/``) and L+R-together sweeps
(default: ``L+R合成数据/``) and reports ``sum_gain = measured L+R - incoherent_sum(L, R)``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from eq_dsp import (
    SumCheckResult,
    analyze_lr_sum,
    assert_grids_match,
    discover_channel_files,
    energy_average,
    load_measurements,
    position_spread,
    save_fig,
    setup_freq_axis,
)
from eq_make import (
    BASE,
    BOOST_CAP,
    ORIG_DIR,
    OUTPUT_DIR,
    SPREAD_SMOOTHING,
    SUM_DIR,
    SUM_VETO_DB,
    SUM_VETO_FMAX,
)

BANDS = [
    (40, 63),
    (63, 100),
    (100, 160),
    (160, 250),
    (250, 400),
    (400, 630),
    (630, 1000),
    (1000, 2000),
    (2000, 4000),
    (4000, 8000),
    (8000, 16000),
]


def _resolve_path(raw: str | Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else BASE / p


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose L+R acoustic sum gain and interference veto."
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="directory holding individual L/R sweeps (default: 原始数据)",
    )
    parser.add_argument(
        "--sum-dir",
        default=None,
        help="directory holding L+R *.txt sweeps (default: L+R合成数据)",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="output directory for diagnostic plots (default: output)",
    )
    return parser.parse_args(argv)


def print_sum_report(
    freq: np.ndarray,
    result: SumCheckResult,
    sum_dir: Path,
) -> None:
    print("\n=== Sum gain vs incoherent power sum (dB) ===")
    print("  +3 in phase | 0 random phase | negative = cancelling")
    print("  band (Hz)       mean     min     max    verdict")
    for lo, hi in BANDS:
        m = (freq >= lo) & (freq < hi)
        if not m.any():
            continue
        seg = result.sum_gain[m]
        flag = "CANCELLING" if seg.min() < SUM_VETO_DB and lo < SUM_VETO_FMAX else ""
        print(
            f"  {lo:>5d}-{hi:<6d}  {seg.mean():+6.2f}  {seg.min():+6.2f}  "
            f"{seg.max():+6.2f}   {flag}"
        )

    print(
        f"\n  Sanity check, 2-8 kHz (should be ~0 dB): {result.hf_median_db:+.2f} dB median"
    )
    if result.valid:
        print("  -> sweep levels look consistent; the comparison is valid.")
    else:
        print(
            "  -> REFUSED as a basis for EQ: the L+R sweep did not drive the two\n"
            "     channels at the same level the individual sweeps used, so the\n"
            "     ratio is offset. Re-measure before acting on this."
        )

    if result.vetoed_mask.any():
        vf = freq[result.vetoed_mask]
        print(
            f"\n  Boost forbidden at {int(result.vetoed_mask.sum())} point(s), "
            f"{vf.min():.0f}-{vf.max():.0f} Hz."
        )
        print(f"  eq_make.py applies this automatically whenever {sum_dir.name}/ is present.")
    else:
        print(
            f"\n  No cancellation deeper than {SUM_VETO_DB:.0f} dB below "
            f"{SUM_VETO_FMAX:.0f} Hz -- nothing to veto."
        )

    spread = position_spread(result.sum_spls, freq, smoothing=SPREAD_SMOOTHING)
    print(
        f"\n  L+R inter-position spread: median {np.median(spread):.1f} dB, "
        f"max {spread.max():.1f} dB"
    )


def plot_sum_figures(
    freq: np.ndarray,
    orig_avg: dict[str, np.ndarray],
    result: SumCheckResult,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.axhline(3.0, color="green", linewidth=1.0, linestyle=":", label="+3 dB (fully in phase)")
    ax.axhline(0.0, color="grey", linewidth=1.0, linestyle=":", label="0 dB (random relative phase)")
    ax.axhline(SUM_VETO_DB, color="red", linewidth=1.0, linestyle="--", label=f"{SUM_VETO_DB:.0f} dB (boost vetoed below)")
    ax.axvline(SUM_VETO_FMAX, color="red", linewidth=0.8, alpha=0.4)
    ax.plot(freq, result.sum_gain, linewidth=1.8, color="purple", label="Measured L+R minus incoherent sum")
    ax.set_title("L+R sum gain — how the two speakers combine at the listening position")
    ax.set_ylim(-12, 6)
    setup_freq_axis(ax, ylabel="Sum gain (dB)")
    save_fig(fig, out_dir, "20_sum_gain.png")

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(freq, result.sum_avg, linewidth=1.8, color="purple", label="Measured L+R (avg)")
    ax.plot(freq, result.power_sum, linewidth=1.5, color="grey", linestyle="--", label="Incoherent power sum of L, R")
    ax.plot(freq, orig_avg["L"], linewidth=1.2, color="steelblue", alpha=0.6, label="L alone (avg)")
    ax.plot(freq, orig_avg["R"], linewidth=1.2, color="darkorange", alpha=0.6, label="R alone (avg)")
    rms_lr = float(np.sqrt(np.mean((orig_avg["L"] - orig_avg["R"]) ** 2)))
    ax.set_title(f"Channels vs their sum  (L vs R differ by {rms_lr:.2f} dB RMS broadband)")
    ax.set_ylim(50, 100)
    setup_freq_axis(ax)
    save_fig(fig, out_dir, "21_sum_vs_channels.png")


def run_sum_check(
    data_dir: Path = ORIG_DIR,
    sum_dir: Path = SUM_DIR,
    out_dir: Path = OUTPUT_DIR,
) -> SumCheckResult:
    if not sum_dir.is_dir():
        raise SystemExit(
            f"Missing {sum_dir}\n"
            "Measure L+R playing together (see eq_sum_check.py) and export into that directory."
        )

    print("Loading individual channel measurements...")
    files = discover_channel_files(data_dir, warn_on_axis_mix=False)
    freq, l_spls = load_measurements(files["L"])
    freq_r, r_spls = load_measurements(files["R"])
    assert_grids_match(freq_r, freq, f"L and R grids differ in {data_dir.name}/.")
    print(f"  L: {len(l_spls)} positions   R: {len(r_spls)} positions")

    orig_avg = {"L": energy_average(l_spls), "R": energy_average(r_spls)}

    print("Loading L+R sum measurements...")
    result, skip_reason = analyze_lr_sum(
        freq,
        orig_avg,
        sum_dir,
        smoothing=SPREAD_SMOOTHING,
        boost_cap=BOOST_CAP,
        veto_db=SUM_VETO_DB,
        f_max=SUM_VETO_FMAX,
        orig_dir_name=data_dir.name,
    )
    if result is None:
        raise SystemExit(
            f"No usable L+R measurements in {sum_dir} ({skip_reason})."
        )
    print(f"  L+R: {len(result.sum_spls)} positions")

    print_sum_report(freq, result, sum_dir)
    plot_sum_figures(freq, orig_avg, result, out_dir)
    print("\nDone.")
    return result


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    data_dir = _resolve_path(args.data_dir) if args.data_dir else ORIG_DIR
    sum_dir = _resolve_path(args.sum_dir) if args.sum_dir else SUM_DIR
    out_dir = _resolve_path(args.out_dir) if args.out_dir else OUTPUT_DIR
    run_sum_check(data_dir=data_dir, sum_dir=sum_dir, out_dir=out_dir)


if __name__ == "__main__":
    main()
