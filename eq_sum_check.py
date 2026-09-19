"""
eq_sum_check.py — L+R sum-response diagnostics and veto.

Reads three batches and reports the one quantity per-channel magnitude EQ
cannot control: what the two speakers actually do *together* at the listening
position.

  * 原始数据/      individual L and R listening-position sweeps (the pipeline's
                   normal input, 8 head positions)
  * L+R合成数据/   the same positions re-measured with BOTH channels playing

The comparison is

    sum_gain(f) = measured L+R (f)  -  incoherent_sum(L_avg, R_avg)(f)

where the second term is the power sum of the two channel averages, i.e. the
level two sources of those magnitudes would reach if their relative phase were
random.  Reference points:

    +3 dB   the two speakers add fully in phase
     0 dB   they add with random relative phase
    << 0    they are cancelling each other

Why bother: per-channel EQ equalises each speaker flat *on its own*, and that
says nothing about the sum.  Two channels can each measure flat and still
cancel at the seat, because cancellation depends on the relative phase the two
paths arrive with -- which no per-channel magnitude filter controls.  Boosting
such a null spends amplifier headroom and driver excursion without filling it.
Where the sum falls well below the incoherent reference, the veto forbids
boost (cuts are never restricted); eq_make.py applies it as a third ceiling.

WHY A SEPARATE L+R MEASUREMENT, RATHER THAN COMPUTING THE SUM:
the individual exports carry `no timing reference`, so their absolute delays
are arbitrary and their phase columns are not mutually comparable -- a
computed complex sum would be meaningless.  Measuring L+R together sidesteps
this entirely: the room performs the sum acoustically, and the microphone just
records the result.  No timing reference is needed for that.

HOW TO MEASURE (REW), matching the existing batches exactly:
  1. Leave both channels connected and playing; select L+R as the measurement
     input so the sweep drives both.
  2. Keep the SAME per-channel output level as the individual sweeps.  This is
     the one thing that can silently corrupt the comparison, and the script
     checks it for you: the sum gain at 2-8 kHz must come out near 0 dB, and
     a batch that misses by more than 3 dB is refused rather than trusted.
  3. Same mic orientation (90 deg, pointing at the ceiling) and the matching
     90-degree calibration file.
  4. Same 6-8 head positions.
  5. Export exactly like the other batches: native resolution, smoothing
     None.  Save into L+R合成数据/ as  "L+R 90-1 ...txt", "L+R 90-2 ...txt".

Run:  py -3 eq_sum_check.py
Writes output/20_sum_gain.png and output/21_sum_vs_channels.png.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from eq_common import (
    GRID_MATCH_ATOL,
    energy_average,
    incoherent_sum_db,
    interference_veto_ceiling,
    load_measurements,
    position_spread,
    save_fig,
    setup_freq_axis,
    smooth_oct,
)
from eq_make import (
    ORIG_DIR,
    OUTPUT_DIR,
    SPREAD_SMOOTHING,
    SUM_DIR,
    SUM_VETO_DB,
    SUM_VETO_FMAX,
)

BANDS = [
    (40, 63), (63, 100), (100, 160), (160, 250), (250, 400),
    (400, 630), (630, 1000), (1000, 2000), (2000, 4000),
    (4000, 8000), (8000, 16000),
]


def load_channel(data_dir: Path, ch: str) -> tuple[np.ndarray, list[np.ndarray]]:
    paths = sorted(data_dir.glob(f"{ch} *.txt"))
    if not paths:
        raise FileNotFoundError(f"No {ch}-channel files in {data_dir}")
    return load_measurements(paths)


def load_sum(data_dir: Path) -> tuple[np.ndarray, list[np.ndarray]]:
    paths = sorted(data_dir.glob("L+R *.txt"))
    if not paths:
        raise FileNotFoundError(
            f"No L+R files in {data_dir}. Expect files named 'L+R 90-1 ...txt'."
        )
    return load_measurements(paths)


def main() -> None:
    if not SUM_DIR.is_dir():
        raise SystemExit(
            f"Missing {SUM_DIR}\n"
            "Measure L+R playing together (see the header of this script for the\n"
            "REW recipe) and export into that directory."
        )

    print("Loading individual channel measurements...")
    freq, l_spls = load_channel(ORIG_DIR, "L")
    freq_r, r_spls = load_channel(ORIG_DIR, "R")
    if len(freq_r) != len(freq) or not np.allclose(
        freq_r, freq, rtol=0, atol=GRID_MATCH_ATOL
    ):
        raise ValueError("L and R grids differ in 原始数据/.")
    print(f"  L: {len(l_spls)} positions   R: {len(r_spls)} positions")

    print("Loading L+R sum measurements...")
    sum_freq, sum_spls = load_sum(SUM_DIR)
    if len(sum_freq) != len(freq) or not np.allclose(
        sum_freq, freq, rtol=0, atol=GRID_MATCH_ATOL
    ):
        raise ValueError(f"Grid mismatch between {ORIG_DIR.name}/ and {SUM_DIR.name}/.")
    print(f"  L+R: {len(sum_spls)} positions")

    l_avg = energy_average(l_spls)
    r_avg = energy_average(r_spls)
    sum_avg = energy_average(sum_spls)

    # Smoothed at the same bandwidth the pipeline's consistency gate uses, so a
    # veto marks a band rather than a handful of isolated points.
    sum_gain = smooth_oct(
        freq, sum_avg - incoherent_sum_db(l_avg, r_avg), SPREAD_SMOOTHING
    )
    power_sum = incoherent_sum_db(l_avg, r_avg)

    print("\n=== Sum gain vs incoherent power sum (dB) ===")
    print("  +3 in phase | 0 random phase | negative = cancelling")
    print("  band (Hz)       mean     min     max    verdict")
    for lo, hi in BANDS:
        m = (freq >= lo) & (freq < hi)
        if not m.any():
            continue
        seg = sum_gain[m]
        flag = "CANCELLING" if seg.min() < SUM_VETO_DB and lo < SUM_VETO_FMAX else ""
        print(
            f"  {lo:>5d}-{hi:<6d}  {seg.mean():+6.2f}  {seg.min():+6.2f}  "
            f"{seg.max():+6.2f}   {flag}"
        )

    hf = (freq >= 2000) & (freq <= 8000)
    hf_median = float(np.median(sum_gain[hf]))
    print(f"\n  Sanity check, 2-8 kHz (should be ~0 dB): {hf_median:+.2f} dB median")
    if abs(hf_median) <= 3.0:
        print("  -> sweep levels look consistent; the comparison is valid.")
    else:
        print(
            "  -> REFUSED as a basis for EQ: the L+R sweep did not drive the two\n"
            "     channels at the same level the individual sweeps used, so the\n"
            "     ratio is offset. Re-measure before acting on this."
        )

    veto = interference_veto_ceiling(
        freq, sum_gain, cap=9.0, veto_db=SUM_VETO_DB, f_max=SUM_VETO_FMAX
    )
    vetoed = veto <= 0.0
    if vetoed.any():
        vf = freq[vetoed]
        print(
            f"\n  Boost forbidden at {int(vetoed.sum())} point(s), "
            f"{vf.min():.0f}-{vf.max():.0f} Hz."
        )
        print(f"  eq_make.py applies this automatically whenever {SUM_DIR.name}/ is present.")
    else:
        print(
            f"\n  No cancellation deeper than {SUM_VETO_DB:.0f} dB below "
            f"{SUM_VETO_FMAX:.0f} Hz -- nothing to veto."
        )

    spread = position_spread(sum_spls, freq, smoothing=SPREAD_SMOOTHING)
    print(
        f"\n  L+R inter-position spread: median {np.median(spread):.1f} dB, "
        f"max {spread.max():.1f} dB"
    )

    OUTPUT_DIR.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.axhline(3.0, color="green", linewidth=1.0, linestyle=":",
               label="+3 dB (fully in phase)")
    ax.axhline(0.0, color="grey", linewidth=1.0, linestyle=":",
               label="0 dB (random relative phase)")
    ax.axhline(SUM_VETO_DB, color="red", linewidth=1.0, linestyle="--",
               label=f"{SUM_VETO_DB:.0f} dB (boost vetoed below)")
    ax.axvline(SUM_VETO_FMAX, color="red", linewidth=0.8, alpha=0.4)
    ax.plot(freq, sum_gain, linewidth=1.8, color="purple",
            label="Measured L+R minus incoherent sum")
    ax.set_title("L+R sum gain — how the two speakers combine at the listening position")
    ax.set_ylim(-12, 6)
    setup_freq_axis(ax, ylabel="Sum gain (dB)")
    save_fig(fig, OUTPUT_DIR, "20_sum_gain.png")

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(freq, sum_avg, linewidth=1.8, color="purple", label="Measured L+R (avg)")
    ax.plot(freq, power_sum, linewidth=1.5, color="grey", linestyle="--",
            label="Incoherent power sum of L, R")
    ax.plot(freq, l_avg, linewidth=1.2, color="steelblue", alpha=0.6, label="L alone (avg)")
    ax.plot(freq, r_avg, linewidth=1.2, color="darkorange", alpha=0.6, label="R alone (avg)")
    rms_lr = float(np.sqrt(np.mean((l_avg - r_avg) ** 2)))
    ax.set_title(f"Channels vs their sum  (L vs R differ by {rms_lr:.2f} dB RMS broadband)")
    ax.set_ylim(50, 100)
    setup_freq_axis(ax)
    save_fig(fig, OUTPUT_DIR, "21_sum_vs_channels.png")

    print("\nDone.")


if __name__ == "__main__":
    main()
