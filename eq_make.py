"""
eq_make.py — Daily-use room/desktop EQ generator.

Reads listening-position measurements (default: ``原始数据/``), computes
per-channel Equalizer APO corrections with shared midrange centring,
variable-bandwidth smoothing, physical/consistency/L+R-sum boost ceilings,
and cut-only L/R balance trimming, and writes GraphicEQ text plus
minimum-phase stereo FIR WAV kernels into ``output/`` (or ``--out-dir``).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from eq_dsp import (
    LR_BALANCE_BAND,
    LR_BALANCE_FADE_TO,
    LR_BALANCE_MAX,
    RewParser,
    SumCheckResult,
    analyze_lr_sum,
    assert_grids_match,
    compute_correction,
    consistency_boost_ceiling,
    design_minimum_phase_ir,
    discover_channel_files,
    energy_average,
    harman_nearfield_target,
    ir_magnitude_db,
    load_measurements,
    log_interp,
    lr_balance_trim,
    lr_divergence_table,
    physical_boost_ceiling,
    position_spread,
    read_ir_wav,
    residual_stats,
    save_fig,
    setup_freq_axis,
    variable_smooth_oct,
    write_graphic_eq as write_graphic_eq_file,
    write_stereo_ir_wav,
)


BASE = Path(__file__).resolve().parent
OUTPUT_DIR = BASE / "output"
ORIG_DIR = BASE / "原始数据"
SUM_DIR = BASE / "L+R合成数据"

# --- Boost limiting & cut floor -------------------------------------------
# Cuts are limited only by CUT_FLOOR (-24 dB): removing energy is safe and
# avoids flattening deep room-mode peaks at an artificial -18 dB ceiling.
# Boost is bounded by physical driver limits, inter-position consistency, and
# (when SUM_DIR is present) the measured L+R interference veto.
BOOST_CAP = 6.0
PHYSICAL_CEILING_POINTS: list[tuple[float, float]] = [
    (20.0, 0.0),
    (40.0, 0.0),
    (70.0, 2.0),
    (100.0, 4.0),
    (150.0, 6.0),
]
SPREAD_TOLERANCE = 1.0
SPREAD_SLOPE = 1.5
BASS_FLOOR = 40.0
CUT_FLOOR = -24.0

# Convolution IR parameters (131072 taps = 2.73 s @ 48 kHz, minimum phase).
IR_N = 131072
IR_FS_LIST = (48000, 44100)
IR_READBACK_WARN_DB = 1.0
IR_READBACK_FAIL_DB = 3.0

# --- Correction smoothing ------------------------------------------------
# Split-half reliability across 8 listening positions shows fine structure
# below ~600 Hz is reproducible down to 1/24 oct (r >= 0.93), while HF above
# 2 kHz stays at 1/6 oct (widening to 1/3 degraded both average & per-seat
# residuals).  SPREAD_SMOOTHING deliberately stays at 1/6 oct so narrow
# frequency shifts between positions are not misread as amplitude spread.
SMOOTH_NODES: list[tuple[float, float]] = [
    (20.0, 1 / 24),
    (600.0, 1 / 24),
    (2000.0, 1 / 6),
    (24000.0, 1 / 6),
]
SPREAD_SMOOTHING = 1 / 6

# --- Optional third boost ceiling: measured L+R interference --------------
SUM_VETO_DB = -2.0
SUM_VETO_FMAX = 250.0

PostClampHook = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class RoomEQConfig:
    """Explicit configuration for :func:`compute_room_eq` and :func:`run_room_eq`."""

    data_dir: Path = ORIG_DIR
    sum_dir: Path | None = SUM_DIR
    output_dir: Path = OUTPUT_DIR
    spread_ref_dir: Path | None = None
    spread_margin: float = 0.0
    physical_ceiling_points: tuple[tuple[float, float], ...] = tuple(
        PHYSICAL_CEILING_POINTS
    )
    boost_cap: float = BOOST_CAP
    cut_floor: float = CUT_FLOOR
    bass_floor: float = BASS_FLOOR
    spread_tolerance: float = SPREAD_TOLERANCE
    spread_slope: float = SPREAD_SLOPE
    spread_smoothing: float = SPREAD_SMOOTHING
    smooth_nodes: tuple[tuple[float, float], ...] = tuple(SMOOTH_NODES)
    sum_veto_db: float = SUM_VETO_DB
    sum_veto_fmax: float = SUM_VETO_FMAX
    ir_n: int = IR_N
    ir_fs_list: tuple[int, ...] = IR_FS_LIST
    ir_readback_warn_db: float = IR_READBACK_WARN_DB
    ir_readback_fail_db: float = IR_READBACK_FAIL_DB
    post_clamp_hook: PostClampHook | None = None
    parser: RewParser | None = None


@dataclass(frozen=True)
class RoomBatch:
    """Parsed per-channel room measurements on a verified shared frequency grid."""

    files: dict[str, list[Path]]
    freq: np.ndarray
    spls: dict[str, list[np.ndarray]]
    orig_avg: dict[str, np.ndarray]
    orig_spread: dict[str, np.ndarray]


@dataclass(frozen=True)
class RoomEQResult:
    """Complete computed outputs of a room EQ run (before disk I/O / plotting)."""

    batch: RoomBatch
    orig_sm: dict[str, np.ndarray]
    common_ref: float
    target: np.ndarray
    lr_level_diff: float
    effective_spread: dict[str, np.ndarray]
    physical_ceiling: np.ndarray
    sum_result: SumCheckResult | None
    sum_skip_reason: str | None
    ceiling: dict[str, np.ndarray]
    common_offset: float
    eq_freq: dict[str, np.ndarray]
    eq_gain: dict[str, np.ndarray]
    demand: dict[str, np.ndarray]
    limited: dict[str, np.ndarray]
    shortfall: dict[str, np.ndarray]
    vetoed: np.ndarray
    floored: dict[str, np.ndarray]
    predicted_pre: dict[str, np.ndarray]
    div_pre: np.ndarray
    trim: dict[str, np.ndarray]
    div_post: np.ndarray
    predicted: dict[str, np.ndarray]
    shape_residual: dict[str, np.ndarray]


def _resolve_path(raw: str | Path) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else BASE / p


def room_smooth(freq: np.ndarray, spl: np.ndarray) -> np.ndarray:
    """The room pipeline's smoothing: variable bandwidth per SMOOTH_NODES."""
    return variable_smooth_oct(freq, spl, SMOOTH_NODES)


def _discover_orig_files(data_dir: Path) -> dict[str, list[Path]]:
    """Backward-compatible alias for :func:`discover_channel_files`."""
    return discover_channel_files(data_dir)


def make_eq(
    freq: np.ndarray,
    raw_spl: np.ndarray,
    target: np.ndarray,
    boost_ceiling: np.ndarray,
    level_offset: float | None = None,
    *,
    bass_floor: float = BASS_FLOOR,
    cut_floor: float = CUT_FLOOR,
    boost_cap: float = BOOST_CAP,
    smoother: Callable[[np.ndarray, np.ndarray], np.ndarray] = room_smooth,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute full-resolution correction = target - smooth(raw_spl) with ceilings."""
    # bass_taper with equal endpoints = hard floor, no ramp, so cuts below
    # ~65 Hz are not attenuated while positive boosts follow physical_ceiling.
    correction, used_offset = compute_correction(
        freq,
        raw_spl,
        target,
        smoothing=smoother,
        level_offset=level_offset,
        bass_taper=(bass_floor, bass_floor),
        clip=(cut_floor, boost_cap),
        boost_ceiling=boost_ceiling,
    )
    return freq, correction, used_offset


def write_graphic_eq(
    path: Path, out_freq: np.ndarray, out_gain: np.ndarray
) -> None:
    # No Preamp line: overall level is the user's own adjustment.
    write_graphic_eq_file(path, out_freq, out_gain)
    max_boost = float(np.max(out_gain))
    print(
        f"  Written: {path}  ({len(out_freq)} bands, "
        f"max boost={max_boost:+.1f} dB - Preamp is yours to set)"
    )


def _image_band_rms(freq: np.ndarray, div: np.ndarray) -> float:
    """RMS of the L/R divergence across the stereo-image protection band."""
    lo, hi = LR_BALANCE_BAND
    m = (freq >= lo) & (freq <= hi)
    return float(np.sqrt(np.mean(div[m] ** 2))) if np.any(m) else 0.0


def _print_divergence(
    freq: np.ndarray, before: np.ndarray, after: np.ndarray | None = None
) -> None:
    """Print per-third-octave L/R divergence table."""
    rows = lr_divergence_table(freq, before)
    tail_by_f = dict(lr_divergence_table(freq, after)) if after is not None else None
    if tail_by_f is None:
        print(f"    {'band':>9}  {'L-R':>8}")
    else:
        print(f"    {'band':>9}  {'before':>8}  {'after':>8}")
    for fc, v in rows:
        if tail_by_f is None:
            flag = (
                "  <-- over 2 dB"
                if abs(v) > 2.0
                else ("  <-- over 1 dB" if abs(v) > 1.0 else "")
            )
            print(f"    {fc:>6.0f} Hz  {v:>+8.2f}{flag}")
        else:
            w = tail_by_f.get(fc, float("nan"))
            flag = "  <-- still over 1 dB" if abs(w) > 1.0 else ""
            print(f"    {fc:>6.0f} Hz  {v:>+8.2f}  {w:>+8.2f}{flag}")


def load_room_batch(
    data_dir: Path,
    *,
    spread_smoothing: float = SPREAD_SMOOTHING,
    parser: RewParser | None = None,
) -> RoomBatch:
    """Load L and R sweeps from *data_dir*, verify shared grid, and compute averages."""
    files = discover_channel_files(data_dir)
    spls_by_ch: dict[str, list[np.ndarray]] = {}
    orig_avg: dict[str, np.ndarray] = {}
    orig_spread: dict[str, np.ndarray] = {}
    freq: np.ndarray | None = None

    for ch, paths in files.items():
        freq_ch, spls = load_measurements(paths, parser=parser)
        if freq is None:
            freq = freq_ch
        else:
            assert_grids_match(
                freq_ch, freq, f"Frequency grid mismatch in {ch} measurements."
            )
        spls_by_ch[ch] = spls
        orig_avg[ch] = energy_average(spls)
        orig_spread[ch] = position_spread(spls, freq_ch, smoothing=spread_smoothing)

    if freq is None:
        raise ValueError("No room measurements were loaded.")
    return RoomBatch(
        files=files,
        freq=freq,
        spls=spls_by_ch,
        orig_avg=orig_avg,
        orig_spread=orig_spread,
    )


def load_spread_prior(
    ref_dir: Path,
    target_freq: np.ndarray,
    *,
    margin: float = 0.0,
    smoothing: float = 1 / 6,
    parser: RewParser | None = None,
) -> dict[str, np.ndarray]:
    """Compute per-channel inter-position spread from *ref_dir* on *target_freq*."""
    if margin < 0.0:
        raise ValueError(f"spread_margin cannot be negative, got {margin}.")
    prior: dict[str, np.ndarray] = {}
    log_target = np.log2(target_freq)
    for ch in ("L", "R"):
        paths = sorted(ref_dir.glob(f"{ch} *.txt"))
        if len(paths) < 2:
            raise ValueError(
                f"{ref_dir.name}: {ch} has {len(paths)} file(s) — a spread prior "
                "needs at least 2."
            )
        ch_freq, spls = load_measurements(paths, parser=parser)
        raw_prior = position_spread(spls, ch_freq, smoothing=smoothing) + margin
        prior[ch] = np.interp(log_target, np.log2(ch_freq), raw_prior)
    return prior


def compute_room_eq(batch: RoomBatch, config: RoomEQConfig) -> RoomEQResult:
    """Pure DSP computation of the stereo room EQ (no disk writes or plots)."""
    freq = batch.freq
    nodes = list(config.smooth_nodes)

    def smoother(f: np.ndarray, s: np.ndarray) -> np.ndarray:
        return variable_smooth_oct(f, s, nodes)

    orig_sm = {ch: smoother(freq, batch.orig_avg[ch]) for ch in ("L", "R")}
    idx_1k = int(np.argmin(np.abs(freq - 1000)))
    common_ref = float((orig_sm["L"][idx_1k] + orig_sm["R"][idx_1k]) / 2)
    target = harman_nearfield_target(freq, common_ref)

    mid = (freq >= 200) & (freq <= 8000)
    lr_level_diff = float(np.mean(orig_sm["L"][mid]) - np.mean(orig_sm["R"][mid]))

    if config.spread_ref_dir is not None:
        effective_spread = load_spread_prior(
            config.spread_ref_dir,
            freq,
            margin=config.spread_margin,
            parser=config.parser,
        )
    else:
        effective_spread = dict(batch.orig_spread)

    physical_ceiling = physical_boost_ceiling(
        freq, list(config.physical_ceiling_points), config.boost_cap
    )

    if config.sum_dir is not None:
        sum_result, sum_skip_reason = analyze_lr_sum(
            freq,
            batch.orig_avg,
            config.sum_dir,
            smoothing=config.spread_smoothing,
            boost_cap=config.boost_cap,
            veto_db=config.sum_veto_db,
            f_max=config.sum_veto_fmax,
            orig_dir_name=config.data_dir.name,
            parser=config.parser,
        )
    else:
        sum_result, sum_skip_reason = None, "disabled (--no-sum)"

    sum_veto = sum_result.ceiling if (sum_result is not None and sum_result.valid) else None
    vetoed = (
        sum_result.vetoed_mask
        if (sum_result is not None and sum_result.valid)
        else np.zeros(len(freq), dtype=bool)
    )

    ceiling: dict[str, np.ndarray] = {}
    for ch in ("L", "R"):
        consistency = consistency_boost_ceiling(
            effective_spread[ch],
            config.boost_cap,
            config.spread_tolerance,
            config.spread_slope,
        )
        ceiling[ch] = np.minimum(physical_ceiling, consistency)
        if sum_veto is not None:
            ceiling[ch] = np.minimum(ceiling[ch], sum_veto)

    # Pass 1: each channel's natural mid-band offset.
    natural_offsets = {
        ch: make_eq(
            freq,
            batch.orig_avg[ch],
            target,
            ceiling[ch],
            bass_floor=config.bass_floor,
            cut_floor=config.cut_floor,
            boost_cap=config.boost_cap,
            smoother=smoother,
        )[2]
        for ch in ("L", "R")
    }
    common_offset = (natural_offsets["L"] + natural_offsets["R"]) / 2.0

    # Pass 2: shared offset + optional post-clamp hook (e.g. subsonic HPF).
    eq_freq: dict[str, np.ndarray] = {}
    eq_gain: dict[str, np.ndarray] = {}
    demand: dict[str, np.ndarray] = {}
    limited: dict[str, np.ndarray] = {}
    shortfall: dict[str, np.ndarray] = {}
    floored: dict[str, np.ndarray] = {}
    useful = freq >= config.bass_floor

    for ch in ("L", "R"):
        eq_freq[ch], gain_ch, _ = make_eq(
            freq,
            batch.orig_avg[ch],
            target,
            ceiling[ch],
            level_offset=common_offset,
            bass_floor=config.bass_floor,
            cut_floor=config.cut_floor,
            boost_cap=config.boost_cap,
            smoother=smoother,
        )
        if config.post_clamp_hook is not None:
            gain_ch = np.maximum(config.post_clamp_hook(freq, gain_ch), config.cut_floor)
        eq_gain[ch] = gain_ch

        # Judge ceiling engagement against raw demand (pre post-clamp shaping
        # such as protective HPF or balance trim) so ceiling reports stay exact.
        ch_demand = target - orig_sm[ch] - common_offset
        upper = np.minimum(config.boost_cap, ceiling[ch])
        ch_limited = (ch_demand > 0) & (ch_demand >= upper - 1e-9) & useful & ~vetoed
        demand[ch] = ch_demand
        limited[ch] = ch_limited
        shortfall[ch] = np.where(ch_limited, ch_demand - upper, 0.0)
        floored[ch] = gain_ch <= config.cut_floor + 1e-9

    # Explicit L/R balance layer (cut-only, 1/3 oct smoothed).
    predicted_pre = {
        ch: orig_sm[ch] + log_interp(freq, eq_freq[ch], eq_gain[ch])
        for ch in ("L", "R")
    }
    div_pre = predicted_pre["L"] - predicted_pre["R"]
    trim_l, trim_r = lr_balance_trim(freq, predicted_pre["L"], predicted_pre["R"])
    trim = {"L": trim_l, "R": trim_r}

    if trim_l.any() or trim_r.any():
        for ch in ("L", "R"):
            eq_gain[ch] = np.maximum(eq_gain[ch] - trim[ch], config.cut_floor)
        div_post = div_pre - (trim_l - trim_r)
    else:
        div_post = div_pre

    predicted = {
        ch: orig_sm[ch] + log_interp(freq, eq_freq[ch], eq_gain[ch])
        for ch in ("L", "R")
    }
    # Add common_offset back when judging shape residual: the offset is an
    # intentional level shift that centres the stereo image.
    shape_residual = {ch: predicted[ch] + common_offset for ch in ("L", "R")}

    return RoomEQResult(
        batch=batch,
        orig_sm=orig_sm,
        common_ref=common_ref,
        target=target,
        lr_level_diff=lr_level_diff,
        effective_spread=effective_spread,
        physical_ceiling=physical_ceiling,
        sum_result=sum_result,
        sum_skip_reason=sum_skip_reason,
        ceiling=ceiling,
        common_offset=common_offset,
        eq_freq=eq_freq,
        eq_gain=eq_gain,
        demand=demand,
        limited=limited,
        shortfall=shortfall,
        vetoed=vetoed,
        floored=floored,
        predicted_pre=predicted_pre,
        div_pre=div_pre,
        trim=trim,
        div_post=div_post,
        predicted=predicted,
        shape_residual=shape_residual,
    )


def print_room_diagnostics(result: RoomEQResult, config: RoomEQConfig) -> None:
    """Print ceiling summaries, L+R sum check status, and L/R balance table."""
    freq = result.batch.freq
    useful = freq >= config.bass_floor
    sum_res = result.sum_result

    if sum_res is None:
        print(f"  L+R sum check: skipped ({result.sum_skip_reason})")
    else:
        print(
            f"  L+R sum check: {len(sum_res.paths)} positions, sum gain vs incoherent sum "
            f"= {sum_res.hf_median_db:+.1f} dB median at 2-8 kHz (expect ~0)"
        )
        if not sum_res.valid:
            print(
                "    WARNING: that is too far from 0 dB to trust — the L+R sweep was "
                "probably not at the same per-channel output level as the individual "
                "sweeps. Veto layer NOT applied; re-measure before relying on it."
            )
        elif sum_res.vetoed_mask.any():
            vf = freq[sum_res.vetoed_mask]
            print(
                f"    veto: boost forbidden at {int(sum_res.vetoed_mask.sum())} point(s), "
                f"{vf.min():.0f}-{vf.max():.0f} Hz — the measured sum falls more than "
                f"{-config.sum_veto_db:.0f} dB below the incoherent sum there, so L and R are "
                "cancelling and boost cannot fill it."
            )
        else:
            print(
                f"    veto: nothing forbidden — no L/R cancellation below "
                f"{config.sum_veto_fmax:.0f} Hz exceeds {-config.sum_veto_db:.0f} dB."
            )

    for label, lo, hi in [("45-70 Hz", 45, 70), ("70-150 Hz", 70, 150), ("150 Hz+", 150, 20000)]:
        band = (freq >= lo) & (freq <= hi)
        print(
            f"  boost ceiling {label:>10}: physical {result.physical_ceiling[band].min():+.1f}..{result.physical_ceiling[band].max():+.1f} dB   "
            + "   ".join(
                f"{ch} final {result.ceiling[ch][band].min():+.1f}..{result.ceiling[ch][band].max():+.1f}"
                for ch in ("L", "R")
            )
        )

    for ch in ("L", "R"):
        gain = result.eq_gain[ch]
        rms = float(np.sqrt(np.mean(gain**2)))
        lim = result.limited[ch]
        sf = result.shortfall[ch]
        print(
            f"  {ch}: gain [{gain.min():+.1f}, {gain.max():+.1f}] dB  "
            f"RMS={rms:.1f} dB  ceiling-limited at {int(lim.sum())} of {int(useful.sum())} points"
            + (
                f" (worst shortfall {sf.max():.1f} dB at "
                f"{freq[int(np.argmax(sf))]:.0f} Hz)"
                if lim.any()
                else ""
            )
            + (
                f"  (+{int(result.vetoed.sum())} vetoed by the L+R sum check)"
                if result.vetoed.any()
                else ""
            )
        )
        if result.floored[ch].any():
            ff = freq[result.floored[ch]]
            print(
                f"    NOTE: {int(result.floored[ch].sum())} point(s) clipped at the "
                f"{config.cut_floor:.0f} dB cut floor, {ff.min():.0f}-{ff.max():.0f} Hz. "
                "A peak needing more cut than that wants absorption or a speaker/listener move, not EQ."
            )

    print(
        f"\n  Measured L-R midrange level: {result.lr_level_diff:+.2f} dB "
        f"(positive = L louder) - corrected to centre via shared offset {result.common_offset:+.2f} dB"
    )

    band_lo, band_hi = LR_BALANCE_BAND
    band_label = f"{band_lo:.0f} Hz-{band_hi / 1000:.1f} kHz"
    print("\nL/R divergence left by the correction (positive = L louder):")
    _print_divergence(freq, result.div_pre)
    print(f"    {band_label} L-R RMS: {_image_band_rms(freq, result.div_pre):.2f} dB")

    if any(t.any() for t in result.trim.values()):
        print(
            f"  Balancing with cut only ({LR_BALANCE_MAX:.0f} dB cap, fade to "
            f"{LR_BALANCE_FADE_TO / 1000:.0f} kHz) - no boost ceiling is touched:"
        )
        _print_divergence(freq, result.div_pre, result.div_post)
        for ch in ("L", "R"):
            if result.trim[ch].any():
                print(
                    f"    {ch}: max trim {result.trim[ch].max():.2f} dB at "
                    f"{freq[int(np.argmax(result.trim[ch]))]:.0f} Hz"
                )
        print(
            f"    {band_label} L-R RMS: {_image_band_rms(freq, result.div_pre):.2f} "
            f"-> {_image_band_rms(freq, result.div_post):.2f} dB"
        )
        capped = (np.abs(result.div_post) > 0.5) & (freq >= band_lo) & (freq <= band_hi)
        if capped.any():
            print(
                f"    NOTE: {int(capped.sum())} point(s) still diverge more than 0.5 dB "
                "after trimming - capped, at the cut floor, or a null the other "
                "channel cannot be pulled down to (see the table above)."
            )
    else:
        print("  No L/R balancing needed - the two channels already agree.")


def write_room_artifacts(result: RoomEQResult, config: RoomEQConfig) -> float:
    """Write GraphicEQ text files and minimum-phase WAV IRs, verifying read-back."""
    freq = result.batch.freq
    out_dir = config.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\nWriting EQ configs...")
    write_graphic_eq(out_dir / "left_eq.txt", result.eq_freq["L"], result.eq_gain["L"])
    write_graphic_eq(out_dir / "right_eq.txt", result.eq_freq["R"], result.eq_gain["R"])

    print(f"\nDesigning minimum-phase convolution IRs ({config.ir_n} taps, refined)...")
    ir_readback_worst = 0.0
    for ir_fs in config.ir_fs_list:
        irs = {
            ch: design_minimum_phase_ir(
                freq, result.eq_gain[ch], fs=ir_fs, n_fft=config.ir_n
            )
            for ch in ("L", "R")
        }
        ir_path = out_dir / f"room_eq_{ir_fs}Hz.wav"
        peak = write_stereo_ir_wav(ir_path, irs["L"], irs["R"], fs=ir_fs)
        wav_channels, wav_fs = read_ir_wav(ir_path)
        for idx, ch in enumerate(("L", "R")):
            err = ir_magnitude_db(wav_channels[idx], freq, fs=wav_fs) - result.eq_gain[ch]
            worst = float(np.abs(err).max())
            print(
                f"  {ir_fs} Hz {ch}: read-back vs correction  "
                f"max={worst:.3f} dB  RMS={np.sqrt(np.mean(err ** 2)):.4f} dB"
            )
            if worst > config.ir_readback_fail_db:
                raise RuntimeError(
                    f"{ir_path.name} {ch}: IR magnitude departs from the requested "
                    f"correction by {worst:.2f} dB (limit {config.ir_readback_fail_db:.1f}). "
                    "Refusing to write a correction this file does not implement."
                )
            if worst > config.ir_readback_warn_db:
                print(
                    f"    WARNING: {worst:.2f} dB is above the {config.ir_readback_warn_db:.1f} dB "
                    "fidelity target - a very steep cut the FIR could not track. "
                    "Reported in the summary; not a channel-mapping error."
                )
            ir_readback_worst = max(ir_readback_worst, worst)
        print(
            f"  Written: {ir_path}  (stereo 32-bit float, IR peak {peak:.2f}, "
            "no normalization - level is yours)"
        )
    return ir_readback_worst


def plot_room_figures(result: RoomEQResult, config: RoomEQConfig) -> float:
    """Generate diagnostic plots 15-19 into ``config.output_dir``; return L-R RMS."""
    freq = result.batch.freq
    out_dir = config.output_dir
    mask = (freq >= 40) & (freq <= 10000)

    print("\nGenerating plots...")
    for ch, color in [("L", "steelblue"), ("R", "darkorange")]:
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(freq, result.orig_sm[ch], label="Raw measurement (avg)", linewidth=1.5, color=color, alpha=0.55)
        ax.plot(freq, result.predicted[ch], label="Predicted after EQ", linewidth=2.0, color=color)
        ax.plot(freq, result.target, label="Target (Harman-Nearfield)", linewidth=1.5, linestyle=":", color="red")
        rms, _ = residual_stats(result.shape_residual[ch], result.target, mask)
        ax.set_title(f"{ch} Channel: EQ prediction  (shape RMS vs target: {rms:.2f} dB)")
        ax.set_ylim(50, 100)
        setup_freq_axis(ax)
        save_fig(fig, out_dir, f"15_{ch}_fresh_eq.png")

    fig, ax = plt.subplots(figsize=(11, 5))
    for ch, color in [("L", "steelblue"), ("R", "darkorange")]:
        ax.plot(freq, result.predicted[ch], label=f"{ch} predicted", linewidth=2, color=color)
    ax.plot(freq, result.target, label="Target (Harman-Nearfield)", linewidth=1.5, linestyle=":", color="red")
    diff = result.predicted["L"] - result.predicted["R"]
    rms_lr = float(np.sqrt(np.mean(diff[mask] ** 2)))
    ax.set_title(f"L vs R - EQ predicted  (L-R RMS: {rms_lr:.2f} dB)")
    ax.set_ylim(50, 100)
    setup_freq_axis(ax)
    save_fig(fig, out_dir, "16_LR_fresh_eq.png")

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.axhline(0, color="red", linewidth=1, linestyle="--", label="Target")
    ax.axhspan(-3, 3, color="green", alpha=0.08, label="+/-3 dB zone")
    for ch, color in [("L", "steelblue"), ("R", "darkorange")]:
        ax.plot(freq, result.predicted[ch] - result.target, label=f"{ch} predicted residual", linewidth=1.5, color=color)
    ax.set_ylim(-10, 10)
    ax.set_title("EQ - Predicted Residual vs Harman-Nearfield Target")
    setup_freq_axis(ax, ylabel="Deviation from target (dB)")
    save_fig(fig, out_dir, "17_residual_fresh_eq.png")

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for ch, color in [("L", "steelblue"), ("R", "darkorange")]:
        ax.plot(
            freq,
            result.batch.orig_avg[ch],
            linewidth=0.9,
            color=color,
            alpha=0.35,
            label=f"{ch} energy-avg (raw, {len(result.batch.files[ch])} files)",
        )
        ax.plot(
            freq,
            result.orig_sm[ch],
            linewidth=2.0,
            color=color,
            label=f"{ch} avg + variable smooth (1/24-1/6 oct)",
        )
    ax.plot(freq, result.target, linewidth=1.5, linestyle=":", color="red", label="Target (Harman-Nearfield)")
    ax.axvline(1000, color="gray", linewidth=1, linestyle="--", alpha=0.6)
    ax.text(1050, 55, f"1 kHz anchor = {result.common_ref:.1f} dB", fontsize=9, color="gray")
    ax.set_ylim(35, 100)
    ax.set_title("Energy-Averaged L/R (raw vs variable-smoothed) vs Target")
    setup_freq_axis(ax)
    save_fig(fig, out_dir, "18_avg_LR_vs_target.png")

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, ch, color in zip(axes, ("L", "R"), ("steelblue", "darkorange")):
        ax.axhline(0, color="gray", linewidth=0.8)
        ax.plot(freq, result.demand[ch], linewidth=1.0, color="gray", linestyle="--", label="Raw demand (target - measured)")
        ax.plot(freq, result.physical_ceiling, linewidth=1.2, color="green", linestyle=":", label="Physical ceiling")
        ax.plot(freq, result.ceiling[ch], linewidth=1.5, color="red", label="Final ceiling (physical & consistency)")
        ax.plot(freq, result.eq_gain[ch], linewidth=2.0, color=color, label=f"{ch} applied correction")
        ax.plot(freq, result.effective_spread[ch], linewidth=1.0, color="purple", alpha=0.6, label="Inter-position spread (sd)")
        ax.set_ylim(-20, 14)
        ax.set_title(f"{ch} - boost ceiling vs demand")
        setup_freq_axis(ax, ylabel="Gain (dB)")
    axes[0].set_xlabel("")
    save_fig(fig, out_dir, "19_boost_ceiling.png")
    return rms_lr


def print_room_summary(
    result: RoomEQResult,
    config: RoomEQConfig,
    ir_readback_worst: float,
    rms_lr: float,
) -> None:
    freq = result.batch.freq
    mask = (freq >= 40) & (freq <= 10000)
    mask_mid = (freq >= 100) & (freq <= 10000)

    print("\n" + "=" * 60)
    print("EQ Summary")
    print("=" * 60)
    for ch in ("L", "R"):
        rms, peak = residual_stats(result.shape_residual[ch], result.target, mask)
        rms_mid, _ = residual_stats(result.shape_residual[ch], result.target, mask_mid)
        raw_rms, _ = residual_stats(result.predicted[ch], result.target, mask)
        print(
            f"  {ch}: shape residual  40Hz-10kHz RMS={rms:.2f} dB  "
            f"100Hz-10kHz RMS={rms_mid:.2f} dB  peak={peak:.1f} dB   "
            f"(offset {result.common_offset:+.2f} dB included: {raw_rms:.2f} dB)"
        )
    print(
        f"\n  Shared offset removed: {result.common_offset:+.2f} dB "
        "(this is the intentional level centring, not a correction error)"
    )
    print(f"  IR read-back worst-case magnitude error: {ir_readback_worst:.2f} dB")
    print(f"  Measured L-R midrange level diff: {result.lr_level_diff:+.2f} dB (corrected to centre)")
    print(f"  L/R predicted difference: {rms_lr:.2f} dB RMS")
    print(f"\nAll outputs saved to: {config.output_dir}")
    print("Done.")


def run_room_eq(config: RoomEQConfig, *, batch: RoomBatch | None = None) -> RoomEQResult:
    """Execute the full room EQ workflow: load, compute, report, write, and plot."""
    config.output_dir.mkdir(parents=True, exist_ok=True)
    if batch is None:
        print("Loading original measurements (APO bypassed)...")
        batch = load_room_batch(
            config.data_dir,
            spread_smoothing=config.spread_smoothing,
            parser=config.parser,
        )
    else:
        print("Loading original measurements (APO bypassed)...")

    result = compute_room_eq(batch, config)
    for ch in ("L", "R"):
        sp = result.effective_spread[ch]
        print(
            f"  {ch}: {len(batch.files[ch])} positions, inter-position spread "
            f"median {np.median(sp):.1f} dB, max {sp.max():.1f} dB"
        )

    idx_1k = int(np.argmin(np.abs(batch.freq - 1000)))
    print(f"  Common ref (1kHz avg): {result.common_ref:.1f} dB")
    for ch in ("L", "R"):
        print(f"  {ch}: 1kHz = {result.orig_sm[ch][idx_1k]:.1f} dB")

    print("\nComputing EQ corrections (variable smooth 1/24->1/6, boost ceilings)...")
    print_room_diagnostics(result, config)
    ir_readback_worst = write_room_artifacts(result, config)
    rms_lr = plot_room_figures(result, config)
    print_room_summary(result, config, ir_readback_worst, rms_lr)
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Equalizer APO room EQ corrections from REW exports."
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="measurement directory holding L/R sweeps (default: 原始数据)",
    )
    parser.add_argument(
        "--sum-dir",
        default=None,
        help="directory holding L+R *.txt sweeps (default: L+R合成数据 for default batch, or --data-dir otherwise)",
    )
    parser.add_argument(
        "--no-sum",
        action="store_true",
        help="disable the optional L+R interference veto layer",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="output directory (default: output)",
    )
    parser.add_argument(
        "--spread-ref",
        default=None,
        help="optional alternate batch supplying the inter-position spread prior",
    )
    parser.add_argument(
        "--spread-margin",
        type=float,
        default=0.0,
        help="dB added to the --spread-ref prior (default: 0.0)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, *, parser: RewParser | None = None) -> None:
    args = parse_args(argv)
    data_dir = _resolve_path(args.data_dir) if args.data_dir else ORIG_DIR
    if args.no_sum:
        sum_dir = None
    elif args.sum_dir is not None:
        sum_dir = _resolve_path(args.sum_dir)
    elif data_dir == ORIG_DIR:
        sum_dir = SUM_DIR
    else:
        # Pair the veto layer with the chosen batch rather than mixing in
        # L+R sweeps from the default session.
        sum_dir = data_dir

    out_dir = _resolve_path(args.out_dir) if args.out_dir else OUTPUT_DIR
    spread_ref_dir = _resolve_path(args.spread_ref) if args.spread_ref else None

    config = RoomEQConfig(
        data_dir=data_dir,
        sum_dir=sum_dir,
        output_dir=out_dir,
        spread_ref_dir=spread_ref_dir,
        spread_margin=args.spread_margin,
        parser=parser,
    )
    run_room_eq(config)


if __name__ == "__main__":
    main()
