"""L+R acoustic sum-response analysis and interference veto ceiling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from eq_dsp.correction import interference_veto_ceiling
from eq_dsp.rew_io import RewParser, assert_grids_match, load_measurements
from eq_dsp.smoothing import energy_average, incoherent_sum_db, smooth_oct


@dataclass(frozen=True)
class SumCheckResult:
    """Measured L+R sum response compared against the incoherent L/R power sum."""

    paths: list[Path]
    sum_avg: np.ndarray
    power_sum: np.ndarray
    sum_gain: np.ndarray
    sum_spls: list[np.ndarray]
    hf_median_db: float
    valid: bool
    ceiling: np.ndarray | None
    vetoed_mask: np.ndarray


def analyze_lr_sum(
    freq: np.ndarray,
    orig_avg: dict[str, np.ndarray],
    sum_dir: Path,
    *,
    smoothing: float,
    boost_cap: float,
    veto_db: float = -2.0,
    f_max: float = 250.0,
    sanity_limit_db: float = 3.0,
    orig_dir_name: str = "原始数据",
    parser: RewParser | None = None,
) -> tuple[SumCheckResult | None, str | None]:
    """Load an optional L+R-together batch and evaluate the interference veto.

    Returns ``(None, skip_reason)`` when *sum_dir* is absent or contains no
    ``'L+R *.txt'`` sweeps, or ``(SumCheckResult, None)`` otherwise.  When the
    2-8 kHz sanity check fails (``abs(hf_median_db) > sanity_limit_db``),
    ``result.valid`` is False and ``result.ceiling`` is None so callers know not
    to apply the veto.
    """
    if not sum_dir.is_dir():
        return None, f"{sum_dir.name}/ not present"
    paths = sorted(sum_dir.glob("L+R *.txt"))
    if not paths:
        return None, f"no 'L+R *.txt' files in {sum_dir.name}/"

    sum_freq, sum_spls = load_measurements(paths, parser=parser)
    assert_grids_match(
        sum_freq,
        freq,
        f"Frequency grid mismatch between {orig_dir_name}/ and {sum_dir.name}/.",
    )
    sum_avg = energy_average(sum_spls)
    power_sum = incoherent_sum_db(orig_avg["L"], orig_avg["R"])
    # Smooth at the gate bandwidth so the veto marks a band, not isolated bins.
    sum_gain = smooth_oct(freq, sum_avg - power_sum, smoothing)

    hf = (freq >= 2000) & (freq <= 8000)
    hf_median_db = float(np.median(sum_gain[hf]))
    valid = abs(hf_median_db) <= sanity_limit_db

    if valid:
        ceiling = interference_veto_ceiling(
            freq, sum_gain, boost_cap, veto_db=veto_db, f_max=f_max
        )
        vetoed_mask = ceiling <= 0.0
    else:
        ceiling = None
        vetoed_mask = np.zeros(len(freq), dtype=bool)

    return (
        SumCheckResult(
            paths=paths,
            sum_avg=sum_avg,
            power_sum=power_sum,
            sum_gain=sum_gain,
            sum_spls=sum_spls,
            hf_median_db=hf_median_db,
            valid=valid,
            ceiling=ceiling,
            vetoed_mask=vetoed_mask,
        ),
        None,
    )
