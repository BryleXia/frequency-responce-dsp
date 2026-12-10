"""Matplotlib plotting helpers shared across the EQ pipelines."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


FREQ_TICKS = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000]


def setup_freq_axis(
    ax: plt.Axes, with_legend: bool = True, ylabel: str = "SPL (dB)"
) -> None:
    ax.set_xscale("log")
    ax.set_xlim(20, 20000)
    ax.xaxis.set_major_formatter(
        ticker.FuncFormatter(
            lambda x, _: f"{x:.0f}" if x < 1000 else f"{x / 1000:.0f}k"
        )
    )
    ax.xaxis.set_major_locator(ticker.FixedLocator(FREQ_TICKS))
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel(ylabel)
    ax.grid(True, which="both", alpha=0.3)
    if with_legend:
        ax.legend(fontsize=9)


def save_fig(fig: plt.Figure, output_dir: Path, name: str) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")
    return path
