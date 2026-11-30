#!/usr/bin/env python3
"""
plot_mp_mouse_dx_histogram.py

Plot a histogram from the pre-binned CSV produced by `analyze_mouse_histograms.py`.

This is intended for `scripts/mp_mouse_dx_statistics.csv`, which contains:
    bin,count,percentage

By default we:
- exclude the 0.0 bin (no-movement) so the plot scale matches the example
- scale x by 20 (per-frame degrees at 20 Hz -> deg/s) and clip it to x <= 200

The output format follows the --out extension: .png gives a raster image, and
.pdf or .svg gives vector graphics. Vector output embeds TrueType fonts instead
of matplotlib's default Type 3 fonts, which paper-format checks often reject.

Example (the NeurIPS 2026 App. B figure, figs/assets/mouse_act_histogram.pdf):
    python figures/mouse_act_histogram/plot_mp_mouse_dx_histogram.py \
        --out figures/mouse_act_histogram/plots/mouse_act_histogram.pdf

Copied from jax_oasis (branch neurips2026-camera-ready, scripts/), where the CSV
was produced by scripts/analyze_mouse_histograms.py over the training dataset.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List, Tuple

HERE = Path(__file__).resolve().parent

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

# Embed fonts as TrueType (Type 42) in PDF/PS output and keep SVG text as text.
# These settings only affect vector backends; PNG output is unchanged.
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["svg.fonttype"] = "none"


def read_binned_csv(csv_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    if not csv_path.is_file():
        raise FileNotFoundError(f'CSV not found: "{csv_path}"')

    xs: List[float] = []
    counts: List[int] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f'CSV has no header: "{csv_path}"')

        required = {"bin", "count"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(
                f'CSV missing required columns {sorted(missing)}; '
                f'found columns {reader.fieldnames}'
            )

        for row in reader:
            try:
                x = float(row["bin"])
                c = int(float(row["count"]))
            except (TypeError, ValueError):
                continue
            xs.append(x)
            counts.append(c)

    if not xs:
        raise ValueError(f'No rows parsed from "{csv_path}"')

    x_arr = np.asarray(xs, dtype=np.float64)
    c_arr = np.asarray(counts, dtype=np.int64)
    order = np.argsort(x_arr)
    return x_arr[order], c_arr[order]


def infer_bar_width(x: np.ndarray) -> float:
    """Infer bin width from sorted bin left-edges."""
    if x.size < 2:
        return 0.1
    diffs = np.diff(x)
    diffs = diffs[diffs > 0]
    if diffs.size == 0:
        return 0.1
    # Use the most common / smallest positive step (robust for clipped subsets).
    return float(np.min(diffs))


def plot_histogram(
    x: np.ndarray,
    counts: np.ndarray,
    out_path: Path,
    x_max: float,
    x_scale: float,
    exclude_zero_bin: bool,
    dpi: int,
) -> None:
    if x_scale <= 0:
        raise ValueError(f"--x-scale must be > 0, got {x_scale}")

    x_scaled_all = x * x_scale

    mask = x_scaled_all <= x_max
    if exclude_zero_bin:
        mask = mask & (x > 0.0)

    x_plot = x_scaled_all[mask]
    c_plot = counts[mask]

    if x_plot.size == 0:
        raise ValueError(f"No bins to plot after filtering to x <= {x_max}")

    width = infer_bar_width(x_plot)

    plt.figure(figsize=(12, 7))
    plt.bar(x_plot, c_plot, width=width, edgecolor="none", linewidth=0, alpha=0.85)
    plt.ylabel("Frequency")
    plt.xlabel("deg/s")
    plt.xlim(0, x_max)
    # If x_scale is something like 20 Hz, set ticks so 0..(x_max/x_scale) has a similar density
    # to the original 0..22 plot (i.e., about one tick per original unit).
    if float(x_scale).is_integer():
        step = int(x_scale)
        if step > 0 and (x_max / step) <= 60:
            plt.xticks(np.arange(0, int(np.floor(x_max)) + 1, step))
        else:
            plt.xticks(np.arange(0, int(np.floor(x_max)) + 1, 1))
    else:
        plt.xticks(np.arange(0, int(np.floor(x_max)) + 1, 1))
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=dpi)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot a mouse-dx histogram from a pre-binned CSV."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=HERE / "mp_mouse_dx_statistics.csv",
        help="Input CSV with columns: bin,count,percentage",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=HERE / "plots" / "mouse_act_histogram.pdf",
        help="Output path; the extension picks the format (.png raster, .pdf/.svg vector)",
    )
    parser.add_argument(
        "--x-max",
        type=float,
        default=200.0,
        help="Clip the x-axis at this value in plotted units (default: 200)",
    )
    parser.add_argument(
        "--x-scale",
        type=float,
        default=20.0,
        help="Multiply x values by this factor when plotting (default: 20)",
    )
    parser.add_argument(
        "--include-zero-bin",
        action="store_true",
        help="Include the 0.0 bin (by default it is excluded to match the example).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="DPI for raster output such as PNG (default: 150)",
    )
    args = parser.parse_args()

    x, counts = read_binned_csv(args.csv)
    plot_histogram(
        x=x,
        counts=counts,
        out_path=args.out,
        x_max=args.x_max,
        x_scale=args.x_scale,
        exclude_zero_bin=not args.include_zero_bin,
        dpi=args.dpi,
    )
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()

