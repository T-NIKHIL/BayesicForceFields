"""Parity plots (observed vs predicted) with per-group metrics.

One figure, one model: points grouped by a set label (e.g. train/test)
colored consistently (train = blue, test = orange, other groups cycle),
each group's legend entry carrying its n, RMSE, and R2, with the 1:1
reference line and equal axes. Any QoI, any split - the caller supplies
the arrays or a CSV.

Library use:

    from examples.calvados_openmm.parity_plot import parity_plot

    parity_plot(observed, predicted, "parity.png",
                set_labels=np.array(["train"] * 20 + ["test"] * 20),
                title="...", annotation="...")

CLI use (a predictions table with observed/predicted columns and an
optional set column):

    python -m examples.calvados_openmm.parity_plot \\
        --csv predictions.csv --out parity.png \\
        --x-label "observed Rg (nm)" --y-label "predicted Rg (nm)" \\
        --title "..." --annotation "..."

The set column accepts any labels; 'train'/'test' fix the canonical
colors, anything else cycles the tab palette.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import textwrap  # noqa: E402

GROUP_COLORS = {"train": "tab:blue", "test": "tab:orange"}
FALLBACK_COLORS = ["tab:green", "tab:red", "tab:purple", "tab:brown"]


def metrics(observed, predicted):
    """RMSE, MAE, R2, and max absolute error of one point group."""
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    residual = predicted - observed
    return {
        "n": len(observed),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "mae": float(np.mean(np.abs(residual))),
        "r2": float(
            1 - np.sum(residual**2) / np.sum((observed - observed.mean()) ** 2)
        )
        if np.ptp(observed) > 0
        else float("nan"),
        "max_abs_error": float(np.max(np.abs(residual))),
    }

def plot_split_dimensions(plot_path, correlations, order, ranking, n_dims):
    """The correlation bar chart; split dimensions highlighted."""
    figure, axis = plt.subplots(figsize=(6.5, 4.8))
    colors = [
        "tab:red" if rank < n_dims else "tab:blue"
        for rank in range(len(order))
    ]
    bars = axis.barh(
        range(len(order)), correlations[order], color=colors, height=0.7
    )
    axis.set_yticks(range(len(order)))
    axis.set_yticklabels([name for name, _ in ranking])
    axis.invert_yaxis()
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_xlabel("Pearson correlation with mean Rg (512 samples)")
    axis.set_title(
        "Active lambdas vs mean Rg\n(red = region-split dimensions)"
    )
    for bar, value in zip(bars, correlations[order]):
        offset = -0.02 if value < 0 else 0.02
        axis.text(
            value + offset, bar.get_y() + bar.get_height() / 2,
            f"{value:+.2f}", va="center",
            ha="right" if value < 0 else "left", fontsize=8,
        )
    axis.set_xlim(
        min(correlations.min(), 0) * 1.15,
        max(correlations.max(), 0) * 1.15,
    )
    figure.tight_layout()
    figure.savefig(plot_path, dpi=160)
    plt.close(figure)
    print(f"split-dimension plot: {plot_path}", flush=True)

def parity_plot(
    observed,
    predicted,
    out_file,
    set_labels=None,
    title=None,
    annotation=None,
    x_label="observed",
    y_label="predicted",
    dpi=160,
):
    """Scatter of ``predicted`` against ``observed`` with the 1:1 line.

    ``set_labels`` (one entry per point) groups the points: each group
    gets a legend entry with its n, RMSE, and R2. 'train' points are
    blue, 'test' orange, other names cycle the tab palette. Returns the
    metrics per group as ``{group: metrics dict}``.
    """
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if len(observed) != len(predicted):
        raise ValueError(
            f"parity plot: observed ({len(observed)}) and predicted "
            f"({len(predicted)}) lengths differ"
        )
    if set_labels is None:
        set_labels = np.array(["all"] * len(observed))
    set_labels = np.asarray(set_labels, dtype=object)

    figure, axis = plt.subplots(figsize=(5.4, 5.4))
    fallback = iter(FALLBACK_COLORS)
    group_metrics = {}
    ordered_groups = [
        name for name in ("train", "test") if name in set(set_labels)
    ]
    ordered_groups += [
        name for name in pd.unique(set_labels) if name not in ordered_groups
    ]
    for name in ordered_groups:
        mask = set_labels == name
        block = metrics(observed[mask], predicted[mask])
        group_metrics[name] = block
        color = GROUP_COLORS.get(name, next(fallback, "tab:gray"))
        axis.scatter(
            observed[mask], predicted[mask], s=34, alpha=0.8, color=color,
            label=(
                f"{name} (n={block['n']}, "
                f"RMSE {block['rmse']:.4f}, R$^2$ {block['r2']:.2f})"
            ),
            edgecolors="white", linewidths=0.4,
        )

    pad = 0.04 * max(np.ptp(observed), np.ptp(predicted), 1e-12)
    low = min(observed.min(), predicted.min()) - pad
    high = max(observed.max(), predicted.max()) + pad
    axis.plot([low, high], [low, high], "k--", linewidth=1)
    axis.set_xlim(low, high)
    axis.set_ylim(low, high)
    axis.set_aspect("equal")
    axis.set_xlabel(x_label)
    axis.set_ylabel(y_label)
    axis.legend(fontsize=8, loc="upper left")
    if title:
        axis.set_title(title, fontsize=10)
    if annotation:
        lines = textwrap.wrap(annotation, 110)
        # Reserve bottom space for the caption, then keep the axes (with
        # their xlabel and title) strictly above it.
        figure.tight_layout(rect=(0, 0.03 + 0.026 * len(lines), 1, 1))
        figure.text(
            0.01, 0.012, "\n".join(lines),
            fontsize=6.5, style="italic", color="0.35", va="bottom",
        )
    else:
        figure.tight_layout()
    figure.savefig(out_file, dpi=dpi)
    plt.close(figure)
    return group_metrics


def load_table(csv_path, observed_col, predicted_col, set_col=None):
    """(observed, predicted, set_labels or None) from a predictions CSV."""
    table = pd.read_csv(csv_path)
    for column in (observed_col, predicted_col, *( [set_col] if set_col else [] )):
        if column not in table.columns:
            raise SystemExit(f"{csv_path} lacks the '{column}' column")
    set_labels = (
        table[set_col].to_numpy(dtype=object) if set_col else None
    )
    return (
        table[observed_col].to_numpy(float),
        table[predicted_col].to_numpy(float),
        set_labels,
    )


def parse_args():
    import argparse

    parser = argparse.ArgumentParser(
        description="Parity plot (observed vs predicted) with per-group "
                    "metrics from a predictions CSV.",
    )
    parser.add_argument("--csv", required=True, help="predictions table")
    parser.add_argument("--observed-col", default="observed")
    parser.add_argument("--predicted-col", default="predicted")
    parser.add_argument(
        "--set-col", default=None,
        help="column grouping the points (e.g. set with train/test)",
    )
    parser.add_argument("--out", required=True, help="output PNG")
    parser.add_argument("--title", default=None)
    parser.add_argument("--annotation", default=None)
    parser.add_argument("--x-label", default="observed")
    parser.add_argument("--y-label", default="predicted")
    return parser.parse_args()


def main():
    args = parse_args()
    observed, predicted, set_labels = load_table(
        args.csv, args.observed_col, args.predicted_col, args.set_col
    )
    group_metrics = parity_plot(
        observed, predicted, args.out, set_labels=set_labels,
        title=args.title, annotation=args.annotation,
        x_label=args.x_label, y_label=args.y_label,
    )
    for name, block in group_metrics.items():
        print(
            f"{name}: n={block['n']} RMSE {block['rmse']:.4f} "
            f"MAE {block['mae']:.4f} R2 {block['r2']:+.3f} "
            f"max {block['max_abs_error']:.4f}"
        )
    print(f"parity plot: {args.out}")


if __name__ == "__main__":
    main()
