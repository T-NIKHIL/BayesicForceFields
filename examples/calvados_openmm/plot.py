"""Plot Rg convergence from MD or observed versus predicted values from CSV.

    python -m examples.calvados_openmm.plot --rg actr/campaign_actr --out rg.png
    python -m examples.calvados_openmm.plot --csv test_predictions.csv \\
        --observed-col observed_rg_nm --predicted-col predicted_rg_nm \\
        --out parity.png

Use parity_plot() for arrays and plot_split_dimensions() for LOSO correlations.
"""

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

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


def plot_rg_convergence(campaigns, out_file, title=None):
    """Compare running Rg means and equal-length halves for each trajectory."""
    fig, axes = plt.subplots(
        len(campaigns), 2, figsize=(11, 3 * len(campaigns)),
        squeeze=False, sharey="col", layout="constrained",
    )
    if title:
        fig.suptitle(title, fontweight="bold")
    try:
        for folder, (trace, shift) in zip(campaigns, axes):
            paths = sorted(folder.glob("vec_*/rg.txt"))
            if not paths:
                raise ValueError(f"{folder}: no vec_*/rg.txt files")
            indices = [int(p.parent.name.removeprefix("vec_")) for p in paths]
            changes = np.empty(len(paths))
            for i, path in enumerate(paths):
                rg = np.loadtxt(path, ndmin=1)
                half = len(rg) // 2
                if rg.ndim != 1 or not half or not np.isfinite(rg).all():
                    raise ValueError(f"{path}: expected at least two finite Rg values")
                changes[i] = rg[-half:].mean() - rg[:half].mean()
                frames = np.arange(1, len(rg) + 1)
                trace.plot(frames, rg.cumsum() / frames, color="#517b97", alpha=0.45)

            worst = np.argmax(abs(changes))
            label = f"{paths[worst].parent.name} ({changes[worst]:+.3f} nm)"
            trace.lines[worst].set(
                color="#bf4826", alpha=1, lw=2, zorder=3, label=label,
            )
            trace.legend(fontsize=9)
            trace.set(
                title=folder.name, ylabel="Running mean Rg (nm)",
                xlabel="Production frame",
            )
            shift.axhline(0, color="0.5", lw=1)
            shift.scatter(indices, changes, color="#517b97")
            shift.scatter(indices[worst], changes[worst], color="#bf4826", zorder=3)
            shift.locator_params(axis="x", integer=True)
            median = np.median(abs(changes))
            shift.set(
                title=f"Median |ΔRg| = {median:.3f} nm", ylabel="ΔRg (nm)",
                xlabel="Sample index   ·   ΔRg = second half − first half",
            )
            print(
                f"{folder.name}  n={len(paths)}  median |ΔRg| {median:.3f} nm  "
                f"largest change {label}"
            )
        fig.savefig(out_file, dpi=160)
    finally:
        plt.close(fig)


def plot_split_dimensions(plot_path, ranking, n_dims):
    """Highlight the λ columns used for region splits."""
    names, correlations = zip(*ranking)
    figure, axis = plt.subplots(figsize=(6.5, 4.8))
    colors = ["tab:red" if i < n_dims else "tab:blue" for i in range(len(names))]
    bars = axis.barh(names, correlations, color=colors, height=0.7)
    axis.invert_yaxis()
    axis.axvline(0, color="black", linewidth=0.8)
    axis.set_xlabel("Pearson correlation with mean Rg")
    axis.set_title(
        "Original Sobol design · λ vs mean Rg\n(red = region-split dimensions)"
    )
    for bar, value in zip(bars, correlations):
        offset = -0.02 if value < 0 else 0.02
        axis.text(
            value + offset, bar.get_y() + bar.get_height() / 2,
            f"{value:+.2f}", va="center",
            ha="right" if value < 0 else "left", fontsize=8,
        )
    axis.set_xlim(
        min(min(correlations), 0) * 1.15,
        max(max(correlations), 0) * 1.15,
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
        description="Plot Rg convergence or prediction parity.",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", help="predictions table")
    source.add_argument("--rg", nargs="+", type=Path, help="MD campaign directories")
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
    if args.rg:
        plot_rg_convergence(args.rg, args.out, args.title)
        return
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
