"""Leave-one-region-out evaluation of the CTD2 Rg surrogate.

Regions are the eight axis-aligned blocks obtained by median-splitting
the three most Rg-correlated active lambda dimensions of the 512-sample
Sobol campaign (~64 samples each). Each fold fits the BFF GP on seven
regions and predicts the held-out one - a far harsher test than the
random 80/20 split, because every held-out point is farther from the
training data than any point in a random split.

fit_surrogates only exposes a test fraction, so each fold reorders the
dataset rows so that the held-out region occupies exactly the positions
of fit_surrogates' deterministic internal split (randperm with the same
seed; the random-split scripts assert this equivalence). An assertion
per fold verifies the training set is the exact complement.

Outputs in ``campaign_ctd2/loso/``: per-fold predictions CSV, metrics
JSON, the pooled comparison against the random 80/20 split, and
split_dimensions.png, the bar chart of each active lambda's correlation
with mean Rg (mean over simulation frames) that motivates the region split.

Run from the repository root:

    python -m examples.calvados_openmm.ctd2.fit_ctd2_gp_loso [first_fold last_fold]
    python -m examples.calvados_openmm.ctd2.fit_ctd2_gp_loso --collect

``--collect`` skips the fitting and rebuilds the per-fold predictions and
the pooled report from the saved ``fold<NN>.lgp`` models - the recovery
path when a run stopped before writing them (or after touching only the
reporting code); each loaded model is still verified against its region.
"""

import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
import torch

from bff.bayes.fit import fit_surrogates
from bff.bayes.gaussian_process import LGPCommittee
from bff.io.logs import Logger
from bff.qoi.dataset import QoIDataset
from examples.calvados.fetch_data import RAW, verified_bytes
from examples.calvados_openmm import run_pilot_openmm as rp
from examples.calvados_openmm.ctd2.fit_ctd2_gp import (
    N_HYPER_MAX,
    SEED,
    TEST_FRACTION,
    active_columns,
    regression_metrics,
)

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE / "campaign_ctd2"
LOSO = CAMPAIGN / "loso"
N_DIMS_SPLIT = 3


def split_dimensions(x12, names, plot_path=None, y=None):
    """The N_DIMS_SPLIT active dimensions most correlated with mean Rg.

    Returns the indices of the top dimensions and the ranking of every
    active lambda as (name, correlation) pairs, largest |correlation|
    first. With ``plot_path``, also writes the bar chart of all
    correlations with the region-split dimensions highlighted. ``y``
    defaults to the 512-campaign mean Rg; merged datasets pass their own
    column so the correlations match the folded data.
    """
    if y is None:
        y = QoIDataset.load(str(CAMPAIGN / "rg_ctd2.pt")).y[:, 0]
    y = np.asarray(y, dtype=float)
    correlations = np.array(
        [np.corrcoef(x12[:, c], y)[0, 1] for c in range(x12.shape[1])]
    )
    order = np.argsort(-np.abs(correlations))
    ranking = [(names[i], float(correlations[i])) for i in order]
    if plot_path is not None:
        figure, axis = plt.subplots(figsize=(6.5, 4.8))
        colors = [
            "tab:red" if rank < N_DIMS_SPLIT else "tab:blue"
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
    return order[:N_DIMS_SPLIT], ranking


def regions(x12, dimensions):
    """Eight binary region labels from median splits of the given dims."""
    labels = np.zeros(len(x12), dtype=int)
    for bit, dim in enumerate(dimensions):
        median = np.median(x12[:, dim])
        labels |= (x12[:, dim] > median).astype(int) << bit
    return labels


def record_fold(fold, model, holdout, x12, y, rows, pooled_obs, pooled_pred):
    """Verify, predict, and log one fold; appends to the pooled lists."""
    expected_train = np.setdiff1d(np.arange(len(x12)), holdout)
    np.testing.assert_array_equal(
        np.sort(model.members[0].X_train.numpy().tolist()),
        np.sort(x12[expected_train].tolist()),
    )
    predicted = model.predict(torch.tensor(x12[holdout])).numpy()[:, 0]
    observed = y[holdout]
    metrics = regression_metrics(observed, predicted)
    metrics.update(fold=fold, n_holdout=int(len(holdout)))
    rows.append(metrics)
    pooled_obs.append(observed)
    pooled_pred.append(predicted)
    np.savetxt(
        LOSO / f"fold{fold}_predictions.csv",
        np.column_stack([holdout, observed, predicted]),
        delimiter=",",
        header="sample_index,observed_rg_nm,predicted_rg_nm",
        comments="",
        fmt=["%d", "%.4f", "%.4f"],
    )
    print(
        f"fold {fold}: RMSE {metrics['rmse_nm']:.4f} nm, "
        f"R2 {metrics['r2']:.3f}, max {metrics['max_abs_error_nm']:.4f} nm",
        flush=True,
    )


def parse_args():
    """(first fold, last fold + 1, collect, dataset path, output name)."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Leave-one-region-out evaluation of a CTD2 surrogate.",
    )
    parser.add_argument("folds", nargs="*", type=int, help="first last")
    parser.add_argument(
        "--collect", action="store_true",
        help="rebuild the reports from the saved fold models",
    )
    parser.add_argument(
        "--dataset", default=None,
        help="QoIDataset to fold (default: campaign_ctd2/rg_ctd2.pt)",
    )
    parser.add_argument(
        "--out", default=None,
        help="output directory name under CAMPAIGN (default: loso, or the "
             "dataset stem when --dataset is given)",
    )
    args = parser.parse_args()
    if args.folds and len(args.folds) != 2:
        parser.error("folds must be 'first last' or empty")
    first, last = (args.folds or [0, 8])
    if args.collect and args.folds:
        parser.error("--collect takes no fold range")
    if args.dataset is None and args.out is None:
        args.out = "loso"
    return first, last, args.collect, args.dataset, args.out


def run_folds(first, last, collect=False, dataset_path=None, out_name=None):
    """The LOSO machinery; ``main()`` parses argv into these arguments."""
    global LOSO
    LOSO = CAMPAIGN / (out_name or "loso")
    LOSO.mkdir(parents=True, exist_ok=True)

    dataset = QoIDataset.load(
        str(dataset_path or (CAMPAIGN / "rg_ctd2.pt"))
    )
    active = active_columns(dataset.parameter_names)
    # Choosing only the active columns based one the paremeter names in QoI dataset.
    x12 = dataset.X[:, active]
    y = dataset.y[:, 0]
    names = [dataset.parameter_names[i] for i in active]

    # Returns which of lambdas for the active parameters has the largest correlation with the mean (Rg)
    # Rg averaged over all 50,000 simulation frames.
    dims, ranking = split_dimensions(
        x12, names, LOSO / "split_dimensions.png", y
    )
    labels = regions(x12, dims)
    counts = np.bincount(labels)
    print(
        f"split dims: {ranking[:N_DIMS_SPLIT]} | "
        f"region sizes: {counts.tolist()}",
        flush=True,
    )
    assert len(set(labels.tolist())) == 8
    assert counts.min() >= 32, "unbalanced regions"

    n = len(x12)
    # fit_surrogates' internal test positions under the shared seed
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(SEED)).numpy()

    rows = []
    pooled_obs, pooled_pred = [], [] # Pooled observations and predictions on each heldout region.
    for fold in range(first, last):
        holdout = np.where(labels == fold)[0]
        fold_size = len(holdout)
        fraction = fold_size / n  # regions are unbalanced for merged datasets
        if collect:
            model = LGPCommittee.load(str(LOSO / f"fold{fold}.lgp"))
        else: #training a GP
            # row order: held-out samples at the internal split's test positions
            order = np.empty(n, dtype=int) # Order the dataset such that the first 64 samples are test
            order[perm[:fold_size]] = holdout
            rest = [i for i in np.where(labels != fold)[0]] # rest is training.
            order[perm[fold_size:]] = rest

            trimmed = QoIDataset(
                name="rg_ctd2_loso",
                X=x12[order],
                y=dataset.y[order],
                y_ref=dataset.y_ref,
                nuisance=dataset.nuisance,
                labels=dataset.labels,
                parameter_names=tuple(names),
                sample_ids=dataset.sample_ids,
                metadata={**dataset.metadata, "loso_fold": fold},
            )
            torch.manual_seed(SEED)
            logger = Logger("fit-lgp", str(LOSO / f"fold{fold}.log"), mode="w")
            model = fit_surrogates(
                [trimmed],
                model_paths={"rg_ctd2_loso": LOSO / f"fold{fold}.lgp"},
                reuse_models=False,
                n_hyper_max=N_HYPER_MAX,
                committee_size=1,
                test_fraction=fraction,
                logger=logger,
                max_iter=500,
            )["rg_ctd2_loso"]
        record_fold(fold, model, holdout, x12, y, rows, pooled_obs, pooled_pred)

    # Only write metrics over all 8 folds.
    if last - first == 8:
        pooled_obs = np.concatenate(pooled_obs)
        pooled_pred = np.concatenate(pooled_pred)
        pooled = regression_metrics(pooled_obs, pooled_pred)
        random_split = json.loads((CAMPAIGN / "fit8020" / "metrics.json").read_text())
        report = {
            "split_dimensions": [name for name, _ in ranking[:N_DIMS_SPLIT]],
            "split_correlations": ranking[:N_DIMS_SPLIT],
            "region_sizes": counts.tolist(),
            "folds": rows,
            "pooled_loso": pooled,
            "random_8020": random_split["test"],
        }
        (LOSO / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
        np.savetxt(
            LOSO / "loso_predictions.csv",
            np.column_stack([np.concatenate(
                [np.where(labels == fold)[0] for fold in range(8)]), pooled_obs, pooled_pred]),
            delimiter=",",
            header="sample_index,observed_rg_nm,predicted_rg_nm",
            comments="",
            fmt=["%d", "%.4f", "%.4f"],
        )
        print(
            f"pooled LOSO: RMSE {pooled['rmse_nm']:.4f} nm, "
            f"R2 {pooled['r2']:.3f} vs random 80/20: "
            f"RMSE {random_split['test']['rmse_nm']:.4f} nm, "
            f"R2 {random_split['test']['r2']:.3f}",
            flush=True,
        )


def main():
    # Can run a range of folds : python -m ...fit_ctd2_gp_loso 1 5 (runs 1, 2, 3, 4)
    # (OR) single fold : python -m ...fit_ctd2_gp_loso 7 8 (runs only 7)
    first, last, collect, dataset_path, out_name = parse_args()
    run_folds(first, last, collect, dataset_path, out_name)


if __name__ == "__main__":
    main()
