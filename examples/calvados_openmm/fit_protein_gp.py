"""Fit the CTD2 Rg surrogate to the 512-sample Sobol campaign (12-D).

Loads ``ctd2/campaign_ctd2/rg_ctd2.pt`` (written by run_protein_campaign), extracts
the 12 active lambda columns - the residue types present in CTD2's
sequence; the other 8 columns are pinned at the optimized M1_24 values in
every sample and therefore carry no information - and fits one BFF GP
(single committee member) to the 12-dimensional vectors with mean Rg
(mean over simulation frames) outputs. Reports held-out metrics on a
random 80/20 split.

Outputs in ``campaign_ctd2/fit<NNNN>/`` (NNNN = split tag, e.g. fit8020
for the default 80/20; pass a fraction to override, e.g. ``0.1`` for
90/10): the ``.lgp`` model, fit log, split manifest, test predictions
CSV, metrics.json, and the held-out scatter.

Run from the repository root:

    python -m examples.calvados_openmm.fit_protein_gp                       # 80/20, constant mean
    python -m examples.calvados_openmm.fit_protein_gp --test-fraction 0.1   # 90/10
    python -m examples.calvados_openmm.fit_protein_gp --mean linear         # linear prior mean
    python -m examples.calvados_openmm.fit_protein_gp means                 # mean comparison

``--mean linear`` fits the same GP but with a least-squares linear prior
mean of the 12 active lambdas instead of the constant training mean
(see ``linear_mean``); its outputs land in ``fit<NNNN>_<mean>/`` so the
constant-mean directories stay untouched. ``means`` compares both means
by leave-one-out over the 20 al20 vectors (sample_points.py); until
the al20 runs are complete it falls back to a dry run on the same 20
Sobol rows with their 512-campaign Rg values, exercising the full
pipeline on real data. See ``mean_comparison`` for the outputs.
"""

import io
import json
from contextlib import contextmanager
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import bff.bayes.fit as bayes_fit  # noqa: E402
from bff.bayes.fit import fit_surrogates  # noqa: E402
from bff.bayes.gaussian_process import LGPCommittee  # noqa: E402
from bff.io.logs import Logger  # noqa: E402
from bff.qoi.dataset import QoIDataset  # noqa: E402
from examples.calvados.fetch_data import RAW, verified_bytes  # noqa: E402
from examples.calvados_openmm import run_pilot_openmm as rp  # noqa: E402

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE / "ctd2" / "campaign_ctd2"
AL20 = HERE / "ctd2" / "campaign_ctd2_al20"
SEED = 2026
TEST_FRACTION = 0.2
N_HYPER_MAX = 80
MEAN_SPECS = ("data", "linear")
N_DIMS_SPLIT = 3


def active_columns(parameter_names, protein_id=None):
    """Indices of the 20-column parameter list that the protein samples.

    The campaign varies only the residue types present in the sequence
    (e.g. 12 of 20 for CTD2); the rest are pinned at the optimized
    values in every row and are dropped before fitting.
    """
    residues = pd.read_csv(io.BytesIO(verified_bytes(RAW / "residues.csv")))
    residues = residues.set_index("one")
    one_order = sorted(residues.index)
    sequence, _, _ = rp.type_sequence(protein_id)
    present = sorted(set(sequence))
    active = [one_order.index(one) for one in present]
    names = [parameter_names[index] for index in active]
    if sorted(names) != sorted(set(names)):
        raise ValueError(f"duplicate active parameter names for {protein_id}")
    return active


def regression_metrics(observed, predicted):
    residual = predicted - observed
    return {
        "rmse_nm": float(np.sqrt(np.mean(residual**2))),
        "mae_nm": float(np.mean(np.abs(residual))),
        "r2": float(
            1 - np.sum(residual**2) / np.sum((observed - observed.mean()) ** 2)
        ),
        "max_abs_error_nm": float(np.max(np.abs(residual))),
    }


class LinearMean:
    """A fitted linear prior mean, callable on parameter tensors.

    Module-level class so saved ``.lgp`` models pickle it by reference:
    they load wherever this module is importable (a plain closure would
    not pickle at all).
    """

    def __init__(self, mu, sigma, weights):
        self.mu = mu
        self.sigma = sigma
        self.weights = weights

    def __call__(self, X):
        Z = torch.as_tensor(X, dtype=self.mu.dtype, device=self.mu.device)
        Z = torch.cat([(Z - self.mu) / self.sigma, torch.ones(len(Z), 1)], dim=-1)
        return Z @ self.weights


def linear_mean(X_train, y_train):
    """A least-squares linear prior mean of the (standardized) inputs.

    The experiment-local alternative to the constant ``"data"`` mean:
    ridge OLS of the outputs on the standardized active lambdas plus an
    intercept, fitted on the training split inside ``build_mean`` (so
    every LOO fold refits it on its own training rows).
    """
    X = torch.as_tensor(X_train, dtype=torch.float64)
    y = torch.as_tensor(y_train, dtype=torch.float64)
    mu = X.mean(dim=0)
    sigma = X.std(dim=0)
    sigma = torch.where(sigma > 0, sigma, torch.ones_like(sigma))
    design = torch.cat([(X - mu) / sigma, torch.ones(len(X), 1)], dim=1)
    gram = design.T @ design
    # Barely regularized: stabilization only, the GP absorbs the rest.
    ridge = 1e-8 * float(gram.diagonal().mean())
    weights = torch.linalg.solve(
        gram + ridge * torch.eye(gram.shape[0]), design.T @ y
    )
    return LinearMean(mu, sigma, weights)


@contextmanager
def patched_build_mean():
    """Route the ``"linear"`` mean spec through :func:`linear_mean`.

    fit_surrogates resolves ``build_mean`` in the ``bff.bayes.fit``
    namespace, so the patch swaps it there and restores it on exit.
    """
    original = bayes_fit.build_mean

    def build_mean(spec, X_train, y_train):
        if isinstance(spec, str) and spec == "linear":
            return linear_mean(X_train, y_train)
        return original(spec, X_train, y_train)

    bayes_fit.build_mean = build_mean
    try:
        yield
    finally:
        bayes_fit.build_mean = original


def al20_rows():
    """The 20 selected Sobol rows and, once available, their new Rg.

    Returns (sobol indices, region labels, Rg values, source tag). With
    every al20 run complete the Rg comes from the corrected-friction
    trajectories; otherwise from the 512-campaign values (dry run).
    """
    table = pd.read_csv(AL20 / "points.csv")
    indices = table["sobol_index"].to_numpy()
    points20 = np.loadtxt(CAMPAIGN / "sobol_points.txt")
    if points20.shape[0] <= indices.max():
        raise SystemExit("sobol_points.txt shorter than the selected indices")
    rg_files = [AL20 / f"vec_{index:03d}" / "rg.txt" for index in indices]
    if all(path.is_file() for path in rg_files):
        y = np.array([np.loadtxt(path).mean() for path in rg_files])
        return indices, table["region"].to_numpy(), y, "al20"
    dataset = QoIDataset.load(str(CAMPAIGN / "rg_ctd2.pt"))
    y = np.asarray(dataset.y)[indices, 0]
    return indices, table["region"].to_numpy(), y, "dry_run_512"


def fit_loo(x, y, y_ref, names, spec, out_dir):
    """Leave-one-out predictions of one mean spec over the 20 rows.

    Mirrors the loso row-reordering trick: fit_surrogates
    picks its test split at seeded positions, so each held-out row is
    moved to the first test position; an assertion per fold verifies
    the training set is the exact complement.
    """
    n = len(x)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(SEED)).numpy()
    predictions = np.empty(n)
    lengthscales = []
    for held in range(n):
        order = np.empty(n, dtype=int)
        order[perm[:1]] = held
        order[perm[1:]] = [i for i in range(n) if i != held]
        dataset = QoIDataset(
            name=f"rg_ctd2_loo_{spec}",
            X=x[order],
            y=y[order],
            y_ref=y_ref,
            parameter_names=tuple(names),
            sample_ids=tuple(f"loo_{i:03d}" for i in range(n)),
            metadata={"mean_spec": spec, "loo_holdout": held},
        )
        torch.manual_seed(SEED)
        logger = Logger(
            "fit-lgp", str(out_dir / f"loo_{spec}.log"),
            mode="w" if held == 0 else "a",
        )
        model = fit_surrogates(
            [dataset],
            model_paths={dataset.name: out_dir / f"loo_{spec}_fold{held:02d}.lgp"},
            means={dataset.name: spec},
            reuse_models=False,
            n_hyper_max=N_HYPER_MAX,
            committee_size=1,
            test_fraction=1 / n,
            logger=logger,
            max_iter=500,
        )[dataset.name]
        np.testing.assert_array_equal(
            np.sort(model.members[0].X_train.numpy().tolist()),
            np.sort(np.delete(x, held, axis=0).tolist()),
        )
        predictions[held] = model.predict(
            torch.tensor(x[held][None, :])
        ).numpy()[0, 0]
        lengthscales.append(model.members[0].hyperparameters["lengthscales"])
        print(
            f"  {spec} fold {held + 1}/{n}: predicted "
            f"{predictions[held]:.4f} nm (observed {float(y[held, 0]):.4f})",
            flush=True,
        )
    return predictions, np.asarray(lengthscales)


def mean_comparison():
    """LOO comparison of the constant and linear prior means.

    Writes loo_predictions.csv, mean_comparison.json (pooled metrics and
    per-fold lengthscale summaries), and mean_comparison.png under
    campaign_ctd2_al20/mean_loo (real al20 Rg) or
    campaign_ctd2/mean_loo_dry (512-campaign values, dry run).
    """
    torch.set_num_threads(4)
    indices, regions, y, source = al20_rows()
    points20 = np.loadtxt(CAMPAIGN / "sobol_points.txt")
    dataset = QoIDataset.load(str(CAMPAIGN / "rg_ctd2.pt"))
    active = active_columns(dataset.parameter_names)
    x = points20[indices][:, active]
    y_ref = dataset.y_ref
    out_dir = (
        AL20 / "mean_loo" if source == "al20" else CAMPAIGN / "mean_loo_dry"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"mean comparison over {len(indices)} rows ({source}); "
        f"outputs in {out_dir}",
        flush=True,
    )

    predictions, lengthscales = {}, {}
    active_names = [dataset.parameter_names[i] for i in active]
    with patched_build_mean():
        for spec in MEAN_SPECS:
            predictions[spec], lengthscales[spec] = fit_loo(
                x, y[:, None], y_ref, active_names, spec, out_dir
            )

    metrics = {
        spec: regression_metrics(y, predictions[spec]) for spec in MEAN_SPECS
    }
    table = pd.DataFrame(
        {
            "sobol_index": indices,
            "region": regions,
            "observed_rg_nm": y,
            **{
                f"predicted_{spec}_nm": predictions[spec]
                for spec in MEAN_SPECS
            },
        }
    )
    table.to_csv(out_dir / "loo_predictions.csv", index=False)

    report = {
        "source": source,
        "n_points": len(indices),
        "sobol_indices": indices.tolist(),
        "loo_metrics": metrics,
        "lengthscales_mean": {
            spec: {
                name: float(value)
                for name, value in zip(
                    active_names, lengthscales[spec].mean(axis=0)
                )
            }
            for spec in MEAN_SPECS
        },
        "lengthscales_std": {
            spec: {
                name: float(value)
                for name, value in zip(
                    active_names, lengthscales[spec].std(axis=0)
                )
            }
            for spec in MEAN_SPECS
        },
        "units": "nm (mass-weighted Rg, mean over simulation frames)",
    }
    (out_dir / "mean_comparison.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )

    figure, axis = plt.subplots(figsize=(5, 5))
    markers = {"data": "o", "linear": "s"}
    for spec in MEAN_SPECS:
        axis.scatter(
            y, predictions[spec], s=30, alpha=0.75, marker=markers[spec],
            label=(
                f"{spec}: RMSE {metrics[spec]['rmse_nm']:.3f} nm, "
                f"R2 {metrics[spec]['r2']:.2f}"
            ),
        )
    limits = [
        min(y.min(), min(predictions[s].min() for s in MEAN_SPECS)) - 0.05,
        max(y.max(), max(predictions[s].max() for s in MEAN_SPECS)) + 0.05,
    ]
    axis.plot(limits, limits, "k--", linewidth=1)
    axis.set_xlim(limits)
    axis.set_ylim(limits)
    axis.set_xlabel("observed mean Rg (nm)")
    axis.set_ylabel("LOO predicted mean Rg (nm)")
    axis.set_title(f"CTD2 20-point LOO ({source})")
    axis.legend(fontsize=8, loc="upper left")
    figure.tight_layout()
    figure.savefig(out_dir / "mean_comparison.png", dpi=160)

    for spec in MEAN_SPECS:
        block = metrics[spec]
        print(
            f"{spec}: RMSE {block['rmse_nm']:.4f} nm, "
            f"MAE {block['mae_nm']:.4f} nm, R2 {block['r2']:.3f}, "
            f"max err {block['max_abs_error_nm']:.4f} nm"
        )
    print(f"outputs in {out_dir}", flush=True)


LOSO = CAMPAIGN / "loso"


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


def regions(x12, dimensions, medians=None):
    """Eight binary region labels from median splits of the given dims.

    ``medians`` fixes the split points (shape ``(n_dims,)``), e.g. the
    512-campaign medians when labeling points outside that design;
    otherwise the medians of ``x12`` itself.
    """
    labels = np.zeros(len(x12), dtype=int)
    for bit, dim in enumerate(dimensions):
        median = np.median(x12[:, dim]) if medians is None else medians[bit]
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


def parse_args():
    """Mode, held-out fraction, prior mean, and LOSO options."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Fit the CTD2 12-D Rg surrogate to the 512-sample "
                    "campaign, compare prior means ('means'), or run the "
                    "leave-one-region extrapolation test ('loso').",
    )
    parser.add_argument(
        "mode", nargs="?", default="fit", choices=("fit", "means", "loso"),
        help="'fit' fits one GP (default); 'means' compares the constant "
             "and linear prior means by leave-one-out over 20 points; "
             "'loso' evaluates a surrogate on the eight median-split "
             "regions (train on seven, predict the held-out one)",
    )
    parser.add_argument(
        "--test-fraction", type=float, default=TEST_FRACTION,
        help=f"held-out fraction of the 512 samples for 'fit' "
             f"(default {TEST_FRACTION}; 0.1 = 90/10)",
    )
    parser.add_argument(
        "--mean", default="data", choices=MEAN_SPECS,
        help="prior mean for 'fit': 'data' (constant training mean, "
             "default) or 'linear' (least-squares linear mean of the "
             "active lambdas)",
    )
    parser.add_argument(
        "loso_folds", nargs="*", type=int, help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--collect", action="store_true",
        help="loso: rebuild the reports from the saved fold models",
    )
    parser.add_argument(
        "--dataset", default=None,
        help="loso: QoIDataset to fold (default: ctd2/campaign_ctd2/rg_ctd2.pt)",
    )
    parser.add_argument(
        "--out", default=None,
        help="loso: output directory name under CAMPAIGN (default: loso)",
    )
    args = parser.parse_args()
    if args.mode == "loso" and args.loso_folds and len(args.loso_folds) != 2:
        parser.error("loso folds must be 'first last' or empty")
    if args.mode == "loso" and args.collect and args.loso_folds:
        parser.error("--collect takes no fold range")
    return args


def main():
    args = parse_args()
    if args.mode == "means":
        mean_comparison()
        return
    if args.mode == "loso":
        first, last = args.loso_folds or [0, 8]
        run_folds(first, last, args.collect, args.dataset, args.out)
        return
    fraction = args.test_fraction
    mean_spec = args.mean
    tag = f"{int(round((1 - fraction) * 100)):02d}{int(round(fraction * 100)):02d}"
    if mean_spec != "data":
        tag = f"{tag}_{mean_spec}"
    fit_dir = CAMPAIGN / f"fit{tag}"
    torch.set_num_threads(4)
    fit_dir.mkdir(parents=True, exist_ok=True)
    dataset = QoIDataset.load(str(CAMPAIGN / "rg_ctd2.pt"))
    n = dataset.n_samples
    active = active_columns(dataset.parameter_names)
    print(f"dataset: {n} samples, {len(active)}/20 active parameters")
    if n != 512:
        print(f"warning: expected 512 samples, got {n}")

    x = dataset.X[:, active]
    y = dataset.y[:, 0]

    indices = torch.randperm(n, generator=torch.Generator().manual_seed(SEED))
    n_test = int(n * fraction)
    test_indices = indices[:n_test].numpy()
    train_indices = indices[n_test:].numpy()

    # A trimmed dataset in the 12 active columns keeps the fit and the
    # saved model consistent with the parameters that actually vary.
    trimmed = QoIDataset(
        name=dataset.name,
        X=x,
        y=dataset.y,
        y_ref=dataset.y_ref,
        nuisance=dataset.nuisance,
        labels=dataset.labels,
        parameter_names=tuple(
            dataset.parameter_names[index] for index in active
        ),
        sample_ids=dataset.sample_ids,
        metadata={
            **dataset.metadata,
            "active_columns": active,
            "note": "20-column campaign trimmed to the 12 sampled residues",
        },
    )
    trimmed.write(str(fit_dir / "rg_ctd2_12d.pt"))

    torch.manual_seed(SEED)
    logger = Logger("fit-lgp", str(fit_dir / "rg_ctd2_12d.log"), mode="w")
    with patched_build_mean():
        model = fit_surrogates(
            [trimmed],
            model_paths={"rg_ctd2": fit_dir / "rg_ctd2_12d.lgp"},
            means={"rg_ctd2": mean_spec},
            reuse_models=False,
            n_hyper_max=N_HYPER_MAX,
            committee_size=1,
            test_fraction=fraction,
            logger=logger,
            max_iter=500,
        )["rg_ctd2"]

    np.testing.assert_array_equal(
        model.members[0].X_train.numpy(), x[train_indices]
    )
    predicted = model.predict(torch.tensor(x[test_indices])).numpy()[:, 0]
    observed = y[test_indices]
    baseline = np.full_like(observed, y[train_indices].mean())
    metrics = {
        "seed": SEED,
        "mean_spec": mean_spec,
        "train_samples": int(len(train_indices)),
        "test_samples": int(len(test_indices)),
        "active_parameters": [
            dataset.parameter_names[index] for index in active
        ],
        "n_hyper_max": N_HYPER_MAX,
        "test": regression_metrics(observed, predicted),
        "baseline_train_mean": regression_metrics(observed, baseline),
        "units": "nm (mass-weighted Rg, mean over simulation frames, 500 ns)",
    }
    for name, block in (
        ("GP", metrics["test"]),
        ("training-mean baseline", metrics["baseline_train_mean"]),
    ):
        print(
            f"{name}: RMSE {block['rmse_nm']:.4f} nm, "
            f"MAE {block['mae_nm']:.4f} nm, R2 {block['r2']:.3f}, "
            f"max err {block['max_abs_error_nm']:.4f} nm"
        )
    (fit_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    np.savetxt(
        fit_dir / "test_predictions.csv",
        np.column_stack([test_indices, observed, predicted]),
        delimiter=",",
        header="test_index,observed_rg_nm,predicted_rg_nm",
        comments="",
        fmt=["%d", "%.4f", "%.4f"],
    )
    figure, axis = plt.subplots(figsize=(5, 5))
    axis.scatter(observed, predicted, s=25, alpha=0.7)
    limits = [min(observed.min(), predicted.min()) - 0.05,
              max(observed.max(), predicted.max()) + 0.05]
    axis.plot(limits, limits, "k--", linewidth=1)
    axis.set_xlim(limits)
    axis.set_ylim(limits)
    axis.set_xlabel("observed mean Rg (nm)")
    axis.set_ylabel("predicted mean Rg (nm)")
    axis.set_title(
        f"CTD2 held-out ({int(fraction * 100)}%, mean {mean_spec}): "
        f"RMSE {metrics['test']['rmse_nm']:.3f} nm, "
        f"R2 = {metrics['test']['r2']:.2f}"
    )
    figure.tight_layout()
    figure.savefig(fit_dir / f"held_out_predictions_{tag}.png", dpi=160)
    print(f"outputs in {fit_dir}")


if __name__ == "__main__":
    if __spec__ is not None:
        # Running via ``python -m``: re-enter through the importable
        # module so LinearMean instances (pickled inside .lgp models)
        # reference the importable path instead of "__main__". Without
        # this, saved linear-mean models fail to load elsewhere with
        # "it's not the same object as ... LinearMean".
        import examples.calvados_openmm.fit_protein_gp as _module

        _module.main()
    else:
        main()
