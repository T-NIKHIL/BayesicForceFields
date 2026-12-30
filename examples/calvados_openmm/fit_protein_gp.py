"""Fit an Rg surrogate using the campaign's active λ columns.

Pass a campaign path or protein ID. In config/fit.yaml, mode 'fit' saves
a GP and held-out predictions. Mode 'loso' holds out one region per fold
and writes the errors used by sample_points in region mode.
"""

import json
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import bff.bayes.fit as bayes_fit  # noqa: E402
from bff.bayes.fit import fit_surrogates  # noqa: E402
from bff.bayes.gaussian_process import LGPCommittee  # noqa: E402
from bff.io.logs import Logger  # noqa: E402
from examples.calvados_openmm.plot import metrics as prediction_metrics
from examples.calvados_openmm.sample_points import (
    load_active_dataset,
    regions,
    split_dimensions,
)
from examples.calvados_openmm.utils import (
    analysis_dir,
    campaign_dir,
    campaign_protein_from_dir,
    region_rounds,
    set_campaign,
    setting,
)

HERE = Path(__file__).resolve().parent


def regression_metrics(observed, predicted):
    """Keep the campaign's nm field names in metrics.json."""
    scores = prediction_metrics(observed, predicted)
    return {
        "rmse_nm": scores["rmse"],
        "mae_nm": scores["mae"],
        "r2": scores["r2"],
        "max_abs_error_nm": scores["max_abs_error"],
    }


def holdout_model_path(campaign, protein, n_active, fraction, mean_spec):
    """Path shared by the holdout fit and the posterior sampler."""
    tag = f"{round((1 - fraction) * 100):02d}{round(fraction * 100):02d}"
    if mean_spec != "data":
        tag += f"_{mean_spec}"
    return campaign / f"fit{tag}" / f"rg_{protein.lower()}_{n_active}d.lgp"


class LinearMean:
    """Importable by name when loading a saved linear-mean GP."""

    def __init__(self, mu, sigma, weights):
        self.mu = mu
        self.sigma = sigma
        self.weights = weights

    def __call__(self, X):
        Z = torch.as_tensor(X, dtype=self.mu.dtype, device=self.mu.device)
        Z = torch.cat([(Z - self.mu) / self.sigma, torch.ones(len(Z), 1)], dim=-1)
        return Z @ self.weights


class NeuralMean(torch.nn.Module):
    def __init__(self, x_mean, x_scale, n_outputs):
        super().__init__()
        self.register_buffer("x_mean", x_mean)
        self.register_buffer("x_scale", x_scale)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(x_mean.numel(), 16),
            torch.nn.Tanh(),
            torch.nn.Linear(16, n_outputs),
        ).to(x_mean)

    def forward(self, x):
        standardized = (x.to(self.x_mean) - self.x_mean) / self.x_scale
        return self.net(standardized).to(x)


def linear_mean(X_train, y_train):
    """Fit a ridge-stabilized linear mean on this split's training rows."""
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


def neural_mean(X_train, y_train):
    x_mean = X_train.mean(dim=0)
    x_scale = X_train.std(dim=0, unbiased=False)
    x_scale = torch.where(x_scale > 0, x_scale, torch.ones_like(x_scale))

    mean = NeuralMean(x_mean, x_scale, y_train.shape[1])
    optimizer = torch.optim.AdamW(mean.parameters(), lr=3e-3, weight_decay=1e-2)

    for _ in range(300):
        optimizer.zero_grad()
        loss = (mean(X_train) - y_train).square().mean()
        loss.backward()
        optimizer.step()

    return mean.eval().requires_grad_(False)


def fit_gp(dataset, model_path, fraction, seed, mean_spec, n_hyper_max):
    """Fit one GP, learning custom means on BFF's training split only."""
    logger = Logger("fit-lgp", str(model_path.with_suffix(".log")), mode="w")
    torch.manual_seed(seed)
    original = bayes_fit.build_mean

    def build_mean(spec, X_train, y_train):
        if isinstance(spec, str) and spec == "linear":
            return linear_mean(X_train, y_train)
        if isinstance(spec, str) and spec == "nn":
            return neural_mean(X_train, y_train)
        return original(spec, X_train, y_train)

    bayes_fit.build_mean = build_mean
    try:
        return fit_surrogates(
            [dataset],
            model_paths={dataset.name: model_path},
            means={dataset.name: mean_spec},
            reuse_models=False,
            n_hyper_max=n_hyper_max,
            committee_size=1,
            test_fraction=fraction,
            logger=logger,
            max_iter=500,
        )[dataset.name]
    finally:
        bayes_fit.build_mean = original


def check_training_rows(model, expected, *, context):
    """Compare complete lambda vectors, allowing a different sample order."""
    actual = model.members[0].X_train.numpy()
    np.testing.assert_array_equal(
        sorted(map(tuple, actual)),
        sorted(map(tuple, expected)),
        err_msg=f"{context}: GP training rows differ from the expected split",
    )


def record_fold(fold, model, holdout, x, y, *, loso_dir):
    """Verify the training split and score the held-out region."""
    train = np.setdiff1d(np.arange(len(x)), holdout)
    check_training_rows(model, x[train], context=f"run_folds fold {fold}")

    observed = y[holdout]
    predicted = model.predict(torch.as_tensor(x[holdout])).numpy()[:, 0]
    metrics = regression_metrics(observed, predicted)
    metrics.update(fold=fold, n_holdout=len(holdout))

    np.savetxt(
        loso_dir / f"fold{fold}_predictions.csv",
        np.column_stack((holdout, observed, predicted)),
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
    return metrics, observed, predicted


def run_folds(first, last, collect=False, dataset_path=None, out_name=None):
    """Fit or reload one GP per held-out region and pool complete runs."""
    campaign_path = campaign_dir()
    protein = campaign_protein_from_dir(campaign_path)
    seed = setting("fit", "seed")
    n_hyper_max = setting("fit", "n_hyper_max")
    mean_spec = setting("fit", "mean_spec")
    n_dims_split = setting("sampling", "n_dims_split")
    n_regions = 2**n_dims_split
    rounds = region_rounds()
    if rounds and dataset_path is not None:
        raise SystemExit("Set fit.loso.dataset to null when using fit.region_rounds")
    out_name = Path(out_name or "loso")
    if rounds and (out_name.is_absolute() or ".." in out_name.parts):
        raise SystemExit("fit.loso.out_name must stay inside the rounds directory")
    dataset, _ = load_active_dataset(
        dataset_path or campaign_path / f"rg_{protein.lower()}.pt", protein, rounds
    )
    loso_dir = analysis_dir(campaign_path, rounds) / out_name
    loso_dir.mkdir(parents=True, exist_ok=True)

    x, y = dataset.X, dataset.y[:, 0]
    dims, medians, ranking = split_dimensions(
        dataset, n_dims_split, plot=loso_dir / "split_dimensions.png",
    )
    labels = regions(x, dims, medians)
    counts = np.bincount(labels, minlength=n_regions)

    if len(dims) != n_dims_split or len(counts) != n_regions or counts.min() < 1:
        raise ValueError(
            f"Expected {n_regions} nonempty regions from {n_dims_split} "
            f"median splits over {len(x)} samples: {counts.tolist()}"
        )

    print(f"Split lambdas: {ranking}")
    print(f"Region sizes: {counts.tolist()}")

    n = len(x)
    # fit_surrogates' internal test positions under the shared seed
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=generator).numpy()

    rows = []
    pooled_obs = []
    pooled_pred = []

    for fold in range(first, last):
        holdout = np.flatnonzero(labels == fold)
        model_path = loso_dir / f"fold{fold}.lgp"

        if collect:
            model = LGPCommittee.load(str(model_path))
        else:
            train = np.flatnonzero(labels != fold)
            # Put the held-out region at BFF's seeded test positions.
            order = np.empty(n, dtype=int)
            order[perm] = np.concatenate((holdout, train))

            fold_data = replace(
                dataset,
                name=f"rg_{protein.lower()}_loso",
                X=x[order],
                y=dataset.y[order],
                sample_ids=(
                    tuple(dataset.sample_ids[i] for i in order)
                    if dataset.sample_ids is not None
                    else None
                ),
                metadata={**dataset.metadata, "loso_fold": fold},
            )
            # BFF truncates n * test_fraction to an integer.
            fraction = float(np.nextafter(len(holdout) / n, 1.0))
            model = fit_gp(
                fold_data, model_path, fraction, seed, mean_spec, n_hyper_max
            )

        metrics, observed, predicted = record_fold(
            fold, model, holdout, x, y, loso_dir=loso_dir
        )
        rows.append(metrics)
        pooled_obs.append(observed)
        pooled_pred.append(predicted)

    # Only write metrics over all folds.
    if (first, last) != (0, n_regions):
        return

    observed = np.concatenate(pooled_obs)
    predicted = np.concatenate(pooled_pred)
    sample_indices = np.concatenate(
        [np.flatnonzero(labels == fold) for fold in range(n_regions)]
    )
    pooled = regression_metrics(observed, predicted)

    report = {
        "region_rounds": rounds,
        "dataset_fingerprint": dataset.fingerprint(),
        "split_dimensions": [name for name, _ in ranking],
        "split_correlations": ranking,
        "split_medians_campaign": medians.tolist(),
        "region_sizes": counts.tolist(),
        "folds": rows,
        "pooled_loso": pooled,
    }

    (loso_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")

    np.savetxt(
        loso_dir / "loso_predictions.csv",
        np.column_stack((sample_indices, observed, predicted)),
        delimiter=",",
        header="sample_index,observed_rg_nm,predicted_rg_nm",
        comments="",
        fmt=["%d", "%.4f", "%.4f"],
    )

    print(f"pooled LOSO RMSE {pooled['rmse_nm']:.4f} nm")


def run_loso_from_settings():
    first = setting("fit", "loso", "first_fold")
    stop = setting("fit", "loso", "stop_fold")
    collect = setting("fit", "loso", "collect")
    dataset = setting("fit", "loso", "dataset")
    out_name = setting("fit", "loso", "out_name")
    n_regions = 2 ** setting("sampling", "n_dims_split")
    if not 0 <= first < stop <= n_regions:
        raise SystemExit(
            f"config/fit.yaml: fit.loso requires "
            f"0 <= first_fold < stop_fold <= {n_regions}"
        )
    if collect and (first, stop) != (0, n_regions):
        raise SystemExit(
            f"config/fit.yaml: fit.loso.collect requires all "
            f"{n_regions} folds"
        )
    run_folds(
        first,
        stop,
        collect=collect,
        dataset_path=HERE / dataset if dataset is not None else None,
        out_name=out_name,
    )


def run_holdout_fit():
    fraction = setting("fit", "test_fraction")
    mean_spec = setting("fit", "mean_spec")
    seed = setting("fit", "seed")
    n_hyper_max = setting("fit", "n_hyper_max")
    campaign_path = campaign_dir()
    protein = campaign_protein_from_dir(campaign_path)

    torch.set_num_threads(4)
    rounds = region_rounds()
    dataset, active = load_active_dataset(
        campaign_path / f"rg_{protein.lower()}.pt", protein, rounds
    )
    model_path = holdout_model_path(
        analysis_dir(campaign_path, rounds), protein, len(active), fraction, mean_spec
    )
    fit_dir = model_path.parent
    fit_dir.mkdir(parents=True, exist_ok=True)
    n = dataset.n_samples
    x, y = dataset.X, dataset.y[:, 0]
    print(f"dataset: {n} samples, {len(active)}/20 active parameters")

    indices = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    n_test = int(n * fraction)
    test_indices = indices[:n_test].numpy()
    train_indices = indices[n_test:].numpy()

    dataset.metadata.update(
        active_columns=active,
        note=f"20-column campaign trimmed to the {len(active)} sampled residues",
    )
    dataset.write(str(model_path.with_suffix(".pt")))
    model = fit_gp(dataset, model_path, fraction, seed, mean_spec, n_hyper_max)

    np.testing.assert_array_equal(
        model.members[0].X_train.numpy(), x[train_indices]
    )
    observed = y[test_indices]
    predicted = model.predict(torch.tensor(x[test_indices])).numpy()[:, 0]
    baseline = np.full_like(observed, y[train_indices].mean())
    metrics = {
        "region_rounds": rounds,
        "seed": seed,
        "mean_spec": mean_spec,
        "train_samples": len(train_indices),
        "test_samples": len(test_indices),
        "active_parameters": list(dataset.parameter_names),
        "n_hyper_max": n_hyper_max,
        "test": regression_metrics(observed, predicted),
        "baseline_train_mean": regression_metrics(observed, baseline),
        "units": "nm (mass-weighted Rg, mean over simulation frames)",
    }

    for name, key in (
        ("GP", "test"), ("training-mean baseline", "baseline_train_mean")
    ):
        block = metrics[key]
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
    limits = [
        min(observed.min(), predicted.min()) - 0.05,
        max(observed.max(), predicted.max()) + 0.05,
    ]
    axis.plot(limits, limits, "k--", linewidth=1)
    axis.set_xlim(limits)
    axis.set_ylim(limits)
    axis.set_xlabel("observed mean Rg (nm)")
    axis.set_ylabel("predicted mean Rg (nm)")
    axis.set_title(
        f"{protein} held-out ({round(fraction * 100)}%, mean {mean_spec}): "
        f"RMSE {metrics['test']['rmse_nm']:.3f} nm, "
        f"R2 = {metrics['test']['r2']:.2f}"
    )
    figure.tight_layout()
    tag = fit_dir.name.removeprefix("fit")
    figure.savefig(fit_dir / f"held_out_predictions_{tag}.png", dpi=160)
    plt.close(figure)
    print(f"outputs in {fit_dir}")


def main(argv=None):
    """Read the selected campaign's fit mode and run it."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="fit_protein_gp",
        description="Fit the Rg surrogate of one campaign directory.",
    )
    parser.add_argument(
        "campaign",
        help="campaign directory (tau35/campaign_tau35, an absolute path, "
        "or the bare protein id)",
    )
    args = parser.parse_args(argv)
    set_campaign(args.campaign)
    mode = setting("fit", "mode")
    if mode == "loso":
        run_loso_from_settings()
    elif mode == "fit":
        run_holdout_fit()
    else:
        raise SystemExit(
            f"config/fit.yaml: invalid fit.mode {mode}. Expected 'fit' or 'loso'."
        )


if __name__ == "__main__":
    if __spec__ is not None:
        # Keep pickled mean classes importable when invoked with python -m.
        import examples.calvados_openmm.fit_protein_gp as _module

        _module.main()
    else:
        main()
