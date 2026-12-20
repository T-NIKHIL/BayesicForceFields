"""Fit the Rg surrogate of one Sobol campaign (any protein, any size).

Loads ``<campaign>/rg_<protein lc>.pt`` (written by run_protein_campaign
or run_design_sweep), extracts the active lambda columns - the residue
types present in the sequence; the other columns are pinned at the
optimized M1_24 values in every sample and therefore carry no
information - and fits one BFF GP (single committee member) to the
active-dimensional vectors with mean Rg (mean over simulation frames)
outputs. Reports held-out metrics on a random split.

The campaign: section of config/ is the driver (campaign.protein,
campaign.name); pointing it at a design-sweep campaign
(``<lc>/campaign_<lc>``) fits that protein. There are no command-line
options:

    fit.mode: 'fit'  runs the held-out fit of run_holdout_fit into
                     ``<campaign>/fit<NNNN[_mean]>/`` (NNNN = split tag,
                     e.g. fit8020 for fit.test_fraction 0.2): the .lgp
                     model, fit log, test predictions CSV, metrics.json,
                     and the held-out scatter. fit.mean_spec 'linear'
                     fits the same GP but with a least-squares linear
                     prior mean of the active lambdas instead of the
                     constant training mean (see ``linear_mean``); its
                     outputs land in ``fit<NNNN>_<mean>/`` so the
                     constant-mean directories stay untouched.

    fit.mode: 'loso' runs the leave-one-region-out validation of
                     run_folds: the campaign is split into
                     2**sampling.n_dims_split regions by median splits
                     of the most Rg-correlated lambdas (sample_points.
                     split_dimensions), one fold per region, into
                     ``<campaign>/<fit.loso.out_name>/``. Fold slices
                     (fit.loso.first_fold/stop_fold) let Slurm array
                     tasks share one fold set; collect: true reloads
                     the saved fold models to rebuild the pooled
                     report without refitting.

Model and trimmed-dataset names carry the active dimension count,
``rg_<lc>_<nd>d.{pt,lgp}`` (e.g. rg_ctd2_12d for CTD2, rg_hst5_10d for
Hst5); learn_protein_posterior resolves the same name for its default
posterior.model.
"""

import json
from contextlib import contextmanager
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
from bff.qoi.dataset import QoIDataset  # noqa: E402
from examples.calvados_openmm.sample_points import (  # noqa: E402, F401
    active_columns,
    regions,
    split_dimensions,
)
from examples.calvados_openmm.utils import campaign_dir, setting  # noqa: E402

HERE = Path(__file__).resolve().parent

CAMPAIGN = campaign_dir()
SEED = setting("fit", "seed")
TEST_FRACTION = setting("fit", "test_fraction")
N_HYPER_MAX = setting("fit", "n_hyper_max")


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
        if isinstance(spec, str) and spec == "nn":
            return neural_mean(X_train, y_train)
        return original(spec, X_train, y_train)

    bayes_fit.build_mean = build_mean
    try:
        yield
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
    """Verify, predict, and log one fold; appends to the pooled lists."""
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
    """The LOSO machinery; ``main()`` parses argv into these arguments."""
    loso_dir = CAMPAIGN / (out_name or "loso")
    loso_dir.mkdir(parents=True, exist_ok=True)

    protein = setting("campaign", "protein")
    mean_spec = setting("fit", "mean_spec")
    n_dims_split = setting("sampling", "n_dims_split")
    n_regions = 2**n_dims_split
    dataset = QoIDataset.load(
        str(dataset_path or (CAMPAIGN / f"rg_{protein.lower()}.pt"))
    )

    active = active_columns(dataset.parameter_names, protein)
    names = tuple(dataset.parameter_names[i] for i in active)
    # Choosing only the active columns based one the paremeter names in QoI dataset.
    x = dataset.X[:, active]
    y = dataset.y[:, 0]

    # Which active lambdas correlate most with the mean Rg (averaged
    # over all simulation frames).
    dims, ranking = split_dimensions(
        x, names, y=y, plot=loso_dir / "split_dimensions.png")
    labels = regions(x, dims)
    counts = np.bincount(labels, minlength=n_regions)

    if len(dims) != n_dims_split or len(counts) != n_regions or counts.min() < 1:
        raise ValueError(
            f"Expected {n_regions} nonempty regions from {n_dims_split} "
            f"median splits over {len(x)} samples: {counts.tolist()}"
        )

    print(f"Split lambdas: {ranking[:len(dims)]}")
    print(f"Region sizes: {counts.tolist()}")

    n = len(x)
    # fit_surrogates' internal test positions under the shared seed
    generator = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(n, generator=generator).numpy()

    rows = []
    pooled_obs = [] # Pooled observations
    pooled_pred = [] # Pooled predictions on each heldout region.

    for fold in range(first, last):
        holdout = np.flatnonzero(labels == fold)
        model_path = loso_dir / f"fold{fold}.lgp"

        if collect:
            model = LGPCommittee.load(str(model_path))
        else:
            # training a GP
            # row order: held-out samples at the internal split's test positions
            train = np.flatnonzero(labels != fold)

            # Put the held-out region at BFF's seeded test positions.
            order = np.empty(n, dtype=int)
            order[perm] = np.concatenate((holdout, train))

            trimmed = QoIDataset(
                name=f"rg_{protein.lower()}_loso",
                X=x[order],
                y=dataset.y[order],
                y_ref=dataset.y_ref,
                nuisance=dataset.nuisance,
                labels=dataset.labels,
                parameter_names=names,
                sample_ids=(
                    tuple(dataset.sample_ids[i] for i in order)
                    if dataset.sample_ids is not None
                    else None
                ),
                metadata={**dataset.metadata, "loso_fold": fold},
            )

            logger = Logger("fit-lgp", str(loso_dir / f"fold{fold}.log"), mode="w")
            # BFF truncates n * test_fraction to an integer.
            fraction = float(np.nextafter(len(holdout) / n, 1.0))
            torch.manual_seed(SEED)
            with patched_build_mean():
                model = fit_surrogates(
                    [trimmed],
                    model_paths={trimmed.name: model_path},
                    means={trimmed.name: mean_spec},
                    reuse_models=False,
                    n_hyper_max=N_HYPER_MAX,
                    committee_size=1,
                    test_fraction=fraction,
                    logger=logger,
                    max_iter=500,
                )[trimmed.name]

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
        "split_dimensions": [name for name, _ in ranking[:len(dims)]],
        "split_correlations": ranking[:len(dims)],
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
    run_folds(first,
              stop,
              collect=collect,
              dataset_path=HERE / dataset if dataset is not None else None,
              out_name=out_name
    )

def run_holdout_fit():
    fraction = setting("fit", "test_fraction")
    mean_spec = setting("fit", "mean_spec")
    protein = setting("campaign", "protein")

    train_pct = round((1 - fraction) * 100)
    test_pct = round(fraction * 100)
    tag = f"{train_pct:02d}{test_pct:02d}"
    if mean_spec != "data":
        tag = f"{tag}_{mean_spec}"

    fit_dir = CAMPAIGN / f"fit{tag}"
    torch.set_num_threads(4)
    fit_dir.mkdir(parents=True, exist_ok=True)

    dataset = QoIDataset.load(str(CAMPAIGN / f"rg_{protein.lower()}.pt"))
    n = dataset.n_samples
    active = active_columns(dataset.parameter_names, protein)
    active_names = tuple(dataset.parameter_names[i] for i in active)
    x = dataset.X[:, active]
    y = dataset.y[:, 0]
    tag_nd = f"{len(active)}d"

    print(f"dataset: {n} samples, {len(active)}/20 active parameters")

    indices = torch.randperm(n, generator=torch.Generator().manual_seed(SEED))
    n_test = int(n * fraction)
    test_indices = indices[:n_test].numpy()
    train_indices = indices[n_test:].numpy()

    trimmed = QoIDataset(
        name=dataset.name,
        X=x,
        y=dataset.y,
        y_ref=dataset.y_ref,
        nuisance=dataset.nuisance,
        labels=dataset.labels,
        parameter_names=active_names,
        sample_ids=dataset.sample_ids,
        metadata={
            **dataset.metadata,
            "active_columns": active,
            "note": (
                "20-column campaign trimmed to the "
                f"{len(active)} sampled residues"
            ),
        },
    )
    trimmed.write(str(fit_dir / f"rg_{protein.lower()}_{tag_nd}.pt"))

    torch.manual_seed(SEED)
    logger = Logger(
        "fit-lgp", str(fit_dir / f"rg_{protein.lower()}_{tag_nd}.log"), mode="w"
    )
    with patched_build_mean():
        model = fit_surrogates(
            [trimmed],
            model_paths={
                trimmed.name: fit_dir / f"rg_{protein.lower()}_{tag_nd}.lgp"
            },
            means={trimmed.name: mean_spec},
            reuse_models=False,
            n_hyper_max=N_HYPER_MAX,
            committee_size=1,
            test_fraction=fraction,
            logger=logger,
            max_iter=500,
        )[trimmed.name]

    np.testing.assert_array_equal(
        model.members[0].X_train.numpy(), x[train_indices]
    )
    observed = y[test_indices]
    predicted = model.predict(torch.tensor(x[test_indices])).numpy()[:, 0]
    baseline = np.full_like(observed, y[train_indices].mean())
    metrics = {
        "seed": SEED,
        "mean_spec": mean_spec,
        "train_samples": len(train_indices),
        "test_samples": len(test_indices),
        "active_parameters": list(active_names),
        "n_hyper_max": N_HYPER_MAX,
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
        f"{protein} held-out ({test_pct}%, mean {mean_spec}): "
        f"RMSE {metrics['test']['rmse_nm']:.3f} nm, "
        f"R2 = {metrics['test']['r2']:.2f}"
    )
    figure.tight_layout()
    figure.savefig(fit_dir / f"held_out_predictions_{tag}.png", dpi=160)
    plt.close(figure)
    print(f"outputs in {fit_dir}")


def main():
    mode = setting('fit', 'mode')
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
        # Running via ``python -m``: re-enter through the importable
        # module so LinearMean instances (pickled inside .lgp models)
        # reference the importable path instead of "__main__". Without
        # this, saved linear-mean models fail to load elsewhere with
        # "it's not the same object as ... LinearMean".
        import examples.calvados_openmm.fit_protein_gp as _module

        _module.main()
    else:
        main()
