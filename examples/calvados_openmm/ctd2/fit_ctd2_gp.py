"""Fit the CTD2 Rg surrogate to the 512-sample Sobol campaign (12-D).

Loads ``campaign_ctd2/rg_ctd2.pt`` (written by run_ctd2_campaign), extracts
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

    python -m examples.calvados_openmm.ctd2.fit_ctd2_gp                       # 80/20, constant mean
    python -m examples.calvados_openmm.ctd2.fit_ctd2_gp --test-fraction 0.1   # 90/10
    python -m examples.calvados_openmm.ctd2.fit_ctd2_gp --mean linear         # linear prior mean
    python -m examples.calvados_openmm.ctd2.fit_ctd2_gp means                 # mean comparison

``--mean linear`` fits the same GP but with a least-squares linear prior
mean of the 12 active lambdas instead of the constant training mean
(see ``linear_mean``); its outputs land in ``fit<NNNN>_<mean>/`` so the
constant-mean directories stay untouched. ``means`` compares both means
by leave-one-out over the 20 al20 vectors (sample_new_points.py); until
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
from bff.io.logs import Logger  # noqa: E402
from bff.qoi.dataset import QoIDataset  # noqa: E402
from examples.calvados.fetch_data import RAW, verified_bytes  # noqa: E402
from examples.calvados_openmm import run_pilot_openmm as rp  # noqa: E402

HERE = Path(__file__).resolve().parent
CAMPAIGN = HERE / "campaign_ctd2"
FIT = CAMPAIGN / "fit8020"
AL20 = HERE / "campaign_ctd2_al20"
SEED = 2026
TEST_FRACTION = 0.2
N_HYPER_MAX = 80
MEAN_SPECS = ("data", "linear")


def active_columns(parameter_names):
    """Indices of the 20-column parameter list that CTD2 actually samples.

    The campaign varies only the residue types present in the sequence
    (12 of 20); the rest are pinned at the optimized values in every
    row and are dropped before fitting.
    """
    residues = pd.read_csv(io.BytesIO(verified_bytes(RAW / "residues.csv")))
    residues = residues.set_index("one")
    one_order = sorted(residues.index)
    sequence, _, _ = rp.type_sequence()
    present = sorted(set(sequence))
    active = [one_order.index(one) for one in present]
    names = [parameter_names[index] for index in active]
    if sorted(names) != sorted(set(names)):
        raise ValueError("CTD2 GP fit: duplicate active parameter names")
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

    Mirrors the fit_ctd2_gp_loso row-reordering trick: fit_surrogates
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


def parse_args():
    """Mode, held-out fraction, and prior mean from the command line."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Fit the CTD2 12-D Rg surrogate to the 512-sample "
                    "campaign, or compare prior means ('means').",
    )
    parser.add_argument(
        "mode", nargs="?", default="fit", choices=("fit", "means"),
        help="'fit' fits one GP (default); 'means' compares the constant "
             "and linear prior means by leave-one-out over 20 points",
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
    return parser.parse_args()


def main():
    args = parse_args()
    if args.mode == "means":
        mean_comparison()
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
        # module so LinearMean (saved inside .lgp models) pickles by its
        # importable path instead of "__main__".
        import examples.calvados_openmm.ctd2.fit_ctd2_gp as _module

        _module.main()
    else:
        main()
