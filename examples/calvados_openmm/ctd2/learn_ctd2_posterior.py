"""Posterior learning for the CTD2 Rg surrogate with NUTS.

Samples the posterior of the 12 active CTD2 lambdas (plus a learned log
noise) against the experimental Rg, with the fitted GP as the forward
model inside a Gaussian likelihood. The sampler is pyro's NUTS
(gradient-based Hamiltonian Monte Carlo); bff's own ``learn`` uses an
adaptive-Gaussian random-walk Metropolis instead.

The GP prediction is rebuilt from the saved committee's tensors with
autograd enabled - ``LGPCommittee.predict`` runs under ``torch.no_grad``,
which NUTS cannot differentiate through - using the same kernel and
alpha form (``bff.bayes.kernels.gaussian_kernel``), and the likelihood
follows ``bff.bayes.likelihoods``: one effective observation with
variance ``sigma**2 + tolerance**2``.

Priors follow ``Priors.from_bounds``: normal in the middle of the
sampled range (``--prior uniform`` switches to uniform) for each
lambda, and Normal(-2, 2) on the log noise. ``--prior beta`` instead
loads the independent per-residue Beta priors prepared by
``examples/calvados/prepare_priors.py`` (method-of-moments fits of the
70 hydrophobicity scales in ``generated/priors/priors.json``), taking
the columns of the 12 active CTD2 residues; pyro transforms the
constrained support to unconstrained space for NUTS internally.

``--prior-exponent`` tempers the lambda prior (the calvados paper's
PRIOR_EXPONENT, 0.05): the target uses ``prior**e``. The tempered beta
is exactly Beta(e (a - 1) + 1, e (b - 1) + 1); the tempered normal is
Normal(center, scale / sqrt(e)); the uniform prior is unchanged. The
likelihood is never tempered.

Outputs in ``<model dir>/posterior`` (or ``posterior_<prior>`` when a
non-default prior is chosen): chain.pt (samples, prior, diagnostics,
metadata), summary.json (per-lambda mean/std, n_eff, R-hat), and
marginals.png (posterior histograms with the prior overlaid).

Run from the repository root:

    python -m examples.calvados_openmm.ctd2.learn_ctd2_posterior
    python -m examples.calvados_openmm.ctd2.learn_ctd2_posterior \
        --model examples/calvados_openmm/ctd2/campaign_ctd2/fit8020_linear/rg_ctd2_12d.lgp \
        --num-warmup 500 --num-samples 1000
    python -m examples.calvados_openmm.ctd2.learn_ctd2_posterior --prior beta
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import pyro  # noqa: E402
import pyro.distributions as dist  # noqa: E402
from pyro.infer import MCMC, NUTS  # noqa: E402

from bff.bayes.gaussian_process import LGPCommittee  # noqa: E402
from bff.bayes.kernels import gaussian_kernel  # noqa: E402

# Importing the fit module registers LinearMean, which the saved linear
# models reference in their pickled mean.
import examples.calvados_openmm.ctd2.fit_ctd2_gp  # noqa: E402, F401

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL = HERE / "campaign_ctd2" / "fit8020" / "rg_ctd2_12d.lgp"
LAMBDA_LOW, LAMBDA_HIGH = 0.001, 0.999
PYRO_SEED = 2026
BETA_PRIOR_NAME = "independent_beta"


def beta_prior_columns(lambda_names):
    """(alpha, beta) of the prepared calvados priors, in ``lambda_names`` order.

    ``lambda_names`` are the model's active "lambda <THREE>" columns; the
    prepared priors carry all 20 residues, so the needed rows are mapped
    by name.
    """
    from examples.calvados.prepare_priors import load_priors

    prior = load_priors()[BETA_PRIOR_NAME]
    index = {name: column for column, name in enumerate(prior.parameter_names)}
    missing = [name for name in lambda_names if name not in index]
    if missing:
        raise ValueError(
            f"The prepared calvados priors lack columns for {missing}"
        )
    columns = [index[name] for name in lambda_names]
    return (
        torch.as_tensor(prior.alpha[columns], dtype=torch.float64),
        torch.as_tensor(prior.beta[columns], dtype=torch.float64),
    )


def differentiable_predict(model, X):
    """Committee-averaged GP prediction with autograd enabled.

    Same algebra as ``LocalGaussianProcess.predict``: prior mean plus
    the kernel-weighted alpha, but outside ``torch.no_grad`` so NUTS
    gets d(predict)/d(X).
    """
    predictions = []
    for member in model.members:
        mean = (
            member.mean(X)
            if callable(member.mean)
            else member.mean.expand(len(X), -1)
        )
        kernel = gaussian_kernel(
            X, member.X_train, member.lengthscales, member.amplitude
        )
        predictions.append(mean + kernel @ member.alpha)
    return torch.stack(predictions).mean(dim=0)


def tempered_beta(alpha, beta, exponent):
    """Parameters of Beta(alpha, beta)**exponent: Beta(e(a-1)+1, e(b-1)+1)."""
    return exponent * (alpha - 1.0) + 1.0, exponent * (beta - 1.0) + 1.0


def build_model(model, prior_kind, lambda_names=None, exponent=1.0):
    """The pyro model: priors, GP prediction, Gaussian Rg likelihood."""
    y_ref = torch.tensor(model.y_ref, dtype=torch.float64)
    tolerance = float(model.tolerance)
    n_eff = float(model.n_eff)
    low = torch.full((model.n_inputs,), LAMBDA_LOW)
    high = torch.full((model.n_inputs,), LAMBDA_HIGH)
    alpha = beta = None
    if prior_kind == "beta":
        alpha, beta = beta_prior_columns(lambda_names)
        if exponent != 1.0:
            alpha, beta = tempered_beta(alpha, beta, exponent)

    def model_fn():
        if prior_kind == "uniform":
            theta = pyro.sample("theta", dist.Uniform(low, high).to_event(1))
        elif prior_kind == "beta":
            theta = pyro.sample("theta", dist.Beta(alpha, beta).to_event(1))
        else:
            center = 0.5 * (low + high)
            spread = 0.2 * (high - low) / exponent**0.5
            theta = pyro.sample("theta", dist.Normal(center, spread).to_event(1))
        log_noise = pyro.sample("log_noise_rg", dist.Normal(-2.0, 2.0))
        sigma = log_noise.exp()
        predicted = differentiable_predict(model, theta.unsqueeze(0))
        difference = y_ref - predicted[0]
        mse = torch.mean(difference**2)
        variance = sigma**2 + tolerance**2
        pyro.factor(
            "rg_likelihood",
            -0.5 * n_eff * mse / variance - 0.5 * n_eff * variance.log(),
        )

    return model_fn


def marginal_plot(samples, prior_kind, prior, out_file):
    """Posterior histogram per lambda and the learned log noise."""
    names = [f"lambda {name}" for name in sorted_names()]
    figure, axes = plt.subplots(3, 5, figsize=(16, 8))
    axes = axes.ravel()
    grid = np.linspace(LAMBDA_LOW, LAMBDA_HIGH, 500)
    for axis, name, column in zip(axes, names, range(samples["theta"].shape[1])):
        axis.hist(
            samples["theta"][:, column], bins=40, density=True,
            color="tab:blue", alpha=0.75,
        )
        if prior_kind == "normal":
            center = 0.5 * (LAMBDA_LOW + LAMBDA_HIGH)
            spread = 0.2 * (LAMBDA_HIGH - LAMBDA_LOW)
            density = np.exp(-0.5 * ((grid - center) / spread) ** 2) / (
                spread * np.sqrt(2 * np.pi)
            )
            axis.plot(grid, density, "k--", linewidth=1, label="prior")
            axis.legend(fontsize=6)
        elif prior_kind == "beta":
            from scipy.stats import beta as beta_distribution

            axis.plot(
                grid, beta_distribution.pdf(
                    grid, prior.alpha[column], prior.beta[column]
                ),
                "k--", linewidth=1, label="Beta prior",
            )
            axis.legend(fontsize=6)
        axis.set_title(name, fontsize=9)
    axis = axes[len(names)]
    axis.hist(samples["log_noise_rg"], bins=40, density=True, color="tab:red")
    density = np.exp(-0.5 * ((grid + 2.0) / 2.0) ** 2) / (2.0 * np.sqrt(2 * np.pi))
    axis.plot(grid, density, "k--", linewidth=1, label="prior")
    axis.set_title("log noise Rg", fontsize=9)
    axis.legend(fontsize=6)
    for axis in axes[len(names) + 1:]:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(out_file, dpi=160)
    plt.close(figure)


def sorted_names():
    """The 12 active lambda names in one-letter order, from the fit."""
    from examples.calvados_openmm.ctd2.fit_ctd2_gp import active_columns
    from bff.qoi.dataset import QoIDataset

    dataset = QoIDataset.load(str(HERE / "campaign_ctd2" / "rg_ctd2.pt"))
    return [
        dataset.parameter_names[i].split()[1]
        for i in active_columns(dataset.parameter_names)
    ]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Learn the CTD2 lambda posterior with pyro NUTS.",
    )
    parser.add_argument(
        "--model", type=Path, default=DEFAULT_MODEL,
        help="committee .lgp to learn against (default: fit8020)",
    )
    parser.add_argument(
        "--prior", default="normal", choices=("normal", "uniform", "beta"),
        help="lambda prior: normal centred in the sampled range (default), "
             "uniform over it, or the prepared independent Beta priors "
             "from examples/calvados/prepare_priors",
    )
    parser.add_argument(
        "--prior-exponent", type=float, default=1.0,
        help="tempering exponent of the lambda prior (calvados paper: "
             "0.05); the likelihood is never tempered",
    )
    parser.add_argument("--num-warmup", type=int, default=500)
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=PYRO_SEED)
    parser.add_argument(
        "--device", default="cpu", help="'cpu' (default) or 'cuda'",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(args.seed)
    pyro.set_rng_seed(args.seed)

    model = LGPCommittee.load(str(args.model))
    lambda_names = list(model.parameter_names)
    prior_object = None
    if args.prior == "beta":
        alpha, beta = beta_prior_columns(lambda_names)
        if args.prior_exponent != 1.0:
            alpha, beta = tempered_beta(alpha, beta, args.prior_exponent)
        from types import SimpleNamespace

        prior_object = SimpleNamespace(alpha=alpha.numpy(), beta=beta.numpy())
    print(
        f"surrogate: {args.model.name} | members {model.n_members} | "
        f"train points {len(model.members[0].X_train)} | "
        f"y_ref {model.y_ref[0]:.3f} nm | n_eff {model.n_eff:.1f} | "
        f"prior {args.prior} exponent {args.prior_exponent}",
        flush=True,
    )
    if prior_object is not None:
        preview = ", ".join(
            f"{name.split()[1]}~B({a:.2f},{b:.2f})"
            for name, a, b in zip(lambda_names, prior_object.alpha, prior_object.beta)
        )
        print(f"beta prior columns: {preview}", flush=True)

    kernel = NUTS(
        build_model(model, args.prior, lambda_names, args.prior_exponent),
        target_accept_prob=0.8,
        max_tree_depth=10,
    )
    mcmc = MCMC(
        kernel,
        num_samples=args.num_samples,
        warmup_steps=args.num_warmup,
        disable_progbar=True,
    )
    mcmc.run()
    samples = {
        key: values.detach().cpu().numpy()
        for key, values in mcmc.get_samples().items()
    }

    diagnostics = mcmc.diagnostics()
    theta_diag = diagnostics["theta"]
    n_eff = np.asarray(torch.as_tensor(theta_diag["n_eff"]), dtype=float)
    r_hat = np.asarray(torch.as_tensor(theta_diag["r_hat"]), dtype=float)
    summary = {
        "model": str(args.model),
        "prior": args.prior,
        "prior_exponent": args.prior_exponent,
        "num_warmup": args.num_warmup,
        "num_samples": args.num_samples,
        "seed": args.seed,
        "lambda_names": [f"lambda {name}" for name in sorted_names()],
        "posterior_mean": {
            name: float(value)
            for name, value in zip(
                [f"lambda {n}" for n in sorted_names()],
                samples["theta"].mean(axis=0),
            )
        },
        "posterior_std": {
            name: float(value)
            for name, value in zip(
                [f"lambda {n}" for n in sorted_names()],
                samples["theta"].std(axis=0),
            )
        },
        "log_noise_rg_mean": float(samples["log_noise_rg"].mean()),
        "log_noise_rg_std": float(samples["log_noise_rg"].std()),
        "ess_bulk_min": float(np.min(n_eff)),
        "rhat_max": float(np.max(r_hat)),
    }
    if prior_object is not None:
        summary["beta_prior"] = {
            name: {"alpha": float(a), "beta": float(b)}
            for name, a, b in zip(lambda_names, prior_object.alpha, prior_object.beta)
        }

    out_dir = args.model.parent / (
        "posterior" if args.prior == "normal" else f"posterior_{args.prior}"
    )
    if args.prior_exponent != 1.0:
        out_dir = Path(f"{out_dir}_e{args.prior_exponent:g}")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "samples": {key: torch.as_tensor(value) for key, value in samples.items()},
            "model": str(args.model),
            "prior": args.prior,
            "lambda_names": summary["lambda_names"],
            "num_warmup": args.num_warmup,
            "num_samples": args.num_samples,
            "seed": args.seed,
            "diagnostics": {
                "n_eff": torch.as_tensor(n_eff),
                "r_hat": torch.as_tensor(r_hat),
            },
        },
        out_dir / "chain.pt",
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    marginal_plot(samples, args.prior, prior_object, out_dir / "marginals.png")

    print(
        f"posterior mean/std (first 4 lambdas): "
        + ", ".join(
            f"{name.split()[1]} {summary['posterior_mean'][name]:.3f}"
            f"+-{summary['posterior_std'][name]:.3f}"
            for name in summary["lambda_names"][:4]
        ),
        flush=True,
    )
    print(
        f"log noise: {summary['log_noise_rg_mean']:.3f} "
        f"+- {summary['log_noise_rg_std']:.3f} | "
        f"min ESS {summary['ess_bulk_min']:.0f} | "
        f"max R-hat {summary['rhat_max']:.3f}",
        flush=True,
    )
    print(f"outputs in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
