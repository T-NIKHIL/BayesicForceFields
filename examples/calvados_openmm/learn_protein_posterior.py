"""Infer residue stickiness and Rg noise from one fitted GP using Pyro NUTS.

Pass a campaign directory or protein ID. Its config/posterior.yaml selects
the model, prior and sampler settings. The prior exponent tempers only the
lambda prior. Results are saved beside the GP in model parameter order.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyro  # noqa: E402
import pyro.distributions as dist  # noqa: E402
import torch  # noqa: E402
from pyro.infer import MCMC, NUTS  # noqa: E402

from bff.bayes.gaussian_process import LGPCommittee  # noqa: E402
from bff.bayes.kernels import gaussian_kernel  # noqa: E402
from examples.calvados_openmm.fit_protein_gp import holdout_model_path
from examples.calvados_openmm.prepare_priors import beta_prior_columns, tempered_beta
from examples.calvados_openmm.sample_points import active_columns, parameter_names
from examples.calvados_openmm.utils import (
    EXAMPLE_DIR,
    analysis_dir,
    campaign_dir,
    campaign_protein_from_dir,
    region_rounds,
    set_campaign,
    setting,
)


def posterior_model():
    """Use the specified model or the campaign's default holdout fit."""
    explicit = setting("posterior", "model")
    if explicit is not None:
        return EXAMPLE_DIR / explicit
    campaign = campaign_dir()
    protein = campaign_protein_from_dir(campaign)
    return holdout_model_path(
        analysis_dir(campaign, region_rounds()),
        protein,
        len(active_columns(parameter_names(), protein)),
        setting("fit", "test_fraction"),
        setting("fit", "mean_spec"),
    )


def differentiable_predict(model, X):
    """Keep GP gradients enabled so NUTS can differentiate through λ."""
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


def build_model(model, lambda_prior):
    """Combine the λ prior and Gaussian Rg likelihood for NUTS."""
    y_ref = torch.tensor(model.y_ref, dtype=torch.float64)
    tolerance = float(model.tolerance)
    n_eff = float(model.n_eff)

    def model_fn():
        theta = pyro.sample("theta", lambda_prior.to_event(1))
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


def marginal_plot(samples, names, lambda_prior, low, high, out_file):
    """Plot each posterior against the prior used by NUTS."""
    rows = (len(names) + 5) // 5  # Include the log noise panel.
    figure, axes = plt.subplots(rows, 5, figsize=(16, 2.8 * rows))
    axes = axes.ravel()
    grid = torch.linspace(low, high, 500, dtype=torch.float64)
    if not isinstance(lambda_prior, dist.Uniform):
        density = lambda_prior.log_prob(grid[:, None]).exp().numpy()
        label = "Beta prior" if isinstance(lambda_prior, dist.Beta) else "prior"
    for column, name in enumerate(names):
        axis = axes[column]
        axis.hist(
            samples["theta"][:, column], bins=40, density=True,
            color="tab:blue", alpha=0.75,
        )
        if not isinstance(lambda_prior, dist.Uniform):
            axis.plot(grid, density[:, column], "k--", linewidth=1, label=label)
            axis.legend(fontsize=6)
        axis.set_title(name, fontsize=9)
    axis = axes[len(names)]
    axis.hist(samples["log_noise_rg"], bins=40, density=True, color="tab:red")
    grid = np.linspace(-10, 6, 500)
    density = np.exp(-0.5 * ((grid + 2.0) / 2.0) ** 2) / (2.0 * np.sqrt(2 * np.pi))
    axis.plot(grid, density, "k--", linewidth=1, label="prior")
    axis.set_title("log noise Rg", fontsize=9)
    axis.legend(fontsize=6)
    for axis in axes[len(names) + 1:]:
        axis.axis("off")
    figure.tight_layout()
    figure.savefig(out_file, dpi=160)
    plt.close(figure)


def main(argv=None):
    """Learn the posterior for a campaign path or protein ID."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="learn_protein_posterior",
        description="NUTS posterior over the lambdas of one campaign's GP.",
    )
    parser.add_argument(
        "campaign",
        help="campaign directory (tau35/campaign_tau35, an absolute path, "
        "or the bare protein id)",
    )
    args = parser.parse_args(argv)
    set_campaign(args.campaign)
    model_path = posterior_model()
    prior = setting("posterior", "prior")
    prior_exponent = setting("posterior", "prior_exponent")
    num_warmup = setting("posterior", "num_warmup")
    num_samples = setting("posterior", "num_samples")
    seed = setting("posterior", "seed")
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(seed)
    pyro.set_rng_seed(seed)

    model = LGPCommittee.load(str(model_path))
    lambda_names = list(model.parameter_names)
    low = setting("posterior", "lambda_low")
    high = setting("posterior", "lambda_high")
    if prior == "beta":
        alpha, beta = beta_prior_columns(
            lambda_names, setting("posterior", "beta_prior_name")
        )
        if prior_exponent != 1.0:
            alpha, beta = tempered_beta(alpha, beta, prior_exponent)
        lambda_prior = dist.Beta(alpha, beta)
    elif prior == "uniform":
        lambda_prior = dist.Uniform(low, high).expand([len(lambda_names)])
    else:
        center = 0.5 * (low + high)
        spread = 0.2 * (high - low) / prior_exponent**0.5
        lambda_prior = dist.Normal(center, spread).expand([len(lambda_names)])

    print(
        f"surrogate: {model_path.name} | members {model.n_members} | "
        f"train points {len(model.members[0].X_train)} | "
        f"y_ref {model.y_ref[0]:.3f} nm | n_eff {model.n_eff:.1f} | "
        f"prior {prior} exponent {prior_exponent}",
        flush=True,
    )
    if prior == "beta":
        preview = ", ".join(
            f"{name.split()[1]}~B({a:.2f},{b:.2f})"
            for name, a, b in zip(lambda_names, alpha, beta)
        )
        print(f"beta prior columns: {preview}", flush=True)

    kernel = NUTS(
        build_model(model, lambda_prior),
        target_accept_prob=0.8,
        max_tree_depth=10,
    )
    mcmc = MCMC(
        kernel,
        num_samples=num_samples,
        warmup_steps=num_warmup,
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
        "model": str(model_path),
        "prior": prior,
        "prior_exponent": prior_exponent,
        "num_warmup": num_warmup,
        "num_samples": num_samples,
        "seed": seed,
        "lambda_names": lambda_names,
        "posterior_mean": {
            name: float(value)
            for name, value in zip(lambda_names, samples["theta"].mean(axis=0))
        },
        "posterior_std": {
            name: float(value)
            for name, value in zip(lambda_names, samples["theta"].std(axis=0))
        },
        "log_noise_rg_mean": float(samples["log_noise_rg"].mean()),
        "log_noise_rg_std": float(samples["log_noise_rg"].std()),
        "ess_bulk_min": float(np.min(n_eff)),
        "rhat_max": float(np.max(r_hat)),
    }
    if prior == "beta":
        summary["beta_prior"] = {
            name: {"alpha": float(a), "beta": float(b)}
            for name, a, b in zip(lambda_names, alpha, beta)
        }

    out_dir = model_path.parent / (
        "posterior" if prior == "normal" else f"posterior_{prior}"
    )
    if prior_exponent != 1.0:
        out_dir = Path(f"{out_dir}_e{prior_exponent:g}")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "samples": {key: torch.as_tensor(value) for key, value in samples.items()},
            "model": str(model_path),
            "prior": prior,
            "lambda_names": summary["lambda_names"],
            "num_warmup": num_warmup,
            "num_samples": num_samples,
            "seed": seed,
            "diagnostics": {
                "n_eff": torch.as_tensor(n_eff),
                "r_hat": torch.as_tensor(r_hat),
            },
        },
        out_dir / "chain.pt",
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    marginal_plot(
        samples, lambda_names, lambda_prior, low, high, out_dir / "marginals.png",
    )

    print(
        "posterior mean/std (first 4 lambdas): "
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
