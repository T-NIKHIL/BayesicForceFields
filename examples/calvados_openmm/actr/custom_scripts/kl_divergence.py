"""Compare ACTR λ posteriors in nats. Run with python kl_divergence.py."""

from pathlib import Path

import numpy as np
import torch
from scipy.stats import entropy, gaussian_kde
from torch.distributions import MultivariateNormal, kl_divergence

CAMPAIGN = Path(__file__).resolve().parents[1]


def load_chain(folder):
    path = CAMPAIGN / folder / "fit8020_linear/posterior/chain.pt"
    chain = torch.load(path, map_location="cpu", weights_only=True)
    return chain["lambda_names"], chain["samples"]["theta"].double()


def marginal_kl(x, y):
    """Use one Gaussian kernel width and grid for both unbounded marginals."""
    pooled = np.concatenate((x, y))
    width = pooled.std(ddof=1) * (len(pooled) / 2) ** -0.2
    grid = np.linspace(pooled.min() - 8 * width, pooled.max() + 8 * width, 1024)
    p = gaussian_kde(x, bw_method=width / x.std(ddof=1))(grid)
    q = gaussian_kde(y, bw_method=width / y.std(ddof=1))(grid)
    return entropy(p, q), entropy(q, p)


def main():
    names, first = load_chain("rounds_01")
    other, second = load_chain("rounds_01_02")
    if sorted(names) != sorted(other) or len(set(names)) != len(names):
        raise ValueError("Expected the same unique λ names in both chains")
    second = second[:, [other.index(name) for name in names]]

    print("parameter,KL_01_to_01_02_nats,KL_01_02_to_01_nats")
    for name, x, y in zip(names, first.T.numpy(), second.T.numpy(), strict=True):
        forward, reverse = marginal_kl(x, y)
        print(f"{name},{forward:.6f},{reverse:.6f}")

    # Keep correlations in the joint approximation.
    p = MultivariateNormal(first.mean(0), torch.cov(first.T))
    q = MultivariateNormal(second.mean(0), torch.cov(second.T))
    print(f"joint Gaussian,{kl_divergence(p, q):.6f},{kl_divergence(q, p):.6f}")


if __name__ == "__main__":
    main()
