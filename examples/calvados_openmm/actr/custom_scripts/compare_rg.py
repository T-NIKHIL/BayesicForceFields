"""Compare the ACTR design with the largest 18 ns |ΔRg| against its 90 ns run.

Run python compare_rg.py. Each ΔRg is the second half mean minus the first.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
SHORT = HERE.parent / "campaign_actr"
LONG = HERE.parent / "90ns" / "campaign_actr"


def compare():
    """Select by the short run alone and verify the shared trajectory prefix."""
    size = len(np.loadtxt(SHORT / "sobol_points.txt", ndmin=2))
    names = [f"vec_{i:03d}" for i in range(size)]
    rg = np.stack([np.loadtxt(SHORT / name / "rg.txt") for name in names])
    if rg.shape != (size, 600) or not np.isfinite(rg).all():
        raise ValueError(f"{SHORT}: expected 600 finite Rg values per design vector")
    drift = rg[:, 300:].mean(axis=1) - rg[:, :300].mean(axis=1)
    index = np.argmax(abs(drift))
    name = names[index]
    short, long = SHORT / name, LONG / name
    if json.loads((short / "lambda.json").read_text()) != json.loads(
        (long / "lambda.json").read_text()
    ):
        raise ValueError(f"{name}: λ vectors differ")
    full = np.loadtxt(long / "rg.txt")
    if full.shape != (3000,) or not np.isfinite(full).all():
        raise ValueError(f"{long}: expected 3,000 finite Rg values")
    if not np.array_equal(rg[index], full[:600]):
        raise ValueError(f"{name}: first 18 ns differ")

    # Five 9 + 9 ns comparisons, then one 45 + 45 ns comparison.
    windows = full.reshape(5, 2, 300).mean(axis=2)
    halves = np.vstack([windows, full.reshape(2, 1500).mean(axis=1)])
    labels = [f"{i}–{i + 18} ns" for i in range(0, 90, 18)] + ["Full 90 ns"]
    print(f"{name}   mean Rg (nm)   first     second    ΔRg (nm)")
    for label, (first, last) in zip(labels, halves):
        print(f"{label:12} {(first + last) / 2:9.4f} {first:9.4f} "
              f"{last:9.4f} {last - first:+10.4f}")
    return name, full, labels, halves


def main():
    name, rg, labels, halves = compare()
    blue, red = "#146782", "#bc4929"
    fig, (trace, pairs) = plt.subplots(2, 1, figsize=(10, 7), layout="constrained")
    fig.suptitle(f"ACTR  ·  {name}  |  Same λ vector, longer production", weight="bold")
    trace.axvspan(0, 18, color="#f9e6d9", label="Original 18 ns")
    frames = np.arange(1, len(rg) + 1)
    trace.plot(np.arange(0.75, 90, 1.5), rg.reshape(-1, 50).mean(axis=1),
               color="#7d99a7", lw=1.3, label="1.5 ns means")
    trace.plot(frames * 0.03, rg.cumsum() / frames, color=blue, lw=2,
               label="Running mean")
    trace.set(xlim=(0, 90), xticks=range(0, 91, 9), xlabel="Production time (ns)",
              ylabel="Rg (nm)")
    trace.legend(ncol=3, loc="lower right", frameon=False)

    y = np.array([5, 4, 3, 2, 1, -0.5])
    pairs.axhline(0.25, color="0.8", lw=1)
    pairs.hlines(y, halves[:, 0], halves[:, 1], color="#9aaab0", lw=2)
    pairs.scatter(halves[:, 0], y, color=blue, label="First half", zorder=3)
    pairs.scatter(halves[:, 1], y, color=red, label="Second half", zorder=3)
    for row, (first, last) in zip(y, halves):
        pairs.text(1.02, row, f"{last - first:+.3f} nm", va="center",
                   transform=pairs.get_yaxis_transform(), family="monospace")
    pairs.set_yticks(y, labels)
    pairs.set(xlabel="Mean Rg (nm)", ylim=(-1.1, 5.65))
    pairs.set_title("Half-window means", loc="left", fontsize=11, weight="bold")
    pairs.legend(loc="lower right", bbox_to_anchor=(1, 1), frameon=False, ncol=2)
    pairs.text(1.02, 1.03, "ΔRg", transform=pairs.transAxes, weight="bold")
    for ax in (trace, pairs):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.16)
    fig.savefig(HERE / f"{name}_rg.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
