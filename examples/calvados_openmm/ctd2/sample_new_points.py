"""Select 20 Sobol vectors for the corrected-friction retraining campaign.

Region-guided selection from the existing 512-point Sobol design, in the
12 active lambda dimensions (the residue types present in CTD2; the
other 8 columns stay pinned at the optimized M1_24 values in every row):

- regions are the eight median-split blocks of the three most
  Rg-correlated lambdas (SER, THR, ALA; fit_ctd2_gp_loso)
- every region gets 2 points, and the four regions where the leave-one-
  region-out fit was worst (loso metrics.json, written by
  fit_ctd2_gp_loso) get 1 extra each
- within a region, points are picked greedily by maximum minimum
  distance to everything already selected (Euclidean, 12-D, raw lambda
  units); deterministic, no RNG

Outputs in ``campaign_ctd2_al20/``:

- points.csv        one row per selected vector: selection order, Sobol
                    index, region, its LOSO fold RMSE, the old-friction
                    mean Rg, and the full 20-column lambda vector in GP
                    column order
- selection.json    allocation, ranking, and per-point spacing

Run from the repository root:

    python -m examples.calvados_openmm.ctd2.sample_new_points
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from bff.qoi.dataset import QoIDataset
from examples.calvados_openmm.ctd2 import run_ctd2_campaign as parent
from examples.calvados_openmm.ctd2.fit_ctd2_gp import active_columns
from examples.calvados_openmm.ctd2.fit_ctd2_gp_loso import (
    N_DIMS_SPLIT,
    CAMPAIGN,
    regions,
    split_dimensions,
)

HERE = Path(__file__).resolve().parent
AL20 = HERE / "campaign_ctd2_al20"
N_POINTS = 20 # Total number of new points
BASE_PER_REGION = 2 # Each region needs this minimum number of points
EXTRA_FOR_WORST = N_POINTS - 8 * BASE_PER_REGION  # Extra needed in the worse performing regions


def fold_rmse_ranking():
    """LOSO fold RMSEs from the loso metrics report, worst region first."""
    metrics_file = CAMPAIGN / "loso" / "metrics.json"
    if not metrics_file.is_file():
        raise SystemExit(
            f"{metrics_file} is missing; run "
            "examples.calvados_openmm.ctd2.fit_ctd2_gp_loso --collect first"
        )
    metrics = json.loads(metrics_file.read_text())
    rmse = {fold["fold"]: fold["rmse_nm"] for fold in metrics["folds"]}
    return rmse, sorted(rmse, key=lambda fold: -rmse[fold])


def isolation(x_active, candidates):
    """Distance of each candidate to the nearest other design point."""
    distances = np.linalg.norm(
        x_active[candidates][:, None, :] - x_active[None, :, :], axis=-1
    )
    distances[np.arange(len(candidates)), candidates] = np.inf
    return distances.min(axis=1)


def distance_to_selected(x_active, candidates, selected):
    """Distance of each candidate to the nearest already-selected point."""
    return np.linalg.norm(
        x_active[candidates][:, None, :] - x_active[np.asarray(selected)][None, :, :],
        axis=-1,
    ).min(axis=1)


def main():
    AL20.mkdir(parents=True, exist_ok=True)
    dataset = QoIDataset.load(str(CAMPAIGN / "rg_ctd2.pt"))
    active = active_columns(dataset.parameter_names)
    x_active = dataset.X[:, active]
    names = [dataset.parameter_names[i] for i in active]
    points20 = np.loadtxt(CAMPAIGN / "sobol_points.txt")
    if points20.shape != (len(x_active), len(dataset.parameter_names)):
        raise SystemExit(
            f"sobol_points.txt {points20.shape} does not match the dataset "
            f"({len(x_active)}, {len(dataset.parameter_names)})"
        )
    gp_names = parent.parameter_names()

    dims, ranking = split_dimensions(x_active, names)
    labels = regions(x_active, dims)
    #Get the RMSE of each fold.
    rmse, priority = fold_rmse_ranking()
    #Actively sampled points to add in each of the 8 regions.
    quota = {fold: BASE_PER_REGION for fold in range(8)}
    #Extra to add in the poorer performing regions.
    for fold in priority[:EXTRA_FOR_WORST]:
        quota[fold] += 1
    print(
        f"split dims: {ranking[:N_DIMS_SPLIT]} | "
        f"fold RMSE ranking (worst first): "
        f"{[(f, round(rmse[f], 3)) for f in priority]} | "
        f"quota: {[quota[f] for f in priority]}",
        flush=True,
    )

    selected, rows, spacing = [], [], {}
    for region in priority:
        candidates = np.where(labels == region)[0]
        for _ in range(quota[region]):
            if selected:
                distances = distance_to_selected(x_active, candidates, selected)
            else:
                distances = isolation(x_active, candidates)
            pick = int(candidates[int(np.argmax(distances))])
            spacing[pick] = float(distances.max())
            selected.append(pick)
            rows.append(
                {
                    "selection_order": len(selected),
                    "sobol_index": pick,
                    "region": region,
                    "fold_rmse_nm": rmse[region],
                    "rg_old_nm": float(dataset.y[pick, 0]),
                }
            )

    table = pd.DataFrame(rows)
    for column, name in enumerate(gp_names):
        table[name] = points20[selected, column]
    table.to_csv(AL20 / "points.csv", index=False)

    extra = [f for f in priority[:EXTRA_FOR_WORST]]
    repeat = [i for i in selected if i in (0, 1, 2)]
    report = {
        "n_points": N_POINTS,
        "allocation": {
            "base_per_region": BASE_PER_REGION,
            "extra_regions": extra,
            "quota_by_region": quota,
        },
        "split_dimensions": [
            name for name, _ in ranking[:N_DIMS_SPLIT]
        ],
        "split_correlations": ranking[:N_DIMS_SPLIT],
        "fold_rmse": rmse,
        "priority_worst_first": priority,
        "selected": [
            {
                "selection_order": row["selection_order"],
                "sobol_index": row["sobol_index"],
                "region": int(row["region"]),
                "rg_old_nm": row["rg_old_nm"],
                "min_distance_nm": spacing[row["sobol_index"]],
            }
            for row in rows
        ],
        "notes": (
            "regions are median splits of the split dimensions over the "
            "512-sample design; spacing is Euclidean in the 12 active "
            "lambda dimensions; region-guided reruns at friction 0.01 "
            "also give an old-vs-new comparison on identical lambdas"
            + (f"; vectors already rerun in the 10 ns+100 ns friction "
               f"validation and now repeated at the parent protocol: "
               f"{repeat}" if repeat else "")
        ),
    }
    (AL20 / "selection.json").write_text(json.dumps(report, indent=2) + "\n")

    print(table[
        ["selection_order", "sobol_index", "region", "fold_rmse_nm",
         "rg_old_nm"]
    ].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"outputs in {AL20}", flush=True)


if __name__ == "__main__":
    main()
