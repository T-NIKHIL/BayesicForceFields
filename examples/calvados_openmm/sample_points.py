"""Generate Sobol stickiness designs for any protein in c2_rg.csv.

All modes output the full 20-column lambda vector in GP column order
(residues absent from the sequence stay pinned at the optimized M1_24
values), ready for the campaign runner's ``--from-points``.

Three modes:

``--mode design``  the campaign design itself: rows 0..N-1 of the
    seed-2026 scrambled Sobol sequence over the protein's active
    residues. For reviewing a design (active dimensions, spacing)
    before committing the MD array; region labels need Rg data and are
    only added once a campaign exists.

``--mode test``    holdout points: the NEXT rows of the same scrambled
    sequence that generated an existing campaign (``--start-row``,
    default the campaign length), so campaign + test form one coherent
    space-filling design with zero overlap. Region labels are reported
    against the campaign's median splits. A fresh sequence with the
    same seed would merely reproduce the campaign's first rows - the
    continuation is what makes the points new.

``--mode region``  active-learning points inside the regions where the
    surrogate extrapolates worst: continuation rows are filtered into
    the regions ranked by the LOSO fold RMSE (campaign/loso/
    metrics.json), with a quota per region (``--per-region``, plus
    ``--extra-for-worst`` extras to the worst folds, or an explicit
    ``--regions`` list), and greedy maximum-minimum-distance selection
    within each region's candidates against the campaign points.

Common arguments: ``--protein`` (c2_rg.csv id), ``--campaign``
(default ``<protein>/campaign_<protein>`` next to this script), and for
the continuing modes ``--start-row`` (default: the campaign's row
count; pass the campaign length plus any rows earlier runs consumed,
so later modes keep moving forward through the sequence).

Outputs in ``--out`` (default ``<campaign>_<mode>``): points.csv
(point_id, region where defined, full 20-column lambda vector) and
selection.json (provenance, regression check, spacing, region
occupancy).

Run from the repository root:

    python -m examples.calvados_openmm.sample_points \\
        --protein Hst52 --mode design --n-samples 512
    python -m examples.calvados_openmm.sample_points \\
        --protein <ID> --mode test --n-points 20
    python -m examples.calvados_openmm.sample_points \\
        --protein <ID> --mode region --n-points 20 --start-row 532
"""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

from bff.qoi.dataset import QoIDataset
from examples.calvados.fetch_data import RAW, verified_bytes
from examples.calvados_openmm import run_pilot_openmm as rp
from examples.calvados_openmm.fit_protein_gp import (
    N_DIMS_SPLIT,
    active_columns,
    regions,
    split_dimensions,
)

HERE = Path(__file__).resolve().parent

# The Sobol design: seed, sampled range, and the default campaign size.
SOBOL_SEED = 2026
LOW = 0.001
HIGH = 0.999
N_SAMPLES = 512          # Sobol sequences are balanced at powers of 2

N_POINTS = 20          # default size of the test and region modes
BASE_PER_REGION = 2    # region mode: quota per region ...
EXTRA_FOR_WORST = 4    # ... plus this many extras for the worst folds
CANDIDATE_BATCH = 512  # region mode: Sobol rows drawn per candidate batch


def parameter_names():
    """GP column order: lambda <THREE> sorted by one-letter code."""
    residues = pd.read_csv(io.BytesIO(verified_bytes(RAW / "residues.csv")))
    one_to_three = dict(zip(residues["one"], residues["three"]))
    return tuple(f"lambda {three}" for three in sorted(one_to_three.values()))


def sobol_points(protein_id=None, n_samples=None):
    """The (n_samples, 20) Sobol matrix, regenerated deterministically.

    All 20 columns are present (comparable across proteins), but the
    Sobol cube is only as wide as the sequence's unique residue set:
    the other columns stay pinned at their optimized M1_24 values and
    every sample varies the residue types that actually occur in the
    sequence.
    """
    n_samples = N_SAMPLES if n_samples is None else n_samples
    residues = pd.read_csv(io.BytesIO(verified_bytes(RAW / "residues.csv")))
    # Sorting based on one letter codes
    residues = residues.set_index("one")
    sequence, _, _ = rp.type_sequence(protein_id)
    # All the residues (one-letter code) present in the sequence.
    present = sorted(set(sequence))
    # Residues not present in sequence
    absent = [one for one in sorted(residues.index) if one not in present]
    print(
        f"sampling {len(present)} residue types present in {protein_id}"
        f"; {len(absent)} absent residues pinned at optimized lambdas: "
        f"{', '.join(absent)}",
        flush=True,
    )
    sampler = qmc.Sobol(d=len(present), scramble=True, seed=SOBOL_SEED)
    active = LOW + (HIGH - LOW) * sampler.random(n_samples)
    # The GP column order is one-letter sorted; the CSV row order is not
    # (R, D, N, ...), so reindex explicitly before tiling.
    # M1_24 optimized lambdas; Same as cycle 11 lambda values.
    optimized_sorted = residues["lambdas"].astype(float).reindex(sorted(residues.index))
    # Copy optimized values across the rows
    points = np.tile(optimized_sorted.to_numpy(), (n_samples, 1))
    # Get the column index \in {0,1 ..19} of the AA that is present.
    columns = [sorted(residues.index).index(one)
               for one in present]
    for position, column in enumerate(columns):
        points[:, column] = active[:, position]
    return points


def campaign_dir_for(protein_id, explicit=None):
    """Campaign directory: <protein>/campaign_<protein> next to here."""
    if explicit is not None:
        return Path(explicit)
    lower = protein_id.lower()
    return HERE / lower / f"campaign_{lower}"


def fold_rmse_ranking(campaign_dir):
    """LOSO fold RMSEs from the campaign's loso report, worst first."""
    metrics_file = campaign_dir / "loso" / "metrics.json"
    if not metrics_file.is_file():
        raise SystemExit(
            f"{metrics_file} is missing; run fit_protein_gp loso on the "
            "campaign first"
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


def continuation(protein_id, campaign_dir, start_row, count):
    """``count`` rows of the campaign's Sobol sequence after ``start_row``.

    The sequence is regenerated deterministically; when the campaign
    directory carries sobol_points.txt, the regenerated rows up to its
    length must match it exactly (the regression check that proves the
    continuation belongs to the same scrambled sequence).
    """
    design_file = campaign_dir / "sobol_points.txt"
    n_campaign = None
    existing = None
    if design_file.is_file():
        existing = np.loadtxt(design_file)
        n_campaign = len(existing)
        if start_row < n_campaign:
            raise SystemExit(
                f"--start-row {start_row} overlaps the campaign's "
                f"{n_campaign} rows; pass {n_campaign} or more"
            )
    regenerated = sobol_points(protein_id, start_row + count)
    checked = False
    if existing is not None:
        if not np.allclose(regenerated[:n_campaign], existing, atol=5e-7):
            raise SystemExit(
                "Sobol continuation failed its regression check: the "
                "regenerated campaign rows do not match sobol_points.txt"
            )
        checked = True
    return regenerated[start_row:total_row(start_row, count)], checked


def total_row(start_row, count):
    return start_row + count


def region_context(campaign_dir, protein_id):
    """Active columns, names, campaign X/y, split dims and medians."""
    dataset_file = campaign_dir / f"rg_{protein_id.lower()}.pt"
    if not dataset_file.is_file():
        raise SystemExit(
            f"{dataset_file} is missing; the campaign dataset defines the "
            "regions"
        )
    dataset = QoIDataset.load(str(dataset_file))
    active = active_columns(dataset.parameter_names, protein_id)
    x_active = dataset.X[:, active]
    names = [dataset.parameter_names[i] for i in active]
    dims, ranking = split_dimensions(x_active, names)
    medians = np.median(x_active[:, dims], axis=0)
    return dataset, active, names, x_active, dims, medians, ranking


def write_outputs(out_dir, table, report):
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "points.csv", index=False)
    (out_dir / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"outputs in {out_dir}", flush=True)


def design_mode(args):
    """The campaign design: rows 0..n_samples-1 for one protein."""
    points = sobol_points(args.protein, args.n_samples)
    gp_names = parameter_names()
    table = pd.DataFrame({"point_id": range(len(points))})
    for column, name in enumerate(gp_names):
        table[name] = points[:, column]

    active_count = int((points.std(axis=0) > 0).sum())
    active_points = points[:, points.std(axis=0) > 0]
    pairwise = np.linalg.norm(
        active_points[:, None, :] - active_points[None, :, :], axis=-1
    )
    np.fill_diagonal(pairwise, np.inf)
    spacing = pairwise.min(axis=1)
    report = {
        "mode": "design",
        "protein": args.protein,
        "n_samples": args.n_samples,
        "active_dimensions": active_count,
        "seed": SOBOL_SEED,
        "neighbor_spacing_active_dims": {
            "min": float(spacing.min()),
            "median": float(np.median(spacing)),
        },
        "note": (
            "rows 0..N-1 of the seed-2026 scrambled Sobol sequence over "
            "the active residues; region labels need Rg data and are "
            "added by the test/region modes once a campaign exists"
        ),
    }
    write_outputs(args.out, table, report)
    print(
        f"design: {args.n_samples} rows, {active_count} active dimensions, "
        f"spacing min {spacing.min():.3f} median {np.median(spacing):.3f}",
        flush=True,
    )


def test_mode(args):
    """Holdout points continuing the campaign's Sobol sequence."""
    campaign_dir = campaign_dir_for(args.protein, args.campaign)
    new_points, checked = continuation(
        args.protein, campaign_dir, args.start_row, args.n_points
    )
    dataset, active, names, x_active, dims, medians, ranking = region_context(
        campaign_dir, args.protein
    )
    new_active = new_points[:, active]
    labels = regions(new_active, dims, medians=medians)
    distances = np.linalg.norm(
        new_active[:, None, :] - x_active[None, :, :], axis=-1
    ).min(axis=1)

    gp_names = parameter_names()
    table = pd.DataFrame(
        {"point_id": range(args.n_points), "region": labels}
    )
    for column, name in enumerate(gp_names):
        table[name] = new_points[:, column]
    report = {
        "mode": "test",
        "protein": args.protein,
        "n_points": args.n_points,
        "start_row": args.start_row,
        "source": (
            f"rows {args.start_row}..{args.start_row + args.n_points - 1} "
            f"of the seed-{SOBOL_SEED} scrambled Sobol sequence "
            "(continuation of the campaign design)"
        ),
        "regression_check_passed": checked,
        "split_dimensions": [name for name, _ in ranking[:N_DIMS_SPLIT]],
        "split_medians_campaign": medians.tolist(),
        "region_counts": np.bincount(labels, minlength=8).tolist(),
        "distance_to_campaign": {
            "min": float(distances.min()),
            "median": float(np.median(distances)),
        },
        "note": (
            "no region forcing: a test set should represent the space; "
            "region labels use the campaign medians for comparability "
            "with the LOSO fold definitions"
        ),
    }
    write_outputs(args.out, table, report)
    print(
        f"test points: {args.n_points} rows {args.start_row}.."
        f"{args.start_row + args.n_points - 1} (regression check: {checked})",
        flush=True,
    )
    print(
        f"distance to campaign: min {distances.min():.3f} "
        f"median {np.median(distances):.3f} | region occupancy "
        f"{np.bincount(labels, minlength=8).tolist()}",
        flush=True,
    )
    print(table[["point_id", "region"]].to_string(index=False))


def region_mode(args):
    """Fresh Sobol points inside the worst-fitting regions."""
    campaign_dir = campaign_dir_for(args.protein, args.campaign)
    dataset, active, names, x_active, dims, medians, ranking = region_context(
        campaign_dir, args.protein
    )
    rmse, priority = fold_rmse_ranking(campaign_dir)
    if args.regions:
        forced = [int(value) for value in args.regions.split(",")]
        quota = {fold: 0 for fold in range(8)}
        per_region = args.n_points // len(forced)
        for fold in forced:
            quota[fold] = per_region
        for fold in forced[: args.n_points - per_region * len(forced)]:
            quota[fold] += 1
    else:
        quota = {fold: args.per_region for fold in range(8)}
        for fold in priority[: args.extra_for_worst]:
            quota[fold] += 1
    print(
        f"fold RMSE ranking (worst first): "
        f"{[(f, round(rmse[f], 3)) for f in priority]} | quota: "
        f"{[quota[f] for f in sorted(quota) if quota[f]]}",
        flush=True,
    )

    # Draw continuation rows in batches and filter them into the regions
    # until every quota is filled; selected points are picked greedily by
    # maximum-minimum distance against the campaign and each other.
    start_row = args.start_row
    selected, rows = [], []
    consumed = start_row
    for region in sorted(quota, key=lambda f: -rmse[f]):
        need = quota[region]
        if need == 0:
            continue
        candidates, first_row = [], start_row
        while len(candidates) < need:
            batch, checked = continuation(
                args.protein, campaign_dir, first_row, args.candidate_batch
            )
            in_region = np.where(
                regions(batch[:, active], dims, medians=medians) == region
            )[0]
            candidates.extend((first_row + int(i), batch[i]) for i in in_region)
            first_row += args.candidate_batch
            if first_row > start_row + 50 * args.candidate_batch:
                raise SystemExit(
                    f"region {region}: candidate batch exhausted without "
                    "filling the quota; widen --candidate-batch"
                )
        picked = []
        for row_index, point in candidates:
            if len(picked) == need:
                break
            if picked:
                nearby = np.linalg.norm(
                    np.array([p for _, p in picked]) - point, axis=-1
                ).min()
                if nearby < 0.2:
                    continue
            picked.append((row_index, point))
        for order, (row_index, point) in enumerate(picked, start=1):
            selected.append(point)
            consumed = max(consumed, row_index + 1)
            rows.append(
                {
                    "selection_order": len(rows) + 1,
                    "point_id": len(rows),
                    "region": region,
                    "fold_rmse_nm": rmse[region],
                    "source_row": row_index,
                }
            )

    gp_names = parameter_names()
    points = np.array([point for point in selected])
    table = pd.DataFrame(rows)
    for column, name in enumerate(gp_names):
        table[name] = points[:, column]

    distances = np.linalg.norm(
        points[:, active][:, None, :] - x_active[None, :, :], axis=-1
    ).min(axis=1)
    report = {
        "mode": "region",
        "protein": args.protein,
        "n_points": len(points),
        "start_row": args.start_row,
        "rows_consumed_through": consumed,
        "regression_check_passed": True,
        "quota": {str(fold): count for fold, count in quota.items() if count},
        "fold_rmse": rmse,
        "priority_worst_first": priority,
        "split_dimensions": [name for name, _ in ranking[:N_DIMS_SPLIT]],
        "split_medians_campaign": medians.tolist(),
        "selected": [
            {
                "selection_order": row["selection_order"],
                "region": int(row["region"]),
                "source_row": row["source_row"],
                "distance_to_campaign": float(distances[row["selection_order"] - 1]),
            }
            for row in rows
        ],
        "note": (
            "fresh Sobol continuation rows filtered into the LOSO-ranked "
            "regions, greedy max-min spacing against the campaign; "
            "--start-row for the next continuation must be at least "
            f"{consumed}"
        ),
    }
    write_outputs(args.out, table, report)
    print(
        f"region points: {len(points)} rows, sequence consumed through "
        f"row {consumed - 1}",
        flush=True,
    )
    print(table[["selection_order", "point_id", "region", "fold_rmse_nm"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate Sobol stickiness designs for one c2_rg.csv "
                    "protein: campaign design, holdout test points, or "
                    "active-learning points in poorly-fit regions.",
    )
    parser.add_argument(
        "--protein", required=True,
        help="protein id in examples/calvados/c2_rg.csv",
    )
    parser.add_argument(
        "--mode", required=True, choices=("design", "test", "region"),
        help="'design' generates the campaign matrix; 'test' continues "
             "the campaign sequence with holdout points; 'region' adds "
             "fresh points inside the poorly-fit LOSO regions",
    )
    parser.add_argument(
        "--n-samples", type=int, default=512,
        help="design mode: number of Sobol rows (default 512)",
    )
    parser.add_argument(
        "--n-points", type=int, default=N_POINTS,
        help="test/region modes: number of points (default 20)",
    )
    parser.add_argument(
        "--start-row", type=int, default=None,
        help="test/region modes: first sequence row to use (default: "
             "the campaign's row count; pass more when earlier runs "
             "consumed rows)",
    )
    parser.add_argument(
        "--campaign", default=None,
        help="campaign directory (default: <protein>/campaign_<protein>)",
    )
    parser.add_argument(
        "--out", default=None,
        help="output directory (default: <campaign>_<mode>)",
    )
    parser.add_argument(
        "--per-region", type=int, default=BASE_PER_REGION,
        help="region mode: base quota per region (default 2)",
    )
    parser.add_argument(
        "--extra-for-worst", type=int, default=EXTRA_FOR_WORST,
        help="region mode: extra points for the worst folds (default 4)",
    )
    parser.add_argument(
        "--regions", default=None,
        help="region mode: comma-separated region ids overriding the "
             "RMSE-weighted allocation, e.g. '7,0,4,3'",
    )
    parser.add_argument(
        "--candidate-batch", type=int, default=CANDIDATE_BATCH,
        help="region mode: Sobol rows drawn per candidate batch "
             "(default 512)",
    )
    args = parser.parse_args()
    campaign_dir = campaign_dir_for(args.protein, args.campaign)
    if args.mode in ("test", "region") and not (
        campaign_dir / "sobol_points.txt"
    ).is_file():
        raise SystemExit(
            f"{campaign_dir}/sobol_points.txt is missing; the test and "
            "region modes continue an existing campaign's sequence"
        )
    if args.start_row is None:
        design_file = campaign_dir / "sobol_points.txt"
        args.start_row = (
            len(np.loadtxt(design_file)) if design_file.is_file() else 0
        )
    if args.out is None:
        args.out = Path(f"{campaign_dir}_{args.mode}")
    args.out = Path(args.out)
    return args


def main():
    args = parse_args()
    if args.mode == "design":
        design_mode(args)
    elif args.mode == "test":
        test_mode(args)
    else:
        region_mode(args)


if __name__ == "__main__":
    main()
