"""Generate 20-column λ CSVs for a campaign path or protein ID.

Set sampling.mode in the campaign's config/sampling.yaml. Design exports
the initial Sobol rows, test continues the sequence, and region selects
new rows using the LOSO errors. Run MD separately with campaign.points_csv.
"""

import io
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

from bff.qoi.dataset import QoIDataset
from examples.calvados.fetch_data import RAW, verified_bytes
from examples.calvados_openmm import run_pilot_openmm as rp
from examples.calvados_openmm.plot import plot_split_dimensions
from examples.calvados_openmm.utils import (
    analysis_dir,
    campaign_protein_from_dir,
    copy_config,
    region_rounds,
    set_campaign,
    setting,
)

HERE = Path(__file__).resolve().parent


def parameter_names():
    """Design columns in sorted three-letter residue order."""
    return tuple(f"lambda {three}" for three in sorted(rp.residue_codes().values()))


def active_columns(parameter_names, protein_id):
    """Match sampled residues to columns by name, in three-letter order."""
    one_to_three = rp.residue_codes()
    sequence = rp.protein_record(protein_id)[0]
    # Need to sort since parameter_names is also sorted according to 3 letter code.
    present = sorted(one_to_three[one] for one in set(sequence))
    # Get the index
    active = [parameter_names.index(f"lambda {three}") for three in present]
    if len(set(active)) != len(active):
        raise ValueError(f"duplicate active parameter names for {protein_id}")
    return active


def load_active_dataset(path, protein, rounds):
    """Stack the design and selected rounds, matching λ columns by name."""
    # Load the entire QoI dataset which contains 20 lambda values.
    design = QoIDataset.load(str(path))
    # Idnetify only the active lambdas and get their col indices
    columns = active_columns(design.parameter_names, protein)
    # Idnetify only the active lambdas and get their names
    names = tuple(design.parameter_names[i] for i in columns)
    # Replace the dataset with only the active columns
    active = replace(design, X=design.X[:, columns], parameter_names=names)
    if not rounds:
        return active, columns

    xs, ys = [active.X], [design.y]
    ids = list(design.sample_ids or range(design.n_samples))
    conditions = (
        "protein", "temperature_k", "ionic_m", "ph", "engine", "equilibration_ns",
        "production_ns", "report_interval_steps", "sobol_seed", "qoi",
    )
    for number in rounds:
        # Get the rg_{protein_id}.pt file. This is path.name
        source = Path(f"{path.parent}_region_{number:02d}") / path.name
        if not source.is_file():
            raise SystemExit(f"{protein}: missing {source}; finish this round's MD")
        # Ensure the parameter names in batch matches up with y_ref in design.
        batch = QoIDataset.load(str(source))
        if sorted(batch.parameter_names or ()) != sorted(design.parameter_names):
            raise ValueError(f"{source}: λ columns differ from {path}")
        # Ensure the y_ref in batch matches up with y_ref in design.
        if batch.name != design.name or not np.array_equal(batch.y_ref, design.y_ref):
            raise ValueError(f"{source}: Rg target differs from {path}")
        # Ensure the metadata in batch matches up with metadata in design.
        for key in conditions:
            if batch.metadata.get(key) != design.metadata.get(key):
                raise ValueError(f"{source}: {key} differs from {path}")
        # Append to the active xs and ys
        xs.append(batch.X[:, [batch.parameter_names.index(name) for name in names]])
        ys.append(batch.y)
        ids.extend(
            f"region_{number:02d}/{sample}"
            for sample in batch.sample_ids or range(batch.n_samples)
        )
    if len(set(ids)) != len(ids):
        raise ValueError(f"{protein}: duplicate sample IDs in {path} or region rounds")
    combined = replace(
        active,
        X=np.vstack(xs),
        y=np.vstack(ys),
        sample_ids=tuple(ids),
        metadata={
            **design.metadata, "region_rounds": rounds, "n_samples": len(ids),
            "n_design": design.n_samples,
        },
    )
    return combined, columns


def sobol_points(protein_id, n_samples):
    """Vary the protein's residues and pin the rest at optimized M1_24 values."""
    residues = pd.read_csv(io.BytesIO(verified_bytes(RAW / "residues.csv")))
    # Set indez according to 3 letter code and sort.
    residues = residues.set_index("three").sort_index()
    # Get the parameter names as a tuple. Ex: ('lambda ALA', 'lambda ASP' ...)
    names = tuple(f"lambda {three}" for three in residues.index)
    # Pass all the 20 parameter names and protein_id to find which cols (i.e indices) are active.
    active = active_columns(names, protein_id)
    absent = residues.index.delete(active)
    print(
        f"sampling {len(active)} residue types present in {protein_id}"
        f"; {len(absent)} absent residues pinned at optimized lambdas: "
        f"{', '.join(absent)}",
        flush=True,
    )
    seed = setting("campaign", "sobol", "seed")
    low = setting("campaign", "sobol", "low")
    high = setting("campaign", "sobol", "high")
    sampler = qmc.Sobol(d=len(active), scramble=True, seed=seed)
    points = np.tile(residues["lambdas"].to_numpy(float), (n_samples, 1))
    points[:, active] = low + (high - low) * sampler.random(n_samples)
    return points


def write_outputs(mode, out_dir, table, report):
    if mode in ("region", "test") and (
        (out_dir / "selection.json").exists()
        or (out_dir / f"{mode}_points.csv").exists()
        or any(out_dir.glob("vec_*"))
    ):
        raise SystemExit(f"{out_dir}: existing batch, refusing to replace its points")
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / f"{mode}_points.csv", index=False)
    (out_dir / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
    if mode in ("test", "region") and copy_config(out_dir / "config"):
        print(f"config copied to {out_dir / 'config'}", flush=True)
    print(f"outputs in {out_dir}", flush=True)


def design_mode(protein, campaign_dir, out_dir):
    """The campaign design: rows 0..n_samples-1 for one protein."""
    n_samples = setting("campaign", "n_samples")
    points = sobol_points(protein, n_samples)
    gp_names = parameter_names()
    table = pd.DataFrame(points, columns=gp_names)
    table.insert(0, "point_id", range(n_samples))
    active = active_columns(gp_names, protein)
    active_count = len(active)
    active_points = points[:, active]
    pairwise = np.linalg.norm(
        active_points[:, None, :] - active_points[None, :, :], axis=-1
    )
    np.fill_diagonal(pairwise, np.inf)
    spacing = pairwise.min(axis=1)
    report = {
        "mode": "design",
        "protein": protein,
        "n_samples": n_samples,
        "active_dimensions": active_count,
        "seed": setting("campaign", "sobol", "seed"),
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
    write_outputs("design", out_dir, table, report)
    print(
        f"design: {n_samples} rows, {active_count} active dimensions, "
        f"spacing min {spacing.min():.3f} median {np.median(spacing):.3f}",
        flush=True,
    )


def split_dimensions(dataset, n_dims, plot=None):
    """Define fold axes and medians using only the original Sobol design."""
    n = dataset.metadata.get("n_design", dataset.n_samples)
    x, y = dataset.X[:n], dataset.y[:n, 0]
    correlations = np.array(
        [np.corrcoef(x[:, c], y)[0, 1] for c in range(x.shape[1])]
    )
    order = np.argsort(-np.abs(correlations), kind="stable")
    names = dataset.parameter_names
    ranking = [(names[i], float(correlations[i])) for i in order]
    if plot:
        plot_split_dimensions(plot, ranking, n_dims)
    dims = order[:n_dims]
    return dims, np.median(x[:, dims], axis=0), ranking[:n_dims]


def fold_rmse_ranking(campaign_dir, rounds, dataset, split_names, medians):
    """LOSO fold RMSEs from the campaign's loso report, worst first."""
    out_name = setting("fit", "loso", "out_name") or "loso"
    metrics_file = analysis_dir(campaign_dir, rounds) / out_name / "metrics.json"
    if not metrics_file.is_file():
        raise SystemExit(
            f"{metrics_file} is missing; run fit_protein_gp loso on the "
            "campaign first"
        )
    metrics = json.loads(metrics_file.read_text())
    fingerprint = metrics.get("dataset_fingerprint")
    saved_medians = metrics.get("split_medians_campaign")
    if (
        metrics["split_dimensions"] != split_names
        or ((rounds or saved_medians is not None) and saved_medians != medians.tolist())
        or metrics.get("region_rounds", []) != rounds
        or (fingerprint is not None and fingerprint != dataset.fingerprint())
    ):
        raise SystemExit(f"{metrics_file}: rerun LOSO for the selected data and splits")
    rmse = {fold["fold"]: fold["rmse_nm"] for fold in metrics["folds"]}
    return rmse, sorted(rmse, key=lambda fold: -rmse[fold])


def continuation(protein_id, campaign_dir, start_row, count):
    """Continue after checking for overlap and matching the staged design."""
    design_file = campaign_dir / "sobol_points.txt"
    existing = np.loadtxt(design_file, ndmin=2)
    if start_row < len(existing):
        raise SystemExit(
            f"sampling.start_row {start_row} overlaps the campaign's "
            f"{len(existing)} rows; pass {len(existing)} or more"
        )
    regenerated = sobol_points(protein_id, start_row + count)
    # The staged design was written to six decimal places.
    prefix = regenerated[: len(existing)]
    if prefix.shape != existing.shape or not np.allclose(
        prefix, existing, rtol=0, atol=5e-7 + 1e-12
    ):
        raise SystemExit(
            f"Sobol continuation for {protein_id} does not match {design_file}"
        )
    return regenerated[start_row:]


# def regions(x, dimensions, medians):
#     """Assign each row to the same side of each original design median."""
#     labels = np.zeros(len(x), dtype=int)
#     for bit, dim in enumerate(dimensions):
#         labels |= (x[:, dim] > medians[bit]).astype(int) << bit
#     return labels

def regions(x, dimensions, medians):
    #     LEU   ASP   ASN
    # x = np.array([
    #     [0.2,  0.3,  0.4],
    #     [0.8,  0.3,  0.4],
    #     [0.2,  0.7,  0.4],
    #     [0.8,  0.3,  0.9],
    # ])
    # dimensions = [0, 1, 2]
    # medians = [0.5, 0.5, 0.5]
    #
    # Initially labels = [0, 0, 0, 0]
    #

    labels = np.zeros(len(x), dtype=int)

    for i, dim in enumerate(dimensions):
        above_median = x[:, dim] > medians[i]
        labels += above_median.astype(int) * (2**i)

    return labels



def region_context(campaign_dir, protein_id, n_dims, rounds):
    """Use the same data and median splits as the selected GP fit."""
    dataset_file = campaign_dir / f"rg_{protein_id.lower()}.pt"
    if not dataset_file.is_file():
        raise SystemExit(f"{dataset_file} is missing; the campaign defines the regions")
    # Combine the lambdas and observables from the design and region rounds into one QoI dataset.
    dataset, _ = load_active_dataset(dataset_file, protein_id, rounds)
    # Now do 'n_dims' splits based on this combined dataset.
    dims, medians, ranking = split_dimensions(dataset, n_dims)
    return dataset, dims, medians, [name for name, _ in ranking]


def test_mode(protein, start_row, campaign_dir, out_dir, rounds):
    """Holdout points continuing the campaign's Sobol sequence."""
    n_points = setting("sampling", "n_points")
    n_dims = setting("sampling", "n_dims_split")
    new_points = continuation(protein, campaign_dir, start_row, n_points)
    dataset, dims, medians, split_names = region_context(
        campaign_dir, protein, n_dims, rounds
    )
    names = parameter_names()
    new_active = new_points[:, active_columns(names, protein)]
    labels = regions(new_active, dims, medians)
    counts = np.bincount(labels, minlength=2**n_dims).tolist()
    distances = np.linalg.norm(
        new_active[:, None, :] - dataset.X[None, :, :], axis=-1
    ).min(axis=1)
    table = pd.DataFrame(new_points, columns=names)
    table.insert(0, "region", labels)
    table.insert(0, "point_id", range(n_points))
    sobol_seed = setting("campaign", "sobol", "seed")
    report = {
        "mode": "test",
        "region_rounds": rounds,
        "rows_consumed_through": start_row + n_points,
        "protein": protein,
        "n_points": n_points,
        "start_row": start_row,
        "source": (
            f"rows {start_row}..{start_row + n_points - 1} "
            f"of the seed-{sobol_seed} scrambled Sobol sequence "
            "(continuation of the campaign design)"
        ),
        "regression_check_passed": True,
        "split_dimensions": split_names,
        "split_medians_campaign": medians.tolist(),
        "region_counts": counts,
        "distance_to_campaign": {
            "min": float(distances.min()),
            "median": float(np.median(distances)),
        },
        "note": (
            "no region forcing: a test set should represent the space; "
            "region labels use the original design medians for comparability "
            "with the LOSO fold definitions"
        ),
    }
    write_outputs("test", out_dir, table, report)
    print(
        f"test points: {n_points} rows {start_row}.."
        f"{start_row + n_points - 1}",
        flush=True,
    )
    print(
        f"distance to campaign: min {distances.min():.3f} "
        f"median {np.median(distances):.3f} | region occupancy "
        f"{counts}",
        flush=True,
    )
    print(table[["point_id", "region"]].to_string(index=False))


def region_mode(protein, start_row, campaign_dir, out_dir, rounds):
    """Fresh Sobol points inside the worst-fitting regions."""
    forced_regions = setting("sampling", "regions")
    n_dims = setting("sampling", "n_dims_split")
    n_regions = 2**n_dims
    candidate_batch = setting("sampling", "candidate_batch")
    # Get the combined dataset (incld. design and all regions) and
    # Identify along which of the 20 should the splitting be done (region context)
    dataset, dims, medians, split_names = region_context(
        campaign_dir, protein, n_dims, rounds
    )
    names = parameter_names()
    # Active col indices
    active = active_columns(names, protein)
    # Get the rmse on each of the folds/regions.
    # Also identify which regions require more prioirty in sampling.
    rmse, priority = fold_rmse_ranking(
        campaign_dir, rounds, dataset, split_names, medians
    )
    if set(rmse) != set(range(n_regions)):
        raise SystemExit(
            f"{campaign_dir}: expected LOSO metrics for {n_regions} folds"
        )

    # If user specifies which regions to perform sampling in that takes priority.
    if forced_regions:
        forced = [int(value) for value in forced_regions.split(",")]
        unknown = [f for f in forced if not 0 <= f < n_regions]
        if unknown:
            raise SystemExit(
                f"config/sampling.yaml: sampling.regions {unknown} outside "
                f"0..{n_regions - 1} (2**sampling.n_dims_split regions)"
            )
        per_region, remainder = divmod(setting("sampling", "n_points"), len(forced))
        quota = dict.fromkeys(forced, per_region)
        for fold in forced[:remainder]:
            quota[fold] += 1
    else:
        quota = dict.fromkeys(range(n_regions), setting("sampling", "base_per_region"))
        for fold in priority[: setting("sampling", "extra_for_worst")]:
            quota[fold] += 1
    print(f"fold RMSE ranking (worst first): {priority} | quota: {quota}", flush=True)

    # Scan each batch once. Enforce spacing only within the same region.
    picked = {fold: [] for fold in priority if quota.get(fold, 0) > 0}
    if not picked:
        raise SystemExit("sampling.yaml: request at least one region point")
    for batch_index in range(50):
        first_row = start_row + batch_index * candidate_batch
        # Continue the Sobol Seqeunce for candidate_batch number of points.
        batch = continuation(protein, campaign_dir, first_row, candidate_batch)
        # Get the regions in which each of the sampled points lie in.
        labels = regions(batch[:, active], dims, medians)
        # Each point in batch has a "region" label which assigns it to a particular fold.
        for i, (fold, point) in enumerate(zip(labels, batch)):
            # If fold does not exist in picked or the fold quota is filled then pass.
            if fold not in picked or len(picked[fold]) >= quota[fold]:
                continue
            # Should also satisfy a distance criteria.
            if any(np.linalg.norm(other - point) < 0.2 for _, other in picked[fold]):
                continue
            picked[fold].append((first_row + i, point))
        if all(len(points) == quota[fold] for fold, points in picked.items()):
            break
    else:
        raise SystemExit(
            f"{protein}: unfilled region quotas; increase sampling.candidate_batch"
        )

    # Write regions with the highest LOSO RMSE first, preserving Sobol order within each.
    selected, rows = [], []
    for region, choices in picked.items():
        for source_row, point in choices:
            rows.append(
                {
                    "selection_order": len(rows) + 1,
                    "point_id": len(rows),
                    "region": region,
                    "fold_rmse_nm": rmse[region],
                    "source_row": source_row,
                }
            )
            selected.append(point)

    # Identify how many sobol rows consumed. So that new sampling can begin from there.
    consumed = max(row["source_row"] for row in rows) + 1
    points = np.asarray(selected)
    table = pd.DataFrame(rows)
    table[list(names)] = points
    distances = np.linalg.norm(
        points[:, active][:, None, :] - dataset.X[None, :, :], axis=-1
    ).min(axis=1)
    report = {
        "mode": "region",
        "round": max(rounds, default=0) + 1,
        "region_rounds": rounds,
        "protein": protein,
        "n_points": len(points),
        "start_row": start_row,
        "rows_consumed_through": consumed,
        "regression_check_passed": True,
        "quota": {str(fold): count for fold, count in quota.items() if count},
        "fold_rmse": rmse,
        "priority_worst_first": priority,
        "split_dimensions": split_names,
        "split_medians_campaign": medians.tolist(),
        "selected": [
            {
                "selection_order": row["selection_order"],
                "region": int(row["region"]),
                "source_row": row["source_row"],
                "distance_to_campaign": float(distance),
            }
            for row, distance in zip(rows, distances)
        ],
        "note": (
            "fresh Sobol continuation rows filtered into the LOSO-ranked "
            "regions with within-region spacing."
        ),
    }
    write_outputs("region", out_dir, table, report)
    print(
        f"region points: {len(points)} rows, sequence consumed through "
        f"row {consumed - 1}",
        flush=True,
    )
    columns = ["selection_order", "point_id", "region", "fold_rmse_nm"]
    print(table[columns].to_string(index=False, float_format="{:.3f}".format))


def main(argv=None):
    """Select a campaign and run the sampling mode from its YAML."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="sample_points",
        description="Sobol design/test/region points for one campaign.",
    )
    parser.add_argument(
        "campaign",
        help="campaign directory (tau35/campaign_tau35, an absolute path, "
        "or the bare protein id)",
    )
    args = parser.parse_args(argv)
    campaign_path = set_campaign(args.campaign)
    protein = campaign_protein_from_dir(campaign_path)
    mode = setting("sampling", "mode")
    output = setting("sampling", "out_dir")
    out_dir = HERE / output if output is not None else Path(f"{campaign_path}_{mode}")
    if mode == "design":
        design_mode(protein, campaign_path, out_dir)
        return
    if mode not in ("test", "region"):
        raise SystemExit(
            f"config/sampling.yaml: invalid sampling.mode {mode!r}. "
            "Expected 'design', 'test', or 'region'."
        )

    # If not in design mode, then continue for test/region mode.
    # Need an existing design file to ensure continuity of sobol sequence.
    design_file = campaign_path / "sobol_points.txt"
    if not design_file.is_file():
        raise SystemExit(f"{design_file} is missing; {mode} needs an existing design")
    # Count the number of rounds of actively exploring new parameter regions.
    rounds = region_rounds()
    if mode == "region" and output is None:
        number = max(rounds, default=0) + 1
        # Make a new campaign directory to store config and data files.
        out_dir = Path(f"{campaign_path}_region_{number:02d}")

    # A region can skip many candidates. Continue past the last selected row
    # even if a completed round was left out of the current fit.
    # Get the index of next row. Simple if only design points were run.
    next_row = len(np.loadtxt(design_file, ndmin=2))
    batches = {
        path for path in campaign_path.parent.glob(f"{campaign_path.name}_region_*")
        if path.name.rsplit("_", 1)[-1].isdigit() and path.is_dir()
    }
    # Number of region "batches" performed based on number of region campaign directories.
    batches.update(Path(f"{campaign_path}_region_{n:02d}") for n in rounds)
    for suffix in ("region", "test"):
        previous = Path(f"{campaign_path}_{suffix}")
        if (previous / "selection.json").is_file():
            batches.add(previous)
    for batch in batches:
        report = batch / "selection.json"
        if not report.is_file():
            raise SystemExit(f"{report} is missing; cannot verify Sobol continuation")
        selection = json.loads(report.read_text())
        if selection["mode"] == "test":
            end = selection["start_row"] + selection["n_points"]
        else:
            end = selection["rows_consumed_through"]
        next_row = max(next_row, end)

    start_row = setting("sampling", "start_row")
    if start_row is None:
        start_row = next_row
    elif start_row < next_row:
        raise SystemExit(f"{protein}: sampling.start_row must be at least {next_row}")
    if mode == "test":
        test_mode(protein, start_row, campaign_path, out_dir, rounds)
    else:
        region_mode(protein, start_row, campaign_path, out_dir, rounds)


if __name__ == "__main__":
    main()
