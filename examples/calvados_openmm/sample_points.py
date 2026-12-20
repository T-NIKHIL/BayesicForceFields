"""Generate Sobol stickiness designs for any protein in c2_rg.csv.

All modes output the full 20-column lambda vector in GP column order
(residues absent from the sequence stay pinned at the optimized M1_24
values), ready for the campaign runner's ``--from-points``.

Three modes:

``design``  the campaign design itself: rows 0..N-1 of the
    seed-2026 scrambled Sobol sequence over the protein's active
    residues. For reviewing a design (active dimensions, spacing)
    before committing the MD array; region labels need Rg data and are
    only added once a campaign exists.

``test``    holdout points: the NEXT rows of the same scrambled
    sequence that generated an existing campaign (``--start-row``,
    default the campaign length), so campaign + test form one coherent
    space-filling design with zero overlap. Region labels are reported
    against the campaign's median splits. A fresh sequence with the
    same seed would merely reproduce the campaign's first rows - the
    continuation is what makes the points new.

``region``  active-learning points inside the regions where the
    surrogate extrapolates worst: continuation rows are filtered into
    the regions ranked by the LOSO fold RMSE (campaign/loso/
    metrics.json), with a quota per region (``--per-region``, plus
    ``--extra-for-worst`` extras to the worst folds, or an explicit
    ``--regions`` list), and greedy maximum-minimum-distance selection
    within each region's candidates against the campaign points.
"""

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

from bff.qoi.dataset import QoIDataset
from examples.calvados.fetch_data import RAW, verified_bytes
from examples.calvados_openmm import run_pilot_openmm as rp
from examples.calvados_openmm.plot import plot_split_dimensions
from examples.calvados_openmm.utils import (
    campaign_dir as campaign_dir_for_protein,
)
from examples.calvados_openmm.utils import (
    copy_config,
    setting,
)

HERE = Path(__file__).resolve().parent

def active_columns(parameter_names, protein_id):
    """Indices of the 20-column parameter list that the protein samples.

    The campaign varies only the residue types present in the sequence
    (e.g. 12 of 20 for CTD2); the rest are pinned at the optimized
    values in every row and are dropped before fitting. Columns are
    matched by their three-letter name (the canonical order of
    ``parameter_names()``), never by position.
    """
    residues = pd.read_csv(io.BytesIO(verified_bytes(RAW / "residues.csv")))
    one_to_three = dict(zip(residues["one"], residues["three"]))
    sequence, _, _ = rp.type_sequence(protein_id)
    present = sorted(one_to_three[one] for one in set(sequence))
    # Get the list of active indices \in [0 .. 19]
    active = [parameter_names.index(f"lambda {three}") for three in present]
    names = [parameter_names[index] for index in active]
    if sorted(names) != sorted(set(names)):
        raise ValueError(f"duplicate active parameter names for {protein_id}")
    return active

def parameter_names():
    """GP column order: lambda <THREE> sorted by three-letter code.

    The canonical column order of every design matrix and dataset:
    sobol_points() fills columns in exactly this order, and all
    consumers (run_protein_campaign, fit_protein_gp,
    learn_protein_posterior) label columns with these names.
    """
    # Load the .csv file
    residues = pd.read_csv(io.BytesIO(verified_bytes(RAW / "residues.csv")))
    # one_to_three = ('lambda ALA', 'lambda ARG', 'lambda ASN' .. 'lambda VAL')
    one_to_three = dict(zip(residues["one"], residues["three"]))
    return tuple(f"lambda {three}" for three in sorted(one_to_three.values()))

def sobol_points(protein_id, n_samples):
    """The (n_samples, 20) Sobol matrix, regenerated deterministically.

    Columns are in ``parameter_names()`` order: three-letter codes
    sorted. All 20 columns are present (comparable across proteins),
    but the Sobol cube is only as wide as the sequence's unique residue
    set: the other columns stay pinned at their optimized M1_24 values
    and every sample varies the residue types that actually occur in
    the sequence.

    protein_id : The ID value present in c2_rg.csv file. Needed to determine
    the number of active columns
    n_samples  : Number of sobol samples to generate. Used in design and test modes.
    """
    residues = pd.read_csv(io.BytesIO(verified_bytes(RAW / "residues.csv")))
    # {'A':'ALA' ...}
    one_to_three = dict(zip(residues["one"], residues["three"]))
    # Sort by 3 letter code
    residues = residues.set_index("three")
    sequence, _, _ = rp.type_sequence(protein_id)
    # The residues (three-letter code) present in the sequence, in the
    # same three-letter-sorted order as the design columns.
    present = sorted({one_to_three[one] for one in set(sequence)})
    # Residues not present in sequence
    absent = [three for three in sorted(residues.index) if three not in present]
    print(
        f"sampling {len(present)} residue types present in {protein_id}"
        f"; {len(absent)} absent residues pinned at optimized lambdas: "
        f"{', '.join(absent)}",
        flush=True,
    )
    sampler = qmc.Sobol(d=len(present), scramble=True, seed=setting("sobol", "seed"))
    low = setting("sobol", "low")
    high = setting("sobol", "high")
    active = low + (high - low) * sampler.random(n_samples)
    # Optimized M1_24 lambdas per three-letter code (Same as cycle 11
    # lambda values); the tile fills every column of every row.
    all_residues = residues["lambdas"].astype(float).reindex(
        sorted(residues.index)
    )
    points = np.tile(all_residues.to_numpy(), (n_samples, 1))
    # Each present residue's column, by three-letter position, gets its
    # own Sobol dimension.
    columns = [sorted(residues.index).index(three) for three in present]
    for position, column in enumerate(columns):
        points[:, column] = active[:, position]
    return points


def write_outputs(mode, out_dir, table, report):
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / f"{mode}_points.csv", index=False)
    (out_dir / "selection.json").write_text(json.dumps(report, indent=2) + "\n")
    if mode in ("test", "region"):
        # A verbatim copy of config/ travels with the selection: the
        # provenance of the sampling constants and split geometry used.
        if copy_config(out_dir / "config"):
            print(f"config copied to {out_dir / 'config'}", flush=True)
    print(f"outputs in {out_dir}", flush=True)


def design_mode(protein, campaign_dir, out_dir):
    n_samples = setting("sobol", "n_samples")
    """The campaign design: rows 0..n_samples-1 for one protein."""
    points = sobol_points(protein, n_samples)
    gp_names = parameter_names()
    table = pd.DataFrame({"point_id": range(len(points))})
    for column, name in enumerate(gp_names):
        table[name] = points[:, column]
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
        "seed": setting("sobol", "seed"),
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
    write_outputs('design', out_dir, table, report)
    print(
        f"design: {n_samples} rows, {active_count} active dimensions, "
        f"spacing min {spacing.min():.3f} median {np.median(spacing):.3f}",
        flush=True,
    )


def split_dimensions(x, names, n_dims=None, plot_hook=None, plot=None, y=None):
    """The n_dims active dimensions most correlated with mean Rg.

    Returns the indices of the top dimensions and the ranking of every
    active lambda as (name, correlation) pairs, largest |correlation|
    first. ``y`` is the mean Rg per row of ``x``. ``plot`` is an output
    path; when given, ``plot_hook`` (a callable, provided by the caller
    - fit_protein_gp passes its matplotlib hook) receives
    (plot_path, correlations, order, ranking, n_dims) and draws the
    correlation chart.
    """
    # From the settings.yaml file figure out how many dimensions to split across.
    if n_dims is None:
        n_dims = setting("sampling", "n_dims_split")
    y = np.asarray(y, dtype=float)
    # Get the correlations of the lambdas with the RGs.
    correlations = np.array(
        [np.corrcoef(x[:, c], y)[0, 1] for c in range(x.shape[1])]
    )
    order = np.argsort(-np.abs(correlations))
    ranking = [(names[i], float(correlations[i])) for i in order]
    if plot:
        plot_split_dimensions(plot, correlations, order, ranking, n_dims)
    return order[:n_dims], ranking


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
        # Ensuring not overlapping with any of the campaign train points
        if start_row < n_campaign:
            raise SystemExit(
                f"--start-row {start_row} overlaps the campaign's "
                f"{n_campaign} rows; pass {n_campaign} or more"
            )
    regenerated = sobol_points(protein_id, start_row + count)
    checked = False
    # Check if the regenerated campaign matches the existing points in sobol_points.txt
    if existing is not None:
        if not np.allclose(regenerated[:n_campaign], existing, atol=5e-7):
            raise SystemExit(
                "Sobol continuation failed its regression check: the "
                "regenerated campaign rows do not match sobol_points.txt"
            )
        checked = True
    return regenerated[start_row:(start_row + count)], checked


def regions(x, dimensions, medians=None):
    """2**len(dimensions) binary region labels from median splits.

    ``medians`` fixes the split points (shape ``(n_dims,)``), e.g. the
    campaign medians when labeling points outside that design;
    otherwise the medians of ``x`` itself.
    """
    # Region labels
    labels = np.zeros(len(x), dtype=int)
    # dimensions = Active dimensions
    for bit, dim in enumerate(dimensions):
        median = np.median(x[:, dim]) if medians is None else medians[bit]
        labels |= (x[:, dim] > median).astype(int) << bit
    return labels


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
    dims, ranking = split_dimensions(x_active, names, y=dataset.y[:, 0],
                                     plot=None)
    medians = np.median(x_active[:, dims], axis=0)
    return dataset, active, names, x_active, dims, medians, ranking


def test_mode(protein, start_row, campaign_dir, out_dir):
    """Holdout points continuing the campaign's Sobol sequence."""
    n_points = setting("sampling", "n_points")
    new_points, checked = continuation(
        protein, campaign_dir, start_row, n_points
    )
    dataset, active, names, x_active, dims, medians, ranking = region_context(
        campaign_dir, protein
    )
    new_active = new_points[:, active]
    labels = regions(new_active, dims, medians=medians)
    n_regions = 2 ** setting("sampling", "n_dims_split")
    distances = np.linalg.norm(
        new_active[:, None, :] - x_active[None, :, :], axis=-1
    ).min(axis=1)
    gp_names = parameter_names()
    table = pd.DataFrame(
        {"point_id": range(n_points), "region": labels}
    )
    for column, name in enumerate(gp_names):
        table[name] = new_points[:, column]
    sobol_seed = setting("sobol", "seed")
    report = {
        "mode": "test",
        "protein": protein,
        "n_points": n_points,
        "start_row": start_row,
        "source": (
            f"rows {start_row}..{start_row + n_points - 1} "
            f"of the seed-{sobol_seed} scrambled Sobol sequence "
            "(continuation of the campaign design)"
        ),
        "regression_check_passed": checked,
        "split_dimensions": [name for name, _ in ranking[: len(dims)]],
        "split_medians_campaign": medians.tolist(),
        "region_counts": np.bincount(labels, minlength=n_regions).tolist(),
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
    write_outputs('test', out_dir, table, report)
    print(
        f"test points: {n_points} rows {start_row}.."
        f"{start_row + n_points - 1} (regression check: {checked})",
        flush=True,
    )
    print(
        f"distance to campaign: min {distances.min():.3f} "
        f"median {np.median(distances):.3f} | region occupancy "
        f"{np.bincount(labels, minlength=n_regions).tolist()}",
        flush=True,
    )
    print(table[["point_id", "region"]].to_string(index=False))


def region_mode(protein, start_row, campaign_dir, out_dir):
    """Fresh Sobol points inside the worst-fitting regions."""
    forced_regions = setting("sampling", "regions")
    n_points = setting("sampling", "n_points")
    base_per_region = setting("sampling", "base_per_region")
    extra_for_worst = setting("sampling", "extra_for_worst")
    candidate_batch = setting("sampling", "candidate_batch")
    # Compute the lambdas with highest PCC with target.
    #
    dataset, active, names, x_active, dims, medians, ranking = region_context(
        campaign_dir, protein
    )
    # LOSO fold RMSEs from the campaign's loso report, worst first.
    # priority = {'fold': -rmse['fold'] ...} = {'3': -1.01, '2': -0.89 ...}
    rmse, priority = fold_rmse_ranking(campaign_dir)
    n_regions = 2 ** setting("sampling", "n_dims_split")
    if forced_regions:
        forced = [int(value) for value in forced_regions.split(",")]
        unknown = [f for f in forced if not 0 <= f < n_regions]
        if unknown:
            raise SystemExit(
                f"config/sampling.yaml: sampling.regions {unknown} outside "
                f"0..{n_regions - 1} (2**sampling.n_dims_split regions)"
            )
        quota = {fold: 0 for fold in range(n_regions)}
        # Ex : Regions {7, 0, 4}; Num points = 20; Each region gets 6
        per_region = n_points // len(forced)
        for fold in forced:
            quota[fold] = per_region
        # Any remainder goes to first in region. So Regions {7, 0, 4} gets {7, 7, 6}
        for fold in forced[: n_points - per_region * len(forced)]:
            quota[fold] += 1
    else:
        # quota = {'fold' : 'num_points' ...} = {'0': 2, '1': 2 .... '7': 3}
        quota = {fold: base_per_region for fold in range(n_regions)}
        # The folds with worst performance (Ex: 4 worst folds) get an extra point.
        for fold in priority[: extra_for_worst]:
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
    selected, rows = [], []
    consumed = start_row
    # region is the group of points that fold holds out.
    for region in sorted(quota, key=lambda f: -rmse[f]):
        need = quota[region]
        # If region quota is met, skip.
        if need == 0:
            continue
        candidates, first_row = [], start_row
        while len(candidates) < need:
            # Start generating Sobol points from the 'start_row' in yaml.
            # Generate 'candidate_batch' number of rows.
            batch, checked = continuation(
                protein, campaign_dir, first_row, candidate_batch
            )
            # dims = dimensions along which median splitting.
            # medians already known from split_dimensions.
            # If it falls under region
            in_region = np.where(
                regions(batch[:, active], dims, medians=medians) == region
            )[0]
            # candidates = [
            #     (532 + 3, batch[3])   # Sobol row index, Numpy array
            #     (532 + 10, batch[10]) # of 20 lambda vectors
            # ]
            candidates.extend((first_row + int(i), batch[i]) for i in in_region)
            first_row += candidate_batch
            # Raise an error if quota cannot be filled even after 50 iterations.
            if first_row > start_row + 50 * candidate_batch:
                raise SystemExit(
                    f"region {region}: candidate batch exhausted without "
                    "filling the quota; widen --candidate-batch"
                )
        picked = []
        for row_index, point in candidates:
            # Break if we have the exact number we need
            if len(picked) == need:
                break
            # Filter for selecting candidate :
            # Has to be greater than 0.2 to every other point in candidates.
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
        "protein": protein,
        "n_points": len(points),
        "start_row": start_row,
        "rows_consumed_through": consumed,
        "regression_check_passed": True,
        "quota": {str(fold): count for fold, count in quota.items() if count},
        "fold_rmse": rmse,
        "priority_worst_first": priority,
        "split_dimensions": [name for name, _ in
            ranking[:setting("sampling", "n_dims_split")]],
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
    # Writes the points csv file and report as .json file.
    write_outputs('region', out_dir, table, report)
    print(
        f"region points: {len(points)} rows, sequence consumed through "
        f"row {consumed - 1}",
        flush=True,
    )
    print(table[["selection_order", "point_id", "region", "fold_rmse_nm"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def main():
    protein = setting("campaign", "protein")
    mode = setting("sampling", "mode")
    campaign_dir = campaign_dir_for_protein(protein)
    if mode in ("test", "region") and not (
        campaign_dir / "sobol_points.txt"
    ).is_file():
        raise SystemExit(
            f"{campaign_dir}/sobol_points.txt is missing; the test and "
            "region modes continue an existing campaign's sequence"
        )
    start_row = setting("sampling", "start_row")
    if start_row is None:
        design_file = campaign_dir / "sobol_points.txt"
        start_row = (
            len(np.loadtxt(design_file)) if design_file.is_file() else 0
        )
    # This is for the case the sample data must be written elsewhere;
    # not the campaign dir
    out_dir = setting("sampling", "out_dir")
    if out_dir is None:
        out_dir = Path(f"{campaign_dir}_{mode}")
    else:
        out_dir = HERE /  Path(out_dir)
    if mode == "design":
        design_mode(protein, campaign_dir, out_dir)
    elif mode == "test":
        test_mode(protein, start_row, campaign_dir, out_dir)
    elif mode == "region":
        region_mode(protein, start_row, campaign_dir, out_dir)
    else:
        raise SystemExit(
               f"settings.yaml: invalid sampling.mode {mode!r}. "
               "Expected 'design', 'test', or 'region'."
           )

if __name__ == "__main__":
    main()
