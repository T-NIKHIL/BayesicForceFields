"""Sobol stickiness campaign for one c2_rg.csv protein: N lambdas x MD.

settings.yaml is the driver: the campaign: section selects the protein
(campaign.protein, any id in examples/calvados/c2_rg.csv), the campaign
directory, the Sobol size and the protocol lengths, and a missing
constant stops at import with the key and the file. The sample index is
the only command-line input.

The Sobol-campaign pattern of run_sobol_campaign.py generalized to the
protocol and protein of run_pilot_openmm.py:

- 512-sample Sobol sequence over the residues present in the CTD2
  sequence (12 of the 20 amino acids; the remaining 8 columns stay
  pinned at their optimized M1_24 values), reported in the full
  20-column GP order (scipy.stats.qmc)
- per sample: CTD2 (83 beads) at the row-driven conditions of the pilot
  (293 K, 0.12 M, pH 7.5), 50 ns equilibration at dt 0.005 discarded,
  500 ns production at dt 0.01, frames every 10 ps
- per sample: fresh OpenMM context, CUDA -> OpenCL -> CPU platform
  preference, checkpoint/resume via checkpoint.chk, wrap-safe mass-
  weighted Rg per frame; the trajectory stays on the node (SCRATCH/tmp
  when running under Slurm), only rg.txt and lambda.json land next to
  this script
- skip-and-resume: a sample whose rg.txt exists is not rerun, so the
  campaign (and every array task) can be restarted freely

Writes, under campaign_ctd2/:

- sobol_points.txt      the (512, 20) lambda matrix in GP column order
- vec_<index>/rg.txt    mass-weighted Rg per frame (nm), 50000 frames
- vec_<index>/lambda.json  the vector as {'THREE': lambda}
- manifest.csv          per-sample mean/std Rg and wall time
- rg_ctd2.pt            BFF QoIDataset: X = lambdas, y = mean Rg per
                        vector, y_ref = experimental Rg (2.61 nm)

One sample per process: pass the sample index as the only argument and
this module runs exactly that vector (the Slurm array-task entry point).
Without arguments it runs every pending sample in sequence, for local
use.

Run from the repository root:

    python -m examples.calvados_openmm.run_protein_campaign          # all
    python -m examples.calvados_openmm.run_protein_campaign 42       # one sample

On Aurum, one array task per sample:

    sbatch --array=1-512%50 ctd2/campaign_ctd2/job.sh
"""

import csv
import io
import json
import os
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import pandas as pd

from examples.calvados.fetch_data import RAW, verified_bytes
from examples.calvados_openmm import run_pilot_openmm as rp
from examples.calvados_openmm.sample_points import parameter_names, sobol_points
from examples.calvados_openmm.utils import campaign_dir, copy_config, setting

# The campaign that this script runs, from the campaign: section of
# settings.yaml (the driver file); null falls back as commented there.
CAMPAIGN_PROTEIN = setting("campaign", "protein")
CAMPAIGN_POINTS_CSV = setting("campaign", "points_csv")
CAMPAIGN_COMPARE_TO = setting("campaign", "compare_to")

HERE = Path(__file__).resolve().parent
OUT = campaign_dir(CAMPAIGN_PROTEIN)

SEED = setting("md", "seed")  # MD seed: integrator/velocity = SEED + sample index

DT = setting("md", "dt_ps") # ps; equilibration at DT/2

# then 500 ns production at dt 0.01, frames every 10 ps.
# Equilibration 50 ns = 50_000 ps / 0.005 ps = 10_000_000 steps.
# Production 500 ns = 500_000 ps / 0.01 ps = 50_000_000 steps.
REPORT_INTERVAL = setting("md", "report_interval")
CHECKPOINT_INTERVAL = setting("md", "checkpoint_interval")
PROGRESS_INTERVAL = setting("md", "progress_interval")

def set_lambda_in_particle_records(lam_by_three, protein_id=CAMPAIGN_PROTEIN):
    """Bead records with per-sample stickiness overrides applied.

    The lambda of every bead - including the X/Z terminal pseudo-types,
    whose base residue comes from the sequence - is replaced by the
    sample's value; sigma, charge and mass stay at the optimized values.
    """
    records, sequence = rp.particle_records(protein_id=protein_id)
    residues = pd.read_csv(io.BytesIO(verified_bytes(RAW / "residues.csv")))
    one_to_three = dict(zip(residues["one"], residues["three"]))
    for record in records:
        base = record["base"]
        record["lambda"] = lam_by_three[one_to_three[base]]
    return records, sequence


def run_sample(
    index,
    lam_by_three,
    protein_id,
    out_dir,
    equil_steps,
    prod_steps,
    report_interval=None,
):
    """One Sobol trajectory; caches to out_dir/vec_<index>/.

    Defaults reproduce the CTD2 parent campaign exactly (campaign_ctd2,
    50 ns equilibration + 500 ns production at friction 0.01); other
    proteins and protocols pass protein_id/out_dir/steps. Equilibration
    steps are discarded. ``report_interval`` overrides the campaign's
    frame spacing in steps (the design sweep passes each protein's
    upstream N_save); None keeps the campaign behavior.

    Heavy files (checkpoint, DCD) live in the node-local scratch when
    running under Slurm so the shared filesystem sees only rg.txt and
    lambda.json; without SLURM_JOB_ID everything lands in vec_<index>.
    Scratch files carry the out_dir name in their prefix so concurrent
    campaigns on one node cannot collide.
    """
    pdb_name = f"{protein_id.lower()}.pdb"
    prefix = f"{out_dir.name}_vec{index:03d}"
    sample_dir = out_dir / f"vec_{index:03d}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    rg_file = sample_dir / "rg.txt"
    if rg_file.is_file():
        rg = np.loadtxt(rg_file)
        return rg, None  # None seconds marks a cache hit

    scratch = Path(os.environ.get("SCRATCH") or os.environ.get("TMPDIR") or sample_dir)
    scratch.mkdir(parents=True, exist_ok=True)

    # This extracts the exp_rg, exp_rg_err, temp, ionic and pH from c2_rg.csv file.
    protein_record = rp.protein_record(protein_id)
    temp, ionic, ph = rp.protein_conditions(protein_record)
    particle_records, sequence = set_lambda_in_particle_records(
        lam_by_three, protein_id
    )
    # Compute the parameters needed for the Yukawa potential
    kappa, lB, RT = rp.debye(temp, ionic)

    system, box = rp.simulation_box(particle_records)
    # The potential energy function, bonded parameters, cutoffs and LJ
    # parameters are defined in run_pilot_openmm.py.
    rp.add_pair_force(system, particle_records, kappa, lB, RT)
    positions = rp.input_positions(particle_records)
    rp.write_pdb(sample_dir / pdb_name, particle_records, positions, box, protein_id)
    topology = rp.build_topology(particle_records, sequence)

    integrator = mm.LangevinMiddleIntegrator(
        temp * unit.kelvin, setting("md", "friction_ps"), DT * 0.5
    )
    integrator.setRandomNumberSeed(SEED + index)
    platforms = [
        mm.Platform.getPlatform(i).getName()
        for i in range(mm.Platform.getNumPlatforms())
    ]
    platform_name = next(
        (name for name in ("CUDA", "OpenCL", "CPU") if name in platforms),
        "CPU",
    )
    simulation = app.Simulation(
        topology, system, integrator,
        mm.Platform.getPlatformByName(platform_name),
    )

    checkpoint = scratch / f"{prefix}.chk"
    resumed = checkpoint.is_file()
    if resumed:
        simulation.loadCheckpoint(str(checkpoint))
        print(
            f"vec_{index:03d}: resumed from checkpoint at step "
            f"{simulation.currentStep} ({platform_name})",
            flush=True,
        )
    else:
        simulation.context.setPositions(positions)
        simulation.context.setVelocitiesToTemperature(
            temp * unit.kelvin, SEED + index
        )
        print(
            f"vec_{index:03d}: equilibration {equil_steps} steps at "
            f"dt {DT * 0.5} ps on {platform_name}",
            flush=True,
        )
        simulation.step(equil_steps)

    integrator.setStepSize(DT)
    # .dcd stored on scratch
    dcd_path = scratch / f"{prefix}.dcd"
    # Report metrics; the sweep passes each protein's upstream N_save.
    interval = REPORT_INTERVAL if report_interval is None else report_interval
    simulation.reporters.append(
        app.DCDReporter(str(dcd_path), interval, append=resumed)
    )
    # Save checkpoint
    simulation.reporters.append(
        app.CheckpointReporter(str(checkpoint), CHECKPOINT_INTERVAL)
    )
    remaining = max(equil_steps + prod_steps - simulation.currentStep, 0)
    complete = resumed and not rg_file.is_file() and \
        (sample_dir / "final_state.xml").is_file()
    if complete:
        remaining = 0
    print(
        f"vec_{index:03d}: production {remaining}/{prod_steps} steps "
        f"at dt {DT} ps",
        flush=True,
    )
    step = max(simulation.currentStep - equil_steps, 0)
    for block in range(0, remaining, PROGRESS_INTERVAL):
        chunk = min(PROGRESS_INTERVAL, remaining - block)
        simulation.step(chunk)
        step += chunk
        energy = simulation.context.getState(getEnergy=True).getPotentialEnergy()
        # This gets logged in the slurm.out
        print(
            f"  vec_{index:03d} {step}/{prod_steps} steps, "
            f"potential {energy.value_in_unit(unit.kilojoule_per_mole):8.2f}"
            " kJ/mol",
            flush=True,
        )
    # The positions and velocities at the final step.
    simulation.saveState(str(sample_dir / "final_state.xml"))

    # Archive the trajectory next to the sample's outputs: Rg, PRE and
    # other observables are computed from it after the campaign. Copied
    # before rg.txt (the completion marker) so a crash mid-copy leaves
    # the sample unfinished and the task reruns instead of counting a
    # half-archived sample complete.
    archived = sample_dir / f"{protein_id.lower()}.dcd"
    shutil.copyfile(dcd_path, archived)
    print(
        f"vec_{index:03d}: trajectory archived to {archived}", flush=True,
    )

    masses = np.array([r["mass"] for r in particle_records])
    rg = rp.radius_of_gyration(sample_dir / pdb_name, dcd_path, masses, box)
    np.savetxt(rg_file, rg, fmt="%.4f")
    (sample_dir / "lambda.json").write_text(
        json.dumps(lam_by_three, indent=2) + "\n"
    )
    return rg, time.time()


def build_dataset(points, names, protein_id=CAMPAIGN_PROTEIN, out_dir=None):
    """Assemble the BFF QoIDataset from whatever samples are complete."""
    out_dir = (out_dir or OUT).resolve()
    from bff.qoi.dataset import QoIDataset

    rows = []
    for index in range(len(points)):
        rg_file = out_dir / f"vec_{index:03d}" / "rg.txt"
        if rg_file.is_file():
            rows.append(np.loadtxt(rg_file).mean())
    if len(rows) < len(points):
        print(
            f"dataset deferred: {len(rows)}/{len(points)} samples complete",
            flush=True,
        )
        return
    means = np.asarray(rows)
    record = rp.protein_record(protein_id)
    # The entire 20D parameter space is stored in QoIdataset
    dataset = QoIDataset(
        name=f"rg_{protein_id.lower()}",
        X=points,
        y=means[:, None],
        y_ref=np.array([record[1]]),  # tuple: (fasta, exp_rg, exp_err, ...)
        parameter_names=names,
        sample_ids=tuple(f"vec_{i:03d}" for i in range(len(points))),
        metadata={
            "protein": protein_id,
            "temperature_k": record[-3],
            "ionic_m": record[-2],
            "ph": record[-1],
            "equilibration_ns": equilibration_ns,
            "production_ns": production_ns,
            "sobol_seed": SEED,
            "engine": "openmm",
            "experimental_rg_nm": record[1],
            "experimental_rg_err_nm": record[2],
            "qoi": "mass-weighted Rg, mean over simulation frames, wrap-safe",
        },
    )
    dataset.write(str(out_dir / f"rg_{protein_id.lower()}.pt"))
    print(f"QoI dataset: {out_dir / f'rg_{protein_id.lower()}.pt'}", flush=True)


def check_pinned_columns(points, names, protein_id, tolerance=1e-9):
    """Fail loudly if the design's column order is not parameter_names order.

    The Sobol design varies only the residues present in the sequence and
    pins every absent residue at its own optimized lambda. A column-order
    mismatch between the design generator and the names used here shows up
    as a supposedly-pinned column that varies (or a pinned value that is
    another residue's optimized lambda) - the ctd2_old defect. Columns are
    three-letter sorted, the canonical order of parameter_names().

    ``tolerance`` reflects the precision of the source: designs compared
    in memory are exact (1e-9); CSV rows written with d decimals are
    compared with half that rounding unit.
    """
    import io

    residues = pd.read_csv(io.BytesIO(verified_bytes(RAW / "residues.csv")))
    one_to_three = dict(zip(residues["one"], residues["three"]))
    optimized = dict(zip(residues["three"], residues["lambdas"].astype(float)))
    sequence, _, _ = rp.type_sequence(protein_id)
    present = {one_to_three[one] for one in set(sequence)}
    for position, name in enumerate(names):
        three = name.split()[1]
        if three in present:
            continue
        column = points[:, position]
        spread = float(column.max() - column.min())
        if spread > tolerance:
            raise SystemExit(
                f"run_protein_campaign: column {position} ({name}) is for "
                f"residue {three}, absent from {protein_id}, but varies by "
                f"{spread:g} across the design; the design matrix is not "
                "in parameter_names (three-letter sorted) order"
            )
        if abs(float(column[0]) - optimized[three]) > tolerance:
            raise SystemExit(
                f"run_protein_campaign: column {position} ({name}) pins "
                f"{three} at {column[0]:.6f}, not its own optimized lambda "
                f"{optimized[three]:.6f}; the design matrix is not in "
                "parameter_names (three-letter sorted) order"
            )


def resolve_path(value):
    """A settings.yaml path: absolute, else relative to this directory."""
    path = Path(value)
    return path if path.is_absolute() else HERE / path


def run_campaign(indices=()):
    """Run the campaign defined by settings.yaml; indices restrict it."""
    global equilibration_ns, production_ns
    equilibration_ns = setting('md', 'equil_steps') * DT * 0.5 / 1000
    production_ns = setting('md', 'prod_steps') * DT / 1000
    out_dir = OUT.resolve()
    if out_dir.exists():
        warnings.warn(
            f"run_protein_campaign: campaign directory {out_dir} already "
            "exists; samples with rg.txt are skipped, the rest append to it",
            stacklevel=2,
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    # A verbatim copy of config/ travels with the campaign: the
    # provenance of every constant the run used, however the files
    # change later. An existing copy is never overwritten.
    if copy_config(out_dir / "config"):
        print(f"config copied to {out_dir / 'config'}", flush=True)
    # Lambda for each AA sorted by One Letter AA Codes
    names = parameter_names()
    tolerance = 1e-9  # in-memory designs are exact; CSVs set their own
    if CAMPAIGN_POINTS_CSV is not None:
        # Explicit lambda rows (sample_points --mode fresh): the CSV
        # columns are in GP order, including the pinned absent residues.
        with open(resolve_path(CAMPAIGN_POINTS_CSV)) as handle:
            point_records = list(csv.DictReader(handle))
        if not point_records:
            raise SystemExit(f"{CAMPAIGN_POINTS_CSV} has no data rows")
        # The pinned columns must match the optimized lambdas up to the
        # CSV's written precision, not in-memory exactness.
        decimals = max(
            (
                len(cell.partition(".")[2])
                for row in point_records
                for cell in row.values()
                if cell and "." in cell
            ),
            default=0,
        )
        tolerance = 0.5 * 10 ** (-decimals) + 1e-12
        points = np.array(
            [[float(row[name]) for name in names] for row in point_records]
        )
    else:
        points = sobol_points(CAMPAIGN_PROTEIN, setting('sobol', 'n_samples'))
        np.savetxt(out_dir / "sobol_points.txt", points, fmt="%.6f")
    n_design = len(points)
    check_pinned_columns(points, names, CAMPAIGN_PROTEIN, tolerance=tolerance)

    # Array-task entry point: exactly one sample index when given.
    if not indices:
        indices = range(n_design)
    else:
        for index in indices:
            if not 0 <= index < n_design:
                raise SystemExit(
                    f"sample index {index} outside 0..{n_design - 1}"
                )

    frames_per_block = int(1000 / (REPORT_INTERVAL * DT))
    # Compares the Rg against each sample in another campaign directory.
    compare_to = (
        resolve_path(CAMPAIGN_COMPARE_TO)
        if CAMPAIGN_COMPARE_TO is not None else None
    )

    # Run CALVADOS for each sample index
    comparison = []
    for index in indices:
        lam_by_three = {
            name.split()[1]: float(value)
            for name, value in zip(names, points[index])
        }

        rg, cached_seconds = run_sample(
            index,
            lam_by_three,
            CAMPAIGN_PROTEIN,
            out_dir,
            setting('md', 'equil_steps'),
            setting('md', 'prod_steps')
        )

        if cached_seconds is None:
            print(
                f"vec_{index:03d}: Rg {rg.mean():.4f} nm (cached)",
                flush=True,
            )
        else:
            seconds = time.time() - cached_seconds
            print(
                f"vec_{index:03d}: Rg {rg.mean():.4f} +- {rg.std():.4f} nm "
                f"({seconds:.0f} s)",
                flush=True,
            )

        if compare_to is not None:
            n_blocks = len(rg) // frames_per_block
            means = rg[: n_blocks * frames_per_block].reshape(
                n_blocks, frames_per_block
            ).mean(axis=1)
            mean, sem = means.mean(), means.std(ddof=1) / np.sqrt(n_blocks)
            reference_file = compare_to / f"vec_{index:03d}" / "rg.txt"
            reference_mean = (
                float(np.loadtxt(reference_file).mean())
                if reference_file.is_file() else float("nan")
            )
            comparison.append(
                {
                    "index": index,
                    "rg_mean_nm": float(mean),
                    "rg_sem_nm": float(sem),
                    "n_blocks": int(n_blocks),
                    "reference_mean_nm": reference_mean,
                    "difference_nm": float(mean - reference_mean),
                }
            )
            print(
                f"vec_{index:03d}: block mean {mean:.4f} +- {sem:.4f} nm "
                f"({n_blocks} blocks) | reference "
                f"{compare_to.name} -> {reference_mean:.4f} nm "
                f"| difference {mean - reference_mean:+.4f} nm",
                flush=True,
            )

    if compare_to is not None:
        (out_dir / "comparison.json").write_text(
            json.dumps(
                {
                    "friction_ps": setting("md", "friction_ps"),
                    "reference_campaign": str(compare_to),
                    "equil_ns": equilibration_ns,
                    "production_ns": production_ns,
                    "samples": comparison,
                },
                indent=2,
            )
            + "\n"
        )
        print(f"comparison written to {out_dir / 'comparison.json'}", flush=True)

    # The QoI dataset is assembled by whoever runs last; every array task
    # refreshes the manifest cheaply and only index 0 rebuilds the dataset.
    manifest_rows = []
    for index in range(n_design):
        rg_file = out_dir / f"vec_{index:03d}" / "rg.txt"
        if rg_file.is_file():
            rg = np.loadtxt(rg_file)
            manifest_rows.append(
                {
                    "sample_id": f"vec_{index:03d}",
                    "rg_mean_nm": float(rg.mean()),
                    "rg_std_nm": float(rg.std()),
                }
            )
    pd.DataFrame(manifest_rows).to_csv(out_dir / "manifest.csv", index=False)
    if not indices or 0 in indices:
        build_dataset(points, names, CAMPAIGN_PROTEIN, out_dir)


def read_indices(argv):
    """The sample indices to run, from the bare command line.

    The Slurm array task passes exactly one index (job.sh maps
    SLURM_ARRAY_TASK_ID to it); empty means every pending sample.
    """
    try:
        return [int(token) for token in argv]
    except ValueError:
        raise SystemExit(
            f"run_protein_campaign: sample indices must be integers, "
            f"got {argv!r}"
        )


def main():
    run_campaign(read_indices(sys.argv[1:]))


if __name__ == "__main__":
    main()
