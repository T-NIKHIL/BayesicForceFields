"""Sobol stickiness campaign for one c2_rg.csv protein: N lambdas x MD.

Defaults reproduce the CTD2 campaign that produced campaign_ctd2/ (512
lambda vectors x 500 ns); --protein/--out/--n-samples/--equil-ns/
--prod-ns retarget the same machinery to any protein in
examples/calvados/c2_rg.csv and any protocol (run_protein_campaign
wraps the common retargetings). The sampler runs the corrected friction
0.01 ps^-1 (FRICTION_COEFF below; see the friction-validation analysis
in plot_friction_rg.py for why 100 ns at 0.01 is enough).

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
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

import openmm as mm
import openmm.app as app
import openmm.unit as unit

from examples.calvados.fetch_data import RAW, verified_bytes
from examples.calvados_openmm import run_pilot_openmm as rp

PROTEIN_ID = 'CTD2'

HERE = Path(__file__).resolve().parent
# The CTD2 default campaign location; other proteins default to
# HERE / <protein.lower()> / campaign_<protein.lower()> (see run_campaign).
OUT = HERE / "ctd2" / "campaign_ctd2"

# The Sobol design (seed, range, default size) lives in sample_points,
# which owns design generation; the MD seed below is the integrator's.
from examples.calvados_openmm.sample_points import (  # noqa: E402
    N_SAMPLES,
    SOBOL_SEED,
    parameter_names,
    sobol_points,
)
SEED = 2026  # MD seed: integrator and velocity seeds are SEED + sample index

# Integrator and simulation settings
FRICTION_COEFF = 0.01         # ps^-1 (for openMM)
# then 500 ns production at dt 0.01, frames every 10 ps.
# Equilibration 50 ns = 50_000 ps / 0.005 ps = 10_000_000 steps.
# Production 500 ns = 500_000 ps / 0.01 ps = 50_000_000 steps.
EQUIL_STEPS = 10_000_000      # 50 ns at dt 0.005
PROD_STEPS = 50_000_000       # 500 ns at dt 0.01 ps
REPORT_INTERVAL = 1_000       # steps between trajectory frames = 10 ps at dt 0.01
CHECKPOINT_INTERVAL = 500_000 # steps between context checkpoints (~40 s on OpenCL)
PROGRESS_INTERVAL = 50_000    # steps between progress prints (~5 s on OpenCL; user-tunable)

# Protocol lengths of the most recent main() call, recorded for the
# dataset metadata; the module defaults are the parent 50 ns + 500 ns.
equilibration_ns = rp.EQUIL_STEPS * rp.DT * 0.5 / 1000
production_ns = rp.PROD_STEPS * rp.DT / 1000


def set_lambda_in_particle_records(lam_by_three, protein_id=PROTEIN_ID):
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
    protein_id=PROTEIN_ID,
    out_dir=None,
    equil_steps=None,
    prod_steps=None,
):
    """One Sobol trajectory; caches to out_dir/vec_<index>/.

    Defaults reproduce the CTD2 parent campaign exactly (campaign_ctd2,
    50 ns equilibration + 500 ns production at friction 0.01); other
    proteins and protocols pass protein_id/out_dir/steps. Equilibration
    steps are discarded.

    Heavy files (checkpoint, DCD) live in the node-local scratch when
    running under Slurm so the shared filesystem sees only rg.txt and
    lambda.json; without SLURM_JOB_ID everything lands in vec_<index>.
    Scratch files carry the out_dir name in their prefix so concurrent
    campaigns on one node cannot collide.
    """
    out_dir = (out_dir or OUT).resolve()
    equil_steps = rp.EQUIL_STEPS if equil_steps is None else equil_steps
    prod_steps = rp.PROD_STEPS if prod_steps is None else prod_steps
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
    # The potential energy function, bonded parameters, cutoffs and LJ parameters are defined in run_pilot_openmm.py
    rp.add_pair_force(system, particle_records, kappa, lB, RT)
    positions = rp.input_positions(particle_records)
    rp.write_pdb(sample_dir / pdb_name, particle_records, positions, box)
    topology = rp.build_topology(particle_records, sequence)

    integrator = mm.LangevinMiddleIntegrator(
        temp * unit.kelvin, FRICTION_COEFF, rp.DT * 0.5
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
            f"dt {rp.DT * 0.5} ps on {platform_name}",
            flush=True,
        )
        simulation.step(equil_steps)

    integrator.setStepSize(rp.DT)
    # .dcd stored on scratch
    dcd_path = scratch / f"{prefix}.dcd"
    simulation.reporters.append(
        app.DCDReporter(str(dcd_path), REPORT_INTERVAL, append=resumed)
    )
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
        f"at dt {rp.DT} ps",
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

    masses = np.array([r["mass"] for r in particle_records])
    rg = rp.radius_of_gyration(sample_dir / pdb_name, dcd_path, masses, box)
    np.savetxt(rg_file, rg, fmt="%.4f")
    (sample_dir / "lambda.json").write_text(
        json.dumps(lam_by_three, indent=2) + "\n"
    )
    return rg, time.time()


def build_dataset(points, names, protein_id=PROTEIN_ID, out_dir=None):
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


def parse_args():
    """Sample indices plus the campaign definition from the command line.

    Defaults reproduce the CTD2 parent campaign; other proteins pass
    --protein/--out, and shorter validated protocols pass --equil-ns/
    --prod-ns (the friction analysis: 10 ns + 100 ns at friction 0.01
    samples ~6x more effective time than the parent 50 ns + 500 ns).
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Sobol stickiness campaign for one c2_rg.csv protein.",
    )
    parser.add_argument(
        "indices", nargs="*", type=int,
        help="sample indices to run; all N_SAMPLES when empty. One index "
             "per array task is the Slurm entry point.",
    )
    parser.add_argument(
        "--protein", default=PROTEIN_ID,
        help=f"protein id in examples/calvados/c2_rg.csv (default {PROTEIN_ID})",
    )
    parser.add_argument(
        "--out", type=Path, default=None,
        help="campaign directory (default: ctd2/campaign_ctd2 for CTD2, "
             "else <protein>/campaign_<protein> next to this script)",
    )
    parser.add_argument(
        "--n-samples", type=int, default=N_SAMPLES,
        help=f"Sobol sequence size; powers of 2 stay balanced "
             f"(default {N_SAMPLES})",
    )
    parser.add_argument(
        "--equil-ns", type=float, default=None,
        help="equilibration length in ns (default: the parent 50 ns)",
    )
    parser.add_argument(
        "--prod-ns", type=float, default=None,
        help="production length in ns (default: the parent 500 ns)",
    )
    parser.add_argument(
        "--protocol", default="parent", choices=("validation", "parent"),
        help="protocol preset: 'parent' (50 ns + 500 ns, default) or "
             "'validation' (10 ns + 100 ns; explicit --equil-ns/--prod-ns "
             "override the preset)",
    )
    parser.add_argument(
        "--from-points", type=Path, default=None, metavar="CSV",
        help="run explicit lambda rows from a points.csv with 'lambda "
             "<THREE>' columns (e.g. sample_points --mode fresh); "
             "positional integers are CSV row numbers, not Sobol indices",
    )
    parser.add_argument(
        "--compare-to", type=Path, default=None, metavar="DIR",
        help="reference campaign directory: after each sample report its "
             "mean against vec_<index>/rg.txt there and write "
             "comparison.json in the output directory",
    )
    args = parser.parse_args()
    args.point_records = None
    if args.from_points is not None:
        with open(args.from_points) as handle:
            args.point_records = list(csv.DictReader(handle))
        if not args.point_records:
            raise SystemExit(f"{args.from_points} has no data rows")
        if not args.indices:
            args.indices = list(range(len(args.point_records)))
    return args


def run_campaign(args):
    global equilibration_ns, production_ns
    if args.equil_ns is None and args.prod_ns is None and args.protocol == "validation":
        args.equil_ns, args.prod_ns = 10.0, 100.0
    equil_steps = (
        rp.EQUIL_STEPS if args.equil_ns is None
        else int(round(args.equil_ns * 1000 / (rp.DT * 0.5)))
    )
    prod_steps = (
        rp.PROD_STEPS if args.prod_ns is None
        else int(round(args.prod_ns * 1000 / rp.DT))
    )
    equilibration_ns = equil_steps * rp.DT * 0.5 / 1000
    production_ns = prod_steps * rp.DT / 1000
    out_dir = args.out or (
        OUT if args.protein == "CTD2"
        else HERE / args.protein.lower() / f"campaign_{args.protein.lower()}"
    )
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Lambda for each AA sorted by One Letter AA Codes
    names = parameter_names()
    if args.point_records is not None:
        # Explicit lambda rows (sample_points --mode fresh): the CSV
        # columns are in GP order, including the pinned absent residues.
        points = np.array(
            [[float(row[name]) for name in names] for row in args.point_records]
        )
        n_design = len(points)
        if not args.indices:
            args.indices = list(range(n_design))
    else:
        points = sobol_points(args.protein, args.n_samples)
        np.savetxt(out_dir / "sobol_points.txt", points, fmt="%.6f")
        n_design = args.n_samples

    # Array-task entry point: exactly one sample index when given.
    indices = range(n_design)
    if args.indices:
        for index in args.indices:
            if not 0 <= index < n_design:
                raise SystemExit(
                    f"sample index {index} outside 0..{n_design - 1}"
                )
        indices = args.indices

    frames_per_block = int(1000 / (REPORT_INTERVAL * rp.DT))
    comparison = []
    for index in indices:
        lam_by_three = {
            name.split()[1]: float(value)
            for name, value in zip(names, points[index])
        }
        rg, cached_seconds = run_sample(
            index, lam_by_three, args.protein, out_dir, equil_steps, prod_steps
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
        if args.compare_to is not None:
            n_blocks = len(rg) // frames_per_block
            means = rg[: n_blocks * frames_per_block].reshape(n_blocks, frames_per_block).mean(axis=1)
            mean, sem = means.mean(), means.std(ddof=1) / np.sqrt(n_blocks)
            reference_file = args.compare_to / f"vec_{index:03d}" / "rg.txt"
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
                f"{args.compare_to.name} -> {reference_mean:.4f} nm "
                f"| difference {mean - reference_mean:+.4f} nm",
                flush=True,
            )

    if args.compare_to is not None:
        (out_dir / "comparison.json").write_text(
            json.dumps(
                {
                    "friction_ps": rp.FRICTION_COEFF,
                    "reference_campaign": str(args.compare_to),
                    "protocol": args.protocol,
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
    if not args.indices or 0 in args.indices:
        build_dataset(points, names, args.protein, out_dir)


def main():
    run_campaign(parse_args())


if __name__ == "__main__":
    main()
