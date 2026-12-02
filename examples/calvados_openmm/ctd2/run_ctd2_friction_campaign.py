"""Re-run selected CTD2 Sobol vectors at the corrected Langevin friction.

The original campaign (campaign_ctd2/) ran with friction 1.16 ps^-1,
which misread HOOMD's mass/time gamma (MW/100, i.e. tau = 100 ps) as
OpenMM's 1/ps friction. The corrected value is 0.01 ps^-1
(FRICTION_COEFF in run_pilot_openmm.py). Equilibrium means are
friction-independent in exact Langevin dynamics, so comparing the two
campaigns checks exactly this: whether the 1.16 runs were equilibrated
enough despite the 116x slowed dynamics.

Two protocols:

- default (validation): 10 ns equilibration + 100 ns production. The
  dynamics are 116x faster at the correct friction, so this samples
  ~11.6x more true time than the parent campaign's 50 + 500 ns.
- ``--parent``: the parent campaign's 50 ns + 500 ns unchanged, for
  retraining points that must be protocol-identical to the 512-sample
  dataset (the campaign_ctd2_al20 vectors).

This script reuses every mechanism of run_ctd2_campaign (row-driven
conditions, per-sample lambda overrides, checkpoint/resume, wrap-safe
Rg) and runs only the requested sample indices. Outputs under --out
(default campaign_ctd2_friction_0_01/): per sample vec_<index>/rg.txt,
lambda.json, final_state.xml, ctd2.pdb, plus comparison.json against
the campaign_ctd2 means. No Sobol matrix or QoI dataset is written.

Run from the repository root:

    python -m examples.calvados_openmm.ctd2.run_ctd2_friction_campaign           # 0,1,2
    python -m examples.calvados_openmm.ctd2.run_ctd2_friction_campaign 5 17
    python -m examples.calvados_openmm.ctd2.run_ctd2_friction_campaign --parent \
        --out examples/calvados_openmm/ctd2/campaign_ctd2_al20 \
        --from-points examples/calvados_openmm/ctd2/campaign_ctd2_al20/points.csv
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

import openmm as mm
import openmm.app as app
import openmm.unit as unit

from examples.calvados_openmm import run_pilot_openmm as rp
from examples.calvados_openmm.ctd2 import run_ctd2_campaign as parent

HERE = Path(__file__).resolve().parent
OUT = HERE / "campaign_ctd2_friction_0_01"

# Validation protocol: dynamics are 116x faster at the correct friction,
# so 10 ns equilibration + 100 ns production samples ~11.6x more true
# time than the parent campaign's 50 + 500 ns did at the wrong friction.
# --parent switches to the parent campaign's step counts unchanged.
EQUIL_STEPS = 2_000_000       # 10 ns at dt 0.005
PROD_STEPS = 10_000_000       # 100 ns at dt 0.01
REPORT_INTERVAL = 1_000       # 10 ps per frame
CHECKPOINT_INTERVAL = 500_000
PROGRESS_INTERVAL = 50_000
DEFAULT_INDICES = (0, 1, 2)


def run_sample(index, lam_by_three, out_dir, equil_steps, prod_steps):
    """One corrected-friction trajectory; caches to out_dir/vec_<index>/.

    Heavy files (checkpoint, DCD) live in the node-local scratch under a
    prefix that includes the output directory name, so concurrent
    campaigns cannot collide; rg.txt and lambda.json land in vec_<index>.
    """
    sample_dir = out_dir / f"vec_{index:03d}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    rg_file = sample_dir / "rg.txt"
    if rg_file.is_file():
        rg = np.loadtxt(rg_file)
        return rg, None

    import os

    scratch = Path(os.environ.get("SCRATCH") or os.environ.get("TMPDIR") or sample_dir)
    scratch.mkdir(parents=True, exist_ok=True)

    record = rp.protein_record()
    temp, ionic, ph = rp.protein_conditions(record)
    records, sequence = parent.set_lambda_in_particle_records(lam_by_three)
    kappa, lB, RT = rp.debye(temp, ionic)

    system, box = rp.simulation_box(records)
    rp.add_pair_force(system, records, kappa, lB, RT)
    positions = rp.input_positions(records)
    rp.write_pdb(sample_dir / "ctd2.pdb", records, positions, box)
    topology = rp.build_topology(records, sequence)

    integrator = mm.LangevinMiddleIntegrator(
        temp * unit.kelvin, rp.FRICTION_COEFF, rp.DT * 0.5
    )
    integrator.setRandomNumberSeed(parent.SEED + index)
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

    prefix = f"{out_dir.name}_vec{index:03d}"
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
            temp * unit.kelvin, parent.SEED + index
        )
        print(
            f"vec_{index:03d}: equilibration {equil_steps} steps at "
            f"dt {rp.DT * 0.5} ps on {platform_name} "
            f"(friction {rp.FRICTION_COEFF} ps^-1)",
            flush=True,
        )
        simulation.step(equil_steps)

    integrator.setStepSize(rp.DT)
    dcd_path = scratch / f"{prefix}.dcd"
    simulation.reporters.append(
        app.DCDReporter(str(dcd_path), REPORT_INTERVAL, append=resumed)
    )
    simulation.reporters.append(
        app.CheckpointReporter(str(checkpoint), CHECKPOINT_INTERVAL)
    )
    remaining = max(equil_steps + prod_steps - simulation.currentStep, 0)
    if resumed and (sample_dir / "final_state.xml").is_file():
        print("final_state.xml present: trajectory already complete", flush=True)
        remaining = 0
    print(f"vec_{index:03d}: production {remaining}/{prod_steps} steps", flush=True)
    step = max(simulation.currentStep - equil_steps, 0)
    for block in range(0, remaining, PROGRESS_INTERVAL):
        chunk = min(PROGRESS_INTERVAL, remaining - block)
        simulation.step(chunk)
        step += chunk
        energy = simulation.context.getState(getEnergy=True).getPotentialEnergy()
        print(
            f"  vec_{index:03d} {step}/{prod_steps} steps, "
            f"potential {energy.value_in_unit(unit.kilojoule_per_mole):8.2f}"
            " kJ/mol",
            flush=True,
        )
    simulation.saveState(str(sample_dir / "final_state.xml"))

    masses = np.array([r["mass"] for r in records])
    rg = rp.radius_of_gyration(sample_dir / "ctd2.pdb", dcd_path, masses, box)
    np.savetxt(rg_file, rg, fmt="%.4f")
    (sample_dir / "lambda.json").write_text(json.dumps(lam_by_three, indent=2) + "\n")
    return rg, time.time()


def parse_args():
    """Indices, protocol, and output location from the command line."""
    parser = argparse.ArgumentParser(
        description="Re-run CTD2 Sobol vectors at the corrected friction.",
    )
    parser.add_argument(
        "indices", nargs="*", type=int,
        help="sample indices to run (default: 0 1 2)",
    )
    parser.add_argument(
        "--parent", action="store_true",
        help="use the parent campaign protocol (50 ns + 500 ns) instead "
             "of the shorter validation protocol (10 ns + 100 ns)",
    )
    parser.add_argument(
        "--out", type=Path, default=OUT,
        help="output directory (default: campaign_ctd2_friction_0_01)",
    )
    parser.add_argument(
        "--from-points", type=Path, default=None, metavar="CSV",
        help="run every sobol_index listed in a points.csv, in row order "
             "(overrides positional indices)",
    )
    args = parser.parse_args()
    if args.from_points is not None:
        with open(args.from_points) as handle:
            args.indices = [
                int(row["sobol_index"]) for row in csv.DictReader(handle)
            ]
    elif not args.indices:
        args.indices = list(DEFAULT_INDICES)
    return args


def main():
    args = parse_args()
    equil_steps = rp.EQUIL_STEPS if args.parent else EQUIL_STEPS
    prod_steps = rp.PROD_STEPS if args.parent else PROD_STEPS
    args.out.mkdir(parents=True, exist_ok=True)
    names = parent.parameter_names()
    points = parent.sobol_points(parent.PROTEIN_ID)

    for index in args.indices:
        if not 0 <= index < parent.N_SAMPLES:
            raise SystemExit(
                f"sample index {index} outside 0..{parent.N_SAMPLES - 1}"
            )

    comparison = []
    for index in args.indices:
        lam_by_three = {
            name.split()[1]: float(value)
            for name, value in zip(names, points[index])
        }
        rg, cached = run_sample(
            index, lam_by_three, args.out, equil_steps, prod_steps
        )
        frames_per_block = int(1000 / (REPORT_INTERVAL * rp.DT))
        n_blocks = len(rg) // frames_per_block
        means = rg[: n_blocks * frames_per_block].reshape(n_blocks, frames_per_block).mean(axis=1)
        mean, sem = means.mean(), means.std(ddof=1) / np.sqrt(n_blocks)
        reference_file = parent.OUT / f"vec_{index:03d}" / "rg.txt"
        reference_mean = float(np.loadtxt(reference_file).mean()) if reference_file.is_file() else float("nan")
        comparison.append(
            {
                "index": index,
                "rg_mean_nm": float(mean),
                "rg_sem_nm": float(sem),
                "n_blocks": int(n_blocks),
                "parent_1_16_mean_nm": reference_mean,
                "difference_nm": float(mean - reference_mean),
            }
        )
        print(
            f"vec_{index:03d}: friction 0.01 -> {mean:.4f} +- {sem:.4f} nm "
            f"({n_blocks} blocks) | parent 1.16 -> {reference_mean:.4f} nm "
            f"| difference {mean - reference_mean:+.4f} nm",
            flush=True,
        )

    (args.out / "comparison.json").write_text(
        json.dumps(
            {
                "friction_ps": rp.FRICTION_COEFF,
                "parent_friction_ps": 1.16,
                "protocol": "parent" if args.parent else "validation",
                "equil_ns": equil_steps * rp.DT * 0.5 / 1000,
                "production_ns": prod_steps * rp.DT / 1000,
                "samples": comparison,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"comparison written to {args.out / 'comparison.json'}", flush=True)


if __name__ == "__main__":
    main()

