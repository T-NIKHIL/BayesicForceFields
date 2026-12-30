"""Run one protein's staged Sobol design or the rows in campaign.points_csv.

    python -m examples.calvados_openmm.run_protein_campaign Hst5 0 1

This runs the first two rows. Omit the indices to run every pending sample.
"""

import csv
import io
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import pandas as pd

from examples.calvados.fetch_data import RAW, verified_bytes
from examples.calvados_openmm import run_pilot_openmm as rp
from examples.calvados_openmm.sample_points import parameter_names
from examples.calvados_openmm.utils import (
    copy_config,
    md_output_dir,
    md_protocol,
    setting,
)

HERE = Path(__file__).resolve().parent

SEED = setting("campaign", "md", "seed")  # seed = SEED + sample index

DT = setting("campaign", "md", "dt_ps")  # Equilibration uses DT/2.
EQUIL_STEPS = setting("campaign", "md", "equil_steps")

CHECKPOINT_INTERVAL = setting("campaign", "md", "checkpoint_interval")
PROGRESS_INTERVAL = setting("campaign", "md", "progress_interval")


def set_lambda_in_particle_records(lam_by_three, protein_id):
    """Apply each sampled λ to its residue, including terminal beads."""
    records, sequence = rp.particle_records(protein_id=protein_id)
    one_to_three = rp.residue_codes()
    for record in records:
        record["lambda"] = lam_by_three[one_to_three[record["base"]]]
    return records, sequence


def run_simulation(
    index,
    lam_by_three,
    protein_id,
    out_dir,
    equil_steps,
    prod_steps,
    report_interval,
):
    """Run or resume one sample and archive its trajectory before writing Rg."""
    pdb_name = f"{protein_id.lower()}.pdb"
    prefix = f"{out_dir.name}_vec{index:03d}"
    sample_dir = out_dir / f"vec_{index:03d}"
    sample_dir.mkdir(parents=True, exist_ok=True)
    rg_file = sample_dir / "rg.txt"
    if rg_file.is_file():
        rg = np.loadtxt(rg_file)
        return rg, None  # None seconds marks a cache hit

    started = time.monotonic()
    scratch = Path(os.environ.get("SCRATCH") or os.environ.get("TMPDIR") or sample_dir)
    scratch.mkdir(parents=True, exist_ok=True)

    temp, ionic, _ = rp.protein_conditions(rp.protein_record(protein_id))
    particle_records, sequence = set_lambda_in_particle_records(
        lam_by_three, protein_id
    )
    kappa, lB, RT = rp.debye(temp, ionic)

    system, box = rp.simulation_box(particle_records)
    rp.add_pair_force(system, particle_records, kappa, lB, RT)
    positions = rp.input_positions(particle_records)
    rp.write_pdb(sample_dir / pdb_name, particle_records, positions, box, protein_id)
    topology = rp.build_topology(particle_records, sequence)

    integrator = mm.LangevinMiddleIntegrator(
        temp * unit.kelvin, setting("campaign", "md", "friction_ps"), DT * 0.5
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
    dcd_path = scratch / f"{prefix}.dcd"
    simulation.reporters.append(
        app.DCDReporter(str(dcd_path), report_interval, append=resumed)
    )
    simulation.reporters.append(
        app.CheckpointReporter(str(checkpoint), CHECKPOINT_INTERVAL)
    )
    remaining = max(equil_steps + prod_steps - simulation.currentStep, 0)
    # A completed trajectory may still need archiving and Rg analysis.
    if resumed and (sample_dir / "final_state.xml").is_file() and not rg_file.is_file():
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
        print(
            f"  vec_{index:03d} {step}/{prod_steps} steps, "
            f"potential {energy.value_in_unit(unit.kilojoule_per_mole):8.2f}"
            " kJ/mol",
            flush=True,
        )
    simulation.saveState(str(sample_dir / "final_state.xml"))

    # Archive first. A partial copy must never leave the rg.txt completion marker.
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
    return rg, time.monotonic() - started


def build_dataset(points, names, protein_id, out_dir, record, prod_steps, interval):
    """Refresh the manifest and write the dataset once every sample has Rg."""
    from bff.qoi.dataset import QoIDataset

    rows = []
    for index in range(len(points)):
        sample_id = f"vec_{index:03d}"
        rg_file = out_dir / sample_id / "rg.txt"
        if rg_file.is_file():
            rg = np.loadtxt(rg_file)
            rows.append((sample_id, rg.mean(), rg.std()))

    manifest = pd.DataFrame(rows, columns=["sample_id", "rg_mean_nm", "rg_std_nm"])
    manifest.to_csv(out_dir / "manifest.csv", index=False)
    if len(rows) < len(points):
        print(f"dataset deferred: {len(rows)}/{len(points)} samples complete")
        return

    _, exp_rg, exp_err, _, temperature, ionic, ph = record
    dataset = QoIDataset(
        name=f"rg_{protein_id.lower()}",
        X=points,
        y=manifest[["rg_mean_nm"]].to_numpy(),
        y_ref=np.array([exp_rg]),
        parameter_names=names,
        sample_ids=tuple(manifest["sample_id"]),
        metadata={
            "protein": protein_id,
            "temperature_k": temperature,
            "ionic_m": ionic,
            "ph": ph,
            "equilibration_ns": EQUIL_STEPS * DT * 0.5 / 1000,
            "production_ns": prod_steps * DT / 1000,
            "report_interval_steps": interval,
            "sobol_seed": setting("campaign", "sobol", "seed"),
            "n_samples": len(points),
            "engine": "openmm",
            "protocol": (
                f"equil {EQUIL_STEPS} steps at dt {DT * 0.5:g} ps, "
                f"production {prod_steps} steps at dt {DT:g} ps, "
                f"frames every {interval} steps"
            ),
            "experimental_rg_nm": exp_rg,
            "experimental_rg_err_nm": exp_err,
            "qoi": "mass-weighted Rg, mean over simulation frames, wrap-safe",
        },
    )
    path = out_dir / f"rg_{protein_id.lower()}.pt"
    dataset.write(str(path))
    print(f"QoI dataset: {path}", flush=True)


def check_pinned_columns(points, names, protein_id, tolerance=1e-9):
    """Check absent residues against their own optimized λ at source precision."""
    residues = pd.read_csv(io.BytesIO(verified_bytes(RAW / "residues.csv")))
    one_to_three = dict(zip(residues["one"], residues["three"]))
    # optimized residues
    optimized = dict(zip(residues["three"], residues["lambdas"].astype(float)))
    sequence, _, _ = rp.type_sequence(protein_id)
    present = {one_to_three[one] for one in set(sequence)}
    for position, name in enumerate(names):
        three = name.split()[1]
        # If resname in sequence pass
        if three in present:
            continue
        # Else if absent then it must be pinned so performing a check.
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


def run_campaign(protein_id, indices=(), *, sweep=False):
    """Load the selected rows, run MD and assemble the Rg dataset."""
    points_csv = None if sweep else setting("campaign", "points_csv")
    out_dir = md_output_dir(protein_id, points_csv)
    names = parameter_names()
    if points_csv is None:
        design = out_dir / "sobol_points.txt"
        if not design.is_file():
            raise SystemExit(
                f"run_protein_campaign: {protein_id} missing {design}. "
                "Run stage_design_sweep first."
            )
        points = np.loadtxt(design, ndmin=2)
        if not len(points) or points.shape[1] != len(names):
            raise SystemExit(f"{design}: expected rows of {len(names)} λ values")
        tolerance = 5e-7 + 1e-12  # Staged designs have six decimal places.
    else:
        # Explicit lambda rows: the CSV columns are in GP order,
        # including the pinned absent residues.
        with (HERE / points_csv).open() as handle:
            point_records = list(csv.DictReader(handle))
        if not point_records:
            raise SystemExit(f"{points_csv} has no data rows")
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
    check_pinned_columns(points, names, protein_id, tolerance=tolerance)

    out_dir.mkdir(parents=True, exist_ok=True)
    if copy_config(out_dir / "config"):
        print(f"config copied to {out_dir / 'config'}", flush=True)
    compare_to = None if sweep else setting("campaign", "compare_to")
    if compare_to is not None:
        compare_to = HERE / compare_to
    record = rp.protein_record(protein_id)
    prod_steps, report_interval = md_protocol(len(record[0]))
    indices = indices or range(len(points))
    for index in indices:
        if not 0 <= index < len(points):
            raise SystemExit(
                f"{protein_id}: sample index {index} outside 0..{len(points) - 1}"
            )

    frames_per_block = max(1, int(1000 / (report_interval * DT)))
    comparison = []
    for index in indices:
        lam_by_three = {
            name.split()[1]: float(value)
            for name, value in zip(names, points[index])
        }

        rg, seconds = run_simulation(
            index,
            lam_by_three,
            protein_id,
            out_dir,
            EQUIL_STEPS,
            prod_steps,
            report_interval=report_interval,
        )

        result = "nm (cached)" if seconds is None else (
            f"+- {rg.std():.4f} nm ({seconds:.0f} s)"
        )
        print(f"{protein_id} vec_{index:03d}: Rg {rg.mean():.4f} {result}", flush=True)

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
        report = {
            "friction_ps": setting("campaign", "md", "friction_ps"),
            "reference_campaign": str(compare_to),
            "equil_ns": EQUIL_STEPS * DT * 0.5 / 1000,
            "production_ns": prod_steps * DT / 1000,
            "samples": comparison,
        }
        path = out_dir / "comparison.json"
        path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"comparison written to {path}", flush=True)

    build_dataset(
        points, names, protein_id, out_dir, record, prod_steps, report_interval
    )


def main(argv=None):
    """Accept a protein ID and optional sample indices."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="run_protein_campaign",
        description="Run or resume MD for a staged Sobol design or CSV.",
    )
    parser.add_argument(
        "protein",
        help="c2_rg.csv id; its design lives in <lc>/campaign_<lc>",
    )
    parser.add_argument(
        "indices", nargs="*", type=int,
        help="sample indices to run (default: every pending sample)",
    )
    args = parser.parse_args(argv)
    run_campaign(args.protein, args.indices, sweep=os.getenv("CALVADOS_SWEEP") == "1")


if __name__ == "__main__":
    main()
