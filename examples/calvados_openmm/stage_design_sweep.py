"""Stage Sobol designs, configs and Slurm jobs for the proteins in campaign.yaml."""

import sys

import numpy as np

from examples.calvados_openmm import run_pilot_openmm as rp
from examples.calvados_openmm import run_protein_campaign as campaign
from examples.calvados_openmm.sample_points import parameter_names, sobol_points
from examples.calvados_openmm.utils import (
    EXAMPLE_DIR,
    copy_config,
    md_output_dir,
    md_protocol,
    setting,
)

PROTEINS = setting("campaign", "proteins")
N_SAMPLES = setting("campaign", "n_samples")
EQUIL_STEPS = setting("campaign", "md", "equil_steps")
DT = setting("campaign", "md", "dt_ps")
if not PROTEINS:
    raise SystemExit(
        "config/campaign.yaml: campaign.proteins is empty; list the "
        "proteins to sweep"
    )


def write_job(out_dir, protein_id, n_residues):
    """Render a Slurm array script once per campaign."""
    job = out_dir / "job.sh"
    # Preserve historical scripts that still invoke the retired MD entry point.
    if job.is_file() and "calvados_openmm.run_design_sweep" in job.read_text():
        job = out_dir / "sweep_job.sh"
    if job.is_file():
        print(f"{protein_id}: {job.name} already staged, left untouched")
        return
    walltime = next(
        tier for limit, tier in setting("campaign", "time_tier_limits")
        if n_residues < limit
    )
    slurm = setting("campaign", "slurm")
    # Use the template to define the SBATCH headers and then use protein_job.sh
    template = (EXAMPLE_DIR / "sweep_job.sh.in").read_text()
    job.write_text(
        template.format(
            protein=protein_id, lower=protein_id.lower(), walltime=walltime, **slurm
        )
    )
    job.chmod(0o755)


def stage():
    """Validate every protein and stage design + job.sh + config copy."""
    names = parameter_names()
    total_steps = 0
    for protein_id in PROTEINS:
        # Get the number of residues and MD protocol.
        n_res = len(rp.protein_record(protein_id)[0])
        production, interval = md_protocol(n_res)
        total_steps += N_SAMPLES * production

        out_dir = md_output_dir(protein_id, None)
        out_dir.mkdir(parents=True, exist_ok=True)
        if copy_config(out_dir / "config"):
            print(f"{protein_id}: config copied to {out_dir / 'config'}")

        # Get the design sobol points for running CALVADOS simulations
        points = sobol_points(protein_id, N_SAMPLES)
        # Check if the residues not in the sequence are pinned.
        campaign.check_pinned_columns(points, names, protein_id)

        # Store the design points in sobol_points.txt
        design = out_dir / "sobol_points.txt"
        if design.is_file():
            existing = np.loadtxt(design, ndmin=2)
            if existing.shape != points.shape or not np.allclose(
                existing, points, rtol=0, atol=5e-7 + 1e-12
            ):
                raise SystemExit(f"{protein_id}: design mismatch at {design}")
        else:
            np.savetxt(design, points, fmt="%.6f")

        write_job(out_dir, protein_id, n_residues=n_res)

        print(
            f"  {protein_id}: N={n_res}, N_save={interval} steps "
            f"(frames every {interval * DT:.0f} ps), production "
            f"{production} steps = {production * DT / 1000:.1f} ns"
        )
    print(
        f"staged {len(PROTEINS)} proteins x {N_SAMPLES} points; total "
        f"production {total_steps} steps "
        f"(equilibration adds {EQUIL_STEPS} steps each)"
    )


if __name__ == "__main__":
    if sys.argv[1:]:
        raise SystemExit(
            "stage_design_sweep takes no arguments. Use run_protein_campaign for MD."
        )
    stage()
