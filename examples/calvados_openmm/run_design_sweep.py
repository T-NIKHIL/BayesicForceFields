"""One Sobol design per CALVADOS2 training protein, run like the campaign.

config/ensemble.yaml lists the 50 training proteins in upstream order
(examples/calvados/M1_24_analysis_scripts/train_set_idp_composition.csv;
CTD2 is excluded because ctd2/campaign_ctd2 covers it). For each protein
this script reproduces the ctd2/campaign_ctd2 pattern at the upstream
M1_24 simulation protocol, verified against the pinned simulate.py
(KULL-Centre/papers @ 85979b1, optimization/code/simulate.py lines
60-61 and 94-112):

- <protein lc>/campaign_<lc>/   the campaign.name null-fallback layout
- 32-point Sobol design over the residues present in the sequence
  (absent residues pinned at the optimized M1_24 lambdas), seed-2026
  sequence rows 0..31, checked by check_pinned_columns
- equilibration 10000 steps at dt 0.005 ps (50 ps, upstream-exact -
  NOT the 50 ns of md.equil_steps), discarded
- production 600*N_save steps at dt 0.01 ps with frames every N_save
  steps (exactly 600 frames, 30-370 ps spacing), where
  N_save = 3000 if N < 100 else ceil(3e-4*N^2)*1000
- seed rule of the campaign: md.seed + design-point index
- rg.txt + <protein lc>.dcd per vec_NNN, manifest.csv, and the
  per-protein QoIDataset rg_<lc>.pt (y_ref = experimental Rg) once all
  32 samples are complete

Two modes; the bare command line is the only input (no argparse):

    python -m examples.calvados_openmm.run_design_sweep
        stage only: validate every protein id, generate and verify the
        designs, write sobol_points.txt + job.sh + the config/ provenance
        copy, and print the per-protein protocol table. Runs no MD and
        never overwrites an existing design or job.sh (delete to restage).

    python -m examples.calvados_openmm.run_design_sweep Hst5 0
    python -m examples.calvados_openmm.run_design_sweep Hst5 0 1 2
    python -m examples.calvados_openmm.run_design_sweep Hst5
        run the given design points of one protein (a bare protein runs
        every pending point, for local catch-up). One point per array
        task on Aurum: job.sh maps SLURM_ARRAY_TASK_ID - 1 to the index.
"""

import sys
import time

import numpy as np
import pandas as pd

from examples.calvados_openmm import run_pilot_openmm as rp
from examples.calvados_openmm import run_protein_campaign as campaign
from examples.calvados_openmm.sample_points import parameter_names, sobol_points
from examples.calvados_openmm.utils import EXAMPLE_DIR, copy_config, setting

PROTEINS = setting("ensemble", "proteins")
N_SAMPLES = setting("ensemble", "n_samples")
EQUIL_STEPS = setting("ensemble", "equil_steps")
N_SAVE_SMALL = setting("ensemble", "n_save_small")
N_SAVE_COEFF = setting("ensemble", "n_save_coeff")
FRAMES = setting("ensemble", "frames_per_sample")
DT = setting("md", "dt_ps")


def n_save(n_residues):
    """Upstream frame interval in production steps (30-370 ps by length)."""
    if n_residues < 100:
        return N_SAVE_SMALL
    return int(np.ceil(N_SAVE_COEFF * n_residues**2)) * 1000


def ensemble_dir(protein_id):
    """<lc>/campaign_<lc> under the example directory.

    The campaign.name null-fallback rule of utils.campaign_dir(), applied
    to every sweep protein; config/campaign.yaml itself stays pointed at
    the CTD2 campaign. The unique campaign_<lc> name also makes
    run_sample's scratch prefix unique per protein on shared nodes.
    """
    lower = protein_id.lower()
    return EXAMPLE_DIR / lower / f"campaign_{lower}"


def write_job(out_dir, protein_id, n_residues):
    """The per-protein array template, baked and never overwritten.

    Mirrors protein_job.sh (rg.txt + trajectory completion, NO_RESUBMIT
    self-resubmission) with the protein, wall-time tier and campaign
    directory baked in. --output keeps the slurm logs inside the
    campaign directory: the CTD2 array littered the example root with
    64 slurm-*.out files. The relative --output path resolves against
    the submission directory, so submit from the repository root (the
    submitter script does).
    """
    job = out_dir / "job.sh"
    if job.is_file():
        print(f"{protein_id}: job.sh already staged, left untouched")
        return
    walltime = next(
        tier for limit, tier in setting("ensemble", "time_tier_limits")
        if n_residues < limit
    )
    slurm = setting("ensemble", "slurm")
    lower = protein_id.lower()
    campaign_ref = f"$CALVADOS_OPENMM/{lower}/campaign_{lower}"
    text = f"""#!/bin/bash
#SBATCH --job-name=sweep_{lower}
#SBATCH --time={walltime}
#SBATCH --mem={slurm["memory"]}
#SBATCH --cpus-per-task={slurm["cpus"]}
#SBATCH --gres=gpu:{slurm["gpus"]}
#SBATCH --mail-type=FAIL
#SBATCH --output=examples/calvados_openmm/{lower}/campaign_{lower}/slurm-%A_%a.out

# One array task = one design point of the {N_SAMPLES}-point Sobol design
# of {protein_id} (config/ensemble.yaml). A complete sample has rg.txt
# AND its archived trajectory ({lower}.dcd, written before rg.txt).
#
# Submit from the repository root (the relative --output path needs it):
#   sbatch --array=1-{N_SAMPLES}%20 {campaign_ref}/job.sh
#
# Chain behavior per the Aurum agent rules: a complete task exits
# immediately and writes NO_RESUBMIT; an unfinished task resubmits
# itself once. Stop the chain: touch {campaign_ref}/vec_*/NO_RESUBMIT

set -euo pipefail

REPO="$HOME/BayesicForceFields"
CALVADOS_OPENMM="$REPO/examples/calvados_openmm"
SAMPLE_INDEX=$((SLURM_ARRAY_TASK_ID - 1))
SAMPLE_DIR={campaign_ref}/vec_$(printf '%03d' "$SAMPLE_INDEX")

source "$HOME/miniforge/bin/activate" "$HOME/envs/bff"
cd "$REPO"
export PYTHONPATH="$REPO"
export OPENMM_CPU_THREADS="$SLURM_CPUS_PER_TASK"

complete() {{ [ -f "$SAMPLE_DIR/rg.txt" ] && ls "$SAMPLE_DIR"/*.dcd >/dev/null 2>&1; }}

if complete; then
    mkdir -p "$SAMPLE_DIR"
    touch "$SAMPLE_DIR/NO_RESUBMIT"
    echo "vec_${{SAMPLE_INDEX}}: already complete, nothing to do"
    exit 0
fi
mkdir -p "$SAMPLE_DIR"

echo "vec_${{SAMPLE_INDEX}}: job $SLURM_JOB_ID on $(hostname), platform probe:"
python - <<'PY' || true
import openmm as mm
for i in range(mm.Platform.getNumPlatforms()):
    print(f"  {{mm.Platform.getPlatform(i).getName()}}")
PY

python -m examples.calvados_openmm.run_design_sweep {protein_id} "$SAMPLE_INDEX"

if complete; then
    touch "$SAMPLE_DIR/NO_RESUBMIT"
    echo "vec_${{SAMPLE_INDEX}}: complete"
else
    echo "vec_${{SAMPLE_INDEX}}: incomplete - resubmitting"
fi

trap 'if complete; then
        touch "$SAMPLE_DIR/NO_RESUBMIT"
      elif [ ! -f "$SAMPLE_DIR/NO_RESUBMIT" ]; then
        sbatch --array="$SLURM_ARRAY_TASK_ID" \\
            {campaign_ref}/job.sh >/dev/null 2>&1 || true
      fi' EXIT
"""
    job.write_text(text)
    job.chmod(0o755)


def stage():
    """Validate every protein and stage design + job.sh + config copy."""
    names = parameter_names()
    total_steps = 0
    for protein_id in PROTEINS:
        # rp.protein_record raises with a case-corrected suggestion on
        # an unknown id; every access site of the protocol below needs
        # the row anyway.
        record = rp.protein_record(protein_id)
        n_res = len(record[0])
        interval = n_save(n_res)
        production = FRAMES * interval
        total_steps += production

        out_dir = ensemble_dir(protein_id)
        out_dir.mkdir(parents=True, exist_ok=True)
        if copy_config(out_dir / "config"):
            print(f"{protein_id}: config copied to {out_dir / 'config'}")

        points = sobol_points(protein_id, N_SAMPLES)
        campaign.check_pinned_columns(points, names, protein_id, tolerance=1e-9)
        design_file = out_dir / "sobol_points.txt"
        if design_file.is_file():
            existing = np.loadtxt(design_file)
            if existing.shape != points.shape or not np.allclose(
                existing, points, atol=5e-7
            ):
                raise SystemExit(
                    f"run_design_sweep: {design_file} disagrees with the "
                    "regenerated design; the staged design is stale or "
                    "sobol.seed moved - do not overwrite run data, ask "
                    "the user"
                )
            print(f"{protein_id}: staged design verified (N={n_res})")
        else:
            np.savetxt(design_file, points, fmt="%.6f")
            print(f"{protein_id}: design staged (N={n_res})")
        write_job(out_dir, protein_id, n_residues=n_res)

        print(
            f"  {protein_id}: N={n_res}, N_save={interval} steps "
            f"(frames every {interval * DT:.0f} ps), production "
            f"{production} steps = {production * DT / 1000:.1f} ns"
        )
    print(
        f"staged {len(PROTEINS)} proteins x {N_SAMPLES} points; total "
        f"production {total_steps:.3g} steps "
        f"(equilibration adds {EQUIL_STEPS} steps each)"
    )


def update_manifest(out_dir):
    """Per-sample Rg means/stds over the completed vec dirs."""
    rows = []
    for vec_dir in sorted(out_dir.glob("vec_*")):
        rg_file = vec_dir / "rg.txt"
        if rg_file.is_file():
            rg = np.loadtxt(rg_file)
            rows.append(
                {
                    "sample_id": vec_dir.name,
                    "rg_mean_nm": float(rg.mean()),
                    "rg_std_nm": float(rg.std()),
                }
            )
    pd.DataFrame(rows).to_csv(out_dir / "manifest.csv", index=False)


def build_dataset(points, names, protein_id, out_dir):
    """The per-protein QoIDataset once every design point is complete.

    The sweep's own metadata: upstream M1_24 protocol lengths (the
    campaign builder's metadata records the CTD2 campaign constants
    instead).
    """
    from bff.qoi.dataset import QoIDataset

    rows = []
    for index in range(len(points)):
        rg_file = out_dir / f"vec_{index:03d}" / "rg.txt"
        if not rg_file.is_file():
            print(
                f"dataset deferred: {len(rows)}/{len(points)} samples "
                "complete",
                flush=True,
            )
            return
        rows.append(np.loadtxt(rg_file).mean())
    means = np.asarray(rows)
    record = rp.protein_record(protein_id)
    interval = n_save(len(record[0]))
    production = FRAMES * interval
    dataset = QoIDataset(
        name=f"rg_{protein_id.lower()}",
        X=points,
        y=means[:, None],
        y_ref=np.array([record[1]]),
        parameter_names=names,
        sample_ids=tuple(f"vec_{i:03d}" for i in range(len(points))),
        metadata={
            "protein": protein_id,
            "temperature_k": record[-3],
            "ionic_m": record[-2],
            "ph": record[-1],
            "equilibration_ns": EQUIL_STEPS * DT * 0.5 / 1000,
            "production_ns": production * DT / 1000,
            "report_interval_steps": interval,
            "sobol_seed": setting("sobol", "seed"),
            "n_samples": N_SAMPLES,
            "engine": "openmm",
            "protocol": (
                "upstream M1_24 length-scaled: equil 10000 steps at "
                "dt 0.005 ps, production 600*N_save at dt 0.01 ps "
                "(simulate.py @ 85979b1b4123b6b5391b617d16551969eda9f56e)"
            ),
            "experimental_rg_nm": record[1],
            "experimental_rg_err_nm": record[2],
            "qoi": "mass-weighted Rg, mean over simulation frames, wrap-safe",
        },
    )
    dataset.write(str(out_dir / f"rg_{protein_id.lower()}.pt"))
    print(f"QoI dataset: {out_dir / f'rg_{protein_id.lower()}.pt'}", flush=True)


def run_points(protein_id, indices):
    """Run the given design points of one protein through run_sample."""
    out_dir = ensemble_dir(protein_id)
    design_file = out_dir / "sobol_points.txt"
    if not design_file.is_file():
        raise SystemExit(
            f"run_design_sweep: {design_file} is missing; stage the "
            "designs first (run this module without arguments)"
        )
    points = np.loadtxt(design_file)
    names = parameter_names()
    # sobol_points.txt is written with 6 decimals: half of that rounding
    # unit, not the in-memory exactness of staging.
    campaign.check_pinned_columns(points, names, protein_id, tolerance=5e-7 + 1e-12)

    record = rp.protein_record(protein_id)
    interval = n_save(len(record[0]))
    production = FRAMES * interval

    for index in indices:
        if not 0 <= index < len(points):
            raise SystemExit(
                f"run_design_sweep: sample index {index} outside "
                f"0..{len(points) - 1} for {protein_id}"
            )
        lam_by_three = {
            name.split()[1]: float(value)
            for name, value in zip(names, points[index])
        }
        rg, cached_seconds = campaign.run_sample(
            index,
            lam_by_three,
            protein_id,
            out_dir,
            EQUIL_STEPS,
            production,
            report_interval=interval,
        )
        if cached_seconds is None:
            print(
                f"{protein_id} vec_{index:03d}: Rg {rg.mean():.4f} nm "
                "(cached)",
                flush=True,
            )
        else:
            seconds = time.time() - cached_seconds
            print(
                f"{protein_id} vec_{index:03d}: Rg {rg.mean():.4f} +- "
                f"{rg.std():.4f} nm ({seconds:.0f} s)",
                flush=True,
            )

    update_manifest(out_dir)
    if 0 in indices or all(
        (out_dir / f"vec_{i:03d}" / "rg.txt").is_file() for i in range(len(points))
    ):
        build_dataset(points, names, protein_id, out_dir)


def main():
    if not sys.argv[1:]:
        stage()
        return
    protein_id = sys.argv[1]
    try:
        indices = [int(token) for token in sys.argv[2:]]
    except ValueError:
        raise SystemExit(
            f"run_design_sweep: sample indices must be integers, got "
            f"{sys.argv[2:]!r}"
        )
    run_points(protein_id, indices or list(range(N_SAMPLES)))


if __name__ == "__main__":
    main()
