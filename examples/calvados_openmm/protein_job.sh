#!/bin/bash
#SBATCH --job-name=CALVADOS
#SBATCH --time=2:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mail-type=FAIL

# One array task = one Sobol sample of the campaign defined by the
# campaign: section of settings.yaml (campaign.protein, campaign.name,
# campaign.points_csv). settings.yaml is the driver: edit it to retarget,
# then submit; this script only maps the Slurm array task id to the
# sample index. A complete sample has rg.txt AND its archived trajectory
# (protein lc.dcd, written by run_sample before rg.txt).
#
# Submit (from the repo root on the login node):
#   sbatch --array=1-64%20 protein_job.sh
#
# Chain behavior per the Aurum agent rules: a task whose sample is
# complete exits immediately; a finished task writes NO_RESUBMIT; an
# unfinished task resubmits itself once (rg.txt caching makes completed
# work permanent). Stop the chain: touch "$OUT_DIR"/vec_*/NO_RESUBMIT

set -euo pipefail

REPO="$HOME/BayesicForceFields"
CALVADOS_OPENMM="$REPO/examples/calvados_openmm"
SAMPLE_INDEX=$((SLURM_ARRAY_TASK_ID - 1))

# User-managed environment (openmm 8.6.x + numpy/pandas/scipy/MDAnalysis).
source "$HOME/miniforge/bin/activate" "$HOME/envs/bff"
cd "$REPO"
export PYTHONPATH="$REPO"
export OPENMM_CPU_THREADS="$SLURM_CPUS_PER_TASK"

# The campaign directory comes from settings.yaml (the single source).
OUT_DIR="$(python -c \
    'from examples.calvados_openmm.utils import campaign_dir; print(campaign_dir())')"
SAMPLE_DIR="$OUT_DIR/vec_$(printf '%03d' "$SAMPLE_INDEX")"

complete() { [ -f "$SAMPLE_DIR/rg.txt" ] && ls "$SAMPLE_DIR"/*.dcd >/dev/null 2>&1; }

# A complete sample (rg.txt + archived trajectory) must not be rerun.
if complete; then
    mkdir -p "$SAMPLE_DIR"
    touch "$SAMPLE_DIR/NO_RESUBMIT"
    echo "vec_${SAMPLE_INDEX}: already complete, nothing to do"
    exit 0
fi
# If it does not exist then make a new one.
mkdir -p "$SAMPLE_DIR"

echo "vec_${SAMPLE_INDEX}: job $SLURM_JOB_ID on $(hostname), platform probe:"
# Probe only; never fatal. Platform selection happens inside
# run_pilot_openmm (CUDA -> OpenCL -> CPU preference).
python - <<'PY' || true
import openmm as mm
for i in range(mm.Platform.getNumPlatforms()):
    print(f"  {mm.Platform.getPlatform(i).getName()}")
PY

python -m examples.calvados_openmm.run_protein_campaign "$SAMPLE_INDEX"

# Create a NO_RESUBMIT file if the sample is complete (rg.txt + trajectory).
if complete; then
    touch "$SAMPLE_DIR/NO_RESUBMIT"
    echo "vec_${SAMPLE_INDEX}: complete"
# Else resubmit the job.
else
    echo "vec_${SAMPLE_INDEX}: incomplete - resubmitting"
fi

# Resubmit-on-exit while the sample is unfinished; NO_RESUBMIT stops it.
trap 'if complete; then
        touch "$SAMPLE_DIR/NO_RESUBMIT"
      elif [ ! -f "$SAMPLE_DIR/NO_RESUBMIT" ]; then
        sbatch --array="$SLURM_ARRAY_TASK_ID" "$CALVADOS_OPENMM/protein_job.sh" >/dev/null 2>&1 || true
      fi' EXIT
