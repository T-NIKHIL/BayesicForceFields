#!/bin/bash
#SBATCH --job-name=prot_sobol
#SBATCH --time=1:30:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mail-type=FAIL

# One array task = one Sobol sample of one protein's campaign, via
# run_protein_campaign.py. Configure through environment variables:
#
#   PROTEIN     c2_rg.csv id, e.g. Hst52            (required)
#   OUT_DIR     campaign directory                  (default: <repo>/examples/calvados_openmm/<protein lc>/campaign_<protein lc>)
#   N_SAMPLES   Sobol size                          (default 512)
#   PROTOCOL    validation | parent                 (default validation)
#   CONCURRENT  sbatch throttle, %N                 (default 50)
#
# Submit (from the repo root on the login node):
#   PROTEIN=Hst52 sbatch --array=1-512%50 protein_job.sh
#
# Chain behavior per the Aurum agent rules: a task whose rg.txt exists
# exits immediately; a finished task writes NO_RESUBMIT; an unfinished
# task resubmits itself once (rg.txt caching makes completed work
# permanent). Stop the chain: touch "$OUT_DIR"/vec_*/NO_RESUBMIT

set -euo pipefail

PROTEIN="${PROTEIN:?set PROTEIN, e.g. PROTEIN=Hst52 sbatch ...}"
REPO="$HOME/BayesicForceFields"
CALVADOS_OPENMM="$REPO/examples/calvados_openmm"
OUT_DIR="${OUT_DIR:-$CALVADOS_OPENMM/$(echo "$PROTEIN" | tr '[:upper:]' '[:lower:]')/campaign_$(echo "$PROTEIN" | tr '[:upper:]' '[:lower:]')}"
N_SAMPLES="${N_SAMPLES:-512}"
PROTOCOL="${PROTOCOL:-validation}"
CONCURRENT="${CONCURRENT:-50}"

SAMPLE_INDEX=$((SLURM_ARRAY_TASK_ID - 1))
SAMPLE_DIR="$OUT_DIR/vec_$(printf '%03d' "$SAMPLE_INDEX")"

if [ -f "$SAMPLE_DIR/rg.txt" ]; then
    mkdir -p "$SAMPLE_DIR"
    touch "$SAMPLE_DIR/NO_RESUBMIT"
    echo "${PROTEIN} vec_${SAMPLE_INDEX}: already complete, nothing to do"
    exit 0
fi
mkdir -p "$SAMPLE_DIR"

# User-managed environment (openmm 8.6.x + numpy/pandas/scipy/MDAnalysis).
source "$HOME/miniforge/bin/activate" "$HOME/envs/bff"
cd "$REPO"
export PYTHONPATH="$REPO"
export OPENMM_CPU_THREADS="$SLURM_CPUS_PER_TASK"

echo "${PROTEIN} vec_${SAMPLE_INDEX}: job $SLURM_JOB_ID on $(hostname), platform probe:"
# Probe only; never fatal. Platform selection happens inside
# run_pilot_openmm (CUDA -> OpenCL -> CPU preference).
python - <<'PY' || true
import openmm as mm
for i in range(mm.Platform.getNumPlatforms()):
    print(f"  {mm.Platform.getPlatform(i).getName()}")
PY

python -m examples.calvados_openmm.run_protein_campaign \
    --protein "$PROTEIN" --out "$OUT_DIR" \
    --n-samples "$N_SAMPLES" --protocol "$PROTOCOL" \
    "$SAMPLE_INDEX"

if [ -f "$SAMPLE_DIR/rg.txt" ]; then
    touch "$SAMPLE_DIR/NO_RESUBMIT"
    echo "${PROTEIN} vec_${SAMPLE_INDEX}: complete"
else
    echo "${PROTEIN} vec_${SAMPLE_INDEX}: incomplete - resubmitting"
fi

# Resubmit-on-exit while the sample is unfinished; NO_RESUBMIT stops it.
trap 'if [ -f "$SAMPLE_DIR/rg.txt" ]; then
        touch "$SAMPLE_DIR/NO_RESUBMIT"
      elif [ ! -f "$SAMPLE_DIR/NO_RESUBMIT" ]; then
        sbatch --array="$SLURM_ARRAY_TASK_ID" --export=PROTEIN="$PROTEIN",OUT_DIR="$OUT_DIR",N_SAMPLES="$N_SAMPLES",PROTOCOL="$PROTOCOL",CONCURRENT="$CONCURRENT" "$CALVADOS_OPENMM/protein_job.sh" >/dev/null 2>&1 || true
      fi' EXIT
