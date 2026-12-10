#!/bin/bash
#SBATCH --job-name=ctd2_al20
#SBATCH --time=1:30:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mail-type=FAIL

# One array task = one of the 20 region-guided vectors selected by
# sample_new_points.py --mode select (points.csv, selection order = task
# id): rerun at the corrected friction 0.01 with the PARENT campaign
# protocol (50 ns equilibration + 500 ns production).
#
# Chain behavior (per the Aurum agent rules):
# - a task whose rg.txt already exists exits immediately (NO_RESUBMIT)
# - a task that finishes writes NO_RESUBMIT
# - a task that exits without rg.txt (timeout, node failure) resubmits
#   itself once; the fresh attempt starts MD from scratch (the OpenMM
#   checkpoint lives on node-local $SCRATCH, which does not survive to
#   the next job id), but rg.txt caching makes completed work permanent
#
# Submit from the login node:
#   cd ~/BayesicForceFields/examples/calvados_openmm
#   sbatch --array=1-20%10 ctd2/campaign_ctd2_al20/job.sh
#
# Stop the chain early:  touch ctd2/campaign_ctd2_al20/vec_*/NO_RESUBMIT
# Progress:  sacct -j <arrayjobid> | grep -c COMPLETED
#            ls ctd2/campaign_ctd2_al20/vec_*/rg.txt | wc -l

set -euo pipefail

REPO="$HOME/BayesicForceFields"
CAMPAIGN_DIR="$REPO/examples/calvados_openmm/ctd2/campaign_ctd2_al20"
SOBOL_INDEX=$(awk -F, -v order="$SLURM_ARRAY_TASK_ID" \
    '$1 == order {print $2; exit}' "$CAMPAIGN_DIR/points.csv")
if [ -z "$SOBOL_INDEX" ]; then
    echo "selection_order $SLURM_ARRAY_TASK_ID not found in points.csv" >&2
    exit 1
fi
SAMPLE_DIR="$CAMPAIGN_DIR/vec_$(printf '%03d' "$SOBOL_INDEX")"

if [ -f "$SAMPLE_DIR/rg.txt" ]; then
    mkdir -p "$SAMPLE_DIR"
    touch "$SAMPLE_DIR/NO_RESUBMIT"
    echo "vec_${SOBOL_INDEX}: already complete, nothing to do"
    exit 0
fi
mkdir -p "$SAMPLE_DIR"

# User-managed environment (openmm 8.6.x + numpy/pandas/scipy/MDAnalysis).
source "$HOME/miniforge/bin/activate" "$HOME/envs/bff"
cd "$REPO"
export PYTHONPATH="$REPO"
export OPENMM_CPU_THREADS="$SLURM_CPUS_PER_TASK"

echo "vec_${SOBOL_INDEX}: job $SLURM_JOB_ID on $(hostname), platform probe:"
# Probe only; never fatal. Platform selection happens inside
# run_pilot_openmm (CUDA -> OpenCL -> CPU preference).
python - <<'PY' || true
import openmm as mm
for i in range(mm.Platform.getNumPlatforms()):
    print(f"  {mm.Platform.getPlatform(i).getName()}")
PY

# Historical: was  python -m examples.calvados_openmm.run_protein_campaign \
#                      --protein CTD2 --protocol parent \
#                      --compare-to "$REPO/examples/calvados_openmm/ctd2/campaign_ctd2" \
#                      --out "$CAMPAIGN_DIR" "$SOBOL_INDEX"
# Today the campaign: section of settings.yaml drives the script
# (campaign.compare_to: ctd2/campaign_ctd2, campaign.equil_ns/prod_ns:
# null = the parent protocol); the campaign is complete and this file is
# kept as provenance only.

if [ -f "$SAMPLE_DIR/rg.txt" ]; then
    touch "$SAMPLE_DIR/NO_RESUBMIT"
    echo "vec_${SOBOL_INDEX}: complete"
else
    echo "vec_${SOBOL_INDEX}: incomplete - resubmitting"
fi

# Resubmit-on-exit while the sample is unfinished; NO_RESUBMIT stops it.
trap 'if [ -f "$SAMPLE_DIR/rg.txt" ]; then
        touch "$SAMPLE_DIR/NO_RESUBMIT"
      elif [ ! -f "$SAMPLE_DIR/NO_RESUBMIT" ]; then
        sbatch --array="$SLURM_ARRAY_TASK_ID" "$CAMPAIGN_DIR/job.sh" >/dev/null 2>&1 || true
      fi' EXIT
