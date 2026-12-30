#!/bin/bash
#SBATCH --job-name=CALVADOS
#SBATCH --time=2:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mail-type=FAIL

# Submit from the repository root with PROTEIN set to the c2_rg.csv ID.
# Generated sweep jobs also use this worker and pass "sweep" as argument 1.
set -euo pipefail

PROTEIN="${PROTEIN:?export PROTEIN=<c2_rg.csv id> before submitting}"
LOWER=$(printf '%s' "$PROTEIN" | tr '[:upper:]' '[:lower:]')
REPO="$HOME/BayesicForceFields"
CALVADOS_OPENMM="$REPO/examples/calvados_openmm"
source "$HOME/miniforge/bin/activate" "$HOME/envs/bff"
cd "$REPO"
export PYTHONPATH="$REPO"

if [[ ${1:-} == sweep ]]; then
    export CALVADOS_SWEEP=1
    OUT_DIR="$CALVADOS_OPENMM/$LOWER/campaign_$LOWER"
    JOB="$OUT_DIR/job.sh"
    if [[ -f "$OUT_DIR/sweep_job.sh" ]]; then JOB="$OUT_DIR/sweep_job.sh"; fi
else
    unset CALVADOS_SWEEP
    OUT_DIR=$(python -c '
import sys
from examples.calvados_openmm.utils import md_output_dir, setting
print(md_output_dir(sys.argv[1], setting("campaign", "points_csv")))
' "$PROTEIN")
    JOB="$CALVADOS_OPENMM/protein_job.sh"
fi
SAMPLE_INDEX=$((SLURM_ARRAY_TASK_ID - 1))
SAMPLE_DIR="$OUT_DIR/vec_$(printf '%03d' "$SAMPLE_INDEX")"

complete() {
    [[ -f "$SAMPLE_DIR/rg.txt" && -f "$SAMPLE_DIR/$LOWER.dcd" ]]
}

finish_sample() {
    if complete; then
        touch "$SAMPLE_DIR/NO_RESUBMIT"
        echo "vec_$SAMPLE_INDEX: complete"
    elif [[ ! -f "$SAMPLE_DIR/NO_RESUBMIT" ]]; then
        echo "vec_$SAMPLE_INDEX: incomplete, resubmitting"
        sbatch --array="$SLURM_ARRAY_TASK_ID" "$JOB"
    fi
}

if complete; then
    finish_sample
    exit 0
fi

export OPENMM_CPU_THREADS="$SLURM_CPUS_PER_TASK"
mkdir -p "$SAMPLE_DIR"

# Install before Python so a nonzero exit also reaches the recovery handler.
trap finish_sample EXIT
python -m examples.calvados_openmm.run_protein_campaign "$PROTEIN" "$SAMPLE_INDEX"
