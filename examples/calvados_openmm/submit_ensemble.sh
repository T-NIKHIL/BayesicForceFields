#!/bin/bash
# The design-sweep submission driver; run inside tmux on the login node.
#
# Submits one Slurm array per protein (config/ensemble.yaml, upstream
# order) and keeps at most ensemble.max_in_flight arrays in the queue.
# Each array throttles itself to 20 concurrent tasks (--array=1-32%20,
# the CTD2 campaign's throttle), so max_in_flight=6 means at most 120
# running jobs; the whole sweep queues at most 6 x 32 = 192 tasks, far
# under the site's 500-job queue rule. The queue is polled at most once
# per minute. Proteins whose designs are already complete are skipped
# (idempotent restart), and examples/calvados_openmm/NO_RESUBMIT stops
# the driver (the per-sample NO_RESUBMIT files stop the job chains).
#
# Stage first (writes job.sh per protein):
#   python -m examples.calvados_openmm.run_design_sweep
# Then, in tmux:
#   bash examples/calvados_openmm/submit_ensemble.sh

set -euo pipefail

# User-managed environment: config reads go through the bff env python
# (same env the array tasks use, per protein_job.sh).
source "$HOME/miniforge/bin/activate" "$HOME/envs/bff"

REPO="$HOME/BayesicForceFields"
CALVADOS_OPENMM="$REPO/examples/calvados_openmm"
cd "$REPO"
export PYTHONPATH="$REPO"

read_config() {
    python -c \
        "from examples.calvados_openmm.utils import setting; v = setting('ensemble', '$1'); print(' '.join(v) if isinstance(v, list) else v)"
}

PROTEINS=($(read_config proteins))
N_SAMPLES=$(read_config n_samples)
MAX_ARRAYS=$(read_config max_in_flight)
THROTTLE=20   # concurrent tasks per array (job.sh's %20)

echo "$(date +%H:%M) sweep driver: ${#PROTEINS[@]} proteins, " \
     "$N_SAMPLES points each, max $MAX_ARRAYS arrays in flight"

for protein in "${PROTEINS[@]}"; do
    if [ -f "$CALVADOS_OPENMM/NO_RESUBMIT" ]; then
        echo "NO_RESUBMIT present, stopping"
        exit 0
    fi
    lower="${protein,,}"
    out_dir="$CALVADOS_OPENMM/$lower/campaign_$lower"
    if [ ! -f "$out_dir/job.sh" ]; then
        echo "$(date +%H:%M) $protein: not staged, skipping"
        continue
    fi
    # find (not a glob): a fresh protein has no vec_ dirs yet, and an
    # unmatched ls glob would exit 2 through pipefail under set -e.
    n_done=$(find "$out_dir" -mindepth 2 -maxdepth 2 -name rg.txt | wc -l)
    if [ "$n_done" -ge "$N_SAMPLES" ]; then
        echo "$(date +%H:%M) $protein: complete ($n_done/$N_SAMPLES), skipping"
        continue
    fi
    while :; do
        if [ -f "$CALVADOS_OPENMM/NO_RESUBMIT" ]; then
            echo "NO_RESUBMIT present, stopping"
            exit 0
        fi
        active=$(squeue -h --me -o '%j' | sort -u | grep -c '^sweep_' || true)
        queued=$(squeue -h --me | wc -l)
        if [ "$active" -lt "$MAX_ARRAYS" ] && [ "$queued" -lt 500 ]; then
            break
        fi
        sleep 60
    done
    echo "$(date +%H:%M) submitting $protein ($n_done/$N_SAMPLES done)"
    sbatch --array=1-"$N_SAMPLES"%"$THROTTLE" "$out_dir/job.sh"
    sleep 60
done

echo "$(date +%H:%M) sweep driver: all proteins submitted"
