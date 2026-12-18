# Header and launch.env come from config/qoi.yaml via prepare_ctd2_aa.py.
set -euo pipefail
submit_dir="${SLURM_SUBMIT_DIR:?submit from the staged pilot directory}"
source "$submit_dir/launch.env"
if [ -e "$submit_dir/NO_RESUBMIT" ] || [ -e "$submit_dir/COMPLETE" ]; then
    exit 0
fi
segment=1
if [ -f "$submit_dir/segments.txt" ]; then
    segment=$(( $(cat "$submit_dir/segments.txt") + 1 ))
fi
if [ "$segment" -gt "$AA_MAX_SEGMENTS" ]; then
    echo "CTD2-AA: maximum segment budget reached; inspect before extending"
    exit 1
fi
printf '%s\n' "$segment" > "$submit_dir/segments.txt"
module purge
module use /uochb/soft/core/modules/core
module load "$AA_SELECTOR" "$AA_MODULE"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:?}"
export PYTHONDONTWRITEBYTECODE=1
task_scratch="${SCRATCH:?node-local SCRATCH is required}/ctd2_aa_${SLURM_JOB_ID:?}"
mkdir -p "$task_scratch"
cd "$task_scratch"
cp "$submit_dir/input.tar" input.tar
tar -xf input.tar
if [ -f "$submit_dir/latest.txt" ]; then
    latest="$(cat "$submit_dir/latest.txt")"
    case "$latest" in
        segment-*.tar) ;;
        *) echo "Invalid restart archive name"; exit 1 ;;
    esac
    cp "$submit_dir/$latest" restart.tar
    tar -xf restart.tar
fi
interrupted=0
child_pid=""
on_signal() {
    interrupted=1
    if [ -n "$child_pid" ]; then
        kill -TERM "$child_pid" 2>/dev/null || true
        wait "$child_pid" || true
    fi
}
trap on_signal USR1 TERM
set +e
"$AA_PYTHON" -B -m examples.calvados_openmm.qoi.j-couplings.run_ctd2_aa &
child_pid=$!
wait "$child_pid"
run_status=$?
set -e
if [ "$interrupted" -eq 1 ]; then run_status=75; fi
trap - USR1 TERM
# One sequential archive transfer; checkpoints of unfinished stages are retained.
archive="segment-${SLURM_JOB_ID}.tar"
tar -cf "$archive" work
cp "$archive" "$submit_dir/$archive"
printf '%s\n' "$archive" > "$submit_dir/latest.txt"
if [ -f work/COMPLETE ]; then
    cp work/COMPLETE "$submit_dir/COMPLETE"
    cp work/production.log "$submit_dir/production.log"
    exit 0
fi
if [ "$run_status" -eq 75 ] && [ "$segment" -lt "$AA_MAX_SEGMENTS" ] \
   && [ ! -e "$submit_dir/NO_RESUBMIT" ]; then
    cd "$submit_dir"
    sbatch job.sh
    exit 0
fi
echo "CTD2-AA stopped with status $run_status at segment $segment; outputs preserved"
exit "$run_status"
