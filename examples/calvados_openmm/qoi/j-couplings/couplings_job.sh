# Header and scalar-coupling settings are frozen by prepare_couplings.py.
submit_dir="${SLURM_SUBMIT_DIR:?submit from the staged analysis directory}"
task_scratch="${SCRATCH:?node-local SCRATCH is required}/ctd2_j_${SLURM_JOB_ID:?}"
mkdir -p "$task_scratch"
cd "$task_scratch"
cp "$submit_dir/input.tar" input.tar
tar -xf input.tar
set +e
"$analysis_python" -B -m examples.calvados_openmm.qoi.j-couplings.scalar_couplings
status=$?
set -e
if [ -d "$analysis_output" ]; then
    tar -cf "results-${SLURM_JOB_ID}.tar" "$analysis_output"
    cp "results-${SLURM_JOB_ID}.tar" "$submit_dir/"
fi
if [ "$status" -eq 0 ]; then
    printf '%s\n' "Scalar-coupling analysis completed" > "$submit_dir/COMPLETE"
fi
exit "$status"
