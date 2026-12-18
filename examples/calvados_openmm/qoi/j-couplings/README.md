# CTD2 J-coupling experiment

**Start with [the scientific report](REPORT.md).** It introduces J couplings,
states the hypothesis, explains the paired experiment, and presents the
results and conclusions. [Technical provenance](PROVENANCE.md) records the
MD protocol, input sources, launch history and cleanup. The separate
[SAXS observable](../saxs/README.md) has its own data and notes.

## Review the results

| File | What it shows |
| --- | --- |
| [Individual frame comparison](results/j_coupling_comparison/j_coupling_frame_pairs.png) | Original AA versus reconstructed J for each frame–residue pair. |
| [Mean coupling profiles](results/j_coupling_comparison/j_coupling_profiles.png) | AA, AA round trip and CALVADOS ensemble means; paired reconstruction bias. |
| [AA sampling diagnostics](results/j_coupling_comparison/aa_sampling_diagnostics.png) | Rg and block averages; supplementary context for ensemble sampling. |
| [Numerical summary](results/j_coupling_comparison/summary.json) | Machine-readable metrics and quality checks. |
| [Per-residue results](results/j_coupling_comparison/per_residue.csv) | Means, block errors and reconstruction bias for 60 residues. |

## Folder guide

```text
qoi/j-couplings/
  README.md                 navigation and commands
  REPORT.md                 scientific report
  PROVENANCE.md             protocol, sources and historical file mapping
  *.py, *.sh                scripts listed below
  tests/                    in-memory software checks
  models/                   trained cg2all fixed-Cα checkpoint
  data/
    calvados/               Cα topology, finished 500 ns trajectory, parameters
    all_atom/ctd2_100ns/     AA trajectory, topology, force field and checkpoints
  results/
    j_couplings_aa_roundtrip/  paired original/reconstructed arrays and frozen config
    j_couplings_calvados/    reconstructed CG arrays and frozen config
    j_coupling_comparison/   figures, tables and dense AA reference
    provenance/             compact launch history and cleanup manifests
```

Input payloads, model weights and results are git-ignored; short directory
READMEs remain visible to Git. Keep the data when transferring the workspace;
a Git-only transfer will omit the scientific payloads.

The topology `data/calvados/ctd2_calvados_topology.pdb` describes the 83 Cα
beads. Their positions over time are in
`data/calvados/ctd2_calvados_500ns.dcd`. These are complementary files.
The trajectory belongs to campaign sample **vec_000**, whose parameter
vector is in `ctd2_calvados_parameters.json` in the same folder.

## Scripts and commands

All settings come from [`../../config/qoi.yaml`](../../config/qoi.yaml); paths
resolve relative to the example directory. Run modules from the repository
root in the user's `bff` environment. Choose a fresh output directory for
every new analysis; scripts refuse to overwrite completed results.

| Script | Purpose |
| --- | --- |
| `prepare_ctd2_aa.py` | Prepare a new atomistic simulation bundle without submitting it. |
| `ctd2_aa_job.sh`, `run_ctd2_aa.py` | Run and resume the atomistic simulation on Aurum. |
| `prepare_couplings.py`, `couplings_job.sh` | Prepare and run an isolated CPU Slurm analysis. |
| `scalar_couplings.py` | Calculate per-frame J values, means and the paired benchmark. |
| `assess_ctd2.py` | Assess the completed datasets and generate comparison figures. |

```bash
python -m examples.calvados_openmm.qoi.j-couplings.prepare_couplings
python -m examples.calvados_openmm.qoi.j-couplings.assess_ctd2
```

The first command stages `<output_dir>_run/input.tar` and `job.sh`. Transfer
these to a new Aurum run directory and submit `sbatch job.sh`; inference uses
the existing cg2all environment. The second command reads downloaded results
locally. The current config describes the completed CALVADOS calculation,
so set a new output directory before repeating it. To repeat the paired
benchmark, select `mode: roundtrip`, the AA PDB/XTC under
`data/all_atom/ctd2_100ns/`, and the frame selection documented
in the report. Historical frozen configs retain their original paths; see
[the rename map](PROVENANCE.md#file-names-and-cleanup).

```bash
PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -q -p no:cacheprovider examples/calvados_openmm/qoi/j-couplings/tests
ruff check --no-cache examples/calvados_openmm/qoi
ruff format --check --no-cache examples/calvados_openmm/qoi
bash -n examples/calvados_openmm/qoi/j-couplings/couplings_job.sh
bash -n examples/calvados_openmm/qoi/j-couplings/ctd2_aa_job.sh
git diff --check
```

The focused checks comprise 19 tests. The actual MD and cg2all runs were
verified separately; mocked software tests alone do not establish that they
ran. Full-repository checks and packaging were not part of this experiment.
