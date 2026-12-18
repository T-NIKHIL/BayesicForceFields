# CALVADOS2 IDP simulations in OpenMM, driven by BFF

Single-bead CALVADOS2 models of intrinsically disordered proteins, implemented
directly as OpenMM custom forces, wrapped in a BFF workflow:

(1) lambda (stickiness) sampling campaigns
(2) GP surrogate fits, and
(3) posterior learning.

The physics reproduces the upstream KULL-Centre M1_24 simulation
(`simulate.py`, HOOMD + azplugins) exactly:

- one bead per residue, terminal beads X (+1 e, +2 Da) and Z (-1 e, +16 Da)
- **Ashbaugh-Hatch pair energy**, **arithmetic sigma/lambda mixing**, **energy-shifted
  at 2.4 nm**; **Yukawa (Debye-Huckel) electrostatics, energy-shifted at 4.0 nm**
- harmonic bonds k = 8033 kJ/mol/nm^2, r0 = 0.38 nm; bonded pairs excluded
- Langevin dynamics, dt 0.01 ps (equilibration at dt/2), friction 0.01 ps^-1

Residue parameters come from the checksum-verified upstream `residues.csv`
via `examples/calvados/fetch_data.py`. Protein metadata (sequence,
experimental Rg, temperature, ionic strength, pH) comes from
`examples/calvados/c2_rg.csv`; **protein ids are case-sensitive** (`CTD2`,
not `ctd2`).

## Configuration: the config/ directory is the driver

The `config/` directory is the only input source for every script in this
example: one yaml file per top-level section (`sobol.yaml`, `md.yaml`,
`forcefield.yaml`, `campaign.yaml`, `sampling.yaml`, `fit.yaml`,
`posterior.yaml`, `proteins.yaml`, `qoi.yaml`). `utils.py` merges them, so
scripts read dotted keys (`setting("md", "dt_ps")`) as before. Every key
is marked **(Required)** or **(Optional)** in its comment; a missing
required key stops the script at the access site with the dotted key and
the owning file (`config/md.yaml: missing constant 'md.equil_steps'`).
A section defined in two files is a hard error.

`config/campaign.yaml` drives `run_protein_campaign.py`:

```yaml
campaign:
  protein: CTD2                       # c2_rg.csv id to run (Required)
  name: null    # (Optional) campaign directory: a path relative to the
                # example directory (absolute wins);
                # null = <protein lc>/campaign_<protein lc>
  points_csv: null   # (Optional) explicit lambda rows CSV; null = the Sobol design
  compare_to: null   # (Optional) reference campaign dir for per-sample comparison
```

`utils.py` loads the file and exposes:

- `setting(*keys)` - one constant, e.g. `setting("md", "dt_ps")`. A missing
  key stops at the access site with the dotted key and the file
  (`config/md.yaml: missing constant 'md.equil_steps'`).
- `campaign_dir(protein)` - the campaign directory from `campaign.name` /
  `campaign.protein`, resolved identically by every consumer
  (`run_protein_campaign`, `sample_points`, `fit_protein_gp`); importable
  from job scripts (imports nothing heavy).

Some entries are **baked into committed artifacts and must never change
retroactively** (see the yaml header): `sobol.seed` (every completed design
and continuation check) and `forcefield.*` (the pair physics baked into
`pilot/` tables, `validate/expected_energy.txt`, and every run).

## The scripts

All scripts are yaml-driven and have **no argparse** (the only exception:
`plot.py`'s standalone CLI). The single command-line input anywhere is the
bare sample index of `run_protein_campaign.py`.

| Script | Input (all from config/) | Output |
| --- | --- | --- |
| `build_pilot.py` | `forcefield.*`, `md.dt_ps` | GROMACS pilot system + `validate/` two-bead table-convention check |
| `run_pilot_openmm.py` | `proteins.default`, `md.*`, `forcefield.*` | `pilot_openmm/`: pilot trajectory, Rg, two-bead energy check |
| `sample_points.py` | `sampling.mode` (`design`/`test`/`region`), `campaign.*`, `sobol.*` | `<out_dir>/<mode>_points.csv` + `selection.json` (+ a `config/` copy in test/region modes) |
| `run_protein_campaign.py` | `campaign.*`, `md.*`, `sobol.n_samples`; bare sample index on the command line | campaign dir: `sobol_points.txt`, `vec_<i>/rg.txt` + `lambda.json`, `manifest.csv`, `rg_<protein>.pt`, a `config/` copy |
| `fit_protein_gp.py` | `fit.mode` (`fit`/`loso`), `fit.*`, `campaign.*` | `fit<NNNN>[_<mean>]/` GP fits; `loso/` region metrics + `split_dimensions.png` |
| `learn_protein_posterior.py` | `posterior.*` (model, prior, sampler lengths) | `<model dir>/posterior[_<prior>[_e<exp>]]/`: `chain.pt`, `summary.json`, `marginals.png` |
| `prepare_priors.py` | upstream `selHPS.csv` (70 hydrophobicity scales) | `generated/priors/`: `priors.json`, `beta_parameters.csv`, `prior_marginals.png` |
| `plot.py` | fit/campaign outputs | parity and split-dimension figures |

The pipeline:

```
prepare_priors                       Beta priors from the 70 scales (once)
sample_points (design)               the Sobol campaign matrix
run_protein_campaign                 512 lambdas x MD -> rg_<protein>.pt
fit_protein_gp (fit, then loso)      GP surrogate + LOSO region metrics
sample_points (test|region)          holdout / active-learning points
run_protein_campaign (points_csv)    evaluate the new rows
learn_protein_posterior              posterior over the lambdas
```

## Explicit lambda rows: campaign.points_csv

Setting `campaign.points_csv` to a CSV path (absolute, or relative to the
example directory) replaces the Sobol design with the file's explicit lambda
rows - the active-learning flow: `sample_points` (region mode) proposes
new vectors, and the campaign evaluates exactly those rows.

- The CSV needs a header with `lambda <THREE>` columns in
  `parameter_names()` order (three-letter sorted, all 20), which is what
  `sample_points` writes.
- Bare sample indices on the command line are then **CSV row numbers**,
  not Sobol indices.
- The design is validated before any MD: every residue absent from the
  protein must be pinned at its own optimized lambda, matched up to the
  CSV's written precision (a `%.6f` file is fine; a genuinely wrong or
  varying pinned column aborts with a named error).
- Sobol-mode campaigns must keep varying exactly the residues present in
  the sequence - the same guard runs on the generated design, so the
  column-order defect recorded in `ctd2_old/README.md` cannot recur
  silently.

## Running

From the repository root (`conda activate bff`):

```bash
# one-time: the Beta priors from the 70 hydrophobicity scales
python -m examples.calvados_openmm.prepare_priors

# pilot (GROMACS artifacts + OpenMM MD of the default protein)
python -m examples.calvados_openmm.build_pilot
python -m examples.calvados_openmm.run_pilot_openmm

# sampling: set sampling.mode (and out_dir if wanted) in config/sampling.yaml, then
python -m examples.calvados_openmm.sample_points

# campaign: set campaign.protein/name in config/campaign.yaml, then either
python -m examples.calvados_openmm.run_protein_campaign            # all samples
python -m examples.calvados_openmm.run_protein_campaign 42         # one sample

# fit + learn: set fit.mode / posterior.* in config/fit.yaml and config/posterior.yaml, then
python -m examples.calvados_openmm.fit_protein_gp
python -m examples.calvados_openmm.learn_protein_posterior
```

`run_protein_campaign.py` takes **no options**: the campaign definition lives
in `config/campaign.yaml`; the only command-line input is the (optional) sample
index. A sample whose `rg.txt` exists is skipped, so runs are freely
resumable; rerunning into an existing campaign directory emits a warning.

Each run records its own settings: the campaign directory gets a verbatim
copy of `config/` on first run (never overwritten on resume), and
`sample_points` test/region outputs carry one too.

On Slurm (Aurum), one array task per sample with a resubmit-on-failure chain:

```bash
sbatch --array=1-512%50 examples/calvados_openmm/protein_job.sh
```

`protein_job.sh` reads the campaign definition from `config/campaign.yaml` and only
maps `SLURM_ARRAY_TASK_ID` to the sample index. The `job.sh` files inside
completed campaign directories are historical provenance: they document the
flag-based invocations used before the yaml driver existed.

## Validation

- `validate/` + `build_pilot.py`: the two-bead H-Y single-point check pins
  the GROMACS user-table convention (`expected_energy.txt`).
- `run_pilot_openmm.single_point_check()`: the same pair energy evaluated by
  OpenMM vs the table math - agreement within 1e-4 kJ/mol.
- `sample_points` continuation: regenerated Sobol rows must match
  `sobol_points.txt` exactly before extending a sequence.
- `check_pinned_columns` (campaign): the design must vary exactly the
  sequence's residues and pin the absent ones at their own optimized
  lambdas.

Run outputs (`campaign_*/`, `pilot_openmm/`, `generated/`, figures) are not
committed; the committed artifacts are the pilots, the validation systems,
and the historical campaign summaries referenced by the notebooks and
analyses.
