# CALVADOS2 in OpenMM

This example uses OpenMM to simulate intrinsically disordered proteins.
It varies residue stickiness (λ), fits a Gaussian process (GP) to the mean
radius of gyration (Rg) computed from simulations, then performs posterior
learning to infer the distribution of λ values for each amino acid.

## Code layout



## Workflow

```text
stage_design_sweep.py        Stage Sobol designs, configs and Slurm jobs
        │
        ▼
run_protein_campaign.py      Run MD for one protein's staged Sobol points
        │
        ▼
fit_protein_gp.py            Fit GPs and measure error by region (loso)
        │
        ▼
sample_points.py             Choose new λ values in poorly predicted regions (region)
        │
        ▼
run_protein_campaign.py      Run MD for the selected points to obtain Rg
        │
        ▼
fit_protein_gp.py            Add completed rounds and refit (fit)
        │                    Repeat LOSO and selection for another round
        ▼
sample_points.py             Draw fresh Sobol points for independent testing (test)
        │
        ▼
run_protein_campaign.py      Run MD for the test points
        │
        ▼
Check predictions (manual)   Compare GP predictions with the test MD results
        │
        ▼
learn_protein_posterior.py   Infer λ values using the tested GP and experimental Rg
```

**Every new set of points needs MD.** The region results improve the fit.
Keep the fresh Sobol test results separate so they measure how well the
refitted GP predicts unseen simulations.

## Worked example for tau35

Run commands from the **repository root** with `conda activate bff`.
If you already have `sobol_points.txt`, `rg_tau35.pt` and matching
`loso/metrics.json`, start at step 3.

### 1. Stage the sweep and run MD

The [driver](config/campaign.yaml) selects 35 proteins, including A1 and
GHRICD, with 32 Sobol samples each. For this example,
add `tau35` to `campaign.proteins` before staging. Protein IDs must match
the case in [c2_rg.csv](../calvados/c2_rg.csv).

```bash
python -m examples.calvados_openmm.stage_design_sweep          # stage all proteins
python -m examples.calvados_openmm.run_protein_campaign tau35  # run tau35 locally
```

Staging takes no arguments. With `campaign.points_csv: null`, the second
command reads the saved `sobol_points.txt`. To run only the first two rows, append
`0 1` after `tau35`. Wait for all 32 samples to finish before fitting.

For the full sweep on Aurum, run `bash examples/calvados_openmm/submit_sweep.sh`
inside tmux after staging. **Each Slurm array task runs one sample.**
New jobs use `sweep_job.sh.in` and the shared worker `protein_job.sh`.
The worker resubmits unfinished tasks unless the sample has a `NO_RESUBMIT`
marker. Sweep jobs always use the staged Sobol design, even when a CSV is
configured for a separate run. If an old `job.sh` calls the retired runner,
rerun staging to create `sweep_job.sh` alongside it. Submission and retries
use the new script and leave the historical one intact.

On Aurum, check progress from the repository root with the `bff` environment active.

```bash
python -m examples.calvados_openmm.sweep_status
```

A sample counts as complete when both `rg.txt` and the archived `.dcd` exist.
The ETA uses the current number of running sweep tasks and the observed
throughput on Aurum.

For `tau35`, look in `examples/calvados_openmm/tau35/campaign_tau35/`.

| File | Contents |
| --- | --- |
| `sobol_points.txt` | One row per sample, with 20 λ columns |
| `vec_000/tau35.dcd` and `vec_000/rg.txt` | First sample's trajectory and Rg per frame |
| `manifest.csv` | Mean and standard deviation of Rg for each completed sample |
| `rg_tau35.pt` | BFF dataset with the design, mean Rg and experimental target, written once all samples finish |

Reruns skip samples with `rg.txt`. Keep the same design and MD settings when
resuming. Use a fresh campaign location for a different design or protocol.

Check Rg before fitting. Pass one or more campaign directories to compare runs.

```bash
python -m examples.calvados_openmm.plot --rg examples/calvados_openmm/tau35/campaign_tau35 --out rg.png
```

Each row shows the running mean and the difference between the second and
first halves of each available `vec_*/rg.txt`. Orange marks the largest
absolute change. A flat running mean alone cannot establish convergence.

### 2. Fit the GP and measure error by region

Edit the files in `examples/calvados_openmm/tau35/campaign_tau35/config/`.
For tau35, set `sampling.n_dims_split` to `2` in `sampling.yaml`. This gives
four regions. In `fit.yaml`, start with `fit.region_rounds: []` and
`fit.mode: loso`. Set `fit.loso.first_fold` to `0` and `fit.loso.stop_fold`
to `4` (exclusive). Keep `fit.loso.dataset` at `null`.

```bash
python -m examples.calvados_openmm.fit_protein_gp tau35
```

Each fit holds out one region and predicts its Rg values. The next step
uses the errors in `loso/metrics.json` to rank the regions.

The original Sobol design fixes the λ ranking and median cutoffs for all
rounds. Keep `sampling.n_dims_split` unchanged. The plot and
`split_medians_campaign` in the LOSO report describe those original splits.
New samples join the corresponding folds, so compare predictions on the same
held-out rows when measuring improvement. For older multi-round results, set
`fit.loso.out_name` to a fresh directory such as `loso_fixed` and rerun LOSO
with `collect: false` before selecting more points.

### 3. Propose follow-up simulations

In `tau35/campaign_tau35/config/sampling.yaml`, set `sampling.mode` to
`region`. Keep the split settings from step 2. For a first selection, set
`start_row`, `regions` and `out_dir` to `null`. To request two points per
region plus one extra in each of the two worst regions, set `base_per_region` to `2` and
`extra_for_worst` to `2`.

```bash
python -m examples.calvados_openmm.sample_points tau35
```

Open `tau35/campaign_tau35_region_01/` under the example directory. Review
the proposed λ values in `region_points.csv` and the quotas and distances
in `selection.json`. The sampler uses this report to continue the Sobol
sequence next time.

### 4. Run MD on the selected points

Keep the original MD and force field settings. In `config/campaign.yaml`,
set `points_csv` under `campaign` to the file from step 3.

```yaml
  points_csv: tau35/campaign_tau35_region_01/region_points.csv
```

Run all selected rows from the repository root.

```bash
python -m examples.calvados_openmm.run_protein_campaign tau35
```

The new samples start at `vec_000/` inside `tau35/campaign_tau35_region_01/`.
Wait for `rg_tau35.pt` in that directory. The original design stays in
`tau35/campaign_tau35/`.

### 5. Refit and repeat as needed

In the **original** `tau35/campaign_tau35/config/fit.yaml`, change these
two entries under `fit`. Keep the other settings.

```yaml
  mode: fit
  region_rounds: [1]
```

```bash
python -m examples.calvados_openmm.fit_protein_gp tau35
```

Both fit modes combine the original design with the listed rounds in memory.
They match λ columns by name and keep each simulation paired with its Rg.
The source datasets stay unchanged. Models and metrics live under
`tau35/campaign_tau35/` in separate directories for each selection.

| `fit.region_rounds` | Fit and LOSO directories | Next batch |
| --- | --- | --- |
| `[]` or omitted | `fit8020_linear/`, `loso/` | `campaign_tau35_region_01/` |
| `[1]` | `rounds_01/fit8020_linear/`, `rounds_01/loso/` | `campaign_tau35_region_02/` |
| `[1, 2]` | `rounds_01_02/fit8020_linear/`, `rounds_01_02/loso/` | `campaign_tau35_region_03/` |

For another round, keep the same list, set `fit.mode: loso` and rerun
step 2. Repeat steps 3–5 using the new numbered CSV in step 4. Add the
round number to the list only after MD finishes. Use increasing positive
integers without duplicates. Switch back to `fit.mode: fit` for the GP
you want to test.

### 6. Test the refitted GP on fresh Sobol points

In the original campaign's `sampling.yaml`, set `sampling.mode` to `test`
and choose `n_points`. Keep `start_row: null` for both region and test
sampling. This continues past the highest consumed Sobol row, including
skipped candidates and rounds omitted from the fit.
Test points come from the same scrambled Sobol sequence without filtering by
region. Their MD results stay out of training. The test directory's
`selection.json` records the seed and row range.

```bash
python -m examples.calvados_openmm.sample_points tau35
```

With `out_dir: null`, set the driver's `campaign.points_csv` to
`tau35/campaign_tau35_test/test_points.csv` and run MD again.

```bash
python -m examples.calvados_openmm.run_protein_campaign tau35
```

Use `tau35/campaign_tau35_test/rg_tau35.pt` for scoring. Reset
`campaign.points_csv` to `null` after the test jobs finish.

Score the test set manually. Use the refitted model's parameter names to
select and order the test λ columns. Compare each prediction with the
corresponding mean Rg from test MD and report the RMSE in nm. The fit's
own `test_predictions.csv` covers only its internal holdout.

### 7. Learn the posterior

After checking the independent test error, keep `fit.region_rounds` and
the fit settings unchanged. With `posterior.model: null`, the sampler uses
that selection's holdout model. You can also specify the tested `.lgp`
explicitly. For a Beta prior, first run
`python -m examples.calvados_openmm.prepare_priors` once.

```bash
python -m examples.calvados_openmm.learn_protein_posterior tau35
```

Learning compares the GP's predicted Rg with experimental Rg. Look for
`chain.pt`, `summary.json` and `marginals.png` under the model directory.

## Choose the settings

Edit [config/campaign.yaml](config/campaign.yaml) **before staging**. It controls
the protein list, design size, Sobol range and seed, force field, MD protocol
and Slurm resources. The simulation scripts read this shared file.

For an existing campaign, edit its own `config/` files. For example, change
`tau35/campaign_tau35/config/fit.yaml` to choose the fit mode for tau35.

| Campaign file | What it controls |
| --- | --- |
| `fit.yaml` | Held-out fit (`fit`) or leave-one-region-out validation (`loso`) |
| `posterior.yaml` | GP model, prior, warmup and posterior sample count |
| `sampling.yaml` | Point selection, region splits and output directory |
| `qoi.yaml` | Additional observables. Standalone [QoI scripts](qoi/README.md) use the example's `config/qoi.yaml` |

The four files are copied once. Changing a template leaves existing campaigns
alone. A missing campaign file or key raises an error. Relative YAML paths
start at `examples/calvados_openmm/`, even inside a campaign copy.

The analysis commands accept a protein ID, an example-relative campaign path
such as `tau35/campaign_tau35`, or an absolute campaign path.

Use `sampling.mode: design` to export the initial Sobol rows. Both `test`
and `region` need the original `sobol_points.txt` and Rg dataset.

For `run_protein_campaign`, the CSV path selects the MD directory.
Optional indices select zero-based rows within that batch.

| `campaign.points_csv` | MD directory for tau35 |
| --- | --- |
| `null`, `design_points.csv` or another CSV name | `tau35/campaign_tau35/` |
| `tau35/campaign_tau35_region_02/region_points.csv` | `tau35/campaign_tau35_region_02/` |
| `test_points.csv` | `tau35/campaign_tau35_test/` |

Keep each region CSV in its numbered directory. Older unnumbered
`region_points.csv` inputs still run in `campaign_tau35_region/` and are
excluded from numbered fits. Each directory
has its own config, trajectories, manifest and Rg dataset. Reruns resume
that batch. Leave `campaign.points_csv` unchanged while its Slurm tasks
are queued or running. The worker `protein_job.sh` requires `PROTEIN`.
Keep all 20 `lambda <THREE>` columns in sorted three-letter order. Absent
residues stay at their optimized λ values.

## Model and pilot

The [M1_24 model](../calvados/) uses one bead per residue with terminal
charge and mass corrections. Ashbaugh–Hatch and Yukawa energies are shifted
at 2.4 and 4.0 nm. The sweep discards 50 ps of equilibration and runs
500 ns of production per sample, saving 50,000 frames at 10 ps intervals.

```bash
python -m examples.calvados_openmm.build_pilot
python -m examples.calvados_openmm.run_pilot_openmm CTD2
```

The first command builds the GROMACS pilot and two-bead validation files.
The second runs an OpenMM pilot in `pilot_openmm/`. See the
[validation checks](AGENTS.md#validation) and [historical CTD2 data notes](ctd2_old/README.md).
