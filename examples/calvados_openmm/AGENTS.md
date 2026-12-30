# Working in calvados_openmm

Follow the [repository guidance](../../AGENTS.md). The [README](README.md)
covers running the example. Keep changes focused and preserve local work.

## Protect campaigns

- Treat campaign directories and run outputs as user data. Never clean,
  overwrite, delete or commit them. Preserve historical `job.sh` files,
  including old invocations in comments. Avoid broad globs across campaign
  trees. See [the previous data loss incident](MISTAKES.md).
- Keep [ctd2_old/](ctd2_old/README.md) read-only. Its one-letter versus
  three-letter column mismatch created four phantom posterior dimensions
  and pinned four residues incorrectly. Never run new jobs there.
- Preserve `campaign.sobol.seed` (2026) and `campaign.forcefield` for existing
  designs. Use a separate campaign for changed physics or MD settings.
  Allow analysis settings to differ between campaigns without drift checks.

## Configuration and commands

- `config/campaign.yaml` is the only driver. Keep `sobol`, `forcefield` and
  `md` nested under `campaign`. Reject separate files for these sections.
  Use `campaign.n_samples` everywhere. A sweep requires a nonempty
  `campaign.proteins` list. Keep required and optional YAML comments accurate.
- Use `utils.setting("campaign", "md", "dt_ps")` for driver values.
  Only driver constants may be read at import time. `utils.set_campaign`
  selects a directory. Inside analysis functions, `utils.setting("fit", "seed")`
  reads that directory's `config/fit.yaml` directly. Never merge, cache or
  fall back to templates. Standalone QoI scripts use `config/qoi.yaml`.
- Use `utils.copy_config` to copy only `fit.yaml`, `posterior.yaml`, `qoi.yaml`
  and `sampling.yaml` on first staging. Preserve existing copies. Keep copies
  in QoI outputs and `test`/`region` sampling outputs. Skip them for `design`.
- Use `pathlib.Path`. Resolve relative YAML paths from `utils.EXAMPLE_DIR`.
  Accept a bare protein ID, relative campaign path or absolute campaign path.
  Keep the `campaign_<lowercase id>` naming convention and use
  `campaign_protein_from_dir`. Preserve case-sensitive IDs from `c2_rg.csv`
  and suggest the correct case on lookup errors.
- Keep region MD in numbered siblings such as `campaign_<id>_region_01`
  and independent test MD in `campaign_<id>_test`. Both the
  single-protein runner and Slurm worker use `utils.md_output_dir`.
  The design sweep always uses the original `campaign_<id>` directory.
- Keep command arguments positional. `stage_design_sweep.py` takes no
  arguments and only stages designs. `run_protein_campaign.py` runs MD
  for a protein ID and optional zero-based indices. Analysis takes a campaign.
  Keep modes, `points_csv` and
  `compare_to` in YAML. Only `plot.py` has its own option flags.
- Read mode settings at call time and pass paths explicitly. Avoid hidden
  dataset reloads. Errors should name the script, protein or sample, and
  the offending key or path.

## Model and sampling

- Read `fit.region_rounds` from the original campaign. Combine only the
  listed rounds with the design. Keep independent test data separate.
  Rank λ columns and compute median splits on the original Sobol design
  only. Apply those boundaries to all LOSO, region and test rows. Use the
  selected rounds for GP fits, LOSO and posterior model lookup.
  Preserve earlier outputs and continue after the highest
  `rows_consumed_through` recorded in the selection reports.

- Use `utils.md_protocol` for production steps and report interval. Require
  exactly one complete group under `campaign.md`. The length-scaled group
  uses `n_save_small`, `n_save_coeff` and `frames_per_sample`. The explicit
  group uses `prod_steps` and `report_interval`. Both drivers share
  `equil_steps`, `checkpoint_interval` and `progress_interval`.
- Generate and label all 20 λ columns in `parameter_names()` order, sorted
  by three-letter code. Match by name with `active_columns`. Preserve
  `check_pinned_columns`, its precision-based tolerance for absent residues
  and the Sobol continuation check against `sobol_points.txt`.
- Keep the 70-scale Beta prior fit and prior accessors in `prepare_priors.py`.
  Use `beta_prior_columns` and `tempered_beta` directly. Preserve the
  `priors.json` format and compatibility with both `load_priors` readers.
- Prefer short, direct Python 3.10 code. Follow Ruff's 88-column limit.
  Keep scripts independent. Repeated constants are fine. Import OpenMM
  pair math from `run_pilot_openmm` and use shared helpers without wrappers.

## Validation

- Test public behavior and mock `run_simulation` for campaign dry runs. Keep
  scratch data outside the repository. Report staging and real MD separately.
- After changing pair math, cutoffs or bonds, check in memory that
  `build_pilot` reproduces `validate/table_H-Y.xvg` byte for byte and
  matches `validate/expected_energy.txt`. Verify `run_pilot_openmm.single_point_check`
  agrees within 1e-4 kJ/mol.
