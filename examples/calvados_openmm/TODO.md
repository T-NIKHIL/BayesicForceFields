# CALVADOS OpenMM tasks

See the [README](README.md) for commands and [AGENTS.md](AGENTS.md) for
campaign safeguards. Local files were checked on 2026-12-21.

## Before the next run

- [ ] Check one newly staged job on Aurum, including resubmission and
  `NO_RESUBMIT`. Existing campaign job scripts retain their original logic.
- [ ] Sync the code, templates and reviewed campaign config changes to Aurum
  together. Preserve per-protein settings and historical records.
- [ ] Leave the config, sweep and GP fit commit to the user. Review
  [MISTAKES.md](MISTAKES.md) before any bulk file operation.

## Verify the 50-protein sweep

The previous log reports the Aurum sweep finished (50 × 32 samples).
All 50 local campaigns have `fit.yaml`. ACTR and tau35 have local sweep
datasets, held-out fits and LOSO results.

- [ ] Verify completion on Aurum. Check 32 Rg series and archived DCDs per
  protein, the pinned columns, `manifest.csv` and `rg_<id>.pt`. Check one
  protein end to end before collecting all results.
- [ ] Fit each GP and run LOSO where all regions have samples. Compare
  predicted and experimental Rg for all 50 proteins. Identify campaigns
  that would benefit from 64 points or targeted follow-up samples.

## ACTR follow-up

- [ ] Check Rg convergence and NUTS sampling before adding a third region
  round. See the [ACTR checklist](actr/TODO.md) for the outliers and KL results.

## Next IDPs

- [ ] Start with shorter chains. Compare Hst52 and p532070 with Hst5 as
  the shortest case. Check how much the mean Rg changes across λ values
  relative to the uncertainty in each trajectory mean.

The [Flory ranking](../calvados/idp_rg_ranking.csv) scales experimental Rg
by chain length (`rg_flory = exp_rg / N^0.51446`). Use `rank_flory` for
relative compactness. The last two columns measure variation across the
32 original mean Rg values in each Aurum sweep manifest.

| IDP | Residues | Flory rank | Scaled Rg | SD (nm) | SD / mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hst5 | 24 | 78 | 0.261 | 0.047 | 3.6% |
| Hst52 | 48 | 70 | 0.255 | 0.122 | 6.0% |
| p532070 | 62 | 134 | 0.286 | 0.131 | 5.9% |
| ACTR | 71 | 142 | 0.293 | 0.218 | 9.9% |

## CTD2 follow-up

The local 64-sample campaign has a dataset, fit and LOSO results. Fold 0
overpredicts Rg (RMSE 0.0810 nm versus 0.0457 nm pooled).

- [ ] Locate the original config and `sobol_points.txt` missing from the
  local `ctd2/campaign_ctd2/` copy. Verify the SER/PRO/TYR split labels
  before selecting points. The earlier “all high” note conflicts with
  the current fold numbering.
- [ ] Run `sampling.mode: region`, review quotas and distances, then run
  follow-up MD on Aurum. Refit and repeat LOSO. Consider BME reweighting.
- [ ] Run NUTS on `fit8020_linear/rg_ctd2_12d.lgp`. Record the prior,
  exponent, warmup and sample count. Report λ means, effective sample sizes
  and R-hat, and compare with optimized M1_24 values.

## Other observables

- [ ] PRE on Aurum needs PULCHRA and DEERPREdict 0.2.2 (user setup).
  Collect aSyn data for 12 sites in `qoi/pre/data/` with `DATA.md` and
  `source.json`. Check the pinned KULL-Centre sources for ACTR, FhuA and A1.
- [ ] Build `qoi/pre/pre.py` with reconstruction, PRE predictions (Γ₂ and
  intensity ratios), `optTauC`, YAML settings, config copies, dataset
  assembly and tests with mocked external tools. Decide whether to use
  uniform σ, all measured points as GP outputs and τc = 5 ns for the QoI
  with a posterior scan.
- [ ] Test transferability using aSyn and the 11 residues shared with CTD2.
  Fit a PRE surrogate and compare NUTS posteriors.
- [ ] Analyze the [staged SAXS data](qoi/saxs/README.md). Coordinate
  [J-coupling work](qoi/j-couplings/README.md) with its owner before editing.
- [ ] Pool ensemble averages for BME reweighting and active learning.
