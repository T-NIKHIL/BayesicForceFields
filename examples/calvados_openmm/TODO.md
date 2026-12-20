# TODO — calvados_openmm

## 2026-12-20

### CTD2 campaign (64 samples, complete on Aurum + local dataset)
- [ ] **Region mode analysis** — `sample_points.py` region mode on
      `ctd2/campaign_ctd2`: LOSO ranked fold 0 worst (RMSE 0.081 nm,
      systematic over-prediction at the SER/PRO/TYR-all-high corner,
      pooled RMSE 0.0457 nm). Generate region points into the
      worst-fitting regions (sampling.mode: region), review the
      selection (quotas, distances), and run the follow-up MD on Aurum
      to repair the corner bias.
- [ ] **Posterior HMC-NUTS** — `learn_protein_posterior.py` against
      `ctd2/campaign_ctd2/fit8020_linear/rg_ctd2_12d.lgp` (resolves
      automatically from config/posterior.yaml). Choices live in the
      yaml: prior (normal/uniform/beta), prior_exponent, warmup/samples.
      Report per-lambda means, n_eff, R-hat; compare the posterior mean
      lambdas against the optimized M1_24 values.
- [ ] Follow-up: rerun fit/LOSO after region points are added; consider
      BME reweighting of the Rg ensemble against experiment.

### 51-IDP campaign run (design sweep, running on Aurum)
- [ ] Monitor `sweep_driver.log` / `squeue --me`: 50 proteins x 32
      design points, arrays upstream-order, <= 6 arrays in flight.
      Per-protein completion = 32 x (rg.txt + <lc>.dcd), then
      `manifest.csv` + `rg_<lc>.pt`.
- [ ] Verify the first finished protein end to end (rg series sane,
      DCD archived, guard passed, dataset written).
- [ ] Batch per-protein GP fits (fit_protein_gp is campaign-agnostic:
      point campaign.name at `<lc>/campaign_<lc>`); LOSO where region
      counts allow; collect the train-set Rg error table (predicted vs
      experimental Rg, all 50 proteins).
- [ ] Decide: extend 32 -> 64 points per protein where the GP underfits
      (region/test modes per protein).

### Other QoIs
- [ ] **PRE** (Phase B): PULCHRA on Aurum (user sourcing) +
      DEERPREdict 0.2.2 (user install); fetch aSyn exp PRE data (12
      sites) -> `qoi/pre/data/` + DATA.md + source.json;
      `qoi/pre/pre.py` (CG -> PULCHRA -> PREpredict -> Gamma_2/i_ratio,
      yaml-driven `pre:` section in config/qoi.yaml, copy_config
      provenance); optTauC; QoIDataset assembly; mocked-external tests
      in `qoi/pre/tests/`. Decisions pending: uniform sigma likelihood
      (lean yes), GP output = all measured points (lean yes), tau_c
      fixed 5 ns in the QoI, scanned in the posterior phase (lean yes).
- [ ] **Scalar couplings** — other agent's work (qoi/j-couplings/);
      coordinate, don't touch.
- [ ] **SAXS** — qoi/saxs/ data staged; analysis pending.
- [ ] Ensemble-average QoIs over the 32-point designs -> per-protein
      data pools for BME reweighting / active learning.

### Bigger arcs (after the sweep + PRE pipeline land)
- [ ] ACTR/FhuA/A1 experimental PRE sources: check the pinned
      KULL-Centre/papers commit for test sets before hunting further.
- [ ] aSyn transferability: aSyn campaign on the 11 residues common
      with CTD2 -> GP on PRE -> NUTS posterior -> verdict.
- [ ] Commit: config split + design sweep + generalized fit (user's
      commit; MISTAKES.md documents the rm-glob lesson).
