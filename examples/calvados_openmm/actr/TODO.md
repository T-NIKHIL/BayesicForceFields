# ACTR follow-up

Before adding another 32 region points, check whether longer MD and more
reliable posterior sampling would improve the estimates. Round 02 barely
changed [LOSO RMSE on the same 32 points](campaign_actr/rounds_01_02/loso_fixed/comparison.md)
(0.0513 to 0.0511 nm). RMSE on the 20 independent points rose from 0.0363
to 0.0375 nm.

## Rg convergence

- [ ] Pilot 90 ns of production (3,000 frames at 30 ps) in a separate
  campaign. Keep the 18 ns runs intact. Include the four samples whose
  first and second 9 ns means differed by more than 0.15 nm.

  | Batch | Sample | Second half − first half (nm) |
  | --- | --- | ---: |
  | Design | `vec_024` | −0.196 |
  | Region 01 | `vec_020` | +0.223 |
  | Region 02 | `vec_008` | −0.179 |
  | Independent test | `vec_004` | +0.192 |

- [ ] Include a few stable runs for comparison. Check running means with
  [plot.py](../plot.py) and compare block standard errors at 18 and 90 ns.
  Keep the independent test samples out of training.

## Posterior convergence

- [ ] Run multiple independently seeded NUTS chains for each fit. Investigate
  divergences before interpreting λ shifts. There were 25 per 1,000 draws
  in round 01 and 18 in round 02. Raising target acceptance from 0.80 to
  0.99 left 9 in round 01. Check effective sample sizes and between-chain R-hat.
- [ ] Repeat the [KL comparison](campaign_actr/custom_scripts/kl_divergence.py)
  across rounds and between chains of the same fit. The joint Gaussian
  estimate was 0.4091 nats from round 01 to rounds 01+02, versus 0.3548
  between round 01 runs with different sampler settings. Check whether
  the ARG and LEU marginal shifts persist across seeds.
- [ ] Reassess the need for round 03 using fixed LOSO regions and the same
  20 independent test points.
