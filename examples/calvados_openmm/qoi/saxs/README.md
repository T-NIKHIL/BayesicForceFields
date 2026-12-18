# CTD2 SAXS observable

SAXS is a separate observable from [J couplings](../j-couplings/README.md), so
its data and future analyses live beside that experiment under `qoi/`.

```text
saxs/
  data/       published CTD2 scattering curves, Rg comparison and provenance
  model/      reserved for scattering-model assets and configuration
  results/    reserved for calculated profiles and comparisons
  tests/      reserved for SAXS-specific tests
```

Only published data have been acquired so far. No SAXS forward calculation,
model fit, reweighting or GP training has been run.

## Available data and scientific notes




Published numerical SAXS data were located in
[Jin & Gräter (2021), S1 Data](https://doi.org/10.1371/journal.pcbi.1008939.s014)
and saved, without modifying their contents, under `data/`:

| File | Contents |
| --- | --- |
| `ctd2_scattering_curves.dat` | 260 rows: q, experimental unphosphorylated CTD2 intensity, simulated unphosphorylated intensity, q, experimental phosphorylated intensity, simulated phosphorylated intensity. |
| `ctd2_rg_comparison.dat` | Published Rg comparison, including the experimental 26.14 Å value used in the CALVADOS metadata. |
| `source.json` | URLs, SHA256 hashes, column meanings, validation and experimental-match limitations. |

Read **columns 1 and 2** of `ctd2_scattering_curves.dat` for unphosphorylated experimental
CTD2, i.e. `np.loadtxt(path, usecols=(0, 1))`. The available range is
0.020–0.279 Å⁻¹ in steps of 0.001 Å⁻¹, following the original experimental
q convention. The supplement header says only q. Intensity is on the
publication's scale; do not assume absolute units. The other intensity
columns are simulations or a different phosphorylation state.

This is numerical figure data, **not yet a complete training reference**:

- No per-point uncertainty or covariance is included. Do not invent an
  error column or substitute the simulated curve as an experimental error.
  The [original experiment](https://doi.org/10.1038/ncomms15233) states that
  supporting data are available from the corresponding author on request.
- The 2021 Table 1 sequence matches our 83 residues, but the original
  experimental methods report a retained N-terminal GPG cloning artifact.
  Our simulations do not include it; reconcile the full construct before
  claiming an exact match.
- The original SAXS buffer was 80 mM Tris/HCl pH 7.5, 50 mM KCl, 10% glycerol
  and 5 mM DTT, with 4–11 mg/ml protein. This differs from the pilot's NaCl
  solution without glycerol. The 2021 figure caption instead labels the
  experimental curves 150 mM NaCl; this discrepancy remains unresolved.
  Temperature and the concentration of the specific replotted curve have
  not been independently established.
- The supplement reports an Rg error of 0.1 Å whereas `c2_rg.csv` uses
  0.05 nm. Existing CALVADOS metadata and submitted MD inputs were not changed.

BFF currently estimates a reference curve's correlation length and an
effective number of observations in
[`effective_observations.py`](../../../../bff/bayes/effective_observations.py).
The likelihood uses this number to reduce the weight of redundant bins;
it does not delete bins or whiten residuals. No Savitzky–Golay filter is
used in the current implementation. This correlation-length model describes
curve redundancy; it is not measured experimental noise covariance.

For SAXS, [Shannon-channel analysis / SHANUM](https://www.embl-hamburg.de/biosaxs/manuals/shanum.html)
provides an established approach to the information content and useful q
range. Smoothing alone does not produce independent observations. A future
SAXS target should propagate experimental uncertainties through any
compression and avoid counting the same redundancy correction twice.
No SAXS forward-calculation or GP-training code has been added yet.

