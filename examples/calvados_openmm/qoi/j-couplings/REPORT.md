# Can backmapped CALVADOS structures predict backbone J couplings?

**CTD2 paired reconstruction experiment — 18 December 2026**

The calculation runs successfully and preserves much of the original
residue-dependent coupling pattern. Individual predictions have a pooled
correlation of **0.709** with the original AA predictions and an RMS
difference of **1.646 Hz**. Averaging over frames improves the profile
correlation to **0.856** and reduces the RMS difference to **0.683 Hz**.
There is a persistent mean shift of **+0.478 Hz**.

These are comparisons of calculated couplings. No experimental CTD2
J-coupling measurements were used.

## 1. Introduction: what is a J coupling?

Nuclear magnetic resonance (NMR) probes nuclei with magnetic moments.
Two such nuclei can influence one another through the electrons in their
connecting bonds. This interaction is called a **scalar coupling**, or
**J coupling**, and is reported in hertz (Hz). It contributes to the splitting
of peaks in an NMR spectrum.

Here we study **³J(HN,Hα)**: the coupling between a backbone amide hydrogen
and the hydrogen attached to the same residue's alpha carbon. The superscript
3 means that three chemical bonds connect the two nuclei:

```text
HN — N — Cα — Hα
```

The coupling depends on local backbone geometry. A **Karplus relationship**
approximates this dependence using a dihedral angle. Our implementation uses
the backbone angle phi, with a phase shift to express the relevant hydrogen
geometry:

\[
J(\phi)=7.09\cos^2(\phi-60^\circ)-1.42\cos(\phi-60^\circ)+1.55\quad\mathrm{Hz}.
\]

This is the Hu–Bax parameterization tabulated as `Bax1997` in
[MDTraj](https://mdtraj.readthedocs.io/en/latest/_modules/mdtraj/nmr/scalar_couplings.html).
Angles in the displayed equation are expressed in degrees.
The equation is an empirical forward model. We use it identically for the
original and reconstructed structures, allowing the comparison to isolate
the effect of reconstruction under that model.

An intrinsically disordered protein (IDP) visits many conformations. Its
measured solution J couplings reflect conformational averaging. To predict
an ensemble value, calculate J for every frame and then average:

\[
\langle J\rangle=\frac{1}{N}\sum_{k=1}^{N}J(\phi_k).
\]

Because the Karplus equation is nonlinear, calculating J from an average
angle generally gives a different answer. The sensitivity of couplings to
angle fluctuations is discussed by
[Lindorff-Larsen, Best and Vendruscolo](https://doi.org/10.1007/s10858-005-8873-0).

## 2. Hypothesis

CALVADOS represents each residue by one bead at the Cα position. It does
not explicitly contain the N, C and hydrogen positions needed for the
coupling model. The proposed calculation is:

```text
CALVADOS frame → cg2all reconstruction → phi angles → J couplings
                                                        ↓
                                              average across frames
```

**Hypothesis:** a single fixed-Cα reconstruction per frame retains enough
local backbone information to give useful J predictions and ensemble means.

We test this with paired structures whose original atomistic geometry is
known. This also measures information lost by reconstruction. Repeated
seed changes were not treated as independent samples of possible AA
structures; no stochastic reconstruction ensemble was generated.

No numerical acceptance threshold was declared beforehand. The experiment
therefore quantifies agreement and bias rather than producing a binary
pass/fail decision.

## 3. Experiment

### Protein and atomistic trajectory

We used the **83-residue, unphosphorylated CTD2 construct** from the CALVADOS
metadata. This is a fragment of the RNA polymerase II C-terminal domain.
Its complete sequence and input sources are in [the provenance notes](PROVENANCE.md).

A separate AA pilot ran for **100 ns production** using a99SB-disp,
its matching four-site water and bundled ion parameters, at **293 K and
0.12 M NaCl**. It used free charged termini, fixed protonation appropriate
to pH 7.5, and a 2 fs timestep. Minimization and 6.2 ns equilibration preceded
production and were excluded from the analysis. The trajectory contains
10,001 stored protein frames at 10 ps intervals.

### Primary test: compare the same frame before and after reconstruction

We selected **1,001 frames at 100 ps spacing** across the full production run.
For each selected frame:

1. Calculate phi and J directly from the original AA backbone.
2. Retain only the Cα coordinates and residue identities.
3. Make the chain whole across periodic boundaries and reconstruct it with
   cg2all's fixed-Cα checkpoint.
4. Calculate J from the reconstructed backbone using the same Karplus model.
5. Match original and reconstructed values by residue identity and frame.

[cg2all's fixed-coordinate mode](https://github.com/huhlim/cg2all#usages)
preserves the input Cα positions. The largest measured Cα displacement in
our paired test was **4.81 × 10⁻⁷ nm**. No minimization or MD was performed
on the reconstructed analysis structures.

We excluded proline, which lacks the relevant backbone HN, glycine, whose
two alpha hydrogens require separate treatment, and the chain start, where
the usual phi angle is unavailable. This leaves **60 residues**, giving
**60,060 paired frame–residue predictions**. These pairs share residues and
correlated frames; they are not 60,060 independent observations.

### Secondary test: run the calculation on CALVADOS

We also backmapped **500 frames at 1 ns spacing** from the completed 500 ns
CALVADOS trajectory for campaign sample **vec_000**. This demonstrates the
intended CG calculation. Its parameter vector is preserved with the input
data; the result belongs to this particular campaign point.

Comparing this separately sampled CG ensemble with the AA ensemble cannot
isolate reconstruction error. The paired AA test above performs that role.

### Why Rg convergence is not a requirement for the primary test

The primary question is whether a frame's calculated J values survive
reconstruction. The original and reconstructed structures are paired, so
the AA simulation need not have an equilibrium Rg distribution for this
comparison to be meaningful.

The conformations visited still define the scope of the test. An unsampled
conformational state could have a different reconstruction error. This
limits generalization without invalidating the paired measurements made here.

## 4. Results

### Individual frame predictions

| Metric across the paired frame–residue predictions | Result |
| --- | ---: |
| Pooled Pearson correlation | **0.709** |
| RMS difference | **1.646 Hz** |
| Mean signed difference, reconstructed minus original | **+0.478 Hz** |
| RMS difference after removing that one overall shift | **1.575 Hz** |

RMS difference is the square root of the average squared error: it measures
a typical discrepancy while giving more weight to larger deviations.
Correlation measures whether values vary together; it does not guarantee
that their absolute values agree. The pooled correlation includes both
variation between residues and variation between frames.

![Individual paired predictions and their errors](results/j_coupling_comparison/j_coupling_frame_pairs.png)

The reconstruction retains substantial local information, although individual
frame predictions can differ appreciably. Removing the overall bias leaves
most of the framewise spread.

### Ensemble-mean residue profiles

| Metric after averaging each residue over 1,001 frames | Result |
| --- | ---: |
| Pearson correlation between the two profiles | **0.856** |
| RMS difference between the profiles | **0.683 Hz** |
| Mean absolute difference between residue averages | **0.560 Hz** |

![Ensemble coupling profiles and paired mean bias](results/j_coupling_comparison/j_coupling_profiles.png)

**The orange and blue curves line up well in their overall pattern.** Most
peaks and troughs are retained. The lower panel shows the remaining offsets
more clearly than the overlaid profiles. The blue profile uses the paired
AA frames; the CSV also contains the dense AA mean from all stored frames.

Averaging reduces the overall discrepancy, but it does not remove systematic
residue-dependent errors. Examples are Ala2 (**+2.073 Hz**), Thr65
(**+1.484 Hz**) and Gln83 (**−1.438 Hz**). A single global offset therefore
cannot correct every residue. Terminal residues deserve particular attention
in a future validation set.

The AA mean profile from the 1,001 selected frames differs from the dense
10,001-frame AA mean by only **0.043 Hz RMS**. Frame selection contributes
much less to this particular comparison than reconstruction does.

Error bars use complete 10 ns blocks for AA sampling and paired bias. They
are sampling diagnostics; they do not include Karplus-model or experimental
uncertainty and should not be interpreted as a complete accuracy estimate.

### CG calculation and simulation checks

The CALVADOS-derived profile is shown in green. Its RMS difference from the
dense AA profile is **1.142 Hz**. This combines differences in ensembles,
force fields and reconstruction, so it is not a direct estimate of the
physical accuracy of CALVADOS.

The AA trajectory has substantial global conformational drift: Cα Rg has
a mean of **1.678 nm**, with 10 ns block means spanning **1.403–1.909 nm**.
The two halves' J profiles differ by **0.807 Hz RMS**. All observed proline
peptide bonds remain trans. These facts matter if this trajectory is later
used as an equilibrium reference; they do not overturn the paired test.
See the [sampling diagnostics](results/j_coupling_comparison/aa_sampling_diagnostics.png).

Production energy frames average **293.016 K**, **1.395 bar** and
**1007.652 kg/m³**. Checking 101 frames at 1 ns spacing gives a minimum
protein-heavy-atom distance to a periodic copy of **3.990 nm**. Corner-of-box
placement is consequently a visualization issue in those sampled frames.
The topology-only PDB also stores an earlier box; the production XTC/TPR
or final GRO contains the actual box geometry.

## 5. Implications for posterior inference

The reconstruction error can be represented as **forward-model discrepancy**
in the likelihood used to infer force-field parameters. It is distinct
from experimental observation noise. One possible Gaussian model for an
ensemble-averaged observation is

\[
y_i\sim\mathcal{N}\left(
\mu_i^{\mathrm{backmap}}(\theta)-b_i,
\sigma_{i,\mathrm{exp}}^2+
\sigma_{i,\mathrm{map\ mean}}^2+
\sigma_{i,\mathrm{sampling}}^2
\right),
\]

where the second argument is the variance, theta denotes force-field
parameters, and b describes reconstruction bias. Adding variances assumes
the corresponding error contributions are independent. Karplus-model and
GP-emulator uncertainty would need separate treatment when relevant.

BFF currently adds `tolerance²` to a learned or fixed nuisance variance in
its [likelihood](../../../../bff/bayes/likelihoods.py). That provides a place
for a simple discrepancy allowance, but the per-residue bias model above
has **not** been implemented. Bayesian treatment of forward-model uncertainty
and Karplus parameters has precedent in
[BICePs forward-model calibration](https://pmc.ncbi.nlm.nih.gov/articles/PMC11160882/).

For experimental ensemble means, the 1.646 Hz framewise RMS difference is
not automatically the correct likelihood width. Nor should it simply be
divided by the square root of the frame count: frames are correlated and
bias persists. A useful next analysis would estimate bias and uncertainty
of block-averaged predictions on held-out blocks or additional conformations.

## 6. Conclusions

1. **The proposed workflow runs successfully.** One fixed-Cα reconstruction
   per stored CG frame produces per-residue J values and ensemble means.
2. **The paired AA experiment is encouraging.** It retains much of the
   original coupling pattern, with stronger agreement for mean profiles
   than for individual predictions. The error is quantified rather than
   assumed negligible.
3. **Rg convergence is not a condition for this paired validation.** Broader
   conformational coverage is a question of transferability; an equilibrium
   reference or force-field validation would be a separate objective.
4. **J couplings are a plausible candidate GP observable.** Before using
   them quantitatively in posterior inference, assess sensitivity to the
   force-field parameters and calibrate reconstruction bias/discrepancy
   using held-out data. This experiment has not trained a GP or compared
   calculated J values with experimental CTD2 couplings.

The next useful step is to examine whether differences between CALVADOS
parameter sets can be resolved relative to this calibrated discrepancy.
No additional MD was submitted as part of this analysis.
