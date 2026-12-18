# Technical provenance

The scientific interpretation is in [REPORT.md](REPORT.md). This page records
how the data were produced and how to locate the retained inputs.

## Protein and MD protocol

The case-sensitive CTD2 row of `examples/calvados/c2_rg.csv` supplies the
83-residue sequence, 293 K, 0.12 M ionic-strength metadata and pH 7.5:

```text
FAGSGSNIYSPGNAYSPSSSNYSPNSPSYSPTSPSYSPSSPSYSPTSPCYSPTSPSYSPTSPNYTPVTPSYSPTSPNYSASPQ
```

The metadata cites [Jin & Gräter (2021)](https://doi.org/10.1371/journal.pcbi.1008939).
CTD2 is an RNA polymerase II C-terminal domain fragment.

| Item | Atomistic pilot protocol |
| --- | --- |
| Force field | Complete a99SB-disp GROMACS files, matching a99SBdisp four-site water and bundled c22 ions. |
| Chemistry | Unphosphorylated; neutral Cys/Tyr, one Cys and no disulfide; free NH3+/COO− termini. |
| Start | cg2all reconstruction of zero-based vec_000 CG frame 10000, around 100 ns; starting Cα Rg about 2.04 nm. |
| Solvent | Dodecahedral box with 2 nm initial padding; explicit 0.12 M NaCl and neutralization. |
| Preparation | Steepest-descent minimization; 0.2 ns restrained NVT; 1 ns restrained NPT; 5 ns unrestrained NPT. |
| Production | 100 ns NPT at 293 K and 1 bar; 2 fs timestep, H-bond LINCS constraints, rigid water. |
| Nonbonded | PME; 1 nm real-space and LJ cutoffs; potential shift and analytical energy/pressure dispersion correction. |
| Coupling | v-rescale thermostat, tau 1 ps; isotropic C-rescale barostat, tau 5 ps. |
| Storage | Protein-only XTC every 10 ps, production energies, full-system checkpoints and final coordinates. |

pH is represented by fixed protonation. The AA conditions follow the
CALVADOS metadata and do not exactly reproduce every component of the
original SAXS buffer, as discussed in the [SAXS notes](../saxs/README.md).

CALVADOS adds +1 e to the first residue bead and −1 e to the last. No
explicit ACE/NME cap beads are used. CTD2's terminal side chains are neutral,
so the AA free charged termini match this representation.

All 16 force-field files matched the authors' upstream Git blobs at commit
`25e729d64065aa4f5f61dc5e9036f8e6dd070a36`. The audit is retained in the launch
history archive. This is parameter-file verification; no cross-engine
energy comparison or cutoff-sensitivity study was performed. The
[force-field authors](https://github.com/paulrobustelli/Force-Fields) explain
the intended water/ion combination and recommend cross-engine energy checks.

## Data and model sources

| Local path | Origin and verification |
| --- | --- |
| `data/calvados/ctd2_calvados_topology.pdb` | Aurum vec_000 residue identities; 83 beads. Legacy box/element fields are bypassed by `cg_topology()`. |
| `data/calvados/ctd2_calvados_500ns.dcd` | Completed vec_000 trajectory; 50,000 frames, every 10 ps, 500 ns. Source SHA256 matches; final frame is readable. |
| `data/calvados/trajectory_source.json` | Transfer SHA256, header/reader counts and starting-frame verification. |
| `data/calvados/ctd2_calvados_parameters.json` | Exact campaign sample parameter vector. |
| `models/CalphaBasedModel-FIX.ckpt` | [Authors' cg2all checkpoint release](https://zenodo.org/records/8393343); verified MD5 `7fd6176c9d14ba2045484bb547b0e7de`. |
| `data/all_atom/ctd2_100ns/a99SBdisp_ff.tar` | Snapshot of existing Aurum `/home/thota/IDPAnneal/multitemp_aamd/forcefields/a99SBdisp.ff`. |
| `data/all_atom/ctd2_100ns/` | Full extracted final MD archive; protein topology/trajectory, system topology, checkpoints, logs and final structures retained. |

The standard cg2all checkpoint initialized the MD structure; the separate
FIX checkpoint was used for both coupling analyses. Karplus coefficients
7.09, −1.42, 1.55 Hz and phase −60° are read from the YAML.

## Remote storage and run history

Original CG source:

```text
/home/thota/BayesicForceFields/examples/calvados_openmm/ctd2/campaign_ctd2/vec_000/
```

Original AA run directory, unchanged by local cleanup:

```text
/home/thota/BayesicForceFields/examples/calvados_openmm/qoi/results/ctd2_aa_pilot/
```

The AA pilot finished in job **4456287** on 2026-12-18. Its original
`segment-4456287.tar` remains on Aurum. Its SHA256 is
`4672722e170e2db41e0f4d92ab50acaa9c5e22d31424a6cfdca7fe527ad6ee70`.
Every archived file was verified against the retained local extraction
before removing the duplicate local tar.

Initial MD job 4453222 stopped before minimization because the GROMACS
rank count was unspecified. The correction added `-ntmpi 1` alongside
`-ntomp 4`; job 4453231 resumed the prepared system, followed by bounded
continuation jobs. Original and corrected input bundles and launchers,
submission records and the force-field audit are consolidated in
`results/provenance/launch_history.tar.gz`.

The paired backmapping completed in **4456595**, and the CG calculation in
**4456602**. An earlier analysis launch, 4456590, lacked MDTraj in its driver
environment; the corrected launcher used the existing cg2all environment.
Those launch records are also in the history archive. All substantial
remote computation ran through Slurm and node-local scratch. No packages
were installed and no extra MD was submitted for the coupling benchmark.

The AA benchmark used frames 0, 10, ..., 10000 (1,001 total), with blocks
of 100 selected frames. The CG calculation used frames 0, 100, ..., 49900
(500 total), with blocks of 50 selected frames. Overall means include all
selected frames; block SEM uses only complete blocks. Frozen configuration,
commands and inference logs remain inside each result directory.

## File names and cleanup

The experiment now lives under `qoi/j-couplings/`. Models are beside `data/`,
and the AA files were flattened from `results/ctd2_all_atom_100ns/extracted/work/`
into `data/all_atom/ctd2_100ns/`, with the original force-field archive.
All 78 original AA files were verified unchanged by SHA256; see
`results/provenance/layout_changes.json`. Frozen logs and archived launchers
retain historical paths, including the original Aurum paths.

`vec_000` identifies the CALVADOS campaign parameter sample. The old name
`complete` distinguished the finished DCD from an earlier copy made while
the simulation was running. The renamed files now state their contents.

| Original path under the former qoi root | Current path under j-couplings |
| --- | --- |
| `data/ctd2_vec000.pdb` | `data/calvados/ctd2_calvados_topology.pdb` |
| `data/ctd2_vec000_complete.dcd` | `data/calvados/ctd2_calvados_500ns.dcd` |
| `data/ctd2_vec000_complete.json` | `data/calvados/trajectory_source.json` |
| `data/ctd2_vec000_lambda.json` | `data/calvados/ctd2_calvados_parameters.json` |
| `data/CalphaBasedModel-FIX.ckpt` | `models/CalphaBasedModel-FIX.ckpt` |
| `data/a99SBdisp_ff.tar` | `data/all_atom/ctd2_100ns/a99SBdisp_ff.tar` |
| `data/ctd2_saxs/fig4b.dat` | `../saxs/data/ctd2_scattering_curves.dat` |
| `data/ctd2_saxs/fig4cd.dat` | `../saxs/data/ctd2_rg_comparison.dat` |
| `data/ctd2_saxs/provenance.json` | `../saxs/data/source.json` |
| `results/ctd2_aa_pilot` | `data/all_atom/ctd2_100ns/` |
| `results/ctd2_roundtrip_100ns` | `results/j_couplings_aa_roundtrip` |
| `results/ctd2_cg_couplings` | `results/j_couplings_calvados` |
| `results/ctd2_benchmark_report` | `results/j_coupling_comparison` |
| `results/ctd2_benchmark_report/couplings.png` | `results/j_coupling_comparison/j_coupling_profiles.png` |
| `results/ctd2_benchmark_report/sampling.png` | `results/j_coupling_comparison/aa_sampling_diagnostics.png` |

Frozen configs, command records and archived launchers retain historical
paths exactly as submitted. When replaying one, translate input paths with
this table and select a fresh output directory. Current `config/qoi.yaml`
already uses the new names. Python entry-point names were kept stable.

The earlier partial `ctd2_vec000_snapshot.dcd` was removed after verifying
that every coordinate byte after its header matches the same prefix of the
finished trajectory. Its original length, checksum and header are retained
in `results/provenance/cleanup_manifest.json`; the MD starting frame was
also verified identical. The initial Cα structure is preserved in the
original AA input bundle inside the history archive.

About 382 MiB of verified duplicate local bundles/trajectory data were
removed. Every large analysis input member was checked against a retained
input, source file or frozen config, and every result-tar member against
its retained extraction. The partial report attempt and small launch records
were consolidated into the history archive. Finder metadata was removed.
No nested repositories were found under `qoi`; no external environment or
repository was removed. Remote run directories and extracted MD checkpoints
were left intact. The cleanup manifest records hashes and reasons.

For visualization, use the actual production box in the XTC/TPR or final
GRO. `protein.pdb` was written before solvation and stores an earlier box.

## SAXS data: a separate future observable

The published CTD2 scattering data and their scientific limitations are now
in the separate [SAXS experiment](../saxs/README.md), under `qoi/saxs/data/`.
