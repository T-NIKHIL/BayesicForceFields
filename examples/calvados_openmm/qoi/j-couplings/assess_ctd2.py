"""Assess the CTD2 pilot and paired backmapping benchmark, without relaxation."""

import csv
import itertools
import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mdtraj as md
import numpy as np
from scipy.spatial import cKDTree

from ...utils import EXAMPLE_DIR, copy_config, setting
from .scalar_couplings import coupling_series, prepare_ca, summarize


def time_blocks(time_ps, block_ns):
    """Convert XTC times before differencing; float32 ns loses grid precision."""
    time_ns = np.asarray(time_ps, dtype=np.float64) / 1000
    dt = np.diff(time_ns)
    if len(dt) < 1 or not np.allclose(dt, dt[0]) or dt[0] <= 0:
        raise ValueError("assess_ctd2: expected a uniform increasing time grid")
    block_size = round(block_ns / dt[0])
    if block_size < 1:
        raise ValueError("assess_ctd2: block_ns is shorter than one frame interval")
    return time_ns, block_size


def reference_precision_error(reference, selected):
    """Allow microhertz platform rounding while rejecting mismatched AA frames."""
    if not np.allclose(reference, selected, atol=1e-5, rtol=0):
        raise ValueError("assess_ctd2: paired and dense AA reference values differ")
    return float(np.max(np.abs(reference - selected)))


def main():
    """Write dense-reference checks, paired errors and reviewable figures."""
    base = EXAMPLE_DIR
    options = setting("qoi", "assessment")
    output = base / options["output_dir"]
    if output.exists():
        raise FileExistsError(f"assess_ctd2: refusing to overwrite {output}")
    work = base / setting("qoi", "atomistic", "output_dir")
    trajectory = md.load(str(work / "production.xtc"), top=str(work / "protein.pdb"))
    ca = prepare_ca(trajectory, "roundtrip", "HSE", 0.6)
    sequence = "".join(r.code for r in trajectory.top.residues)
    with (base.parent / "calvados/c2_rg.csv").open() as handle:
        expected = next(row for row in csv.DictReader(handle) if row[""] == "CTD2")
    if sequence != expected["fasta"] or trajectory.n_residues != 83:
        raise ValueError("assess_ctd2: production sequence differs from CTD2")
    coefficients = [
        setting("qoi", "scalar_couplings", "karplus", key)
        for key in ("a_hz", "b_hz", "c_hz", "phase_deg")
    ]
    labels, _, values = coupling_series(
        trajectory,
        coefficients,
        setting("qoi", "scalar_couplings", "excluded_residues"),
    )
    time_ns, block_size = time_blocks(trajectory.time, options["block_ns"])
    mean, _, sem = summarize(values, block_size)
    count = len(values) // block_size
    block_j = values[: count * block_size].reshape(count, block_size, -1).mean(1)
    rg = md.compute_rg(ca)
    split = len(values) // 2
    half_difference = values[split:].mean(0) - values[:split].mean(0)
    omega_atoms, omega = md.compute_omega(trajectory)
    proline = [
        trajectory.top.atom(int(row[2])).residue.name == "PRO" for row in omega_atoms
    ]
    cis_fraction = float(np.mean(np.abs(omega[:, proline]) < np.pi / 2))
    heavy = [
        atom for atom in trajectory.top.atoms if atom.element != md.element.hydrogen
    ]
    sampled = trajectory[:: options["image_stride_frames"]]
    sampled_ca = ca[:: options["image_stride_frames"]]
    anchors = [
        next(atom.index for atom in r.atoms if atom.name == "CA")
        for r in trajectory.top.residues
    ]
    pairs = [[anchors[a.residue.index], a.index] for a in heavy]
    offsets = md.compute_displacements(sampled, pairs, periodic=True)
    residue_indices = [atom.residue.index for atom in heavy]
    heavy_xyz = sampled_ca.xyz[:, residue_indices] + offsets
    shifts = np.array(
        [v for v in itertools.product((-1, 0, 1), repeat=3) if v != (0, 0, 0)]
    )
    image_minimum = []
    for xyz, box in zip(heavy_xyz, sampled.unitcell_vectors):
        tree = cKDTree(xyz)
        image_minimum.append(
            min(float(tree.query(xyz + shift @ box)[0].min()) for shift in shifts)
        )
    report = {
        "sequence": sequence,
        "frames": len(trajectory),
        "atoms": trajectory.n_atoms,
        "time_range_ns": [float(time_ns[0]), float(time_ns[-1])],
        "ca_rg_mean_nm": float(rg.mean()),
        "ca_rg_sd_nm": float(rg.std()),
        "ca_rg_block_means_nm": [
            float(x.mean()) for x in rg[: count * block_size].reshape(count, block_size)
        ],
        "block_ns": options["block_ns"],
        "eligible_residues": len(labels),
        "aa_half_profile_difference_rmse_hz": float(
            np.sqrt(np.mean(half_difference**2))
        ),
        "proline_cis_fraction_over_frames_and_bonds": cis_fraction,
        "minimum_heavy_atom_periodic_image_distance_nm": min(image_minimum),
        "periodic_image_frames_checked": len(sampled),
        "interpretation": (
            "Paired reconstruction accuracy is distinct from ensemble convergence. "
            "Block SEM is a sampling diagnostic, not model accuracy or experiment."
        ),
    }
    output.mkdir(parents=True, exist_ok=False)
    copy_config(output / "config")
    gromacs = Path(sys.executable).with_name("gmx")
    if gromacs.is_file():
        with (output / "gromacs_energy.log").open("w") as log:
            subprocess.run(
                [
                    str(gromacs),
                    "energy",
                    "-f",
                    str(work / "production.edr"),
                    "-o",
                    str(output / "energy.xvg"),
                    "-xvg",
                    "none",
                ],
                input="Potential\nTemperature\nPressure\nDensity\n0\n",
                text=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        energy = np.loadtxt(output / "energy.xvg")
        report["energy_frame_means"] = dict(
            zip(
                ["potential_kj_mol", "temperature_k", "pressure_bar", "density_kg_m3"],
                energy[:, 1:].mean(0).tolist(),
            )
        )
    paired = np.load(base / options["roundtrip_dir"] / "per_frame.npz")
    if list(paired["labels"]) != labels:
        raise ValueError("assess_ctd2: round-trip residue labels differ")
    ref, reconstructed = paired["reference_j_hz"], paired["j_hz"]
    reference_error = reference_precision_error(ref, values[paired["frame_indices"]])
    delta = reconstructed - ref
    # Derive block duration from the frozen round-trip settings, not CG settings.
    frozen = json.loads((base / options["roundtrip_dir"] / "summary.json").read_text())
    paired_block = frozen["block_size"]
    bias, _, bias_sem = summarize(delta, paired_block)
    report["roundtrip"] = dict(
        frames=len(ref),
        cross_platform_reference_max_difference_hz=reference_error,
        mean_profile_rmse_hz=float(np.sqrt(np.mean(bias**2))),
        mean_absolute_profile_bias_hz=float(np.mean(np.abs(bias))),
        frame_rmse_hz=float(np.sqrt(np.mean(delta**2))),
        mean_bias_hz=float(delta.mean()),
        frame_pair_correlation=float(
            np.corrcoef(ref.ravel(), reconstructed.ravel())[0, 1]
        ),
        bias_removed_frame_rmse_hz=float(np.sqrt(np.mean((delta - delta.mean()) ** 2))),
        stride_vs_dense_reference_rmse_hz=float(
            np.sqrt(np.mean((ref.mean(0) - mean) ** 2))
        ),
        max_ca_displacement_nm=frozen["max_ca_displacement_nm"],
        mean_profile_correlation=float(
            np.corrcoef(ref.mean(0), reconstructed.mean(0))[0, 1]
        ),
        largest_absolute_bias_residues=[
            {"residue": labels[i], "bias_hz": float(bias[i])}
            for i in np.argsort(np.abs(bias))[::-1][:5]
        ],
    )
    cg_path = base / options["cg_dir"] / "per_frame.npz"
    cg = np.load(cg_path) if cg_path.is_file() else None
    if cg is not None:
        if list(cg["labels"]) != labels:
            raise ValueError("assess_ctd2: CG residue labels differ")
        report["cg_vs_aa_profile_rmse_hz"] = float(
            np.sqrt(np.mean((cg["j_hz"].mean(0) - mean) ** 2))
        )
    with (output / "per_residue.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "residue",
                "aa_dense_mean_hz",
                "aa_block_sem_hz",
                "aa_half_difference_hz",
                "roundtrip_bias_hz",
                "paired_bias_sem_hz",
                "cg_mean_hz",
            ]
        )
        cg_mean = cg["j_hz"].mean(0) if cg is not None else np.full(len(labels), np.nan)
        writer.writerows(
            zip(labels, mean, sem, half_difference, bias, bias_sem, cg_mean)
        )
    np.savez_compressed(
        output / "aa_reference.npz",
        labels=np.asarray(labels),
        time_ns=time_ns,
        j_hz=values,
        ca_rg_nm=rg,
        block_j_hz=block_j,
        image_check_time_ns=sampled.time / 1000,
        image_distance_nm=np.asarray(image_minimum),
    )
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), constrained_layout=True)
    axes[0].plot(time_ns, rg, lw=0.5)
    axes[0].set(xlabel="Production time (ns)", ylabel="Cα Rg (nm)")
    axes[1].plot(np.arange(count) * options["block_ns"], block_j.mean(1), "o-")
    axes[1].set(xlabel="Block start (ns)", ylabel="Mean J across residues (Hz)")
    fig.savefig(output / "aa_sampling_diagnostics.png", dpi=180)
    plt.close(fig)
    residue_numbers = [int(label.split(":")[1]) for label in labels]
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), constrained_layout=True)
    axes[0].errorbar(
        residue_numbers, ref.mean(0), yerr=sem, fmt=".-", label="AA reference"
    )
    axes[0].plot(residue_numbers, reconstructed.mean(0), ".-", label="AA → CA → cg2all")
    if cg is not None:
        axes[0].plot(
            residue_numbers, cg["j_hz"].mean(0), ".-", label="CALVADOS → cg2all"
        )
    axes[0].set(ylabel="Mean 3J(HN,Hα) (Hz)")
    axes[0].legend()
    axes[1].errorbar(residue_numbers, bias, yerr=bias_sem, fmt=".")
    axes[1].axhline(0, color="black", lw=0.6)
    axes[1].set(xlabel="CTD2 residue", ylabel="Paired mean bias (Hz)")
    fig.savefig(output / "j_coupling_profiles.png", dpi=180)
    plt.close(fig)
    fig = frame_pair_figure(ref, reconstructed)
    fig.savefig(output / "j_coupling_frame_pairs.png", dpi=180)
    plt.close(fig)
    (output / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(report, indent=2))


def frame_pair_figure(reference, reconstructed):
    """Show individual paired predictions separately from ensemble averages."""
    delta = reconstructed - reference
    correlation = np.corrcoef(reference.ravel(), reconstructed.ravel())[0, 1]
    rmse = np.sqrt(np.mean(delta**2))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    density = axes[0].hexbin(
        reference.ravel(), reconstructed.ravel(), gridsize=55, mincnt=1, bins="log"
    )
    low = min(reference.min(), reconstructed.min())
    high = max(reference.max(), reconstructed.max())
    axes[0].plot([low, high], [low, high], color="black", lw=1, ls="--")
    axes[0].set(
        xlabel="Original AA J (Hz)",
        ylabel="Reconstructed J (Hz)",
        title=f"Individual frame–residue pairs: r = {correlation:.3f}",
    )
    fig.colorbar(density, ax=axes[0], label="Number of pairs")
    axes[1].hist(delta.ravel(), bins=65, color="tab:orange", alpha=0.8)
    axes[1].axvline(0, color="black", ls="--", label="Zero error")
    axes[1].axvline(
        delta.mean(), color="tab:blue", label=f"Mean bias {delta.mean():+.3f} Hz"
    )
    axes[1].set(
        xlabel="Reconstructed − original J (Hz)",
        ylabel="Number of pairs",
        title=f"Framewise RMS difference = {rmse:.3f} Hz",
    )
    axes[1].legend()
    return fig


if __name__ == "__main__":
    main()
