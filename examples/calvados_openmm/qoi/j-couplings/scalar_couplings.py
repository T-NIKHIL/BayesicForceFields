"""Backmap stored CALVADOS frames and average 3J(HN, HA), without MD.

Run from the repository root with
``python -m examples.calvados_openmm.qoi.j-couplings.scalar_couplings``.
All run options come from config/qoi.yaml via utils.setting().
"""

import csv
import json
import subprocess
from pathlib import Path

import mdtraj as md
import numpy as np

from ...utils import EXAMPLE_DIR, SETTINGS_FILES, copy_config, setting


def cg_topology(path):
    """Read identities only: legacy CG PDB box/element fields are nonstandard."""
    top = md.Topology()
    chains = {}
    seen = set()
    for line in Path(path).read_text().splitlines():
        if not line.startswith("ATOM  "):
            continue
        chain_id, number = line[21], int(line[22:26])
        key = (chain_id, number)
        if key in seen:
            raise ValueError(f"scalar_couplings: duplicate bead {key} in {path}")
        seen.add(key)
        if chain_id not in chains:
            chains[chain_id] = top.add_chain()
        residue = top.add_residue(line[17:20].strip(), chains[chain_id], resSeq=number)
        top.add_atom("CA", md.element.carbon, residue)
    if not seen:
        raise ValueError(f"scalar_couplings: no CG ATOM records in {path}")
    return top


def load_frames(topology, trajectory, start, stop, stride, chunk_size):
    """Load only the selected original frame indices; stop is exclusive."""
    if start < 0 or stride < 1 or chunk_size < 1:
        raise ValueError("scalar_couplings: invalid frames or chunk_size setting")
    if stop is not None and stop <= start:
        raise ValueError("scalar_couplings: frames.stop must exceed frames.start")
    selected, indices = [], []
    offset = 0
    top = topology if isinstance(topology, md.Topology) else str(topology)
    for chunk in md.iterload(str(trajectory), top=top, chunk=chunk_size):
        frames = offset + np.arange(len(chunk))
        keep = (frames >= start) & ((frames - start) % stride == 0)
        if stop is not None:
            keep &= frames < stop
        if keep.any():
            selected.append(chunk[keep])
            indices.extend(frames[keep].tolist())
        offset += len(chunk)
        if stop is not None and offset >= stop:
            break
    if not selected:
        raise ValueError(f"scalar_couplings: no selected frames in {trajectory}")
    return md.join(selected), np.asarray(indices)


def prepare_ca(traj, mode, histidine, max_ca_distance_nm):
    """Make a whole, single-chain CA trajectory without changing the source.

    CALVADOS has one bead per residue, with arbitrary bead atom names.
    Round-trip inputs instead contain atomistic N/CA/C coordinates.
    MDTraj supplies minimum-image displacements for periodic boxes.
    """
    if mode not in {"cg", "roundtrip"}:
        raise ValueError("scalar_couplings: mode must be cg or roundtrip")
    if histidine not in {"HSD", "HSE"}:
        raise ValueError("scalar_couplings: histidine must be HSD or HSE")
    if traj.top.n_chains != 1 or traj.top.n_residues < 3:
        raise ValueError(
            "scalar_couplings: input needs one protein chain, >=3 residues"
        )
    if not np.isfinite(traj.xyz).all():
        raise ValueError("scalar_couplings: input contains nonfinite coordinates")
    top = md.Topology()
    chain = top.add_chain()
    atoms = []
    previous = None
    for residue in traj.top.residues:
        name = residue.name
        if name in {"HIS", "HSD", "HSE", "HID", "HIE"}:
            name = histidine
        elif (
            name
            not in (
                "ALA ARG ASN ASP CYS GLN GLU GLY ILE LEU LYS MET PHE PRO SER THR "
                "TRP TYR VAL"
            ).split()
        ):
            raise ValueError(f"scalar_couplings: unsupported residue {residue}")
        if mode == "cg":
            candidates = list(residue.atoms)
        else:
            candidates = [atom for atom in residue.atoms if atom.name == "CA"]
        if len(candidates) != 1:
            raise ValueError(f"scalar_couplings: {residue} needs exactly one CA/bead")
        if previous is not None and residue.resSeq != previous.residue.resSeq + 1:
            raise ValueError(f"scalar_couplings: residue numbering gap at {residue}")
        atoms.append(candidates[0].index)
        new_residue = top.add_residue(name, chain, resSeq=residue.resSeq)
        atom = top.add_atom("CA", md.element.carbon, new_residue)
        if previous is not None:
            top.add_bond(previous, atom)
        previous = atom
    xyz = traj.xyz[:, atoms].astype(np.float64, copy=True)
    steps = np.diff(xyz, axis=1)
    if traj.unitcell_vectors is not None:
        box = traj.unitcell_vectors
        if not np.isfinite(box).all() or np.any(np.linalg.det(box) <= 0):
            raise ValueError("scalar_couplings: invalid periodic box")
        pairs = np.column_stack([atoms[:-1], atoms[1:]])
        steps = md.compute_displacements(traj, pairs, periodic=True).astype(float)
    distances = np.linalg.norm(steps, axis=-1)
    if (
        not np.isfinite(max_ca_distance_nm)
        or max_ca_distance_nm <= 0
        or np.any(distances <= 0)
        or np.any(distances > max_ca_distance_nm)
    ):
        raise ValueError(
            "scalar_couplings: invalid consecutive CA distances (nm range "
            f"{distances.min():.4g}..{distances.max():.4g}); check units, "
            "periodic box, and qoi.scalar_couplings.max_ca_distance_nm"
        )
    xyz[:, 1:] = xyz[:, :1] + np.cumsum(steps, axis=1)
    xyz -= xyz.mean(axis=1, keepdims=True)
    # Do not pass a box to cg2all: the chain has already been made whole.
    return md.Trajectory(xyz, top, time=traj.time)


def coupling_series(traj, coefficients, excluded_residues):
    """Return residue identities and per-frame couplings from atomistic phi.

    Formula and coefficient convention follow MDTraj's compute_J3_HN_HA:
    J = A*cos(phi + phi0)^2 + B*cos(phi + phi0) + C, in Hz.
    phi0 is supplied in degrees; phi itself is computed in radians.
    """
    indices, phi = md.compute_phi(traj, periodic=True)
    residues = [traj.top.atom(int(row[1])).residue for row in indices]
    keep = [r.name not in excluded_residues for r in residues]
    residues = [r for r, valid in zip(residues, keep) if valid]
    phi = phi[:, keep].astype(np.float64)
    expected = [
        r
        for chain in traj.top.chains
        for r in list(chain.residues)[1:]
        if r.name not in excluded_residues
    ]
    if [r.index for r in residues] != [r.index for r in expected]:
        raise ValueError("scalar_couplings: missing backbone phi atoms or chain breaks")
    if not residues or not np.isfinite(phi).all():
        raise ValueError("scalar_couplings: no valid finite backbone phi angles")
    a, b, c, phase = coefficients
    if not np.isfinite(coefficients).all():
        raise ValueError("scalar_couplings: nonfinite Karplus coefficients")
    cosine = np.cos(phi + np.deg2rad(phase))
    values = a * cosine**2 + b * cosine + c
    labels = [
        f"{r.chain.index}:{r.resSeq}:"
        f"{'HIS' if r.name in {'HSD', 'HSE', 'HID', 'HIE'} else r.name}"
        for r in residues
    ]
    return labels, phi, values


def summarize(values, block_size):
    """Mean, frame SD, and SEM across complete contiguous block means.

    Block SEM is a convergence diagnostic, not a forward-model error.
    Its reliability depends on choosing blocks longer than correlations.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError("scalar_couplings: expected finite (frames, residues) array")
    if block_size < 1:
        raise ValueError("scalar_couplings: block_size must be positive")
    count = len(values) // block_size
    sem = np.full(values.shape[1], np.nan)
    if count >= 2:
        blocks = values[: count * block_size].reshape(count, block_size, -1)
        sem = blocks.mean(axis=1).std(axis=0, ddof=1) / np.sqrt(count)
    std = values.std(axis=0, ddof=1) if len(values) > 1 else sem.copy()
    return values.mean(axis=0), std, sem


def main():
    """Run the configured experiment into a new output directory."""
    mode = setting("qoi", "scalar_couplings", "mode")
    topology = setting("qoi", "scalar_couplings", "topology")
    trajectory = setting("qoi", "scalar_couplings", "trajectory")
    checkpoint = setting("qoi", "scalar_couplings", "checkpoint")
    output = setting("qoi", "scalar_couplings", "output_dir")
    command = setting("qoi", "scalar_couplings", "backmap_command")
    device = setting("qoi", "scalar_couplings", "device")
    histidine = setting("qoi", "scalar_couplings", "histidine")
    max_distance = setting("qoi", "scalar_couplings", "max_ca_distance_nm")
    frames = setting("qoi", "scalar_couplings", "frames")
    start = setting("qoi", "scalar_couplings", "frames", "start")
    stop = setting("qoi", "scalar_couplings", "frames", "stop")
    stride = setting("qoi", "scalar_couplings", "frames", "stride")
    chunk_size = setting("qoi", "scalar_couplings", "chunk_size")
    block_size = setting("qoi", "scalar_couplings", "block_size")
    excluded = setting("qoi", "scalar_couplings", "excluded_residues")
    coefficients = [
        setting("qoi", "scalar_couplings", "karplus", key)
        for key in ("a_hz", "b_hz", "c_hz", "phase_deg")
    ]
    paths = []
    for key, value in (
        ("topology", topology),
        ("trajectory", trajectory),
        ("checkpoint", checkpoint),
    ):
        if not value:
            raise ValueError(
                f"scalar_couplings: set qoi.scalar_couplings.{key} in "
                f"{SETTINGS_FILES['qoi']}"
            )
        path = (EXAMPLE_DIR / Path(value)).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"scalar_couplings: {key}: {path}")
        paths.append(path)
    topology, trajectory, checkpoint = paths
    if (
        not isinstance(command, list)
        or not command
        or not all(isinstance(part, str) and part for part in command)
    ):
        raise ValueError("scalar_couplings: backmap_command must be a list of strings")
    output = (EXAMPLE_DIR / Path(output)).resolve()
    if output.exists():
        raise FileExistsError(f"scalar_couplings: refusing to overwrite {output}")
    print(f"Loading {mode} frames from {trajectory}", flush=True)
    source, frame_indices = load_frames(
        cg_topology(topology) if mode == "cg" else topology,
        trajectory,
        start,
        stop,
        stride,
        chunk_size,
    )
    if mode == "roundtrip":
        # Public trajectories may include ions and terminal caps. Retain every
        # atom of each protein residue that has a CA; omit caps/solvent/ions.
        protein_residues = {
            a.residue.index
            for a in source.top.atoms
            if a.name == "CA" and a.residue.is_protein
        }
        protein_atoms = [
            a.index for a in source.top.atoms if a.residue.index in protein_residues
        ]
        if not protein_atoms:
            raise ValueError("scalar_couplings: no protein CA residues in reference")
        source = source.atom_slice(protein_atoms)
    ca = prepare_ca(source, mode, histidine, max_distance)
    output.mkdir(parents=True, exist_ok=False)
    copy_config(output / "config")
    ca[0].save_pdb(str(output / "ca.pdb"))
    ca.save_dcd(str(output / "ca.dcd"))
    argv = [
        *command,
        "-p",
        str(output / "ca.pdb"),
        "-d",
        str(output / "ca.dcd"),
        "-o",
        str(output / "aa.dcd"),
        "-opdb",
        str(output / "aa.pdb"),
        "--cg",
        "CalphaBasedModel",
        "--fix",
        "--ckpt",
        str(checkpoint),
        "--device",
        device,
        "--batch",
        "1",
        "--proc",
        "1",
    ]
    (output / "command.json").write_text(json.dumps(argv, indent=2) + "\n")
    print(f"Backmapping {len(ca)} frames; log: {output / 'cg2all.log'}", flush=True)
    # Explicit existing checkpoint prevents cg2all's automatic model download.
    with (output / "cg2all.log").open("w") as log:
        try:
            subprocess.run(argv, check=True, stdout=log, stderr=subprocess.STDOUT)
        except (OSError, subprocess.CalledProcessError) as error:
            raise RuntimeError(
                f"scalar_couplings: cg2all failed; inspect {output / 'cg2all.log'}"
            ) from error
    aa = md.load(str(output / "aa.dcd"), top=str(output / "aa.pdb"))
    if len(aa) != len(ca) or aa.top.n_residues != ca.top.n_residues:
        raise ValueError("scalar_couplings: backmapped frame/residue count changed")
    reconstructed_ca = prepare_ca(aa, "roundtrip", histidine, max_distance)
    before_ids = [(r.resSeq, r.name) for r in ca.top.residues]
    after_ids = [(r.resSeq, r.name) for r in reconstructed_ca.top.residues]
    if before_ids != after_ids:
        raise ValueError("scalar_couplings: backmapped residue identities changed")
    labels, phi, values = coupling_series(aa, coefficients, excluded)
    mean, std, sem = summarize(values, block_size)
    arrays = dict(
        frame_indices=frame_indices, labels=np.asarray(labels), phi_rad=phi, j_hz=values
    )
    metadata = {
        "mode": mode,
        "topology": str(topology),
        "trajectory": str(trajectory),
        "checkpoint": str(checkpoint),
        "frames": frames,
        "n_frames": len(aa),
        "coupling": "3J(HN,HA)",
        "coefficients_A_B_C_phase_deg": coefficients,
        "histidine": histidine,
        "excluded_residues": excluded,
        "block_size": block_size,
        "complete_blocks": len(aa) // block_size,
        "block_sem_frames": len(aa) // block_size * block_size,
        "max_ca_displacement_nm": float(
            np.linalg.norm(reconstructed_ca.xyz - ca.xyz, axis=-1).max()
        ),
        "interpretation": "Forward prediction, not experimental validation.",
    }
    with (output / "couplings.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["residue", "mean_hz", "frame_sd_hz", "block_sem_hz"])
        writer.writerows(zip(labels, mean, std, sem))
    if mode == "roundtrip":
        original_labels, original_phi, original = coupling_series(
            source, coefficients, excluded
        )
        # Match paired data by residue identity, never an incidental column order.
        if set(labels) != set(original_labels):
            raise ValueError("scalar_couplings: round-trip residue identities differ")
        columns = [original_labels.index(label) for label in labels]
        original, original_phi = original[:, columns], original_phi[:, columns]
        delta = values - original
        arrays.update(reference_j_hz=original, reference_phi_rad=original_phi)
        metadata["roundtrip_mean_profile_rmse_hz"] = float(
            np.sqrt(np.mean(delta.mean(axis=0) ** 2))
        )
        metadata["roundtrip_frame_rmse_hz"] = float(np.sqrt(np.mean(delta**2)))
        metadata["roundtrip_mean_bias_hz"] = float(delta.mean())
        with (output / "roundtrip.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "residue",
                    "original_mean_hz",
                    "backmapped_mean_hz",
                    "bias_hz",
                    "frame_rmse_hz",
                ]
            )
            writer.writerows(
                zip(
                    labels,
                    original.mean(axis=0),
                    mean,
                    delta.mean(axis=0),
                    np.sqrt((delta**2).mean(axis=0)),
                )
            )
    np.savez_compressed(output / "per_frame.npz", **arrays)
    (output / "summary.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    )
    print(f"Saved {len(labels)} residue averages to {output}", flush=True)


if __name__ == "__main__":
    main()
