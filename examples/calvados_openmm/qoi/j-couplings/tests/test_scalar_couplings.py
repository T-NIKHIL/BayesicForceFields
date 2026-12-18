"""In-memory tests; no temporary files, trajectories, or external runs."""

import importlib
from unittest.mock import mock_open

import mdtraj as md
import numpy as np
import pytest

sc = importlib.import_module(
    "examples.calvados_openmm.qoi.j-couplings.scalar_couplings"
)


def test_legacy_cg_pdb_uses_identities_not_box_or_element(monkeypatch):
    text = (
        "ATOM      1    X PHE A   1       0.000   0.000 -15.770  1.00  0.00"
        "           F\n"
        "ATOM      2    A ALA A   2       0.000   0.000 -15.390  1.00  0.00"
        "           A\n"
        "CRYST1   deliberately malformed box fields\n"
    )
    monkeypatch.setattr(sc.Path, "read_text", lambda p: text)
    top = sc.cg_topology("legacy.pdb")
    assert [(r.name, r.resSeq) for r in top.residues] == [("PHE", 1), ("ALA", 2)]
    assert [a.name for a in top.atoms] == ["CA", "CA"]


def ca_trajectory():
    top = md.Topology()
    chain = top.add_chain()
    for i, (name, bead) in enumerate(
        zip(["ALA", "HIS", "GLY", "SER"], ["X", "H", "G", "Z"]), start=1
    ):
        residue = top.add_residue(name, chain, resSeq=i)
        top.add_atom(bead, md.element.carbon, residue)
    xyz = np.array(
        [[[0.8, 0, 0], [0.18, 0, 0], [0.56, 0, 0], [0.94, 0.1, 0]]], dtype=float
    )
    return md.Trajectory(
        xyz, top, unitcell_lengths=[[1, 1, 1]], unitcell_angles=[[90, 90, 90]]
    )


def aa_trajectory():
    top = md.Topology()
    chain = top.add_chain()
    xyz = []
    for i, name in enumerate(["ALA", "GLY", "PRO", "SER"]):
        residue = top.add_residue(name, chain, resSeq=i + 1)
        for atom, element, offset in [
            ("N", md.element.nitrogen, [-0.12, 0.03, 0.02]),
            ("CA", md.element.carbon, [0, 0, 0]),
            ("C", md.element.carbon, [0.12, 0.02, -0.02]),
        ]:
            top.add_atom(atom, element, residue)
            xyz.append(np.array(offset) + [0.38 * i, 0, 0])
    xyz = np.repeat(np.array(xyz)[None], 5, axis=0)
    xyz[1:, 9, 2] += np.array([0.02, -0.04, 0.06, -0.08])
    return md.Trajectory(xyz, top)


def test_ca_conversion_unwraps_and_keeps_source():
    original = ca_trajectory()
    xyz = original.xyz.copy()
    converted = sc.prepare_ca(original, "cg", "HSE", 0.6)
    assert [a.name for a in converted.top.atoms] == ["CA"] * 4
    assert [r.name for r in converted.top.residues] == ["ALA", "HSE", "GLY", "SER"]
    assert converted.top.n_bonds == 3
    assert converted.unitcell_vectors is None
    np.testing.assert_allclose(
        np.diff(converted.xyz, axis=1),
        [[[0.38, 0, 0], [0.38, 0, 0], [0.38, 0.1, 0]]],
        atol=1e-6,
    )
    np.testing.assert_array_equal(original.xyz, xyz)
    assert original.top.residue(1).name == "HIS"


def test_ca_conversion_rejects_bad_units_and_numbering():
    original = ca_trajectory()
    original.unitcell_lengths = None
    with pytest.raises(ValueError, match="distances"):
        sc.prepare_ca(original, "cg", "HSE", 0.6)
    original = ca_trajectory()
    original.top.residue(2).resSeq = 10
    with pytest.raises(ValueError, match="numbering gap"):
        sc.prepare_ca(original, "cg", "HSE", 0.6)


def test_ca_conversion_rejects_nonfinite():
    original = ca_trajectory()
    original.xyz[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        sc.prepare_ca(original, "cg", "HSE", 0.6)


def test_ca_conversion_unwraps_triclinic_box():
    original = ca_trajectory()
    original.unitcell_lengths = [[2, 2, 2]]
    original.unitcell_angles = [[60, 60, 90]]
    # Translate one bead by a non-orthogonal lattice vector. All Cartesian
    # displacements after unwrapping must remain those of the original chain.
    original.xyz[:] = [[[0, 0, 0], [0.38, 0, 0], [0.76, 0, 0], [1.14, 0.1, 0]]]
    original.xyz[0, 2] += original.unitcell_vectors[0, 2]
    converted = sc.prepare_ca(original, "cg", "HSE", 0.6)
    np.testing.assert_allclose(
        np.diff(converted.xyz, axis=1),
        [[[0.38, 0, 0], [0.38, 0, 0], [0.38, 0.1, 0]]],
        atol=1e-6,
    )


def test_roundtrip_ca_selection_uses_names():
    original = aa_trajectory()
    converted = sc.prepare_ca(original, "roundtrip", "HSE", 0.6)
    selected = original.xyz[:, [1, 4, 7, 10]]
    np.testing.assert_allclose(
        converted.xyz, selected - selected.mean(axis=1, keepdims=True), atol=1e-7
    )


def test_couplings_match_mdtraj_and_exclude_missing_nh_and_glycine():
    original = aa_trajectory()
    indices, expected = md.compute_J3_HN_HA(original, model="Bax1997")
    labels, phi, values = sc.coupling_series(
        original, [7.09, -1.42, 1.55, -60], ["PRO", "GLY"]
    )
    keep = [original.top.atom(int(row[1])).residue.name == "SER" for row in indices]
    assert labels == ["0:4:SER"]
    np.testing.assert_allclose(values, expected[:, keep], atol=2e-6)
    assert phi.shape == values.shape == (5, 1)
    # This fixture must distinguish averaging J from J at the mean phi.
    cosine = np.cos(phi.mean(axis=0) - np.pi / 3)
    assert not np.allclose(values.mean(axis=0), 7.09 * cosine**2 - 1.42 * cosine + 1.55)


def test_missing_backbone_is_an_error():
    original = aa_trajectory()
    broken = original.atom_slice([i for i in range(original.n_atoms) if i != 11])
    with pytest.raises(ValueError, match="missing backbone"):
        sc.coupling_series(broken, [7.09, -1.42, 1.55, -60], ["PRO", "GLY"])


def test_block_sem_uses_blocks_and_mean_keeps_remainder():
    values = np.array([[1], [3], [5], [7], [100]])
    mean, std, sem = sc.summarize(values, 2)
    np.testing.assert_allclose(mean, [23.2])
    np.testing.assert_allclose(std, values.std(axis=0, ddof=1))
    np.testing.assert_allclose(sem, [2])
    assert np.isnan(sc.summarize(values[:1], 2)[2]).all()
    with pytest.raises(ValueError, match="finite"):
        sc.summarize([[np.nan]], 2)


def test_frame_selection_preserves_original_indices(monkeypatch):
    original = aa_trajectory()
    monkeypatch.setattr(
        sc.md,
        "iterload",
        lambda *a, **k: iter([original[:2], original[2:4], original[4:]]),
    )
    selected, indices = sc.load_frames("input.pdb", "input.dcd", 1, 5, 2, 2)
    np.testing.assert_array_equal(indices, [1, 3])
    np.testing.assert_allclose(selected.xyz, original.xyz[[1, 3]])


def test_main_stages_and_pairs_roundtrip_without_external_run(monkeypatch):
    monkeypatch.setattr(sc, "copy_config", lambda destination: None)
    original = aa_trajectory()
    options = dict(
        mode="roundtrip",
        topology="input.pdb",
        trajectory="input.dcd",
        checkpoint="model.ckpt",
        output_dir="qoi/results/test-not-written",
        backmap_command=["convert_cg2all"],
        device="cpu",
        histidine="HSE",
        max_ca_distance_nm=0.6,
        frames=dict(start=0, stop=5, stride=1),
        chunk_size=5,
        block_size=2,
        excluded_residues=["PRO", "GLY"],
        karplus=dict(a_hz=7.09, b_hz=-1.42, c_hz=1.55, phase_deg=-60),
    )

    def setting(*keys):
        value = options
        for key in keys[2:]:
            value = value[key]
        return value

    monkeypatch.setattr(sc, "setting", setting)
    monkeypatch.setattr(sc, "load_frames", lambda *a: (original, np.arange(5)))
    monkeypatch.setattr(sc.Path, "is_file", lambda p: True)
    monkeypatch.setattr(sc.Path, "exists", lambda p: False)
    monkeypatch.setattr(sc.Path, "mkdir", lambda *a, **k: None)
    monkeypatch.setattr(sc.Path, "read_bytes", lambda p: b"settings")
    monkeypatch.setattr(sc.Path, "write_bytes", lambda *a: None)
    written = {}
    monkeypatch.setattr(
        sc.Path, "write_text", lambda p, text: written.update({p.name: text})
    )
    monkeypatch.setattr(sc.Path, "open", mock_open())
    monkeypatch.setattr(md.Trajectory, "save_pdb", lambda *a: None)
    monkeypatch.setattr(md.Trajectory, "save_dcd", lambda *a: None)
    monkeypatch.setattr(sc.md, "load", lambda *a, **k: original)
    monkeypatch.setattr(sc.np, "savez_compressed", lambda *a, **k: None)
    calls = []
    monkeypatch.setattr(sc.subprocess, "run", lambda argv, **k: calls.append(argv))
    sc.main()
    assert len(calls) == 1
    assert "--fix" in calls[0]
    assert "--ckpt" in calls[0]
    report = sc.json.loads(written["summary.json"])
    assert report["roundtrip_mean_profile_rmse_hz"] == 0
    assert report["roundtrip_frame_rmse_hz"] == 0


def test_main_refuses_overwrite_before_loading(monkeypatch):
    monkeypatch.setattr(sc.Path, "is_file", lambda p: True)
    monkeypatch.setattr(sc.Path, "exists", lambda p: True)

    # A full config is exercised above; this check targets the public guard.
    def setting(*keys):
        if keys[-1] == "backmap_command":
            return ["convert_cg2all"]
        return "placeholder"

    monkeypatch.setattr(sc, "setting", setting)
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        sc.main()
