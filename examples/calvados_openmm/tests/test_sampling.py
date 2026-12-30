"""Check Sobol selection and campaign inputs without running MD."""

import io
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from bff.qoi.dataset import QoIDataset
from examples.calvados_openmm import run_pilot_openmm as pilot
from examples.calvados_openmm import sample_points as sampling
from examples.calvados_openmm import utils


def test_campaign_bead_labels_without_pilot_selection(monkeypatch):
    monkeypatch.setattr(pilot, "PROTEIN_ID", None)
    records = [{"type": "X", "base": "D"}, {"type": "Z", "base": "Y"}]
    topology = pilot.build_topology(records, ["D", "Y"])
    write = Mock()
    monkeypatch.setattr(Path, "write_text", write)
    positions = pilot.input_positions(records)
    pilot.write_pdb(Path("test.pdb"), records, positions, 10, "test")
    assert [r.name for r in topology.residues()] == ["ASP1", "TYR2"]
    lines = write.call_args.args[0].splitlines()
    assert "ASP" in lines[1] and "TYR" in lines[2]


def test_single_design_row_starts_test_at_one(monkeypatch):
    campaign = Path("campaign_hst5")
    monkeypatch.setattr(sampling, "set_campaign", lambda pointer: campaign)
    options = dict(mode="test", out_dir=None, start_row=None)
    monkeypatch.setattr(sampling, "setting", lambda section, key: options[key])
    monkeypatch.setattr(sampling, "region_rounds", lambda: [])
    monkeypatch.setattr(Path, "is_file", lambda path: path.name == "sobol_points.txt")
    load = np.loadtxt
    row = io.StringIO("0.5 " * 20)
    monkeypatch.setattr(np, "loadtxt", lambda path, **kwargs: load(row, **kwargs))
    run = Mock()
    monkeypatch.setattr(sampling, "test_mode", run)
    sampling.main(["Hst5"])
    run.assert_called_once_with("Hst5", 1, campaign, Path("campaign_hst5_test"), [])


def test_region_selection_replaces_too_close_candidates(monkeypatch):
    options = dict(regions="0", n_points=2, n_dims_split=1, candidate_batch=2)
    monkeypatch.setattr(sampling, "setting", lambda section, key: options[key])
    monkeypatch.setattr(sampling, "parameter_names", lambda: ("lambda ASP",))
    monkeypatch.setattr(sampling, "active_columns", lambda names, protein: [0])
    context = Mock(X=np.array([[0.5]])), [0], np.array([0.5]), ["lambda ASP"]
    monkeypatch.setattr(sampling, "region_context", lambda *args: context)
    ranking = {0: 0.3, 1: 0.1}, [0, 1]
    monkeypatch.setattr(sampling, "fold_rmse_ranking", lambda *args: ranking)
    batches = [np.array([[0.1], [0.15]]), np.array([[0.4], [0.9]])]
    monkeypatch.setattr(sampling, "continuation", Mock(side_effect=batches))
    write = Mock()
    monkeypatch.setattr(sampling, "write_outputs", write)
    sampling.region_mode("Hst5", 32, Path("campaign_hst5"), Path("out"), [])
    _, _, table, report = write.call_args.args
    assert table["source_row"].tolist() == [32, 34]
    assert report["rows_consumed_through"] == 35


def test_continuation_rejects_mismatched_design(monkeypatch):
    monkeypatch.setattr(np, "loadtxt", lambda *args, **kwargs: np.zeros((1, 20)))
    monkeypatch.setattr(sampling, "sobol_points", lambda *args: np.ones((2, 20)))
    with pytest.raises(SystemExit, match="sobol_points.txt"):
        sampling.continuation("Hst5", Path("campaign_hst5"), 1, 1)


def test_selected_rounds_preserve_sample_pairs_and_column_order(monkeypatch):
    root = Path("campaign_hst5")
    design = QoIDataset(
        name="rg_hst5", X=[[0.1, 0.2]], y=[[1.1]], y_ref=[1.3],
        parameter_names=("lambda ASP", "lambda TYR"), sample_ids=("vec_000",),
        metadata={"temperature_k": 293},
    )
    second = replace(
        design, X=[[0.4, 0.3]], y=[[1.2]], parameter_names=design.parameter_names[::-1]
    )
    datasets = {
        root / "rg_hst5.pt": design,
        Path("campaign_hst5_region_02/rg_hst5.pt"): second,
        Path("campaign_hst5_region_03/rg_hst5.pt"): replace(
            design, X=[[0.5, 0.6]], y=[[1.4]]
        ),
    }
    monkeypatch.setattr(Path, "is_file", lambda path: path in datasets)
    monkeypatch.setattr(QoIDataset, "load", lambda path: datasets[Path(path)])
    monkeypatch.setattr(sampling, "active_columns", lambda names, protein: [0, 1])
    path = root / "rg_hst5.pt"
    data, _ = sampling.load_active_dataset(path, "Hst5", [2, 3])
    np.testing.assert_array_equal(data.X, [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])
    np.testing.assert_array_equal(data.y[:, 0], [1.1, 1.2, 1.4])
    assert data.sample_ids == ("vec_000", "region_02/vec_000", "region_03/vec_000")
    assert data.metadata["n_samples"] == 3
    assert design.metadata == {"temperature_k": 293}
    with pytest.raises(SystemExit, match="region_01"):
        sampling.load_active_dataset(path, "Hst5", [1])
    second.y_ref = np.array([1.5])
    with pytest.raises(ValueError, match="Rg target"):
        sampling.load_active_dataset(path, "Hst5", [2])
    second.y_ref = design.y_ref
    second.metadata["temperature_k"] = 310
    with pytest.raises(ValueError, match="temperature_k"):
        sampling.load_active_dataset(path, "Hst5", [2])


@pytest.mark.parametrize("mode", ["region", "test"])
def test_round_continuation_uses_last_consumed_row(monkeypatch, mode):
    campaign = Path("campaign_hst5")
    options = dict(mode=mode, start_row=None, out_dir=None)
    monkeypatch.setattr(sampling, "set_campaign", lambda pointer: campaign)
    monkeypatch.setattr(sampling, "region_rounds", lambda: [1, 2])
    monkeypatch.setattr(sampling, "setting", lambda section, key: options[key])
    monkeypatch.setattr(np, "loadtxt", lambda *a, **kw: np.zeros((32, 20)))
    ends = {"campaign_hst5_region_01": 57, "campaign_hst5_region_02": 84}
    monkeypatch.setattr(
        Path, "is_file", lambda p: p.name == "sobol_points.txt" or p.parent.name in ends
    )

    def report(path):
        end = ends[path.parent.name]
        return json.dumps({"mode": "region", "rows_consumed_through": end})

    monkeypatch.setattr(Path, "read_text", report)
    select = Mock()
    monkeypatch.setattr(sampling, f"{mode}_mode", select)
    sampling.main(["Hst5"])
    suffix = "region_03" if mode == "region" else "test"
    select.assert_called_once_with(
        "Hst5", 84, campaign, Path(f"{campaign}_{suffix}"), [1, 2]
    )
    options["start_row"] = 83
    with pytest.raises(SystemExit, match="at least 84"):
        sampling.main(["Hst5"])


def test_targeted_round_keeps_original_fold_axes_and_medians(monkeypatch):
    root = Path("campaign_hst5")
    design = QoIDataset(
        name="rg_hst5", X=[[0.1, 0.1], [0.4, 0.8], [0.6, 0.2], [0.9, 0.9]],
        y=[[1.1], [1.4], [1.6], [1.9]], y_ref=[1.3],
        parameter_names=("lambda ASP", "lambda TYR"),
    )
    extra = replace(
        design, X=[[0.1, 0.9], [0.2, 0.9], [0.3, 0.9], [0.4, 0.9]],
        y=[[3.0], [3.0], [3.0], [3.0]],
    )
    datasets = {
        root / "rg_hst5.pt": design,
        Path("campaign_hst5_region_01/rg_hst5.pt"): extra,
    }
    monkeypatch.setattr(Path, "is_file", lambda path: path in datasets)
    monkeypatch.setattr(QoIDataset, "load", lambda path: datasets[Path(path)])
    monkeypatch.setattr(sampling, "active_columns", lambda names, protein: [0, 1])
    for rounds in ([], [1]):
        data, dims, medians, names = sampling.region_context(root, "Hst5", 1, rounds)
        assert names == ["lambda ASP"]
        np.testing.assert_array_equal(medians, [0.5])
        labels = sampling.regions(data.X, dims, medians)
        assert labels.tolist() == [0, 0, 1, 1] + [0] * (4 * len(rounds))


def test_round_selection_requires_matching_loso(monkeypatch):
    root = Path("campaign_hst5")
    data = Mock()
    data.fingerprint.return_value = "current"
    metrics = dict(
        split_dimensions=["lambda ASP"], region_rounds=[1, 2],
        dataset_fingerprint="old", folds=[dict(fold=0, rmse_nm=0.1)],
    )
    monkeypatch.setattr(sampling, "setting", lambda *keys: "loso")
    path = root / "rounds_01_02/loso/metrics.json"
    monkeypatch.setattr(Path, "is_file", lambda p: p == path)
    monkeypatch.setattr(Path, "read_text", lambda p: json.dumps(metrics))
    args = root, [1, 2], data, ["lambda ASP"], np.array([0.5])
    metrics["split_medians_campaign"] = [0.5]
    with pytest.raises(SystemExit, match="rerun LOSO"):
        sampling.fold_rmse_ranking(*args)
    metrics["dataset_fingerprint"] = "current"
    ranking = sampling.fold_rmse_ranking(*args)
    assert ranking == ({0: 0.1}, [0])
    metrics["split_medians_campaign"] = [0.4]
    with pytest.raises(SystemExit, match="rerun LOSO"):
        sampling.fold_rmse_ranking(*args)
    del metrics["split_medians_campaign"]
    with pytest.raises(SystemExit, match="rerun LOSO"):
        sampling.fold_rmse_ranking(*args)


def test_existing_selection_is_preserved(monkeypatch):
    monkeypatch.setattr(Path, "exists", lambda p: p.name == "selection.json")
    with pytest.raises(SystemExit, match="existing batch"):
        sampling.write_outputs("region", Path("campaign_hst5_region_01"), None, {})


@pytest.mark.parametrize("rounds", [[0], [1, 1], [True], [2, 1], "1,2"])
def test_invalid_rounds(monkeypatch, rounds):
    monkeypatch.setattr(utils, "ACTIVE_CAMPAIGN", Path("campaign_hst5"))
    monkeypatch.setattr(utils, "setting", lambda *keys: {"region_rounds": rounds})
    with pytest.raises(ValueError, match="fit.region_rounds"):
        utils.region_rounds()
