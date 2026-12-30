"""Exercise staging and campaign execution without MD or Slurm."""

import io
import json
import os
import subprocess
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from bff.qoi.dataset import QoIDataset
from examples.calvados_openmm import run_protein_campaign as campaign
from examples.calvados_openmm import stage_design_sweep as sweep
from examples.calvados_openmm import utils


@pytest.mark.parametrize("protein", ["CTD2", "aSyn", "tau35"])
def test_campaign_id_preserves_csv_case(protein):
    assert utils.campaign_protein_from_dir(f"campaign_{protein.lower()}") == protein


def test_stage_counts_all_rows_and_renders_job(monkeypatch, capsys):
    monkeypatch.setattr(sweep, "PROTEINS", ["Hst5"])
    monkeypatch.setattr(sweep, "N_SAMPLES", 3)
    monkeypatch.setattr(sweep, "parameter_names", lambda: ())
    monkeypatch.setattr(sweep.rp, "protein_record", lambda protein: ("AAA",))
    monkeypatch.setattr(sweep, "copy_config", lambda path: False)
    points = np.array([[0.1], [0.2], [0.3]])
    monkeypatch.setattr(sweep, "sobol_points", lambda protein, n: points)
    monkeypatch.setattr(campaign, "check_pinned_columns", Mock())
    save = Mock()
    monkeypatch.setattr(np, "savetxt", save)
    monkeypatch.setattr(campaign, "run_simulation", Mock(side_effect=AssertionError))
    monkeypatch.setattr(utils, "setting", lambda *keys: {
        "prod_steps": 200, "report_interval": 10
    })
    monkeypatch.setattr(Path, "mkdir", Mock())
    monkeypatch.setattr(Path, "is_file", lambda path: False)
    monkeypatch.setattr(Path, "chmod", Mock())
    write = Mock()
    monkeypatch.setattr(Path, "write_text", write)
    sweep.stage()
    design = utils.md_output_dir("Hst5", None) / "sobol_points.txt"
    save.assert_called_once_with(design, points, fmt="%.6f")
    assert "production 600 steps" in capsys.readouterr().out
    job = write.call_args.args[0]
    assert "sweep_hst5" in job and 'PROTEIN="Hst5"' in job
    subprocess.run(["bash", "-n"], input=job, text=True, check=True)
    monkeypatch.setattr(Path, "is_file", lambda path: path == design)
    monkeypatch.setattr(np, "loadtxt", lambda path, **kw: points + 0.1)
    with pytest.raises(SystemExit, match="design mismatch"):
        sweep.stage()
    save.assert_called_once()


def test_staging_preserves_historical_job(monkeypatch):
    root = Path("campaign_hst5")
    read = Path.read_text
    monkeypatch.setattr(Path, "is_file", lambda p: p == root / "job.sh")
    monkeypatch.setattr(
        Path, "read_text",
        lambda p: "python -m examples.calvados_openmm.run_design_sweep Hst5"
        if p == root / "job.sh" else read(p),
    )
    written = {}
    monkeypatch.setattr(Path, "write_text", lambda p, text: written.update({p: text}))
    monkeypatch.setattr(Path, "chmod", Mock())
    sweep.write_job(root, "Hst5", 24)
    assert list(written) == [root / "sweep_job.sh"]
    assert "protein_job.sh" in written[root / "sweep_job.sh"]


def test_missing_design_requires_staging(monkeypatch):
    monkeypatch.setattr(campaign, "setting", lambda *args: None)
    monkeypatch.setattr(Path, "is_file", lambda p: False)
    monkeypatch.setattr(campaign, "parameter_names", lambda: ("lambda ALA",))
    monkeypatch.setattr(campaign, "run_simulation", Mock(side_effect=AssertionError))
    with pytest.raises(SystemExit, match="sobol_points.txt.*stage_design_sweep"):
        campaign.run_campaign("Hst5")


@pytest.mark.parametrize(
    "source", ["sweep", "csv", "sobol", "region", "region_02", "test"]
)
def test_last_task_builds_ordered_dataset(monkeypatch, source):
    points = np.array([[0.2], [0.8]])
    names = ("lambda ALA",)
    record = ("AAA", 1.5, 0.1, 1.6, 300, 0.1, 7)
    monkeypatch.setattr(campaign.rp, "protein_record", lambda protein: record)
    monkeypatch.setattr(campaign, "check_pinned_columns", Mock())
    copy = Mock(return_value=False)
    monkeypatch.setattr(campaign, "copy_config", copy)
    monkeypatch.setattr(campaign, "parameter_names", lambda: names)
    monkeypatch.setattr(campaign, "md_protocol", lambda n: (200, 10))
    csv = {
        "csv": "points.csv",
        "region": "hst5/campaign_hst5_region/region_points.csv",
        "region_02": "hst5/campaign_hst5_region_02/region_points.csv",
        "test": "/inputs/test_points.csv",
        "sweep": "test_points.csv",
    }.get(source)
    suffix = f"_{source}" if source in ("region", "region_02", "test") else ""
    expected = utils.EXAMPLE_DIR / "hst5" / f"campaign_hst5{suffix}"
    assert utils.campaign_protein_from_dir(expected) == "Hst5"
    options = {"points_csv": csv, "compare_to": None, "n_samples": 2, "seed": 55}
    monkeypatch.setattr(campaign, "setting", lambda *keys: options[keys[-1]])
    monkeypatch.setattr(Path, "mkdir", Mock())
    monkeypatch.setattr(Path, "exists", lambda path: False)
    monkeypatch.setattr(Path, "is_file", lambda path: True)
    monkeypatch.setattr(Path, "open", lambda p: io.StringIO("lambda ALA\n0.2\n0.8\n"))
    monkeypatch.setattr(campaign.pd.DataFrame, "to_csv", Mock())

    def load(path, **kwargs):
        assert path.is_relative_to(expected)
        if path.name == "sobol_points.txt":
            return points
        return np.array([1.0, 3.0] if path.parent.name == "vec_000" else [4.0])

    monkeypatch.setattr(np, "loadtxt", load)
    run = Mock(return_value=(np.array([4.0]), None))
    monkeypatch.setattr(campaign, "run_simulation", run)
    datasets = []

    def save(dataset, path):
        assert Path(path) == expected / "rg_hst5.pt"
        datasets.append(dataset)

    monkeypatch.setattr(QoIDataset, "write", save)
    monkeypatch.setenv("CALVADOS_SWEEP", "1" if source == "sweep" else "0")
    campaign.main(["Hst5", "1"])
    copy.assert_called_once_with(expected / "config")
    tolerance = 5e-7 + 1e-12 if source in ("sweep", "sobol") else 0.05 + 1e-12
    assert campaign.check_pinned_columns.call_args.kwargs["tolerance"] == tolerance
    assert run.call_args.args[3] == expected
    assert campaign.pd.DataFrame.to_csv.call_args.args[0] == expected / "manifest.csv"
    assert run.call_args.args[:3] == (1, {"ALA": 0.8}, "Hst5")
    assert run.call_args.kwargs["report_interval"] == 10
    dataset, = datasets
    assert dataset.sample_ids == ("vec_000", "vec_001")
    np.testing.assert_array_equal(dataset.y, [[2.0], [4.0]])
    assert dataset.metadata["sobol_seed"] == 55
    assert dataset.metadata["n_samples"] == 2
    assert dataset.metadata["production_ns"] == 200 * campaign.DT / 1000


@pytest.mark.parametrize(
    "mode,job",
    [("", "protein_job.sh"), ("sweep", "mockid/campaign_mockid/job.sh")],
)
def test_failed_task_resubmits_same_array_index(mode, job):
    worker = (utils.EXAMPLE_DIR / "protein_job.sh").read_text()
    # Stub all side effects, including environment setup and submission.
    stubs = """
source() { :; }
cd() { :; }
mkdir() { echo "$@"; }
python() {
    if [[ $1 == -c ]]; then
        echo "/mock/campaign_mockid_region"
        return
    fi
    echo "sweep=${CALVADOS_SWEEP:-0} $@"
    return 7
}
sbatch() { echo "$@"; }
"""
    result = subprocess.run(
        ["bash", "-s", "--", mode],
        input=stubs + worker,
        env=dict(os.environ, PROTEIN="MockID", SLURM_ARRAY_TASK_ID="3",
                 SLURM_CPUS_PER_TASK="2"),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 7
    folder = "campaign_mockid" if mode == "sweep" else "campaign_mockid_region"
    assert f"/{folder}/vec_002" in result.stdout
    assert f"sweep={int(mode == 'sweep')} -m" in result.stdout
    assert "examples.calvados_openmm.run_protein_campaign MockID 2" in result.stdout
    assert result.stdout.count("--array=3") == 1
    assert result.stdout.strip().endswith(job)


def test_posterior_reports_all_model_columns_in_order(monkeypatch):
    import torch
    from matplotlib.figure import Figure

    from examples.calvados_openmm import learn_protein_posterior as posterior

    names = [f"lambda {i}" for i in reversed(range(20))]
    model = Mock(parameter_names=names, members=[Mock(X_train=[1])],
                 n_members=1, y_ref=[1.0], n_eff=1.0)
    monkeypatch.setattr(posterior.LGPCommittee, "load", lambda path: model)
    monkeypatch.setattr(posterior, "set_campaign", Mock())
    monkeypatch.setattr(posterior, "posterior_model", lambda: Path("mock.lgp"))
    options = dict(prior="normal", prior_exponent=1, seed=1, num_samples=4,
                   num_warmup=1, lambda_low=0.001, lambda_high=0.999)
    monkeypatch.setattr(posterior, "setting", lambda section, key: options[key])
    monkeypatch.setattr(posterior, "build_model", Mock())
    monkeypatch.setattr(posterior, "NUTS", Mock())
    monkeypatch.setattr(posterior.pyro, "set_rng_seed", Mock())
    monkeypatch.setattr(torch, "manual_seed", Mock())
    monkeypatch.setattr(torch, "set_default_dtype", Mock())
    sampler = Mock()
    sampler.get_samples.return_value = {
        "theta": torch.arange(20).repeat(4, 1).double(),
        "log_noise_rg": torch.zeros(4),
    }
    sampler.diagnostics.return_value = {"theta": {"n_eff": [4], "r_hat": [1]}}
    monkeypatch.setattr(posterior, "MCMC", Mock(return_value=sampler))
    monkeypatch.setattr(Path, "mkdir", Mock())
    monkeypatch.setattr(torch, "save", Mock())
    write = Mock()
    monkeypatch.setattr(Path, "write_text", write)
    monkeypatch.setattr(Figure, "savefig", Mock())
    posterior.main(["mock"])
    summary = json.loads(write.call_args.args[0])
    assert summary["lambda_names"] == names
    assert summary["posterior_mean"][names[-1]] == 19
