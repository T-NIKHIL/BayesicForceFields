"""Atomistic protocol checks using text and arrays in memory only."""

import copy
import csv
import importlib
import json
from unittest.mock import mock_open

import pytest

from examples.calvados_openmm.utils import EXAMPLE_DIR, setting

run_ctd2_aa = importlib.import_module(
    "examples.calvados_openmm.qoi.j-couplings.run_ctd2_aa"
)
stage_files = importlib.import_module(
    "examples.calvados_openmm.qoi.j-couplings.prepare_ctd2_aa"
).stage_files


@pytest.fixture
def protocol():
    with (EXAMPLE_DIR.parent / "calvados/c2_rg.csv").open() as handle:
        row = next(r for r in csv.DictReader(handle) if r[""] == "CTD2")
    return row, copy.deepcopy(setting("qoi", "atomistic"))


def test_pilot_matches_calvados_sequence_conditions_and_budget(protocol):
    row, config = protocol
    files = stage_files(
        row["fasta"], float(row["temp"]), float(row["ionic"]), float(row["pH"]), config
    )
    conditions = json.loads(files["conditions.json"])
    assert conditions["protein"] == "CTD2"
    assert conditions["n_residues"] == 83
    assert conditions["sequence"] == row["fasta"]
    assert conditions["temperature_k"] == 293.0
    assert conditions["salt_molar"] == 0.12
    assert conditions["ph"] == 7.5
    assert conditions["production_ns"] == 100
    assert conditions["steps"]["production"] == 50_000_000
    assert conditions["equilibration_ns"] == 6.2


def test_production_unrestrained_and_keeps_protein_trajectory(protocol):
    row, config = protocol
    files = stage_files(row["fasta"], 293, 0.12, 7.5, config)
    nvt = dict(line.split(" = ", 1) for line in files["nvt.mdp"].splitlines())
    production = dict(
        line.split(" = ", 1) for line in files["production.mdp"].splitlines()
    )
    assert nvt["define"] == "-DPOSRES"
    assert nvt["gen-vel"] == "yes"
    assert "define" not in production
    assert production["gen-vel"] == "no"
    assert production["compressed-x-grps"] == "Protein"
    assert float(production["nstxout-compressed"]) * float(production["dt"]) == 10
    assert production["coulombtype"] == "PME"
    assert production["DispCorr"] == "EnerPres"


def test_wrong_sequence_protonation_and_unsafe_timestep_rejected(protocol):
    row, config = protocol
    config["protein"] = "aSyn"
    with pytest.raises(ValueError, match="CTD2"):
        stage_files(row["fasta"], 293, 0.12, 7.5, config)
    config["protein"] = "CTD2"
    with pytest.raises(ValueError, match="protonation"):
        stage_files(row["fasta"], 293, 0.12, 9.0, config)
    config["timestep_ps"] = 0.01
    with pytest.raises(ValueError, match="timestep"):
        stage_files(row["fasta"], 293, 0.12, 7.5, config)


def test_gromacs_launch_requests_one_rank_with_openmp(monkeypatch, protocol):
    row, config = protocol
    files = stage_files(row["fasta"], 293, 0.12, 7.5, config)
    monkeypatch.setenv("SLURM_JOB_ID", "in-memory")
    monkeypatch.setenv("SCRATCH", "/in-memory")
    monkeypatch.setattr(run_ctd2_aa.signal, "signal", lambda *args: None)
    monkeypatch.setattr(
        run_ctd2_aa.Path, "read_text", lambda p: files["conditions.json"]
    )
    monkeypatch.setattr(
        run_ctd2_aa.Path,
        "exists",
        lambda p: p.name in {"initial_aa.pdb", "setup.done", "em.tpr"},
    )
    # The runner reads the YAML on demand, before opening its log.
    config_text = json.dumps({"qoi": {"atomistic": config}})
    monkeypatch.setattr(run_ctd2_aa.Path, "open", mock_open(read_data=config_text))
    calls = []

    class ObservedLaunch(Exception):
        pass

    def observe(argv, **kwargs):
        calls.append(argv)
        raise ObservedLaunch

    monkeypatch.setattr(run_ctd2_aa.subprocess, "Popen", observe)
    with pytest.raises(ObservedLaunch):
        run_ctd2_aa.run()
    assert len(calls) == 1
    argv = calls[0]
    assert argv[:2] == ["gmx", "mdrun"]
    assert argv[argv.index("-ntmpi") + 1] == "1"
    assert argv[argv.index("-ntomp") + 1] == str(config["slurm"]["cpus"])
