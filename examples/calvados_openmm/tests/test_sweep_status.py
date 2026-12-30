"""Check sweep reporting without a cluster or campaign outputs."""

from pathlib import Path

from examples.calvados_openmm import sweep_status as status


def test_sweep_progress(monkeypatch, capsys):
    proteins = ["Hst5", "tau35", "CTD2", "aSyn"]
    options = dict(proteins=proteins, n_samples=2, dt_ps=0.01)
    monkeypatch.setattr(status, "setting", lambda *keys: options[keys[-1]])
    monkeypatch.setattr(status, "md_protocol", lambda n: (110_000_000, 1000))
    queue = "sweep_tau35 RUNNING\nsweep_tau35 RUNNING\nsweep_ctd2 PENDING\n"
    monkeypatch.setattr(status.subprocess, "check_output", lambda *a, **kw: queue)

    def exists(path):
        if "campaign_hst5" in path.parts:
            return path.name in {"rg.txt", "hst5.dcd"}
        return path.name == "rg.txt"  # Missing trajectories do not count.

    monkeypatch.setattr(Path, "is_file", exists)
    status.main()
    output = capsys.readouterr().out
    states = [line.split()[-1] for line in output.splitlines()[1:5]]
    assert states == ["DONE", "RUNNING", "QUEUED", "WAITING"]
    assert "sims: 2/8 done" in output
    assert "2 jobs running, ETA: 3.0 h" in output

    queue = "unrelated RUNNING\n"
    status.main()
    assert "0 jobs running, ETA unavailable" in capsys.readouterr().out
