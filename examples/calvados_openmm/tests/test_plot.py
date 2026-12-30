"""Check Rg plotting without writing campaign files."""

import io
from pathlib import Path

import numpy as np
import pytest

from examples.calvados_openmm import plot


def test_rg_convergence(monkeypatch, capsys):
    folder = Path("campaign_actr")
    paths = [folder / name / "rg.txt" for name in ("vec_001", "vec_007")]
    monkeypatch.setattr(Path, "glob", lambda self, pattern: paths)
    series = {paths[0]: [2, 2, 2, 2], paths[1]: [3, 3, 4, 2, 2]}
    monkeypatch.setattr(np, "loadtxt", lambda path, **kw: np.array(series[path]))
    output = io.BytesIO()
    plot.plot_rg_convergence([folder], output)
    assert output.getvalue().startswith(b"\x89PNG")
    summary = capsys.readouterr().out
    assert "median |ΔRg| 0.500 nm" in summary
    assert "vec_007 (-1.000 nm)" in summary

    series[paths[1]] = [2, np.nan]
    with pytest.raises(ValueError, match="vec_007/rg.txt"):
        plot.plot_rg_convergence([folder], output)
