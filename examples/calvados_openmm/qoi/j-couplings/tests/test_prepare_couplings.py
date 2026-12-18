"""Exercise analysis staging without filesystem writes or external programs."""

import importlib
from unittest.mock import MagicMock

pc = importlib.import_module(
    "examples.calvados_openmm.qoi.j-couplings.prepare_couplings"
)


def test_analysis_driver_uses_environment_containing_mdtraj(monkeypatch):
    options = {
        "scalar_couplings": {
            "output_dir": "qoi/j-couplings/results/not-written",
            "topology": "qoi/j-couplings/data/input.pdb",
            "trajectory": "qoi/j-couplings/data/input.xtc",
            "checkpoint": "qoi/j-couplings/models/model.ckpt",
        },
        "atomistic": {
            "cg2all_env": "/existing/cg2all",
            "python": "/different/bff/bin/python",
            "slurm": {
                "time": "00:30:00",
                "memory": "8G",
                "cpus": 4,
                "constraint": "gen-d",
            },
        },
    }

    def setting(*keys):
        value = options
        for key in keys[1:]:
            value = value[key]
        return value

    written = {}
    monkeypatch.setattr(pc, "setting", setting)
    monkeypatch.setattr(pc.Path, "exists", lambda path: False)
    monkeypatch.setattr(pc.Path, "is_file", lambda path: True)
    monkeypatch.setattr(pc.Path, "mkdir", lambda *a, **k: None)
    archive = MagicMock()
    monkeypatch.setattr(pc.tarfile, "open", archive)
    monkeypatch.setattr(
        pc.Path, "write_text", lambda path, text: written.update({path.name: text})
    )
    pc.main()
    assert "analysis_python=/existing/cg2all/bin/python\n" in written["job.sh"]
    assert "/different/bff/bin/python" not in written["job.sh"]
    assert (
        "-m examples.calvados_openmm.qoi.j-couplings.scalar_couplings"
        in written["job.sh"]
    )
    contents = archive.return_value.__enter__.return_value
    assert any(
        call.kwargs.get("arcname")
        == "examples/calvados_openmm/qoi/j-couplings/scalar_couplings.py"
        for call in contents.add.call_args_list
    )
    assert any(
        call.args[0].name == "examples/calvados_openmm/qoi/j-couplings/__init__.py"
        for call in contents.addfile.call_args_list
    )
