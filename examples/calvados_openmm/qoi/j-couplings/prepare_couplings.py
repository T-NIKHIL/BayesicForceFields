"""Stage the configured scalar-coupling analysis as an isolated Aurum job."""

import io
import json
import shlex
import tarfile
from pathlib import Path

from ...utils import CONFIG_DIR, EXAMPLE_DIR, setting


def main():
    """Freeze scripts, settings and the three analysis inputs in one archive."""
    output = (EXAMPLE_DIR / setting("qoi", "scalar_couplings", "output_dir")).resolve()
    run = output.with_name(output.name + "_run")
    if run.exists():
        raise FileExistsError(f"prepare_couplings: refusing to overwrite {run}")
    inputs = []
    for key in ("topology", "trajectory", "checkpoint"):
        path = (EXAMPLE_DIR / setting("qoi", "scalar_couplings", key)).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"prepare_couplings: {key}: {path}")
        if not path.is_relative_to(EXAMPLE_DIR):
            raise ValueError(f"prepare_couplings: {key} must be inside {EXAMPLE_DIR}")
        inputs.append(path)
    if not output.is_relative_to(EXAMPLE_DIR):
        raise ValueError("prepare_couplings: output_dir must be inside the example")
    prefix = Path("examples/calvados_openmm")
    sources = [
        EXAMPLE_DIR / "utils.py",
        Path(__file__).with_name("scalar_couplings.py"),
    ]
    sources.extend(sorted(CONFIG_DIR.glob("*.yaml")))
    resources = setting("qoi", "atomistic", "slurm")
    python = str(Path(setting("qoi", "atomistic", "cg2all_env")) / "bin/python")
    run.mkdir(parents=True, exist_ok=False)
    with tarfile.open(run / "input.tar", "w") as archive:
        for path in [*sources, *inputs]:
            archive.add(path, arcname=str(prefix / path.relative_to(EXAMPLE_DIR)))
        for name in (
            "examples/__init__.py",
            str(prefix / "__init__.py"),
            str(prefix / "qoi/__init__.py"),
            str(prefix / "qoi/j-couplings/__init__.py"),
        ):
            member = tarfile.TarInfo(name)
            archive.addfile(member, io.BytesIO())
    relative_output = prefix / output.relative_to(EXAMPLE_DIR)
    header = (
        "#!/bin/bash\n"
        "#SBATCH --job-name=CTD2-J\n"
        f"#SBATCH --time={resources['time']}\n"
        f"#SBATCH --mem={resources['memory']}\n"
        f"#SBATCH --cpus-per-task={resources['cpus']}\n"
        f"#SBATCH --constraint={resources['constraint']}\n"
        "#SBATCH --output=slurm-%j.out\n"
        "set -euo pipefail\n"
        f"export OMP_NUM_THREADS={resources['cpus']}\n"
        "export OPENBLAS_NUM_THREADS=1\n"
        "export PYTHONDONTWRITEBYTECODE=1\n"
        f"analysis_python={shlex.quote(python)}\n"
        f"analysis_output={shlex.quote(str(relative_output))}\n"
    )
    body = (Path(__file__).with_name("couplings_job.sh")).read_text()
    (run / "job.sh").write_text(header + body)
    (run / "staging.json").write_text(
        json.dumps(
            {"output": str(output), "inputs": [str(p) for p in inputs]}, indent=2
        )
        + "\n"
    )
    print(f"Staged {run}; transfer input.tar and job.sh, then sbatch job.sh")


if __name__ == "__main__":
    main()
