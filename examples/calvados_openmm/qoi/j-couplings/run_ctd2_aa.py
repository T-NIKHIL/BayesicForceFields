"""Run the staged CTD2 all-atom pilot on node-local scratch using GROMACS."""

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from ...utils import setting


def run():
    """Resume completed stages and checkpoints; exit 75 on a time-budget stop."""
    if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SCRATCH"):
        raise RuntimeError("run_ctd2_aa: run in a Slurm job with node-local SCRATCH")
    config = {k: setting("qoi", "atomistic", k) for k in setting("qoi", "atomistic")}
    work = Path.cwd() / "work"
    conditions = json.loads((work / "conditions.json").read_text())
    if conditions["protein"] != "CTD2" or conditions["n_residues"] != 83:
        raise ValueError("run_ctd2_aa: expected the staged 83-residue CTD2")
    deadline = time.monotonic() + config["max_runtime_hours"] * 3600
    process = None
    interrupted = False

    def interrupt(signum, frame):
        nonlocal interrupted
        interrupted = True
        if process is not None and process.poll() is None:
            process.terminate()

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)

    def command(argv, *, stdin=None, capture=False, env=None):
        nonlocal process
        if interrupted:
            raise SystemExit(75)
        with (work / "commands.jsonl").open("a") as record:
            record.write(json.dumps(argv) + "\n")
        print("RUN:", " ".join(argv), flush=True)
        process = subprocess.Popen(
            argv,
            cwd=work,
            text=True,
            env=env,
            stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE if capture else None,
        )
        stdout, _ = process.communicate(stdin)
        code = process.returncode
        process = None
        if interrupted:
            raise SystemExit(75)
        if code:
            raise RuntimeError(f"run_ctd2_aa: command failed ({code}): {argv}")
        return stdout

    if not (work / "initial_aa.pdb").exists():
        checkpoint = Path(config["cg2all_checkpoint"])
        if not checkpoint.is_file():
            raise FileNotFoundError(f"run_ctd2_aa: cg2all checkpoint {checkpoint}")
        environment = os.environ.copy()
        environment["PATH"] = (
            str(Path(config["cg2all_env"]) / "bin") + os.pathsep + environment["PATH"]
        )
        environment["OMP_NUM_THREADS"] = str(config["slurm"]["cpus"])
        command(
            [
                str(Path(config["cg2all_env"]) / "bin" / "convert_cg2all"),
                "-p",
                "initial_ca.pdb",
                "-o",
                "initial_aa.pdb",
                "--cg",
                "CalphaBasedModel",
                "--ckpt",
                str(checkpoint),
                "--device",
                "cpu",
                "--proc",
                "1",
            ],
            env=environment,
        )
    if not (work / "setup.done").exists():
        water_models = [
            line.split()[0]
            for line in (work / "a99SBdisp.ff/watermodels.dat").read_text().splitlines()
            if line.strip() and not line.lstrip().startswith((";", "#"))
        ]
        water_choice = water_models.index("a99SBdisp_water") + 1
        # A failed setup restarts from the same atomistic structure. gmx backup
        # files remain in the run archive; no campaign files are removed.
        command(
            [
                "gmx",
                "pdb2gmx",
                "-f",
                "initial_aa.pdb",
                "-o",
                "protein.gro",
                "-p",
                "system.top",
                "-i",
                "posre.itp",
                "-ff",
                "a99SBdisp",
                "-water",
                "select",
                "-ignh",
            ],
            stdin=f"{water_choice}\n",
        )
        command(["gmx", "editconf", "-f", "protein.gro", "-o", "protein.pdb"])
        # Check the actual atomistic topology, before adding any solvent.
        names = {
            "PHE": "F",
            "ALA": "A",
            "GLY": "G",
            "SER": "S",
            "ASN": "N",
            "ILE": "I",
            "TYR": "Y",
            "PRO": "P",
            "THR": "T",
            "CYS": "C",
            "VAL": "V",
            "GLN": "Q",
        }
        ca_lines = [
            line
            for line in (work / "protein.pdb").read_text().splitlines()
            if line.startswith("ATOM") and line[12:16].strip() == "CA"
        ]
        actual_sequence = "".join(
            names.get(line[17:20].strip(), "?") for line in ca_lines
        )
        if actual_sequence != conditions["sequence"]:
            raise ValueError(
                "run_ctd2_aa: constructed atomistic sequence differs from CTD2"
            )
        command(
            [
                "gmx",
                "editconf",
                "-f",
                "protein.gro",
                "-o",
                "boxed.gro",
                "-bt",
                "dodecahedron",
                "-c",
                "-d",
                str(config["padding_nm"]),
            ]
        )
        command(
            [
                "gmx",
                "solvate",
                "-cp",
                "boxed.gro",
                "-cs",
                "a99SBdisp.ff/a99SBdisp_water.gro",
                "-o",
                "solvated.gro",
                "-p",
                "system.top",
            ]
        )
        command(
            [
                "gmx",
                "grompp",
                "-f",
                "em.mdp",
                "-c",
                "solvated.gro",
                "-p",
                "system.top",
                "-o",
                "ions.tpr",
            ]
        )
        command(
            [
                "gmx",
                "genion",
                "-s",
                "ions.tpr",
                "-o",
                "ions.gro",
                "-p",
                "system.top",
                "-pname",
                "NA",
                "-nname",
                "CL",
                "-neutral",
                "-conc",
                str(conditions["salt_molar"]),
                "-seed",
                str(config["seed"]),
            ],
            stdin="SOL\n",
        )
        (work / "setup.done").write_text(
            "Exact CTD2; a99SB-disp; explicit solvent and salt.\n"
        )
    previous = "ions"
    for stage in ("em", "nvt", "npt", "equil", "production"):
        marker = work / f"{stage}.done"
        if marker.exists():
            previous = stage
            continue
        if deadline - time.monotonic() < 600:
            raise SystemExit(75)
        if not (work / f"{stage}.tpr").exists():
            argv = [
                "gmx",
                "grompp",
                "-f",
                f"{stage}.mdp",
                "-c",
                f"{previous}.gro",
                "-p",
                "system.top",
                "-o",
                f"{stage}.tpr",
            ]
            if stage in {"nvt", "npt"}:
                argv += ["-r", "ions.gro"]
            if stage in {"npt", "equil", "production"}:
                argv += ["-t", f"{previous}.cpt"]
            command(argv)
        argv = [
            "gmx",
            "mdrun",
            "-deffnm",
            stage,
            "-ntmpi",
            "1",
            "-ntomp",
            str(config["slurm"]["cpus"]),
            "-pin",
            "off",
            "-cpt",
            str(config["checkpoint_minutes"]),
        ]
        if stage != "em":
            hours = max((deadline - time.monotonic() - 300) / 3600, 0.01)
            argv += ["-maxh", str(hours), "-nb", "gpu", "-pme", "gpu", "-update", "cpu"]
            if (work / f"{stage}.cpt").exists():
                argv += ["-cpi", f"{stage}.cpt", "-append"]
        command(argv)
        if stage == "em":
            log = (work / "em.log").read_text()
            force = re.findall(r"Maximum force\s*=\s*([\d.eE+\-]+)", log)
            if not force or float(force[-1]) > config["em_tolerance"]:
                raise RuntimeError(
                    "run_ctd2_aa: minimization did not reach em_tolerance"
                )
        else:
            dump = command(["gmx", "dump", "-cp", f"{stage}.cpt"], capture=True)
            found = re.search(r"^\s*step\s*=\s*(\d+)", dump, re.MULTILINE)
            if not found:
                raise RuntimeError(f"run_ctd2_aa: cannot read {stage}.cpt step")
            if int(found.group(1)) < conditions["steps"][stage]:
                raise SystemExit(75)
        marker.write_text("complete\n")
        previous = stage
    (work / "COMPLETE").write_text("100 ns CTD2 atomistic pilot complete\n")
    print("CTD2 all-atom pilot complete", flush=True)


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        print(f"CTD2 atomistic pilot failed: {error}", file=sys.stderr, flush=True)
        raise
