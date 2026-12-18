"""Stage one CTD2 atomistic pilot from config/qoi.yaml; does not submit jobs."""

import csv
import hashlib
import io
import json
import shlex
import tarfile
from pathlib import Path

import mdtraj as md

from ...utils import CONFIG_DIR, EXAMPLE_DIR, setting
from .scalar_couplings import cg_topology, prepare_ca


def mdp_text(options):
    """Inspectable GROMACS options, preserving insertion order."""
    return "\n".join(f"{key} = {value}" for key, value in options.items()) + "\n"


def stage_files(sequence, temperature, ionic, ph, config):
    """Build text inputs in memory, independently of coordinates/submission."""
    if config["protein"] != "CTD2" or len(sequence) != 83:
        raise ValueError("prepare_ctd2_aa: this pilot requires the 83-residue CTD2")
    if any(aa in sequence for aa in "DEHKR") or sequence.count("C") != 1:
        raise ValueError(
            "prepare_ctd2_aa: review protonation for changed CTD2 sequence"
        )
    if not (6.5 <= ph <= 7.8):
        raise ValueError("prepare_ctd2_aa: review fixed protonation at this pH")
    dt = config["timestep_ps"]
    if not 0 < dt <= 0.002:
        raise ValueError("prepare_ctd2_aa: timestep_ps must be in (0, 0.002]")
    common = {
        "cutoff-scheme": "Verlet",
        "nstlist": 20,
        "coulombtype": "PME",
        "rcoulomb": config["cutoff_nm"],
        "fourierspacing": 0.12,
        "pme-order": 4,
        "ewald-rtol": 1e-5,
        "vdwtype": "Cut-off",
        "rvdw": config["cutoff_nm"],
        "vdw-modifier": "Potential-shift",
        "DispCorr": "EnerPres",
        "pbc": "xyz",
    }
    em = dict(
        common,
        integrator="steep",
        nsteps=config["em_steps"],
        emtol=config["em_tolerance"],
        emstep=0.01,
    )
    stride = round(config["output_interval_ps"] / dt)
    if stride < 1:
        raise ValueError("prepare_ctd2_aa: output interval is shorter than a step")
    dynamics = dict(common, integrator="md", dt=dt, constraints="h-bonds")
    dynamics.update(
        {
            "constraint-algorithm": "lincs",
            "lincs-order": 4,
            "tcoupl": "v-rescale",
            "tc-grps": "System",
            "tau-t": 1.0,
            "ref-t": temperature,
            "ld-seed": config["seed"],
            "nstxout": 0,
            "nstvout": 0,
            "nstfout": 0,
            "nstenergy": stride,
            "nstlog": stride,
            "nstxout-compressed": stride,
            "compressed-x-grps": "Protein",
            "gen-vel": "no",
            "continuation": "yes",
        }
    )
    texts = {"em.mdp": mdp_text(em)}
    steps = {}
    for name in ("nvt", "npt", "equil", "production"):
        options = dict(dynamics)
        count = config[f"{name}_ns"] * 1000 / dt
        if abs(count - round(count)) > 1e-6 or count < 1:
            raise ValueError(
                f"prepare_ctd2_aa: {name}_ns must give positive whole steps"
            )
        steps[name] = round(count)
        options["nsteps"] = round(count)
        if name in {"nvt", "npt"}:
            options["define"] = "-DPOSRES"
            options["refcoord-scaling"] = "com"
        if name == "nvt":
            options.update(
                {
                    "gen-vel": "yes",
                    "gen-temp": temperature,
                    "gen-seed": config["seed"],
                    "continuation": "no",
                    "pcoupl": "no",
                }
            )
        else:
            options.update(
                {
                    "pcoupl": "C-rescale",
                    "pcoupltype": "isotropic",
                    "tau-p": 5.0,
                    "ref-p": config["pressure_bar"],
                    "compressibility": "4.5e-5",
                }
            )
        texts[f"{name}.mdp"] = mdp_text(options)
    conditions = {
        "protein": "CTD2",
        "sequence": sequence,
        "n_residues": len(sequence),
        "temperature_k": temperature,
        "salt_molar": ionic,
        "ph": ph,
        "protonation": "fixed; NH3+ and COO- termini; neutral CYS and TYR",
        "phosphorylation": "none",
        "disulfides": "none (one cysteine)",
        "forcefield": "a99SB-disp with bundled a99SBdisp water and ions",
        "steps": steps,
        "production_ns": config["production_ns"],
        "equilibration_ns": sum(config[f"{s}_ns"] for s in ("nvt", "npt", "equil")),
        "purpose": "pilot; assess throughput and sampling, not a converged reference",
    }
    texts["conditions.json"] = json.dumps(conditions, indent=2) + "\n"
    return texts


def main():
    config = {
        key: setting("qoi", "atomistic", key) for key in setting("qoi", "atomistic")
    }
    base = EXAMPLE_DIR
    with (base.parent / "calvados" / "c2_rg.csv").open() as handle:
        rows = [r for r in csv.DictReader(handle) if r[""] == config["protein"]]
    if len(rows) != 1:
        raise ValueError("prepare_ctd2_aa: CTD2 missing or duplicated in c2_rg.csv")
    row = rows[0]
    sequence = row["fasta"]
    texts = stage_files(
        sequence, float(row["temp"]), float(row["ionic"]), float(row["pH"]), config
    )
    top_path = base / config["cg_topology"]
    dcd_path = base / config["cg_trajectory"]
    frame = md.load_frame(str(dcd_path), config["cg_frame"], top=cg_topology(top_path))
    ca = prepare_ca(frame, "cg", "HSE", 0.6)
    expected = "".join(r.code for r in ca.top.residues)
    if expected != sequence:
        raise ValueError("prepare_ctd2_aa: CG starting sequence does not match CTD2")
    pdb_buffer = io.StringIO()
    # OpenMM writes a standards-compliant PDB to a file-like object, in nm.
    from openmm import app, unit

    omm_top = app.Topology()
    chain = omm_top.addChain("A")
    for residue in ca.top.residues:
        res = omm_top.addResidue(residue.name, chain, str(residue.resSeq))
        omm_top.addAtom("CA", app.element.carbon, res)
    app.PDBFile.writeFile(omm_top, ca.xyz[0] * unit.nanometer, pdb_buffer)
    texts["initial_ca.pdb"] = pdb_buffer.getvalue()
    forcefield = base / config["forcefield_archive"]
    digest = hashlib.sha256(forcefield.read_bytes()).hexdigest()
    texts["input_provenance.json"] = (
        json.dumps(
            {
                "cg_topology": str(top_path),
                "cg_trajectory": str(dcd_path),
                "cg_frame": config["cg_frame"],
                "forcefield_archive_sha256": digest,
                "sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
                "starting_structure": (
                    "cg2all reconstruction; then atomistic equilibration"
                ),
            },
            indent=2,
        )
        + "\n"
    )
    output = base / config["output_dir"]
    output.mkdir(parents=True, exist_ok=False)
    with tarfile.open(output / "input.tar", "w") as archive:
        for name, value in texts.items():
            encoded = value.encode()
            info = tarfile.TarInfo(f"work/{name}")
            info.size = len(encoded)
            archive.addfile(info, io.BytesIO(encoded))
        for source in (
            base / "utils.py",
            Path(__file__).with_name("run_ctd2_aa.py"),
            *sorted(CONFIG_DIR.glob("*.yaml")),
        ):
            target = f"examples/calvados_openmm/{source.relative_to(base)}"
            archive.add(source, arcname=target)
        with tarfile.open(forcefield) as ff:
            for member in ff.getmembers():
                path = Path(member.name)
                if (
                    path.is_absolute()
                    or ".." in path.parts
                    or path.parts[0] != "a99SBdisp.ff"
                ):
                    raise ValueError(
                        f"prepare_ctd2_aa: unsafe forcefield member {member.name}"
                    )
                if member.issym() or member.islnk():
                    raise ValueError(
                        "prepare_ctd2_aa: forcefield archive must not contain links"
                    )
                stream = ff.extractfile(member) if member.isfile() else None
                member.name = f"work/{member.name}"
                archive.addfile(member, stream)
    slurm = config["slurm"]
    header = "#!/bin/bash\n" + "\n".join(
        [
            "#SBATCH --job-name=CTD2-AA",
            f"#SBATCH --time={slurm['time']}",
            f"#SBATCH --mem={slurm['memory']}",
            f"#SBATCH --cpus-per-task={slurm['cpus']}",
            "#SBATCH --ntasks=1",
            f"#SBATCH --gres=gpu:{slurm['gpus']}",
            f"#SBATCH --constraint={slurm['constraint']}",
            "#SBATCH --signal=B:USR1@300",
            "#SBATCH --output=slurm-%j.out",
            "",
        ]
    )
    body = Path(__file__).with_name("ctd2_aa_job.sh").read_text()
    (output / "job.sh").write_text(header + body)
    (output / "launch.env").write_text(
        "\n".join(
            f"{name}={shlex.quote(str(value))}"
            for name, value in {
                "AA_PYTHON": config["python"],
                "AA_SELECTOR": config["gromacs_selector"],
                "AA_MODULE": config["gromacs_module"],
                "AA_MAX_SEGMENTS": config["max_segments"],
            }.items()
        )
        + "\n"
    )
    (output / "conditions.json").write_text(texts["conditions.json"])
    print(f"Staged CTD2 pilot in {output}; not submitted")


if __name__ == "__main__":
    main()
