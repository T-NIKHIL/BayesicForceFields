"""Run an OpenMM pilot for one protein with optimized M1_24 lambdas.

Pass a case-sensitive protein ID, e.g. CTD2. Outputs go to pilot_openmm/.
The pair expression below uses arithmetic mixing and shifts Ashbaugh–Hatch
and Yukawa energies to zero at their respective cutoffs.
"""

import io
import math
from pathlib import Path

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit
import pandas as pd

from examples.calvados.fetch_data import RAW, verified_bytes
from examples.calvados_openmm.build_pilot import pair_table
from examples.calvados_openmm.utils import md_protocol, setting

PROTEIN_ALIASES = setting("campaign", "aliases")

# The pilot protein, set by main() from the positional argument
# (module-level default args need the name at def time).
PROTEIN_ID = None

HERE = Path(__file__).resolve().parent
OUT = HERE / "pilot_openmm"
LAMBDA_COLUMN = "lambdas"     # 'lambdas' = optimized; 'lambdas_0' = M1 start
SEED = setting("campaign", "md", "seed")
RUN_SINGLE_POINT_CHECK = False

# Simulation parameters
_ff = "campaign", "forcefield"
EPS_HI = 4.184 * setting(*_ff, "eps_hi_kcal_mol")  # kJ/mol, lj_eps
R_AH = setting(*_ff, "ah_cutoff_nm")      # nm, AH cutoff (mode='shift')
R_YK = setting(*_ff, "yukawa_cutoff_nm")  # nm, Yukawa cutoff (mode='shift')
BOND_K = setting(*_ff, "bond_k_kj_mol_nm2")  # kJ/mol/nm^2
BOND_R0 = setting(*_ff, "bond_r0_nm")     # nm
FRICTION_COEFF = setting("campaign", "md", "friction_ps")  # ps^-1
DT = setting("campaign", "md", "dt_ps")   # ps; equilibration at DT/2
TABLE_STEP = setting(*_ff, "table_step_nm")  # nm, user-table grid spacing
TABLE_MAX = setting(*_ff, "table_max_nm")  # table range: must cover rvdw + 1
CHECKPOINT_INTERVAL = setting("campaign", "md", "checkpoint_interval")
PROGRESS_INTERVAL = setting("campaign", "md", "progress_interval")

# The whole pair physics, evaluated by OpenMM per pair. OpenMM takes one
# flat expression, so the algebra is assembled from named pieces: sigma_ij
# and lambda_ij are arithmetic means; the Ashbaugh-Hatch and Yukawa parts
# are each energy-shifted at their own cutoffs (upstream mode='shift').
_SIGMA = "0.5*(sigma1 + sigma2)"
_LAMBDA = "0.5*(lambda1 + lambda2)"
_QQ = "q1*q2*lb*rt"
_SR6 = f"({_SIGMA}/r)^6"
_LJ = f"(4*epsilon*({_SR6}*{_SR6} - {_SR6}))"
_WCA = f"({_LJ} + epsilon*(1 - {_LAMBDA}))"
_ATT = f"({_LAMBDA}*{_LJ})"
# step is a heaviside function. If r <= rmin then _WCA else _ATT, with
# rmin = RMIN_FACTOR * sigma_ij the LJ minimum (build_pilot.ashbaugh_hatch).
RMIN_FACTOR = 2 ** (1 / 6)
_AH = f"select(step({RMIN_FACTOR}*{_SIGMA} - r), {_WCA}, {_ATT})"
_AH_SHIFT = f"(4*epsilon*{_LAMBDA}*(({_SIGMA}/rc_ah)^12 - ({_SIGMA}/rc_ah)^6))"
_YK = f"({_QQ}*exp(-kappa*r)/r)"
_YK_SHIFT = f"({_QQ}*exp(-kappa*rc_yk)/rc_yk)"
PAIR_ENERGY = (
    f"step(rc_ah - r)*({_AH} - {_AH_SHIFT})"
    f" + step(rc_yk - r)*({_YK} - {_YK_SHIFT})"
)


def protein_record(protein_id=None):
    """Return sequence, measured Rg and error, cycle-11 Rg, temperature, salt and pH."""
    if protein_id is None:
        protein_id = PROTEIN_ID  # module global, read at call time
    table = pd.read_csv(HERE.parent / "calvados" / "c2_rg.csv")
    hit = table[table.iloc[:, 0] == protein_id]
    if hit.empty:
        candidates = [
            known for known in table.iloc[:, 0]
            if known.lower() == str(protein_id).lower()
        ]
        hint = (
            f" (did you mean {candidates[0]!r}? ids are case-sensitive)"
            if candidates else ""
        )
        raise ValueError(
            f"calvados_openmm pilot: protein {protein_id!r} not found in "
            f"examples/calvados/c2_rg.csv{hint}"
        )
    row = hit.iloc[0]
    cycle11 = pd.read_pickle(
        io.BytesIO(verified_bytes(RAW / "11_init_proteinsRgs.pkl"))
    )
    # A few c2_rg.csv ids differ from the M1_24 snapshot naming.
    snapshot_id = PROTEIN_ALIASES.get(protein_id, protein_id)
    return (
        str(row["fasta"]),
        float(row["exp_rg"]),
        float(row["exp_rg_err"]),
        float(cycle11.loc[snapshot_id, "Rg"]),
        float(row["temp"]),
        float(row["ionic"]),
        float(row["pH"]),
    )


def protein_conditions(record):
    """(temp, ionic, ph) from the protein's c2_rg.csv row."""
    return record[-3], record[-2], record[-1]


def residue_codes():
    """Map one-letter codes to PDB residue names."""
    data = verified_bytes(RAW / "residues.csv")
    return pd.read_csv(io.BytesIO(data), index_col="one")["three"].to_dict()


def residues_table(lambda_column="lambdas", ph=None):
    """The 20 AA residues; ``lambda_column`` selects the
    parameterization ('lambdas' = optimized, 'lambdas_0' = M1 start).

    The pH-dependent HIS charge is evaluated at ``ph`` (the protein's
    c2_rg.csv value); upstream HPS default when omitted.
    """
    table = pd.read_csv(io.BytesIO(verified_bytes(RAW / "residues.csv")))
    table = table.set_index("one", drop=False)
    table["q"] = table["q"].astype(float)
    if lambda_column not in table.columns:
        raise ValueError(f"AA residues: no column {lambda_column!r}")
    table["lambdas"] = table[lambda_column].astype(float)
    # pH-dependent HIS charge, exactly as upstream genParams
    if ph is None:
        ph = protein_conditions(protein_record())[2]
    table.loc["H", "q"] = 1.0 / (1.0 + 10 ** (ph - 6))
    return table

def debye(temperature, ionic):
    """(kappa in 1/nm, lB in nm, RT in kJ/mol) exactly as upstream.
    Same setup as in KULL-Centre/CALVADOS/calvados/interactions.py
    """
    # Thermal Energy
    RT = 8.3145 * temperature * 1e-3
    fepsw = lambda T: (5321 / T + 233.76 - 0.9297 * T +\
                        0.1417e-2 * T * T - 0.8292e-6 * T ** 3)  # noqa: E731
    # Just the constant
    vacuum_permittivity = 8.854188 # 10^-12 F/m
    relative_permittivity = fepsw(temperature)
    # Bjerrum length
    lB = (
        1.6021766 ** 2
        / (4 * math.pi * vacuum_permittivity * relative_permittivity)
        * 6.022 * 1000 / RT
    )
    # inverse of debye length
    kappa = math.sqrt(8 * math.pi * lB * ionic * 6.022 / 10)
    return kappa, lB, RT

def type_sequence(protein_id=None):
    """The pilot protein with upstream terminal handling: X = N-term
    (+1 charge, +2 MW), Z = C-term (-1 charge, +16 MW)."""
    sequence = list(protein_record(protein_id)[0])
    types = list(sequence)
    first, last = types[0], types[-1]
    # Replacing the first and last AA types with N-term and C-term type
    types[0] = "X"
    types[-1] = "Z"
    terminal = {
        "X": dict(base=first, dq=+1.0, dm=+2.0),
        "Z": dict(base=last, dq=-1.0, dm=+16.0),
    }
    return sequence, types, terminal

def extended_residues(residues, terminal):
    """Residue table extended with the terminal pseudo-types X and Z."""
    table = residues.copy()
    for name, spec in terminal.items():
        # Name : Terminal Bead ; spec : Type of Side chain
        row = residues.loc[spec["base"]].copy()
        row["one"] = name
        row["q"] = row["q"] + spec["dq"]
        row["MW"] = row["MW"] + spec["dm"]
        # Adjust 'q' and 'MW' for the first and last beads.
        table.loc[name] = row
    return table

def particle_records(lambdas=LAMBDA_COLUMN, protein_id=PROTEIN_ID, ph=None):
    """Build bead records with HIS charge set by the simulated protein's pH."""
    if ph is None:
        ph = protein_conditions(protein_record(protein_id))[2]
    residues = residues_table(lambdas, ph)
    sequence, types, terminal = type_sequence(protein_id)
    records_ext = extended_residues(residues, terminal)
    records = []
    for i, one in enumerate(types):
        row = records_ext.loc[one]
        records.append(
            {
                "type": one,
                "base": sequence[i],
                "sigma": float(row.sigmas),
                "lambda": float(row.lambdas),
                "q": float(row.q),
                "mass": float(row.MW),
            }
        )
    return records, sequence


def add_pair_force(system, records, kappa, lB, RT):
    """The Ashbaugh-Hatch + Yukawa pair force with per-particle parameters."""
    force = mm.CustomNonbondedForce(PAIR_ENERGY)
    for name in ("sigma", "lambda", "q"):
        force.addPerParticleParameter(name)
    force.addGlobalParameter("epsilon", EPS_HI)
    force.addGlobalParameter("lb", lB)
    force.addGlobalParameter("rt", RT)
    force.addGlobalParameter("kappa", kappa)
    force.addGlobalParameter("rc_ah", R_AH)
    force.addGlobalParameter("rc_yk", R_YK)
    force.setCutoffDistance(R_YK * unit.nanometer)
    force.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    for record in records:
        force.addParticle(
            [record["sigma"], record["lambda"], record["q"]]
        )
    for i in range(len(records) - 1):
        force.addExclusion(i, i + 1)
    system.addForce(force)
    return force


def simulation_box(records):
    """One bonded bead chain in a periodic box sized to the chain.

    The box must be at least 2x the nonbonded cutoff (2 * R_YK = 8 nm)
    for minimum-image correctness under CutoffPeriodic; the chain term
    (n * BOND_R0 + 1) dominates for every protein of 19+ residues.
    """
    n = len(records)
    box = max(n * BOND_R0 + 1.0, 2 * R_YK + 1.0)
    system = mm.System()
    for record in records:
        system.addParticle(record["mass"])
    bonds = mm.HarmonicBondForce()
    for i in range(n - 1):
        bonds.addBond(i, i + 1, BOND_R0, BOND_K)
    system.addForce(bonds)
    system.setDefaultPeriodicBoxVectors(
        mm.Vec3(box, 0, 0), mm.Vec3(0, box, 0), mm.Vec3(0, 0, box)
    )
    return system, box


# Historical name used by older pilot scripts.
hst5_system = simulation_box


def input_positions(records):
    """Beads on a line along z, exactly as upstream make_snapshot."""
    n = len(records)
    positions = [
        mm.Vec3(0, 0, (i - n / 2) * BOND_R0) for i in range(n)
    ]
    return positions


def single_point_check(energy_text):
    """Two H/Y beads at 0.6 nm: OpenMM energy vs the GROMACS-table math."""
    temp, ionic, ph = protein_conditions(protein_record())
    residues = residues_table(LAMBDA_COLUMN, ph=ph)
    kappa, lB, RT = debye(temp, ionic)
    system = mm.System()
    for one in ("H", "Y"):
        system.addParticle(float(residues.loc[one, "MW"]))
    system.setDefaultPeriodicBoxVectors(
        mm.Vec3(10, 0, 0), mm.Vec3(0, 10, 0), mm.Vec3(0, 0, 10)
    )
    records = [
        {
            "sigma": float(residues.loc["H", "sigmas"]),
            "lambda": float(residues.loc["H", "lambdas"]),
            "q": float(residues.loc["H", "q"]),
        },
        {
            "sigma": float(residues.loc["Y", "sigmas"]),
            "lambda": float(residues.loc["Y", "lambdas"]),
            "q": float(residues.loc["Y", "q"]),
        },
    ]
    force = mm.CustomNonbondedForce(PAIR_ENERGY)
    for name in ("sigma", "lambda", "q"):
        force.addPerParticleParameter(name)
    force.addGlobalParameter("epsilon", EPS_HI)
    force.addGlobalParameter("lb", lB)
    force.addGlobalParameter("rt", RT)
    force.addGlobalParameter("kappa", kappa)
    force.addGlobalParameter("rc_ah", R_AH)
    force.addGlobalParameter("rc_yk", R_YK)
    force.setCutoffDistance(R_YK * unit.nanometer)
    force.setNonbondedMethod(mm.CustomNonbondedForce.CutoffNonPeriodic)
    for record in records:
        force.addParticle([record[k] for k in ("sigma", "lambda", "q")])
    system.addForce(force)
    integrator = mm.LangevinMiddleIntegrator(temp * unit.kelvin, FRICTION_COEFF, DT)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("CPU"))
    context.setPositions([mm.Vec3(0, 0, 0), mm.Vec3(0.6, 0, 0)])
    openmm_energy = context.getState(getEnergy=True).getPotentialEnergy()
    _, values, _, grid = pair_table(residues, "H", "Y", kappa, lB, RT)
    expected = values[int(round(0.6 / 0.002))]
    text = (
        f"two-bead check (H-Y at 0.6 nm, no bonds)\n"
        f"  openmm : {openmm_energy.value_in_unit(unit.kilojoule_per_mole):.8f}"
        " kJ/mol\n"
        f"  tables : {expected:.8f} kJ/mol (build_pilot.py pair math)\n"
    )
    assert abs(
        openmm_energy.value_in_unit(unit.kilojoule_per_mole) - expected
    ) < 1e-4, "pair energy implementations disagree"
    return text + "  agreement within 1e-4 kJ/mol\n"


def build_topology(records, sequence):
    """An OpenMM topology matching the beads, for trajectory reporting."""
    three_of = residue_codes()
    topology = app.Topology()
    chain = topology.addChain("A")
    for i, record in enumerate(records):
        # Terminal pseudo-types X/Z label as their base residue; the
        # charge/mass/sigma/lambda corrections live in the records, not
        # in the display name.
        base = record.get("base", record["type"])
        residue = topology.addResidue(
            f"{three_of[base]}{i + 1}", chain
        )
        element = app.element.carbon
        topology.addAtom(record["type"], element, residue)
    return topology


def write_pdb(path, records, positions, box, protein_id=PROTEIN_ID):
    """Write the input coordinates with the original residue names."""
    three_of = residue_codes()
    lines = [f"REMARK   CALVADOS2 pilot input: {protein_id} beads on a line"]
    for i, (record, position) in enumerate(zip(records, positions), start=1):
        one = record["type"]
        base = record.get("base", one)
        lines.append(
            f"ATOM  {i:5d} {one:>4s} {three_of[base]:>3s} A{i:4d}    "
            f"{position[0]:8.3f}{position[1]:8.3f}{position[2]:8.3f}"
            f"  1.00  0.00          {base:>2s}"
        )
    lines.append(f"CRYST1{box:9.3f}{box:9.3f}{box:9.3f} 90.00 90.00 90.00")
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


def radius_of_gyration(pdb, dcd, masses, box):
    """Mass-weighted Rg per frame, wrap-safe (as run_pilot_a1).

    DCD coordinates are wrapped into the periodic box; a chain whose
    center of mass crosses a box face would otherwise give a wildly
    wrong Rg. Consecutive beads are bonded at BOND_R0 - far below the
    box - so unwrapping by the minimum image of each backbone step is
    unambiguous.
    """
    import MDAnalysis as mda

    universe = mda.Universe(str(pdb), str(dcd))
    values = []
    for _ in universe.trajectory:
        # MDAnalysis positions are in Angstrom; convert to nm.
        positions = universe.atoms.positions / 10.0
        steps = np.diff(positions, axis=0)
        steps -= box * np.round(steps / box)
        positions[1:] = positions[0] + np.cumsum(steps, axis=0)
        com = np.average(positions, axis=0, weights=masses)
        values.append(
            float(np.sqrt(np.average(((positions - com) ** 2).sum(1), weights=masses)))
        )
    return np.array(values)


def main(argv=None):
    """Run the pilot for the requested protein ID."""
    import argparse

    global PROTEIN_ID
    parser = argparse.ArgumentParser(
        prog="run_pilot_openmm",
        description="OpenMM CALVADOS2 pilot simulation of one protein.",
    )
    parser.add_argument("protein", help="c2_rg.csv id to simulate")
    args = parser.parse_args(argv)
    PROTEIN_ID = args.protein
    global EQUIL_STEPS, PROD_STEPS, REPORT_INTERVAL
    EQUIL_STEPS = setting("campaign", "md", "equil_steps")
    record = protein_record()
    PROD_STEPS, REPORT_INTERVAL = md_protocol(len(record[0]))

    OUT.mkdir(parents=True, exist_ok=True)
    temp, ionic, _ = protein_conditions(record)
    records, sequence = particle_records()

    if RUN_SINGLE_POINT_CHECK:
        check_text = single_point_check(None)
        (OUT / "energy_check.txt").write_text(check_text)
        print(check_text, end="")

    kappa, lB, RT = debye(temp, ionic)
    system, box = simulation_box(records)
    add_pair_force(system, records, kappa, lB, RT)
    positions = input_positions(records)
    write_pdb(OUT / f"{PROTEIN_ID.lower()}.pdb", records, positions, box, PROTEIN_ID)

    # Equilibrate at half the timestep. OpenMM friction is 1/tau for every bead.
    integrator = mm.LangevinMiddleIntegrator(
        temp * unit.kelvin, FRICTION_COEFF, DT * 0.5
    )
    integrator.setRandomNumberSeed(SEED)
    platforms = [
        mm.Platform.getPlatform(i).getName()
        for i in range(mm.Platform.getNumPlatforms())
    ]
    # Preference order: CUDA (Aurum L40S/3090), OpenCL (this Mac), CPU.
    platform_name = next(
        (name for name in ("CUDA", "OpenCL", "CPU") if name in platforms),
        "CPU",
    )
    topology = build_topology(records, sequence)
    simulation = app.Simulation(
        topology,
        system,
        integrator,
        mm.Platform.getPlatformByName(platform_name),
    )

    # Checkpoints store absolute steps, including equilibration.
    checkpoint = OUT / "checkpoint.chk"
    resumed = checkpoint.is_file()
    if resumed:
        simulation.loadCheckpoint(str(checkpoint))
        print(
            f"resumed from checkpoint at step {simulation.currentStep} "
            f"({platform_name})",
            flush=True,
        )
    else:
        simulation.context.setPositions(positions)
        simulation.context.setVelocitiesToTemperature(
            temp * unit.kelvin, SEED
        )
        print(
            f"equilibration: {EQUIL_STEPS} steps at dt {DT * 0.5} ps on "
            f"{platform_name}",
            flush=True,
        )
        simulation.step(EQUIL_STEPS)
    remaining = max(EQUIL_STEPS + PROD_STEPS - simulation.currentStep, 0)

    integrator.setStepSize(DT)
    simulation.reporters.append(
        app.DCDReporter(
            str(OUT / "trajectory.dcd"), REPORT_INTERVAL, append=resumed
        )
    )
    simulation.reporters.append(
        app.CheckpointReporter(str(checkpoint), CHECKPOINT_INTERVAL)
    )
    print(f"production: {remaining}/{PROD_STEPS} steps left at dt {DT} ps", flush=True)
    step = max(simulation.currentStep - EQUIL_STEPS, 0)  # production-relative
    # A final state prevents replaying frames after the last checkpoint.
    if resumed and (OUT / "final_state.xml").is_file():
        print("final_state.xml present: trajectory already complete", flush=True)
        remaining = 0
    for block in range(0, remaining, PROGRESS_INTERVAL):
        chunk = min(PROGRESS_INTERVAL, remaining - block)
        simulation.step(chunk)
        step += chunk
        energy = simulation.context.getState(
            getEnergy=True
        ).getPotentialEnergy()
        print(
            f"  {step}/{PROD_STEPS} steps, "
            f"potential {energy.value_in_unit(unit.kilojoule_per_mole):8.2f}"
            " kJ/mol",
            flush=True,
        )
    simulation.saveState(str(OUT / "final_state.xml"))
    masses = np.array([record["mass"] for record in records])
    rg = radius_of_gyration(
        OUT / f"{PROTEIN_ID.lower()}.pdb", OUT / "trajectory.dcd", masses, box
    )
    np.savetxt(OUT / "rg.txt", rg, fmt="%.4f")

    frames_per_block = int(1000 / (REPORT_INTERVAL * DT))  # 100 frames = 1 ns
    n_blocks = len(rg) // frames_per_block
    means = rg[: n_blocks * frames_per_block].reshape(
        n_blocks, frames_per_block
    ).mean(axis=1)
    mean, sem = means.mean(), means.std(ddof=1) / np.sqrt(n_blocks)
    exp_rg, exp_err = record[1], record[2]  # tuple: (fasta, exp_rg, exp_err, ...)
    report = [
        f"{PROTEIN_ID} Rg (mass-weighted, nm), CALVADOS2 optimized lambdas",
        "=" * 60,
        f"ours: {mean:.4f} +- {sem:.4f} nm ({n_blocks} x 1-ns block averages;",
        f"  single {PROD_STEPS * DT // 1000:g} ns trajectory, "
        f"{EQUIL_STEPS * DT * 0.5 // 1000:g} ns equilibration discarded)",
        f"experiment: {exp_rg:.2f} +- {exp_err:.2f} nm",
        f"  difference: {mean - exp_rg:+.4f} nm "
        f"({abs(mean - exp_rg) / max(sem, exp_err):.1f} sigma)",
    ]
    (OUT / "Rg_comparison.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report))
    print(f"outputs in {OUT}")

if __name__ == "__main__":
    main()
