"""Check CTD2 vec_023 against its Sobol row and saved mass-weighted Rg."""

import csv
import json
from pathlib import Path

import numpy as np

from examples.calvados_openmm import run_pilot_openmm as pilot

CTD2 = Path(__file__).resolve().parents[1]
SAMPLE = CTD2 / "campaign_ctd2" / "vec_023"


def main():
    with (CTD2 / "design/design_points.csv").open() as handle:
        row = next(r for r in csv.DictReader(handle) if r["point_id"] == "23")
    expected = {
        key.removeprefix("lambda "): float(v)
        for key, v in row.items() if key.startswith("lambda ")
    }
    if json.loads((SAMPLE / "lambda.json").read_text()) != expected:
        raise ValueError(f"{SAMPLE}: lambda.json differs from design point 23")

    records, sequence = pilot.particle_records(protein_id="CTD2")
    pdb = SAMPLE / "ctd2.pdb"
    codes = pilot.residue_codes()
    residues = [s[17:20] for s in pdb.read_text().splitlines() if s.startswith("ATOM")]
    if residues != [codes[aa] for aa in sequence]:
        raise ValueError(f"{pdb}: bead order differs from the CTD2 sequence")

    masses = np.array([r["mass"] for r in records])
    _, box = pilot.simulation_box(records)
    rg = pilot.radius_of_gyration(pdb, SAMPLE / "ctd2.dcd", masses, box)
    saved = np.loadtxt(SAMPLE / "rg.txt")
    if rg.shape != (50_000,) or saved.shape != rg.shape:
        raise ValueError(
            f"{SAMPLE}: expected 50,000 frames, got {rg.shape} and {saved.shape}"
        )

    # The campaign writes rg.txt with four decimal places in nm.
    np.testing.assert_array_equal(np.round(rg, 4), saved)
    with (SAMPLE.parent / "manifest.csv").open() as handle:
        entry = next(r for r in csv.DictReader(handle) if r["sample_id"] == SAMPLE.name)
    mean = float(entry["rg_mean_nm"])
    np.testing.assert_allclose(saved.mean(), mean, atol=1e-10, rtol=0)
    print(f"{SAMPLE.name}: {len(records)} beads, {len(rg):,} frames")
    print(f"Mean Rg: {rg.mean():.8f} nm (saved {saved.mean():.8f} nm)")
    print(f"Max absolute difference: {np.max(np.abs(rg - saved)):.9f} nm")


if __name__ == "__main__":
    main()
