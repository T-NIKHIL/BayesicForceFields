"""Show sweep progress and estimated time remaining on Aurum."""

import csv
import subprocess

from examples.calvados_openmm.utils import EXAMPLE_DIR, md_protocol, setting


def main():
    proteins = setting("campaign", "proteins")
    n_samples = setting("campaign", "n_samples")
    dt = setting("campaign", "md", "dt_ps")
    with (EXAMPLE_DIR.parent / "calvados/c2_rg.csv").open() as handle:
        lengths = {row[""]: len(row["fasta"]) for row in csv.DictReader(handle)}

    queue = subprocess.check_output(
        ["squeue", "-h", "--me", "-o", "%j %T"], text=True
    ).splitlines()

    total_steps = done_steps = sims_done = running = 0
    print(
        f"{'protein':<15} {'N':>4} {'interval':>9} {'prod/sim':>9} {'done':>7}  status"
    )
    for protein in proteins:
        lower = protein.lower()
        campaign = EXAMPLE_DIR / lower / f"campaign_{lower}"
        n_res = lengths[protein]
        steps, interval = md_protocol(n_res)
        done = 0
        for i in range(n_samples):
            sample = campaign / f"vec_{i:03d}"
            if (sample / "rg.txt").is_file() and (sample / f"{lower}.dcd").is_file():
                done += 1

        active = queue.count(f"sweep_{lower} RUNNING")
        if done == n_samples:
            state = "DONE"
        elif active:
            state = "RUNNING"
        elif f"sweep_{lower} PENDING" in queue:
            state = "QUEUED"
        else:
            state = "WAITING"

        running += active
        sims_done += done
        total_steps += n_samples * steps
        done_steps += done * steps
        print(
            f"{protein:<15} {n_res:>4} {interval * dt:>7g}ps "
            f"{steps / 1e6:>8.1f}M {done:>4}/{n_samples}  {state}"
        )

    remaining = total_steps - done_steps
    print(f"\nsims: {sims_done}/{n_samples * len(proteins)} done")
    print(
        f"steps: {done_steps:.2e} done / {total_steps:.2e} total, "
        f"{remaining:.2e} remaining"
    )
    if running:
        hours = remaining / (running * 1.1e8)  # Observed steps per GPU-hour on Aurum.
        print(f"queue: {running} jobs running, ETA: {hours:.1f} h")
    else:
        print("queue: 0 jobs running, ETA unavailable")


if __name__ == "__main__":
    main()
