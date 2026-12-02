"""Sobol stickiness campaign for any c2_rg.csv protein, one command.

Wraps ``ctd2.run_ctd2_campaign`` (the generalized Sobol engine) with the
per-system conventions: outputs default to
``<protein>/campaign_<protein>/`` next to this script, and the protocol
defaults to the friction-validated short one - 10 ns equilibration +
100 ns production at the corrected friction 0.01 ps^-1, whose 100 ns
runs hold ~6x more effective samples than the parent campaign's 500 ns
at the misread 1.16 (see ctd2/plot_friction_rg.py). ``--protocol parent``
switches to the 50 ns + 500 ns CTD2-parent lengths.

The QoI dataset ``rg_<protein>.pt`` is assembled once every sample is
complete, in the same 20-column GP order as every other system; only
the residues present in the sequence vary (the rest stay pinned at the
optimized M1_24 values).

Run from the repository root:

    python -m examples.calvados_openmm.run_protein_campaign --protein Hst52   # all samples, locally
    python -m examples.calvados_openmm.run_protein_campaign --protein Hst52 4 # one array task
On Aurum, with protein_job.sh:

    PROTEIN=Hst52 OUT_DIR=$HOME/BayesicForceFields/examples/calvados_openmm/hst52/campaign_hst52 \
        sbatch --array=1-512%50 protein_job.sh
"""

import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a Sobol stickiness campaign for one protein.",
    )
    parser.add_argument(
        "--protein", required=True,
        help="protein id in examples/calvados/c2_rg.csv (e.g. Hst52, aSyn)",
    )
    parser.add_argument(
        "--out", type=Path, default=None,
        help="campaign directory (default: <protein>/campaign_<protein> "
             "next to this script)",
    )
    parser.add_argument(
        "--n-samples", type=int, default=512,
        help="Sobol sequence size; powers of 2 stay balanced (default 512)",
    )
    parser.add_argument(
        "--protocol", choices=("validation", "parent"), default="validation",
        help="'validation' = 10 ns + 100 ns at friction 0.01 (default); "
             "'parent' = the CTD2 campaign's 50 ns + 500 ns",
    )
    parser.add_argument(
        "indices", nargs="*", type=int,
        help="sample indices to run; all n-samples when empty",
    )
    args = parser.parse_args()
    if args.out is None:
        system = HERE / args.protein.lower()
        args.out = system / f"campaign_{args.protein.lower()}"
    if args.protocol == "validation":
        args.equil_ns, args.prod_ns = 10.0, 100.0
    else:
        args.equil_ns, args.prod_ns = None, None
    return args


def main():
    from examples.calvados_openmm.ctd2 import run_ctd2_campaign as base

    base.run_campaign(parse_args())


if __name__ == "__main__":
    if __spec__ is not None:
        import examples.calvados_openmm.run_protein_campaign as _module

        _module.main()
    else:
        main()
