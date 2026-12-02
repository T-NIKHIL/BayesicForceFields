"""Finalize the al20 campaign: download, dataset, mean comparison, LOSO.

Steps, each idempotent and skippable:

1. --download: rsync the campaign_ctd2_al20 results (rg.txt per vector,
   comparison.json) from the Aurum login node (AURUM_SSH, default
   aurum; the array job writes them next to job.sh there).
2. --dataset: assemble rg_ctd2_al20.pt, the QoIDataset of the 20
   region-guided vectors simulated at the corrected friction 0.01 with
   the parent protocol (X in the 20-column GP order, y = mean over
   simulation frames, y_ref = experimental 2.614 nm).
3. --means: leave-one-out comparison of the constant and linear prior
   means over the 20 rows (delegates to fit_ctd2_gp.mean_comparison).
4. --loso: refit the merged 512 + 20 dataset and re-run the eight
   leave-one-region folds (--merge builds the merged dataset first),
   with per-fold RMSE against the original 512-only collect run.

Run from the repository root:

    python -m examples.calvados_openmm.ctd2.finalize_al20 --download
    python -m examples.calvados_openmm.ctd2.finalize_al20 --dataset
    python -m examples.calvados_openmm.ctd2.finalize_al20 --merge --loso
    python -m examples.calvados_openmm.ctd2.finalize_al20 --means
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from bff.qoi.dataset import QoIDataset
from examples.calvados_openmm import run_pilot_openmm as rp
from examples.calvados_openmm.ctd2 import run_ctd2_campaign as parent

HERE = Path(__file__).resolve().parent
AL20 = HERE / "campaign_ctd2_al20"
CAMPAIGN = HERE / "campaign_ctd2"
REMOTE_DIR = (
    "~/BayesicForceFields/examples/calvados_gmx/ctd2/campaign_ctd2_al20"
)


def download(remote):
    """rsync the finished sample directories from Aurum."""
    command = [
        "rsync", "-ra", "--include=vec_*/", "--include=vec_*/rg.txt",
        "--include=vec_*/lambda.json", "--include=comparison.json",
        "--exclude=*", f"{remote}:{REMOTE_DIR}/", str(AL20) + "/",
    ]
    print(" ".join(command), flush=True)
    subprocess.run(command, check=True)
    files = sorted(AL20.glob("vec_*/rg.txt"))
    print(f"downloaded: {len(files)}/20 rg.txt files", flush=True)


def dataset():
    """Assemble rg_ctd2_al20.pt from whatever samples are complete."""
    table = pd.read_csv(AL20 / "points.csv")
    indices = table["sobol_index"].to_numpy()
    points20 = np.loadtxt(CAMPAIGN / "sobol_points.txt")
    missing = [
        int(index) for index in indices
        if not (AL20 / f"vec_{index:03d}" / "rg.txt").is_file()
    ]
    if missing:
        raise SystemExit(f"al20 still incomplete; missing vectors {missing}")
    rows = [
        float(np.loadtxt(AL20 / f"vec_{index:03d}" / "rg.txt").mean())
        for index in indices
    ]
    record = rp.protein_record()
    dataset = QoIDataset(
        name="rg_ctd2_al20",
        X=points20[indices],
        y=np.asarray(rows)[:, None],
        y_ref=np.array([record[1]]),
        parameter_names=parent.parameter_names(),
        sample_ids=tuple(f"vec_{i:03d}" for i in indices),
        metadata={
            "protein": parent.PROTEIN_ID,
            "temperature_k": record[-3],
            "ionic_m": record[-2],
            "ph": record[-1],
            "equilibration_ns": parent.rp.EQUIL_STEPS * parent.rp.DT * 0.5 / 1000,
            "production_ns": parent.rp.PROD_STEPS * parent.rp.DT / 1000,
            "friction_ps": parent.rp.FRICTION_COEFF,
            "sobol_seed": parent.SEED,
            "engine": "openmm",
            "experimental_rg_nm": record[1],
            "experimental_rg_err_nm": record[2],
            "qoi": "mass-weighted Rg, mean over simulation frames, wrap-safe",
            "selection": "region-guided rerun of 20 Sobol vectors "
                         "(sample_new_points.py), corrected friction",
        },
    )
    dataset.write(str(AL20 / "rg_ctd2_al20.pt"))
    print(f"dataset: {AL20 / 'rg_ctd2_al20.pt'} ({len(rows)} rows)", flush=True)


def means():
    """The real mean comparison over the 20 corrected-friction rows."""
    from examples.calvados_openmm.ctd2.fit_ctd2_gp import mean_comparison

    mean_comparison()


def merge():
    """rg_ctd2_merged.pt: the 512 campaign rows plus the 20 al20 rows.

    The 512 y values are the 1.16 ps^-1 campaign; the 20 al20 rows are
    the corrected-friction reruns of region-guided vectors. The friction
    validation (plot_friction_rg.py) showed the two protocols' means
    agree within their effective SEMs, so pooling is legitimate; the
    metadata records the mix.
    """
    base = QoIDataset.load(str(CAMPAIGN / "rg_ctd2.pt"))
    al20 = QoIDataset.load(str(AL20 / "rg_ctd2_al20.pt"))
    if base.parameter_names != al20.parameter_names:
        raise SystemExit("merged datasets disagree on the parameter order")
    merged = QoIDataset(
        name="rg_ctd2_merged",
        X=np.vstack([base.X, al20.X]),
        y=np.vstack([base.y, al20.y]),
        y_ref=base.y_ref,
        parameter_names=base.parameter_names,
        sample_ids=tuple(base.sample_ids) + tuple(al20.sample_ids),
        metadata={
            **base.metadata,
            "note": "512 rows at friction 1.16 + 20 region-guided rows "
                    "at friction 0.01 (parent protocol); means agree "
                    "within SEM_eff per the friction validation",
            "friction_rows": {"1.16": 512, "0.01": 20},
        },
    )
    merged.write(str(AL20 / "rg_ctd2_merged.pt"))
    print(f"merged: {AL20 / 'rg_ctd2_merged.pt'} ({merged.n_samples} rows)")


def loso():
    """Refit 512 + 20 merged and re-run the eight LOSO folds.

    Regions are recomputed on the merged 532 rows (median splits of the
    merged-set correlations, so the 20 new points participate in the
    definition), and the per-fold metrics are compared against the
    original 512-only collect run in campaign_ctd2/loso/metrics.json.
    """
    from examples.calvados_openmm.ctd2 import fit_ctd2_gp_loso as loso_module

    merged_path = AL20 / "rg_ctd2_merged.pt"
    if not merged_path.is_file():
        merge()
    loso_module.run_folds(0, 8, dataset_path=str(merged_path), out_name="loso_merged")
    original = json.loads((CAMPAIGN / "loso" / "metrics.json").read_text())["folds"]
    refit = json.loads((CAMPAIGN / "loso_merged" / "metrics.json").read_text())
    print("\nper-fold RMSE (nm), original 512 vs merged 532:", flush=True)
    for old, new in zip(original, refit["folds"]):
        print(
            f"  fold {old['fold']}: {old['rmse_nm']:.4f} -> "
            f"{new['rmse_nm']:.4f} "
            f"({'better' if new['rmse_nm'] < old['rmse_nm'] else 'worse'})",
            flush=True,
        )
    print(
        f"pooled: {original and ''}"
        f"{refit['pooled_loso']['rmse_nm']:.4f} vs "
        f"{json.loads((CAMPAIGN / 'loso' / 'metrics.json').read_text())['pooled_loso']['rmse_nm']:.4f}",
        flush=True,
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--download", action="store_true",
        help="rsync rg.txt files and comparison.json from Aurum",
    )
    parser.add_argument(
        "--remote", default="aurum",
        help="ssh alias of the Aurum login node (default: aurum)",
    )
    parser.add_argument("--dataset", action="store_true")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--means", action="store_true")
    parser.add_argument("--loso", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.download:
        download(args.remote)
    if args.dataset:
        dataset()
    if args.merge:
        merge()
    if args.means:
        means()
    if args.loso:
        loso()


if __name__ == "__main__":
    main()
