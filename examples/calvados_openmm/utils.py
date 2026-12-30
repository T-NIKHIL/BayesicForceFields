"""Read settings directly from their YAML files, without merging or caching.

Simulation settings come from config/campaign.yaml. Analysis settings come
from the selected campaign's config/<section>.yaml, with no template fallback.
Standalone QoI scripts use config/qoi.yaml when no campaign is selected.
"""

import csv
import math
import re
import shutil
from pathlib import Path

import yaml

EXAMPLE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = EXAMPLE_DIR / "config"
CAMPAIGN_FILE = CONFIG_DIR / "campaign.yaml"

# The four knob files copy_config() stages into campaign directories;
# everything else (the driver) stays at the example level.
KNOB_FILES = ("fit.yaml", "posterior.yaml", "qoi.yaml", "sampling.yaml")
ACTIVE_CAMPAIGN = None


def config_file(section):
    """The one file supplying a section's settings."""
    if section == "campaign":
        return CAMPAIGN_FILE
    if section == "qoi" and ACTIVE_CAMPAIGN is None:
        return CONFIG_DIR / "qoi.yaml"
    return campaign_dir() / "config" / f"{section}.yaml"


def setting(*keys):
    """Read a value from its file, e.g. setting("fit", "seed")."""
    path = config_file(keys[0])
    with path.open() as handle:
        node = yaml.safe_load(handle)
    walked = []
    for key in keys:
        walked.append(key)
        if not isinstance(node, dict) or key not in node:
            raise KeyError(f"{path}: missing setting {'.'.join(walked)!r}")
        node = node[key]
    return node


def md_output_dir(protein_id, points_csv):
    """Keep follow-up MD separate from the original Sobol samples."""
    lower = protein_id.lower()
    name = f"campaign_{lower}"
    if points_csv is not None:
        csv_path = EXAMPLE_DIR / points_csv
        if csv_path.name == "region_points.csv":
            parent = csv_path.parent.name
            if re.fullmatch(r"campaign_.+_region_\d+", parent):
                if not parent.startswith(f"{name}_region_"):
                    raise ValueError(f"{protein_id}: wrong campaign for {csv_path}")
                return csv_path.parent
            name += "_region"
        elif csv_path.name == "test_points.csv":
            name += "_test"
    return EXAMPLE_DIR / lower / name


def campaign_protein_from_dir(campaign_path):
    """Recover the case-sensitive CSV ID from a lowercase campaign directory."""
    name = Path(campaign_path).name
    if not name.startswith("campaign_") or name == "campaign_":
        raise ValueError(f"{campaign_path}: expected a campaign_<protein> directory")
    protein = name.removeprefix("campaign_")
    protein = re.sub(r"_(region(_\d+)?|test)$", "", protein)
    table = EXAMPLE_DIR.parent / "calvados/c2_rg.csv"
    with table.open() as handle:
        for row in csv.DictReader(handle):
            if row[""].lower() == protein:
                return row[""]
    raise ValueError(f"{campaign_path}: unknown protein {protein!r} in {table}")


def region_rounds():
    """Read the selected MD rounds. Older campaigns use only the design."""
    rounds = setting("fit").get("region_rounds", [])
    if (
        not isinstance(rounds, list)
        or any(type(n) is not int or n < 1 for n in rounds)
        or rounds != sorted(set(rounds))
    ):
        raise ValueError(
            f"{config_file('fit')}: fit.region_rounds must be an increasing "
            "list of positive integers, for example [1, 2]"
        )
    return rounds


def analysis_dir(campaign, rounds):
    """Keep the original fit and each combination of rounds separate."""
    if not rounds:
        return campaign
    return campaign / ("rounds_" + "_".join(f"{n:02d}" for n in rounds))


def campaign_dir():
    """Return the directory selected by set_campaign()."""
    if ACTIVE_CAMPAIGN is None:
        raise RuntimeError("no campaign selected: pass a campaign path or protein ID")
    return ACTIVE_CAMPAIGN


def set_campaign(pointer):
    """Select a campaign by path or bare protein ID without loading settings."""
    global ACTIVE_CAMPAIGN
    path = Path(pointer)
    if len(path.parts) == 1 and not path.name.startswith("campaign_"):
        protein = path.name.lower()
        path = Path(protein) / f"campaign_{protein}"
    path = EXAMPLE_DIR / path
    if not path.name.startswith("campaign_") or not path.is_dir():
        raise SystemExit(f"campaign {pointer}: no such campaign directory: {path}")
    ACTIVE_CAMPAIGN = path.resolve()
    return ACTIVE_CAMPAIGN


def md_protocol(n_residues=None):
    """Return production steps and frame interval for the configured protocol."""
    explicit = {"prod_steps", "report_interval"}
    scaled = {"n_save_small", "n_save_coeff", "frames_per_sample"}
    md = setting("campaign", "md")
    if explicit.issubset(md) and scaled.issubset(md):
        raise SystemExit(
            "config/campaign.yaml: md: defines both protocols; keep either "
            "prod_steps+report_interval or "
            "n_save_small+n_save_coeff+frames_per_sample"
        )
    if explicit.issubset(md):
        return int(md["prod_steps"]), int(md["report_interval"])
    if scaled.issubset(md):
        if n_residues is None:
            raise SystemExit(
                "config/campaign.yaml: the length-scaled md: protocol needs "
                "the protein length; pass n_residues"
            )
        n_save = (
            int(md["n_save_small"]) if n_residues < 100
            else math.ceil(float(md["n_save_coeff"]) * n_residues**2) * 1000
        )
        return int(md["frames_per_sample"]) * n_save, n_save
    raise SystemExit(
        "config/campaign.yaml: md: defines neither protocol; set either "
        "prod_steps+report_interval or "
        "n_save_small+n_save_coeff+frames_per_sample"
    )


def copy_config(destination):
    """Copy the four analysis files once, preserving existing campaign settings."""
    destination = Path(destination)
    if destination.exists():
        return False
    destination.mkdir(parents=True)
    for name in KNOB_FILES:
        shutil.copyfile(CONFIG_DIR / name, destination / name)
    return True
