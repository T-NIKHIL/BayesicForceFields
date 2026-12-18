"""The shared settings of the calvados_openmm examples, from config/.

The configuration is split one file per top-level section under
config/ (sobol.yaml, md.yaml, forcefield.yaml, campaign.yaml,
sampling.yaml, fit.yaml, posterior.yaml, proteins.yaml, qoi.yaml).
utils merges them into one mapping, so every script keeps its
`setting("md", "dt_ps")` access unchanged. A missing key stops the
script at the access site with the dotted key and the owning file.
Paths resolve relative to this example's directory (EXAMPLE_DIR), not
to the config files. copy_config() snapshots the whole config/
directory for provenance (campaign dirs, qoi outputs).
"""

import shutil
from pathlib import Path

import yaml

EXAMPLE_DIR = Path(__file__).resolve().parent
CONFIG_DIR = EXAMPLE_DIR / "config"

# One top-level section per file; loaded in sorted order for
# determinism. A section defined in two files is a hard error: the
# split exists so every key has exactly one home.
SETTINGS = {}
SETTINGS_FILES = {}
for _path in sorted(CONFIG_DIR.glob("*.yaml")):
    with _path.open() as _handle:
        _document = yaml.safe_load(_handle) or {}
    for _section, _values in _document.items():
        if _section in SETTINGS:
            raise ValueError(
                f"calvados_openmm config: section {_section!r} is defined in "
                f"both {SETTINGS_FILES[_section].name} and {_path.name}"
            )
        SETTINGS[_section] = _values
        SETTINGS_FILES[_section] = _path


def setting(*keys):
    """One constant from the config/ files, e.g. setting("md", "dt_ps").

    A missing key stops the script at the access site with the dotted
    key and the file that owns the section, instead of a bare KeyError
    naming only the leaf.
    """
    node = SETTINGS
    walked = []
    for key in keys:
        walked.append(key)
        if not isinstance(node, dict) or key not in node:
            owner = SETTINGS_FILES.get(walked[0], CONFIG_DIR)
            raise KeyError(
                f"{owner}: missing constant {'.'.join(walked)!r}"
            )
        node = node[key]
    return node


def campaign_dir(protein_id=None):
    """The campaign directory of the campaign: section of config/campaign.yaml.

    campaign.name is a path relative to the example directory
    (absolute paths win), the same rule in every consumer; null means
    <protein lc>/campaign_<protein lc>.
    """
    name = setting("campaign", "name")
    if protein_id is None:
        protein_id = setting("campaign", "protein")
    lower = protein_id.lower()
    name = name or f"{lower}/campaign_{lower}"
    path = Path(name)
    return path if path.is_absolute() else EXAMPLE_DIR / path


def copy_config(destination):
    """A verbatim copy of the whole config/ directory for provenance.

    Used by run_protein_campaign (campaign dir) and the qoi modules
    (their output dirs): the copies record what a run used, however the
    config files change later. An existing copy is never overwritten.
    """
    destination = Path(destination)
    if destination.exists():
        return False
    shutil.copytree(CONFIG_DIR, destination)
    return True
