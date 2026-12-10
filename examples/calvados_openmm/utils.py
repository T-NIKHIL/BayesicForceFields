"""The shared settings of the calvados_openmm examples, from settings.yaml.

Every script keeps its module-level constant names (SOBOL_SEED,
FRICTION_COEFF, TEST_FRACTION, ...), sourced from settings.yaml at
import time, so consumers, job scripts, and in-memory checks are
unaffected by where the values live. Constants are read through
setting(), whose error names the missing key and file; the campaign
directory comes from campaign_dir(), also usable from job scripts
(this module imports nothing heavy).
"""

from pathlib import Path

import yaml

SETTINGS_FILE = Path(__file__).resolve().parent / "settings.yaml"

with SETTINGS_FILE.open() as _handle:
    SETTINGS = yaml.safe_load(_handle)


def setting(*keys):
    """One constant from settings.yaml, e.g. setting("md", "dt_ps").

    A missing key stops the script at the access site with the dotted
    key and the file, instead of a bare KeyError naming only the leaf.
    """
    node = SETTINGS
    walked = []
    for key in keys:
        walked.append(key)
        if not isinstance(node, dict) or key not in node:
            raise KeyError(
                f"{SETTINGS_FILE}: missing constant {'.'.join(walked)!r}"
            )
        node = node[key]
    return node


def campaign_dir(protein_id=None):
    """The campaign directory of the campaign: section of settings.yaml.

    campaign.name is a path relative to this example's directory
    (absolute paths win), the same rule in every consumer;
    null means <protein lc>/campaign_<protein lc>.
    """
    name = setting("campaign", "name")
    if protein_id is None:
        protein_id = setting("campaign", "protein")
    lower = protein_id.lower()
    name = name or f"{lower}/campaign_{lower}"
    path = Path(name)
    return path if path.is_absolute() else SETTINGS_FILE.parent / path
