"""Config reads stay within the requested file, without template fallback."""

import errno
import io
from pathlib import Path
from unittest.mock import patch

import pytest

from examples.calvados_openmm import utils


@pytest.fixture
def configs(monkeypatch):
    monkeypatch.setattr(utils, "ACTIVE_CAMPAIGN", Path("/campaign_first"))
    documents = {}
    reads = []

    def open_config(path):
        reads.append(path)
        if path not in documents:
            raise FileNotFoundError(errno.ENOENT, "No such file", str(path))
        return io.StringIO(documents[path])

    monkeypatch.setattr(Path, "open", open_config)
    return documents, reads


def test_campaign_settings_ignore_template_values(configs):
    documents, reads = configs
    path = Path("/campaign_first/config/fit.yaml")
    documents[path] = "fit:\n  seed: 42\n"
    documents[utils.CONFIG_DIR / "fit.yaml"] = "fit:\n  seed: 99\n"
    assert utils.setting("fit", "seed") == 42
    assert reads == [path]


def test_missing_campaign_file_has_no_template_fallback(configs):
    documents, reads = configs
    documents[utils.CONFIG_DIR / "fit.yaml"] = "fit:\n  seed: 99\n"
    path = Path("/campaign_first/config/fit.yaml")
    with pytest.raises(FileNotFoundError, match=str(path)):
        utils.setting("fit", "seed")
    assert reads == [path]


def test_missing_campaign_key_has_no_template_fallback(configs):
    documents, reads = configs
    path = Path("/campaign_first/config/fit.yaml")
    documents[path] = "fit: {}\n"
    documents[utils.CONFIG_DIR / "fit.yaml"] = "fit:\n  seed: 99\n"
    with pytest.raises(KeyError, match=f"{path}.*fit.seed"):
        utils.setting("fit", "seed")
    assert reads == [path]


def test_driver_reads_only_campaign_yaml(configs):
    documents, reads = configs
    documents[utils.CAMPAIGN_FILE] = "campaign:\n  md:\n    dt_ps: 0.01\n"
    assert utils.setting("campaign", "md", "dt_ps") == 0.01
    assert reads == [utils.CAMPAIGN_FILE]


def test_switching_campaigns_loads_only_their_own_settings(configs):
    documents, reads = configs
    first = Path("/campaign_first/config/fit.yaml")
    second = Path("/campaign_second/config/fit.yaml")
    documents[first] = "fit:\n  seed: 1\n"
    documents[second] = "fit:\n  seed: 2\n"
    with patch.object(Path, "is_dir", return_value=True):
        utils.set_campaign("/campaign_first")
        assert reads == []
        assert utils.setting("fit", "seed") == 1
        utils.set_campaign("/campaign_second")
        assert reads == [first]
        assert utils.setting("fit", "seed") == 2
    assert reads == [first, second]


def test_analysis_requires_a_selected_campaign(monkeypatch):
    monkeypatch.setattr(utils, "ACTIVE_CAMPAIGN", None)
    with pytest.raises(RuntimeError, match="no campaign selected"):
        utils.setting("sampling", "mode")


def test_standalone_qoi_and_campaign_qoi_use_their_own_files(configs, monkeypatch):
    documents, reads = configs
    standalone = utils.CONFIG_DIR / "qoi.yaml"
    campaign = Path("/campaign_first/config/qoi.yaml")
    documents[standalone] = "qoi:\n  label: standalone\n"
    documents[campaign] = "qoi:\n  label: campaign\n"
    assert utils.setting("qoi", "label") == "campaign"
    monkeypatch.setattr(utils, "ACTIVE_CAMPAIGN", None)
    assert utils.setting("qoi", "label") == "standalone"
    assert reads == [campaign, standalone]
