"""``sscl_core.config``: a config is a Python file with a dict ``CONFIG``."""
import pytest

from sscl_core.config import load_config


def test_every_load_is_a_fresh_dict(tmp_path):
    path = tmp_path / "defaults.py"
    path.write_text("CONFIG = {'m': [2 ** 3], 'scaling': {'lam': [1, 2]}}\n")
    cfg = load_config(path)
    assert cfg == {"m": [8], "scaling": {"lam": [1, 2]}}
    cfg["scaling"]["lam"].append(3)
    assert load_config(str(path))["scaling"] == {"lam": [1, 2]}


def test_a_file_without_a_config_is_refused(tmp_path):
    (tmp_path / "a.py").write_text("config = {}\n")
    with pytest.raises(ValueError, match="no dict CONFIG"):
        load_config(tmp_path / "a.py")
    with pytest.raises(ValueError, match="a config is a .py file"):
        load_config(tmp_path / "a.yaml")
