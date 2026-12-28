"""The layout itself: a copy of this experiment runs from ``experiments/<name>/``, no module hides an installed
package, and ``run_all.sh`` only writes commands its scripts accept."""
import importlib.metadata
import os
import shlex
import shutil
import subprocess
import sys

import pytest

import _path

IGNORE = shutil.ignore_patterns("results", "figures", "__pycache__", ".pytest_cache", ".DS_Store")
LOCAL = [f[:-3] for d in (_path.ROOT, os.path.join(_path.ROOT, "scripts")) for f in os.listdir(d) if f.endswith(".py")]


@pytest.mark.parametrize("where", ["copy", os.path.join("experiments", "copy")])
def test_a_copy_runs_at_any_depth(tmp_path, where):
    """The script and its CPU workers find ``sscl_core`` and the model, from an unrelated working directory."""
    shutil.copytree(os.path.join(_path.REPO, "sscl_core"), tmp_path / "sscl_core", ignore=IGNORE)
    shutil.copytree(_path.ROOT, tmp_path / where, ignore=IGNORE)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run([sys.executable, str(tmp_path / where / "scripts" / "run_coverage.py"), "--m", "5", "--s", "2",
                          "--tasks", "6", "--seeds", "2", "--workers", "2", "--no-figures"],
                         capture_output=True, text=True, cwd=os.path.dirname(sys.executable), env=env)
    assert out.returncode == 0, out.stdout + out.stderr
    assert (tmp_path / where / "results" / "coverage" / "cells" / "m5_s2_T6.npz").exists()


def test_find_repo_without_sscl_core(tmp_path):
    with pytest.raises(ImportError, match="holds sscl_core"):
        _path.find_repo(str(tmp_path))


@pytest.mark.skipif(sys.version_info < (3, 10), reason="the package lists need Python 3.10")
def test_no_module_hides_a_package():
    """A model named like a package breaks whatever imports that package (``coverage`` broke ``pytest --cov``)."""
    taken = set(sys.stdlib_module_names) | set(importlib.metadata.packages_distributions()) | {"coverage"}
    assert not taken & set(LOCAL)


BASH = shutil.which("bash")
MODERN = bool(BASH) and int(subprocess.run([BASH, "-c", "echo $BASH_VERSINFO"], capture_output=True, text=True).stdout) >= 4


def _run_all(*argv, **env):
    return subprocess.run([BASH, os.path.join(_path.ROOT, "run_all.sh"), *argv], capture_output=True, text=True,
                          env={**os.environ, "PY": sys.executable, **env})


@pytest.mark.skipif(not MODERN, reason="run_all.sh needs bash ≥ 4")
def test_run_all_writes_commands_the_scripts_accept():
    import argparse

    import common as C
    steps = _run_all("--list").stdout.split()
    cmds = _run_all("--dry-run", PLACE="--workers 4").stdout.splitlines()
    assert len(steps) == len(cmds) > 0
    for cmd in cmds:
        script, *argv = shlex.split(cmd[len(sys.executable):])
        assert os.path.exists(os.path.join(_path.ROOT, script))
        ap = argparse.ArgumentParser()
        C.add_args(ap, "coverage")
        assert ap.parse_args(argv).workers == 4
    assert _run_all("no_such_step").returncode == 1


@pytest.mark.skipif(not MODERN, reason="run_all.sh needs bash ≥ 4")
def test_run_all_reports_a_failed_step(tmp_path):
    ok = _run_all("coverage", PLACE="", BACKEND="numpy", OUT=str(tmp_path / "ok"))
    assert ok.returncode == 0 and "exit 0" in ok.stdout, ok.stdout + ok.stderr
    bad = _run_all("coverage", PLACE="--no-such-flag", OUT=str(tmp_path / "bad"))
    assert bad.returncode == 1 and "FAILED" in bad.stdout
