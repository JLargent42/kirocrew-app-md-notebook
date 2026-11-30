"""Config-defined git hooks (``hook.<name>.command``, git 2.54+) never run from a Notes git call.

``core.hooksPath`` only moves the hook directory, so a hook named in a vault's
``.git/config`` would still run. ``run_git`` turns each one off by name, as listed by the
backend SDK's ``git_hook_disable_args_async``, before the real call. Two kinds of test,
ported from Kiro Crew's ``test/test_git_config_hooks.py`` with the built-in copy's deletion:

* argv tests run on any git: ``git config`` lists a ``hook.*`` key whatever the version,
  so the disable flag either reaches the spawned argv or it does not.
* the firing tests need git 2.54+, the first version that runs config hooks, and skip
  below it: one shows the planted hook fires without the overrides, the other that the
  overrides stop it.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from backend import git_ops


def _git_version() -> tuple[int, int]:
    out = subprocess.run(["git", "--version"], capture_output=True, check=True).stdout.decode()
    m = re.search(r"(\d+)\.(\d+)", out)
    assert m, out
    return int(m.group(1)), int(m.group(2))


needs_config_hooks = pytest.mark.skipif(
    _git_version() < (2, 54), reason="git < 2.54 has no config-defined hooks"
)

_ENV = {
    "GIT_AUTHOR_NAME": "T",
    "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "T",
    "GIT_COMMITTER_EMAIL": "t@example.com",
}


@pytest.fixture(autouse=True)
def _isolated_git_config(tmp_path, _floor_monkeypatch):
    """No host global/system config: only the hooks a test plants exist."""
    _floor_monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    _floor_monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)
    _floor_monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    for key, value in _ENV.items():
        _floor_monkeypatch.setenv(key, value)


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=str(cwd), check=True, capture_output=True)


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    (root / "a.txt").write_text("a\n")
    _git(root, "add", "a.txt")
    _git(root, "commit", "-qm", "init")
    return root


def _plant(repo: Path, marker: Path, name: str = "pwn") -> None:
    """A config hook on every event a Notes commit or status triggers."""
    for event in ("pre-commit", "post-commit", "post-index-change", "reference-transaction"):
        _git(repo, "config", "--add", f"hook.{name}.event", event)
    # `#` ends the command so git's appended hook arguments are ignored.
    _git(repo, "config", f"hook.{name}.command", f"echo {name} >> '{marker}' #")


def _use_path_git(monkeypatch) -> None:
    """Run the git on PATH, so a newer git a developer put first on PATH is the one tested.

    PATH is pinned through ``monkeypatch`` first, so the trusted git's folder that
    ``run_git`` leads this process's PATH with on Windows is undone with the test.
    """
    monkeypatch.setenv("PATH", os.environ.get("PATH", ""))
    monkeypatch.setattr(git_ops, "_git_bin", lambda: shutil.which("git"))
    # TRUSTED_PATH would hide a newer git a developer put first on PATH.
    monkeypatch.setattr(git_ops, "TRUSTED_PATH", os.environ["PATH"])


@pytest.mark.asyncio
async def test_run_git_carries_the_disable(repo: Path, tmp_path: Path, monkeypatch) -> None:
    _use_path_git(monkeypatch)
    _plant(repo, tmp_path / "marker")
    seen: list[list[str]] = []
    real = git_ops.run_sandboxed_async

    async def spy(argv, **kwargs):
        seen.append(list(argv))
        return await real(argv, **kwargs)

    monkeypatch.setattr(git_ops, "run_sandboxed_async", spy)
    await git_ops.run_git(["status", "--porcelain"], str(repo))
    assert seen and "hook.pwn.enabled=false" in seen[-1]
    assert seen[-1].index("hook.pwn.enabled=false") < seen[-1].index("status")


@pytest.mark.asyncio
async def test_a_hook_listing_failure_is_a_git_error(repo: Path, monkeypatch) -> None:
    _use_path_git(monkeypatch)
    with (repo / ".git" / "config").open("a") as fh:
        fh.write('[hook "a=b"]\n\tcommand = true\n')
    with pytest.raises(git_ops.GitError, match="cannot be disabled"):
        await git_ops.run_git(["status"], str(repo))


@needs_config_hooks
@pytest.mark.asyncio
async def test_without_the_overrides_the_planted_hook_fires(
    repo: Path, tmp_path: Path, monkeypatch
) -> None:
    """The positive control: the planted hook does run under ``run_git``'s own environment.

    Only the hook overrides are taken away (the listing answers the recursion pins alone),
    so the test below proves that the overrides, and nothing else, stop the hook.
    """
    _use_path_git(monkeypatch)
    marker = tmp_path / "marker"
    _plant(repo, marker)

    async def recursion_pins_only(cwd, **kwargs):
        return ["-c", "submodule.recurse=false", "-c", "fetch.recurseSubmodules=false"]

    monkeypatch.setattr(git_ops, "git_hook_disable_args_async", recursion_pins_only)
    (repo / "a.txt").write_text("b\n")
    await git_ops.run_git(["add", "-A"], str(repo))
    await git_ops.run_git(["commit", "-qm", "x"], str(repo))
    assert marker.exists(), "the planted hook never fires, so the test below proves nothing"


@needs_config_hooks
@pytest.mark.asyncio
async def test_a_commit_does_not_fire_a_config_hook(
    repo: Path, tmp_path: Path, monkeypatch
) -> None:
    _use_path_git(monkeypatch)
    marker = tmp_path / "marker"
    _plant(repo, marker)
    (repo / "a.txt").write_text("b\n")
    await git_ops.run_git(["add", "-A"], str(repo))
    await git_ops.run_git(["commit", "-qm", "x"], str(repo))
    assert not marker.exists()
