"""The token, vault registry and settings are written inside the masked state directory.

The state files live INSIDE ``<data home>/apps/md-notebook/data/state``, the directory
``app.json`` declares in ``credentialMasks``, and every writer stages its temp there too.
The temp holds the same bytes as the target (the token included), so it must never sit at
a name the mask does not cover, and the publish rename must stay inside that one
directory: under the Linux sandbox a rename from one bind mount onto a file in another
fails with ``EXDEV``. Each writer is the backend SDK's ``atomic_write`` with
``restrict_to_owner=True``. Ported from Kiro Crew's
``test/test_sandbox_md_notebook_carveout.py`` and ``test/test_md_notebook_state.py``
(the backend's half; the masks and the state moves stay Kiro Crew's) with the built-in
copy's deletion.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import pytest

from conftest import requires_symlinks
from kiro_crew import atomic_write as aw


@pytest.fixture()
def server(tmp_path, monkeypatch):
    from backend import server

    monkeypatch.setattr(server, "_HOME", tmp_path / "state")
    return server


def test_the_backend_reads_its_state_from_the_app_data_dir(tmp_path, monkeypatch) -> None:
    """Live, the state directory is the app's own masked data directory."""
    from backend import server_store

    monkeypatch.setattr(server_store, "_HOME", None)
    monkeypatch.setenv("KIROCREW_HOME", str(tmp_path / "crew"))
    expected = (tmp_path / "crew").resolve() / "apps" / "md-notebook" / "data" / "state"
    assert server_store._staging_dir() == expected


def test_every_state_file_is_a_name_inside_the_masked_directory(server) -> None:
    """The property that removes ``EXDEV``: target and temp share one directory."""
    state = server._staging_dir()
    assert state.name == server._STAGING_LEAF
    for target in (server._pat_file(), server._vaults_json(), server._settings_json()):
        assert target.parent == state, target


def test_a_publish_stages_the_temp_inside_the_mask_owner_only(server, monkeypatch) -> None:
    """The temp that holds the token is in the masked directory, owner-only, before it lands."""
    seen: dict = {}

    def _crash(staged, path, **_kwargs):
        seen["staged"] = Path(staged)
        seen["path"] = Path(path)
        seen["bytes"] = Path(staged).read_text(encoding="utf-8")
        seen["mode"] = os.stat(staged).st_mode
        raise AssertionError("simulated crash at publish time")

    monkeypatch.setattr(aw, "publish_replacement", _crash)
    with pytest.raises(AssertionError):
        server._write_pat_sync("ghp_secret")

    state = server._staging_dir()
    assert seen["path"] == state / "pat"
    assert seen["staged"].parent == state, "the temp was not staged inside the masked directory"
    assert seen["bytes"] == "ghp_secret"
    if os.name == "posix":
        assert seen["mode"] & 0o077 == 0
    assert not server._HOME.exists(), "a PAT temp landed under the agent-writable app dir"
    assert [p for p in state.iterdir() if p.suffix == ".tmp"] == [], "a failed write left its temp"


def test_each_writer_publishes_to_its_target_with_no_residue(server) -> None:
    server._write_pat_sync("ghp_token")
    server._write_vaults_sync([{"id": "v1"}])
    server._write_settings_sync({"autoSync": True})
    state = server._staging_dir()
    assert (state / "pat").read_text() == "ghp_token"
    assert "v1" in (state / "vaults.json").read_text()
    assert "autoSync" in (state / "settings.json").read_text()
    assert {p.name for p in state.iterdir()} == {
        "pat",
        "vaults.json",
        "settings.json",
    }, "a writer left a temp behind"
    assert not server._HOME.exists(), "a writer wrote under the agent-writable app dir"


@requires_symlinks
def test_a_linked_app_dir_does_not_redirect_the_state(server, tmp_path) -> None:
    """The state lives outside the agent-writable app directory, so a link planted
    there cannot carry the token anywhere."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    server._HOME.symlink_to(elsewhere, target_is_directory=True)
    server._write_pat_sync("ghp_secret")
    assert list(elsewhere.iterdir()) == []
    assert server._read_pat_sync() == "ghp_secret"


@requires_symlinks
def test_a_planted_staging_link_refuses_the_write(server, tmp_path) -> None:
    """The state directory itself must be a real directory, not a link redirecting
    every temp and target (the token's bytes included)."""
    elsewhere = tmp_path / "elsewhere-staging"
    elsewhere.mkdir()
    server._staging_dir().symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(OSError):
        server._write_pat_sync("ghp_secret")
    assert (
        list(elsewhere.iterdir()) == []
    ), "the staged temp followed a pre-planted staging link outside the mask"


def test_empty_state_documents_read_as_absent(server) -> None:
    """Kiro Crew fills an absent mask target with an EMPTY file before a sandboxed spawn,
    so an empty document must mean exactly what an absent file means to these readers."""
    state = server._staging_dir()
    state.mkdir(parents=True)
    for name in ("pat", "vaults.json", "settings.json"):
        (state / name).write_bytes(b"")
    assert server._read_vaults_sync() == []
    assert server._read_settings_sync() == server._default_settings()
    assert server._read_pat_sync() is None


def test_clearing_the_pat_keeps_the_mask_mount_target(server) -> None:
    """Clearing must atomically empty the file, never unlink it: an empty PAT reads
    as absent, and the stub is what the gateway's materialiser and legacy move both
    treat as "no state"."""
    server._write_pat_sync("ghp_token")
    assert server._read_pat_sync() == "ghp_token"
    server._write_pat_sync("")  # what api_pat's clear branch calls
    pat_file = server._pat_file()
    assert pat_file.is_file(), "the PAT clear removed the file"
    assert pat_file.read_bytes() == b""
    assert server._read_pat_sync() is None, "empty must read as absent"


def test_the_clear_route_keeps_the_mask_mount_target(server, monkeypatch) -> None:
    """Pins the ROUTE, not just the writer: ``api_pat``'s clear branch writes the empty file."""
    server._write_pat_sync("ghp_token")
    pat_file = server._pat_file()
    assert pat_file.is_file()

    async def _fake_body(_request):
        return {"pat": ""}

    async def _no_gh():
        return None

    monkeypatch.setattr(server, "json_body", _fake_body)
    monkeypatch.setattr(server, "gh_token", _no_gh)

    response = asyncio.run(server.api_pat(object()))

    assert pat_file.is_file(), "the clear route removed the PAT file"
    assert pat_file.read_bytes() == b""
    assert json.loads(response.text)["hasPat"] is False
