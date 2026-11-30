"""A refused vault clone is removed with ``rmtree_force``, read-only git objects included.

git writes every object, pack and index under ``.git`` read-only. Windows refuses to
unlink such a file whatever its directory allows, so a plain recursive delete leaves the
checkout behind while the caller carries on as if it were gone. The clone route removes a
checkout it refuses through the backend SDK's ``rmtree_force``, which clears the
read-only bit and retries. Run against ``windows_sim.readonly_unlink_refused`` on every
OS and, for the ``real`` parameter, against the real file attribute on a Windows runner.
Ported from Kiro Crew's ``test/test_git_tree_removal_windows.py`` with the built-in
copy's deletion.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

import pytest
from windows_sim import readonly_unlink_refused

from backend._host import sdk

#: The real read-only attribute exists only on Windows, so that parameter is collected
#: only there. The simulated one runs everywhere.
_READ_ONLY_PARAMS = ["simulated"] if os.name == "posix" else ["simulated", "real"]

_PACK = "pack-0123456789abcdef0123456789abcdef01234567.pack"


@pytest.fixture(params=_READ_ONLY_PARAMS)
def read_only_objects(request: pytest.FixtureRequest) -> Iterator[None]:
    """Run where a read-only file cannot be unlinked: simulated anywhere, for real on Windows."""
    if request.param == "real":
        yield
        return
    with readonly_unlink_refused():
        yield


def _plant_checkout(root: Path) -> Path:
    """What ``git clone`` leaves at *root*: a pack and a loose object, both read-only."""
    pack = root / ".git" / "objects" / "pack" / _PACK
    loose = root / ".git" / "objects" / "ab" / ("c" * 38)
    for blob in (pack, loose):
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(b"PACK")
        os.chmod(blob, 0o444)
    (root / "note.md").write_text("# note\n", encoding="utf-8")
    return pack


@pytest.mark.asyncio
async def test_a_refused_vault_clone_leaves_no_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read_only_objects: None
) -> None:
    from backend import server

    monkeypatch.setattr(server, "_HOME", tmp_path / "home")

    async def _clone(*, dir_: str, vault_id: str, **_kwargs: object) -> dict:
        _plant_checkout(Path(dir_))
        return {"id": vault_id, "localPath": dir_}

    async def _refuse(_vault: dict, _rel: object = None) -> Path:
        raise server.ApiError("subfolder escapes the vault", 400, code="bad_subfolder")

    async def _no_auth() -> None:
        return None

    class _Request:
        async def read(self) -> bytes:
            return b'{"url": "https://example.invalid/notes.git"}'

    monkeypatch.setattr(server.git_ops, "clone_vault", _clone)
    monkeypatch.setattr(server, "vault_path", _refuse)
    monkeypatch.setattr(server, "resolve_auth", _no_auth)

    with pytest.raises(server.ApiError):
        await server.api_vault_clone(_Request())  # type: ignore[arg-type]

    clone_root = server._clone_root()
    assert not clone_root.exists() or list(clone_root.iterdir()) == []


def test_the_clone_route_removes_through_the_sdk_helper() -> None:
    """Rule 3 of the original suite, for this tree: the removal is the SDK's, never a bare rmtree."""
    source = (Path(__file__).resolve().parents[1] / "backend" / "server.py").read_text("utf-8")
    assert "sdk.rmtree_force, str(clone_dir)" in source
    assert "shutil.rmtree" not in source
    assert callable(sdk.rmtree_force)
