"""Reclaim the temporary pack files a killed ``git fetch`` leaves in a vault.

Vendored from Kiro Crew's ``kiro_crew/git_tmp_packs.py`` (kirodotdev/KiroCrew@3c0f4d2420e,
Apache License 2.0): the functions below are that module's, unchanged but for the
entry point's name; its update-fetch deadline, which only the gateway's own update paths
use, is left out. App Kit level 22 publishes the gateway's reaper in the backend SDK under
the original name, and the adoption pin's level scan counts that name as a whole word
wherever a backend file spells it, so a copy under it would ask hosts for level 22 while
this tree needs only level 21. It is a janitor
with no policy, so the backend carries its own copy instead of reaching a private host
name.

``git fetch`` receives its pack through ``git index-pack --stdin``, which writes
``.git/objects/pack/tmp_pack_XXXXXX`` and renames it into place only when the whole pack
arrived. A fetch killed before that (the vault fetch's timeout is such a kill) leaves the
file behind, and git never goes back for it. ``git_ops.sync`` runs on the auto-sync
timer, so without a reap each killed fetch would add one orphan for good.

A live fetch touches its temp pack continuously, so an in-flight pack's mtime is always
recent and a killed one's is frozen at the kill. Any ``tmp_pack_*`` untouched for longer
than :data:`TMP_PACK_MAX_AGE_S` belongs to a fetch that cannot be making progress, and a
pack from a concurrent fetch (the user's own git in an attached vault) is younger than
the threshold for its first ten minutes and is skipped. No git is spawned, nothing
younger than the threshold is touched, directories named ``tmp_pack_*`` are skipped, and
every failure is swallowed: reaping is a janitor, and a janitor that raises is worse
than none.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

#: What git names an in-progress received pack (see ``index-pack``/``unpack
#: -objects`` in git's own sources; only ``index-pack`` writes this one).
TMP_PACK_PREFIX = "tmp_pack_"

#: A ``tmp_pack_*`` older than this is orphaned: the gateway's own threshold, more
#: than three times the vault fetch's default 180s bound (``GIT_NETWORK_TIMEOUT_SEC``).
#: See the module docstring for why the number is the safety argument.
TMP_PACK_MAX_AGE_S = 600.0


def _pack_dirs(clone: Path) -> list[Path]:
    """Every ``objects/pack`` directory *clone* could hold a temp pack in.

    Resolved from the filesystem, not by spawning ``git rev-parse --git-path``:
    the layouts that matter here are fixed (plain checkout, bare repo, linked
    worktree whose ``.git`` is a gitfile pointing at a per-worktree gitdir that
    shares the common object store). Nonexistent candidates are dropped;
    anything weirder than these three simply yields no reaping this call, which
    is the correct failure mode for a janitor.
    """
    candidates: list[Path] = []
    dot_git = clone / ".git"
    if not dot_git.exists():
        # Bare repo only. A checkout's own ``objects/pack`` is project data,
        # so this branch runs only when there is no ``.git`` and the folder
        # carries a bare repo's own metadata.
        if _looks_bare(clone):
            candidates.append(clone / "objects" / "pack")
    elif dot_git.is_dir():
        candidates.append(dot_git / "objects" / "pack")
    elif dot_git.is_file():
        gitdir = _gitfile_target(dot_git, clone)
        if gitdir is not None:
            candidates.append(gitdir / "objects" / "pack")
            common = _commondir_target(gitdir)
            if common is not None:
                # A linked worktree's gitdir holds no objects: they live in the
                # common dir, and that is where its fetches write temp packs.
                candidates.append(common / "objects" / "pack")
    unique: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        real = os.path.normpath(str(candidate))
        if real in seen or not os.path.isdir(real):
            continue
        seen.add(real)
        unique.append(Path(real))
    return unique


def _looks_bare(repo: Path) -> bool:
    """True when *repo* holds a bare repo's own files: ``HEAD``, ``config``, ``refs/``, ``objects/``."""
    try:
        return (
            (repo / "HEAD").is_file()
            and (repo / "config").is_file()
            and (repo / "refs").is_dir()
            and (repo / "objects").is_dir()
        )
    except OSError:
        return False


def _gitfile_target(dot_git: Path, clone: Path) -> Path | None:
    """The gitdir a ``.git`` FILE points at (``gitdir: <path>``), or None."""
    try:
        first = dot_git.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    if not first.startswith("gitdir:"):
        return None
    target = Path(first[len("gitdir:") :].strip())
    if not target.is_absolute():
        target = clone / target
    return target


def _commondir_target(gitdir: Path) -> Path | None:
    """The common dir a linked worktree's ``commondir`` file names, or None."""
    try:
        common = (gitdir / "commondir").read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    if not common:
        return None
    target = Path(common)
    if not target.is_absolute():
        target = gitdir / target
    return target


def reap_orphaned_tmp_packs(
    clone: str | os.PathLike,
    *,
    max_age_s: float = TMP_PACK_MAX_AGE_S,
    now: float | None = None,
) -> list[str]:
    """Unlink every stale ``tmp_pack_*`` under *clone*'s object store.

    Best-effort and silent by design — see the module docstring for the safety
    argument behind :data:`TMP_PACK_MAX_AGE_S`. Returns the absolute paths it
    reaped, so a test can assert the work without this module ever logging.
    """
    if now is None:
        now = time.time()
    reaped: list[str] = []
    for pack_dir in _pack_dirs(Path(clone)):
        try:
            entries = list(os.scandir(pack_dir))
        except OSError:
            continue
        for entry in entries:
            if not entry.name.startswith(TMP_PACK_PREFIX):
                continue
            try:
                if not entry.is_file(follow_symlinks=False):
                    continue
                age = now - entry.stat(follow_symlinks=False).st_mtime
            except OSError:
                continue  # vanished / unreadable mid-scan: skip, never raise
            if age < max_age_s:
                continue  # possibly still in flight — the threshold is the guard
            try:
                os.unlink(entry.path)
            except OSError:
                continue  # gone already, or a live process still holds it open
            reaped.append(entry.path)
    return reaped
