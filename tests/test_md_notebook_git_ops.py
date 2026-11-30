"""Lifecycle tests for the Notes git subprocess boundary."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import time

import pytest

from backend import git_ops


def _sandboxed_git(monkeypatch, run) -> list[dict]:
    """Route ``run_git`` to *run* in place of the backend SDK's sandboxed spawn.

    The hook listing answers no hooks and the trusted-git check passes, so the
    call under test is the one ``run_sandboxed_async`` would start. Returns the
    keyword arguments of every spawn, with its argv under ``"argv"``.
    """
    spawns: list[dict] = []

    async def fake_run(argv, **kwargs):
        spawns.append({"argv": argv, **kwargs})
        return await run(argv, **kwargs)

    async def no_hooks(cwd, **kwargs):
        return ["-c", "submodule.recurse=false"]

    monkeypatch.setattr(git_ops, "_git_bin", lambda: "/usr/bin/git")
    monkeypatch.setattr(git_ops, "_lead_process_path_with", lambda git: None)
    monkeypatch.setattr(git_ops, "_hook_scan_env", lambda env, git: dict(env))
    monkeypatch.setattr(git_ops, "git_hook_disable_args_async", no_hooks)
    monkeypatch.setattr(git_ops, "run_sandboxed_async", fake_run)
    return spawns


@pytest.mark.asyncio
async def test_run_git_goes_through_the_sandbox_with_its_hooks_off(monkeypatch) -> None:
    """Every git call is the backend SDK's sandboxed spawn, hook overrides first."""

    async def ok(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 0, b"main\n", b"")

    spawns = _sandboxed_git(monkeypatch, ok)

    code, out, _ = await git_ops.run_git(["fetch", "origin"], "/vault", timeout=9)

    assert (code, out) == (0, "main\n")
    (spawn,) = spawns
    assert spawn["argv"] == [
        "/usr/bin/git",
        "-c",
        "submodule.recurse=false",
        "fetch",
        "--upload-pack=git-upload-pack",
        "origin",
    ]
    assert spawn["cwd"] == "/vault"
    assert spawn["timeout"] == 9
    assert spawn["env"]["GIT_TERMINAL_PROMPT"] == "0"


@pytest.mark.asyncio
async def test_run_git_reports_a_sandbox_timeout_as_a_git_timeout(monkeypatch) -> None:
    """The chokepoint kills and reaps the tree on a timeout; the caller gets a GitError."""

    async def times_out(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, kwargs["timeout"])

    _sandboxed_git(monkeypatch, times_out)

    with pytest.raises(git_ops.GitError, match="git status timed out after 7s"):
        await git_ops.run_git(["status"], timeout=7)


@pytest.mark.asyncio
async def test_run_git_refuses_when_the_host_cannot_sandbox_git(monkeypatch) -> None:
    """No sandbox, no git: the refusal surfaces as a GitError, never an unsandboxed run."""

    async def refused(argv, **kwargs):
        raise git_ops.SandboxUnavailableError("no sandbox backend", "no_backend", "")

    _sandboxed_git(monkeypatch, refused)

    with pytest.raises(git_ops.GitError, match="git status was not run: no sandbox backend"):
        await git_ops.run_git(["status"])


@pytest.mark.asyncio
async def test_a_hook_listing_refusal_runs_no_git(monkeypatch) -> None:
    """A vault whose hook names cannot be listed safely never gets the real call."""

    async def never(argv, **kwargs):
        raise AssertionError("git ran although its hooks could not be listed")

    _sandboxed_git(monkeypatch, never)

    async def unlistable(cwd, **kwargs):
        raise git_ops.GitHookScanError("too many hook names")

    monkeypatch.setattr(git_ops, "git_hook_disable_args_async", unlistable)

    with pytest.raises(git_ops.GitError, match="too many hook names"):
        await git_ops.run_git(["status"])


def test_a_git_override_not_named_git_is_refused(monkeypatch, tmp_path) -> None:
    """The hook check runs ``git`` by name from the override's folder, so the name must match."""
    other = tmp_path / ("git-2.54.exe" if os.name == "nt" else "git-2.54")
    other.write_bytes(b"")
    other.chmod(0o755)
    monkeypatch.setattr(git_ops, "_git_bin_memo", None)
    monkeypatch.setenv("MD_NOTEBOOK_GIT_BIN", str(other))
    with pytest.raises(git_ops.GitError, match="absolute path to a file called git"):
        git_ops._git_bin()


def test_a_relative_git_override_is_refused(monkeypatch) -> None:
    """A relative override would resolve against the vault in the child, not here."""
    monkeypatch.setattr(git_ops, "_git_bin_memo", None)
    monkeypatch.setenv("MD_NOTEBOOK_GIT_BIN", "git")
    with pytest.raises(git_ops.GitError, match="absolute path to a file called git"):
        git_ops._git_bin()


def test_the_hook_listing_runs_the_trusted_git(tmp_path) -> None:
    """The listing runs ``git`` by name: it must find the git the call runs, or refuse."""
    git = shutil.which("git")
    if git is None:
        pytest.skip("no git on this host")
    git = os.path.realpath(git)
    env = {"PATH": str(tmp_path)}

    scan_env = git_ops._hook_scan_env(env, git)

    if os.name == "posix":
        assert scan_env["PATH"].split(os.pathsep)[0] == os.path.dirname(git)
    found = shutil.which("git", path=scan_env["PATH"] if os.name == "posix" else None)
    assert found is not None and os.path.samefile(found, git)
    # A trusted git the lookup cannot reach is refused, never listed by another git.
    elsewhere = tmp_path / "bin" / ("git.exe" if os.name == "nt" else "git-other")
    elsewhere.parent.mkdir()
    elsewhere.write_bytes(b"")
    with pytest.raises(git_ops.GitError, match="is not the trusted git"):
        git_ops._hook_scan_env(env, str(elsewhere))


# ---------------------------------------------------------------------------
# The failure message names the CAUSE, not only the symptom git repeats
# ---------------------------------------------------------------------------

#: git's access-rights boilerplate, emitted for every fetch/push failure, with
#: an SSH transport diagnosis printed ABOVE it. A remote reachable only through
#: a ``ProxyCommand``/host alias in ``~/.ssh/config`` fails exactly this way when
#: the sandbox falls back to ``ssh -F /dev/null`` and discards that config.
_SSH_RESOLVE_FAILURE = (
    "ssh: Could not resolve hostname git.example.com: Name or service not known\n"
    "fatal: Could not read from remote repository.\n"
    "\n"
    "Please make sure you have the correct access rights\n"
    "and the repository exists.\n"
)


def test_a_transport_cause_outside_the_tail_reaches_the_message():
    """The hostname that failed to resolve must survive into ``GitError``.

    A last-3-lines tail keeps only the access-rights boilerplate, so the one line
    naming the real cause is dropped and the operator is sent to check
    credentials for a host that never resolved.
    """
    detail = git_ops._failure_detail(_SSH_RESOLVE_FAILURE)

    assert "Could not resolve hostname git.example.com" in detail
    # The tail git always prints is still carried -- the cause is added, not swapped for.
    assert "correct access rights" in detail


def test_the_tail_alone_is_unchanged_when_it_already_carries_the_cause():
    """A cause inside the tail must not be repeated, and other failures are untouched."""
    short = "fatal: ambiguous argument 'HEAD': unknown revision\n"

    assert git_ops._failure_detail(short) == short.strip()
    # Nothing is prepended, so the message is byte-identical to this helper's
    # own ``" ".join(stderr.strip().splitlines()[-3:])`` tail.
    plain = "error: cannot lock ref 'refs/heads/main'\n" * 5
    assert git_ops._failure_detail(plain) == " ".join(plain.strip().splitlines()[-3:])


def test_the_tail_is_preserved_including_blank_lines_and_indentation():
    """With no transport cause outside the tail, the tail is not dropped or re-stripped.

    No line is filtered and no indentation is stripped: when no out-of-tail
    cause is prepended, the result is exactly this helper's own
    ``" ".join(stderr.strip().splitlines()[-3:])``.
    """
    raw = (
        "fatal: Could not read from remote repository.\n"
        "remote: Repository not found.\n"
        "\n"
        "    Please make sure you have the correct access rights\n"
        "    and the repository exists.\n"
    )
    expected = " ".join(raw.strip().splitlines()[-3:])

    assert git_ops._failure_detail(raw) == expected
    # The blank line is not dropped (it stays as an empty tail element) and the
    # leading indentation is not stripped.
    assert "" in raw.strip().splitlines()[-3:]
    assert "    Please make sure you have the correct access rights" in git_ops._failure_detail(raw)
    assert "    and the repository exists." in git_ops._failure_detail(raw)


def test_gits_own_boilerplate_is_not_treated_as_a_transport_cause():
    """``Could not read from remote repository`` is git's symptom, not a cause.

    It must never be prepended, or a failure whose real diagnosis is missing
    would lead with the very symptom the access-rights tail already carries.
    """
    # The boilerplate line sits ABOVE the tail; a cause-matcher that recognised
    # it would prepend it, duplicating the symptom. It must not.
    only_boilerplate = (
        "fatal: Could not read from remote repository.\n"
        "remote: Repository not found.\n"
        "fatal: repository 'https://example.com/x.git/' not found\n"
        "Please make sure you have the correct access rights\n"
        "and the repository exists.\n"
    )
    detail = git_ops._failure_detail(only_boilerplate)

    # No lead is prepended: the result is exactly the last three lines.
    assert detail == " ".join(only_boilerplate.strip().splitlines()[-3:])
    assert "Could not read from remote repository" not in detail


def test_an_unprefixed_transport_phrase_is_also_recognised():
    """Some transports relay the diagnosis without ssh's ``prog:`` prefix."""
    unprefixed = (
        "git@git.example.com: Permission denied (publickey).\n"
        "fatal: Could not read from remote repository.\n"
        "Please make sure you have the correct access rights\n"
        "and the repository exists.\n"
    )

    detail = git_ops._failure_detail(unprefixed)

    assert "Permission denied (publickey)" in detail


def test_an_ssh_refusal_is_recognised_in_any_method_order():
    """The server lists its auth methods in its own order; a local error has no list."""
    tail = (
        "fatal: Could not read from remote repository.\n"
        "Please make sure you have the correct access rights\n"
        "and the repository exists.\n"
    )
    refusal = "git@git.example.com: Permission denied (keyboard-interactive,publickey).\n"
    local = "error: open('/x'): Permission denied (os error 13)\n"

    assert "(keyboard-interactive,publickey)" in git_ops._failure_detail(refusal + tail)
    # Method names are case-sensitive and a server may define its own.
    assert "(publickey,SecurID)" in git_ops._failure_detail(
        "git@host: Permission denied (publickey,SecurID).\n" + tail
    )
    assert git_ops._failure_detail(local + tail) == " ".join(tail.strip().splitlines())


def test_empty_stderr_does_not_raise_inside_the_message_builder():
    """A git failure with no stderr must still produce a message, not an IndexError."""
    assert git_ops._failure_detail("") == ""
    assert git_ops._failure_detail("\n\n") == ""


@pytest.mark.asyncio
async def test_run_git_reports_the_transport_cause_on_a_failed_fetch(monkeypatch) -> None:
    """End to end through ``run_git``: the raised ``GitError`` names the cause."""

    async def fails(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 128, b"", _SSH_RESOLVE_FAILURE.encode())

    _sandboxed_git(monkeypatch, fails)

    with pytest.raises(git_ops.GitError) as excinfo:
        await git_ops.run_git(["fetch", "--prune", "origin"])

    assert "Could not resolve hostname git.example.com" in str(excinfo.value)
    assert "failed (128)" in str(excinfo.value)


@pytest.mark.asyncio
async def test_run_git_cancellation_propagates_from_the_sandboxed_spawn(monkeypatch) -> None:
    """A shutdown that cancels run_git propagates the cancellation unchanged.

    The chokepoint kills and reaps the child's whole tree before it re-raises (a
    ``git merge`` must not keep rewriting the working tree after
    ``vault_write_lock`` releases); ``run_git`` adds nothing that could swallow it.
    """

    async def cancelled(argv, **kwargs):
        raise asyncio.CancelledError

    _sandboxed_git(monkeypatch, cancelled)

    with pytest.raises(asyncio.CancelledError):
        await git_ops.run_git(["merge", "--no-edit", "FETCH_HEAD"], timeout=7)


@pytest.mark.asyncio
async def test_sync_reaps_stale_tmp_packs_when_the_fetch_times_out(monkeypatch, tmp_path) -> None:
    """A fetch killed by its timeout leaves its partial ``tmp_pack_*`` in the vault.

    The auto-sync loop runs ``sync`` on a timer, so each killed fetch would add one
    orphan forever. The reap must run on the timeout path and still let the
    ``GitError`` through; a pack younger than the threshold may belong to a live
    fetch and is left alone.
    """
    from backend._tmp_packs import TMP_PACK_MAX_AGE_S

    vault = tmp_path / "vault"
    pack_dir = vault / ".git" / "objects" / "pack"
    pack_dir.mkdir(parents=True)
    now = time.time()
    stale = pack_dir / "tmp_pack_killed"
    stale.write_bytes(b"\0" * 8)
    os.utime(stale, (now - 10 * TMP_PACK_MAX_AGE_S, now - 10 * TMP_PACK_MAX_AGE_S))
    live = pack_dir / "tmp_pack_inflight"
    live.write_bytes(b"\0" * 8)

    async def fake_run_git(args, cwd=None, **kwargs):
        if args[0] == "fetch":
            raise git_ops.GitError(f"git fetch timed out after {kwargs.get('timeout')}s")
        if args[:2] == ["rev-parse", "--abbrev-ref"]:
            return 0, "main\n", ""
        if args[:2] == ["config", "--get-all"] and args[2] == "remote.origin.url":
            return 0, "https://example.invalid/notes.git\n", ""
        if args[0] == "config":
            return 1, "", ""
        return 0, "", ""

    monkeypatch.setattr(git_ops, "run_git", fake_run_git)

    with pytest.raises(git_ops.GitError, match="git fetch timed out"):
        await git_ops.sync(str(vault), branch="main", notes_only=True)

    assert not stale.exists(), "a timed-out fetch must not skip the reap"
    assert live.exists(), "a pack younger than the threshold may be a live fetch"
