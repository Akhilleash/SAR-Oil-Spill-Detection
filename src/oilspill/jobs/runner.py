"""Turn a validated, approved job into a subprocess, safely.

* The command line comes from :data:`ENTRY_POINTS` (fixed in worker code) plus
  paths derived from validated fields. Nothing from the issue is passed to a
  shell or interpreted as code; ``subprocess`` is always called with an
  argument list and ``shell=False``.
* Source code is fetched at the job's exact commit and verified with
  ``git rev-parse``.
* The job's environment is built from the commit's own ``uv.lock`` with
  ``uv sync --frozen`` (never re-resolved, never modified).
* The child process gets a minimal environment: no GitHub token, no Colab
  secrets.
* Logs are redacted for secrets before anything is posted to GitHub.
"""

from __future__ import annotations

import base64
import hashlib
import os
import re
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping

from oilspill.jobs.lease import LeaseLost
from oilspill.jobs.spec import JobSpec

#: job_type -> Python module run with ``python -m``. The only executables a job can reach.
ENTRY_POINTS: dict[str, str] = {
    "inspect_dataset": "oilspill.cli.inspect_dataset",
    "train": "oilspill.cli.train",
    "evaluate": "oilspill.cli.evaluate",
    "predict": "oilspill.cli.predict",
}

#: Variables copied into the job's environment; everything else is dropped.
CHILD_ENV_ALLOWLIST = (
    "PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "TZ", "SHELL", "USER",
    "CUDA_HOME", "CUDA_PATH", "LD_LIBRARY_PATH", "NVIDIA_VISIBLE_DEVICES",
    "NVIDIA_DRIVER_CAPABILITIES", "CUDA_VISIBLE_DEVICES",
    "UV_CACHE_DIR", "UV_PYTHON_INSTALL_DIR", "SYSTEMROOT", "COMSPEC",
    # Network settings git and uv may need (no credentials).
    "SSL_CERT_FILE", "SSL_CERT_DIR", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
)

EXIT_LEASE_LOST = -1001
EXIT_TIMEOUT = -1002
_TOKEN_PATTERNS = (
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"(?i)(authorization:\s*(?:bearer|basic|token)\s+)\S+"),
)


def secret_forms(token: str) -> tuple[str, ...]:
    """The token plus the encoded forms it travels in (git's Basic auth header)."""
    if not token:
        return ()
    basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    return (token, basic)


def redact(text: str, secrets: tuple[str, ...] = ()) -> str:
    """Remove known secrets and anything that looks like a GitHub token."""
    for s in secrets:
        if s:
            text = text.replace(s, "[REDACTED]")
    for pat in _TOKEN_PATTERNS:
        text = pat.sub(lambda m: (m.group(1) if m.groups() else "") + "[REDACTED]", text)
    return text


def child_env(base: Mapping[str, str], extra: Mapping[str, str] | None = None) -> dict[str, str]:
    env = {k: base[k] for k in CHILD_ENV_ALLOWLIST if k in base}
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.update(extra or {})
    return env


def resolve_config(src_root: Path, rel: str) -> Path:
    """Resolve a validated config path inside the checkout; reject escapes and symlinks."""
    root = src_root.resolve()
    candidate = src_root / rel
    if candidate.is_symlink():
        raise ValueError(f"config {rel} is a symlink")
    resolved = candidate.resolve()
    if root not in resolved.parents:
        raise ValueError(f"config {rel} resolves outside the repository")
    if not resolved.is_file():
        raise FileNotFoundError(f"config {rel} does not exist at this commit")
    return resolved


@dataclass(frozen=True)
class JobPaths:
    src_dir: Path
    config: Path
    dataset_dir: Path
    attempt_dir: Path
    checkpoint_dir: Path
    lease_file: Path
    log_file: Path


def build_command(uv: str, spec: JobSpec, attempt: int, paths: JobPaths) -> list[str]:
    module = ENTRY_POINTS[spec.job_type]  # KeyError for anything not allowlisted
    return [
        uv, "run", "--frozen", "--no-sync", "python", "-m", module,
        "--job-id", spec.job_id,
        "--commit", spec.commit,
        "--attempt", str(attempt),
        "--config", str(paths.config),
        "--dataset-dir", str(paths.dataset_dir),
        "--run-dir", str(paths.attempt_dir),
        "--checkpoint-dir", str(paths.checkpoint_dir),
        "--lease-file", str(paths.lease_file),
        "--resume", spec.resume,
    ]


def run_process(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    log_file: Path,
    heartbeat: Callable[[], None],
    heartbeat_seconds: float,
    timeout_seconds: float,
    poll_seconds: float = 2.0,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """Run ``argv`` with output to ``log_file``; call ``heartbeat`` periodically.

    If ``heartbeat`` raises :class:`LeaseLost` the process is stopped and
    :data:`EXIT_LEASE_LOST` returned. Exceeding ``timeout_seconds`` returns
    :data:`EXIT_TIMEOUT`.
    """
    log_file.parent.mkdir(parents=True, exist_ok=True)
    start = last_beat = clock()
    with log_file.open("ab") as log:
        # Own process group on POSIX, so stopping the job also stops anything it
        # spawned (e.g. DataLoader workers), not just `uv run`.
        proc = subprocess.Popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, shell=False,
                                start_new_session=(os.name == "posix"))
        try:
            while True:
                code = proc.poll()
                if code is not None:
                    return code
                now = clock()
                if now - start > timeout_seconds:
                    _stop(proc)
                    return EXIT_TIMEOUT
                if now - last_beat >= heartbeat_seconds:
                    last_beat = now
                    try:
                        heartbeat()
                    except LeaseLost:
                        _stop(proc)
                        return EXIT_LEASE_LOST
                time.sleep(poll_seconds)
        except BaseException:
            _stop(proc)
            raise


def _signal_group(proc: subprocess.Popen, sig: int) -> None:
    if os.name == "posix":
        try:
            os.killpg(proc.pid, sig)  # the group created by start_new_session
            return
        except ProcessLookupError:
            return
    proc.send_signal(sig)


def _stop(proc: subprocess.Popen, grace: float = 30.0) -> None:
    """SIGTERM the job's process group, then SIGKILL it after ``grace`` seconds."""
    if proc.poll() is None:
        try:
            _signal_group(proc, signal.SIGTERM)
            proc.wait(timeout=grace)
        except Exception:
            proc.kill()
            proc.wait()
    if os.name == "posix":  # leftovers in the group (the leader may already be gone)
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def tail(path: Path, lines: int) -> str:
    try:
        data = path.read_bytes()[-200_000:].decode("utf-8", errors="replace")
    except FileNotFoundError:
        return ""
    return "\n".join(data.splitlines()[-lines:])


# --------------------------------------------------------------------------- #
# Source checkout and environment (Colab side; exercised in Colab, not in CI)
# --------------------------------------------------------------------------- #
@dataclass
class SourceManager:
    """Fetches exact commits into ``workdir/src/<sha>`` and builds their venvs."""

    repo: str
    workdir: Path
    token: str = field(default="", repr=False)
    uv: str = "uv"
    python_version: str = "3.12"

    def _git_env(self) -> dict[str, str]:
        # Only what git needs; the token travels in environment-scoped git
        # config (never on the command line, never written to .git/config).
        env = child_env(os.environ, {"GIT_TERMINAL_PROMPT": "0"})
        if self.token:
            env["GIT_CONFIG_COUNT"] = "1"
            env["GIT_CONFIG_KEY_0"] = "http.https://github.com/.extraheader"
            env["GIT_CONFIG_VALUE_0"] = f"AUTHORIZATION: basic {secret_forms(self.token)[1]}"
        return env

    def _git(self, *args: str, cwd: Path) -> str:
        res = subprocess.run(["git", *args], cwd=cwd, env=self._git_env(), stdin=subprocess.DEVNULL,
                             capture_output=True, text=True, timeout=600)
        if res.returncode != 0:
            raise RuntimeError(
                f"git {args[0]} failed: {redact(res.stderr, secret_forms(self.token))[-500:]}"
            )
        return res.stdout.strip()

    def _is_pristine(self, dest: Path, commit: str) -> bool:
        """An earlier checkout can be reused only if it is unmodified."""
        if not (dest / ".git").is_dir():
            return False
        try:
            head = self._git("rev-parse", "HEAD", cwd=dest)
            dirty = self._git("status", "--porcelain", "--untracked-files=all", cwd=dest)
        except RuntimeError:
            return False
        return head == commit and not dirty

    def checkout(self, commit: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise ValueError("commit must be a full SHA")
        dest = self.workdir / "src" / commit
        if self._is_pristine(dest, commit):
            return dest
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        self._git("init", "-q", cwd=dest)
        self._git("remote", "add", "origin", f"https://github.com/{self.repo}.git", cwd=dest)
        self._git("fetch", "-q", "--depth", "1", "origin", commit, cwd=dest)
        self._git("checkout", "-q", "--detach", "FETCH_HEAD", cwd=dest)
        head = self._git("rev-parse", "HEAD", cwd=dest)
        if head != commit:
            raise RuntimeError(f"checked out {head[:12]}, expected {commit[:12]}")
        return dest

    def venv_for(self, src: Path, extra: str) -> Path:
        lock = src / "uv.lock"
        if not lock.is_file():
            raise FileNotFoundError("commit has no uv.lock")
        digest = hashlib.sha256(lock.read_bytes()).hexdigest()[:16]
        return self.workdir / "venvs" / f"{digest}-{extra}"

    def sync(self, src: Path, extra: str, log_file: Path) -> Path:
        """``uv sync --frozen`` for this commit's lock; venvs are reused per lock hash.

        Venvs are shared by commits with the same ``uv.lock``, so the project
        itself is always reinstalled from *this* checkout, and the result is
        verified: the job must import ``oilspill`` from ``src``, never from
        another commit or the worker's own code.
        """
        venv = self.venv_for(src, extra)
        env = child_env(os.environ, {"UV_PROJECT_ENVIRONMENT": str(venv),
                                     "UV_PYTHON": self.python_version})
        log_file.parent.mkdir(parents=True, exist_ok=True)
        with log_file.open("ab") as log:
            res = subprocess.run(
                [self.uv, "sync", "--frozen", "--no-dev", "--extra", extra,
                 "--reinstall-package", "oilspill"],
                cwd=src, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                timeout=3600,
            )
        if res.returncode != 0:
            raise RuntimeError(f"uv sync failed (exit {res.returncode}); see the job log")
        probe = subprocess.run(
            [self.uv, "run", "--frozen", "--no-sync", "python", "-c",
             "import oilspill, pathlib; print(pathlib.Path(oilspill.__file__).resolve())"],
            cwd=src, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=300,
        )
        imported = Path(probe.stdout.strip().splitlines()[-1]) if probe.stdout.strip() else None
        if probe.returncode != 0 or imported is None or src.resolve() not in imported.parents:
            raise RuntimeError(
                f"environment check failed: oilspill is imported from {imported}, not from the "
                f"checkout of this commit ({src})"
            )
        return venv
