"""Download, verify and install a newer release -- only when the user asks.

`updates.check` reads one version number. This module is the step after it:
the user has seen "v1.5.4 is available" and pressed **Update to v1.5.4**.

What happens, in order:

1. The release ZIP and its published ``.sha256`` are downloaded from the
   GitHub release into ``%LOCALAPPDATA%\\RCA\\updates``. Plain GETs, no
   query string, no request body -- the same privacy shape as the check.
2. The ZIP's SHA-256 must match the published one, or nothing is installed.
3. It is extracted next to the download, and the layout is checked (both
   executables present) before anything on disk is touched.
4. A small PowerShell script is written and started. It waits for this
   application to exit, stops the collector and its supervisor, mirrors the
   new ``RCA-Desktop`` and ``RCA-Collector`` folders over the installed ones,
   restarts the supervisor and opens the new version.

Collected data, the trained model and settings live in ``%LOCALAPPDATA%\\RCA``
and are never touched. Only a frozen (installed) build can update itself; a
source checkout is pointed at the release page instead.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import config
from .logsetup import get_logger
from .updates import RELEASES_PAGE

_LOGGER = get_logger(__name__)

DOWNLOAD_BASE = "https://github.com/mathuryashash/RCA-Major_project/releases/download"
CHUNK = 1 << 20
TIMEOUT_SECONDS = 30
MAX_RETRIES = 8
DESKTOP_DIR, COLLECTOR_DIR = "RCA-Desktop", "RCA-Collector"


class UpdateError(Exception):
    """A step failed; the message is written for the user."""


@dataclass(frozen=True)
class Prepared:
    tag: str
    staged_root: Path          # folder holding RCA-Desktop and RCA-Collector
    install_root: Path         # folder the running copy lives in


def asset_name(tag: str) -> str:
    return f"LocalRCA-{tag}-windows-x64.zip"


def asset_urls(tag: str) -> tuple[str, str]:
    name = asset_name(tag)
    return f"{DOWNLOAD_BASE}/{tag}/{name}", f"{DOWNLOAD_BASE}/{tag}/{name}.sha256"


def install_root() -> Path | None:
    """Folder holding RCA-Desktop\\ and RCA-Collector\\, or None from source."""
    if not (getattr(sys, "frozen", False) and config.WINDOWS):
        return None                     # the swap below is a Windows script
    root = Path(sys.executable).resolve().parent.parent
    if (root / DESKTOP_DIR).is_dir() and (root / COLLECTOR_DIR).is_dir():
        return root
    return None


def can_self_update() -> bool:
    return install_root() is not None


def updates_dir() -> Path:
    return config.app_dir() / "updates"


def _valid_tag(tag: str) -> str:
    if not re.fullmatch(r"v?\d+(\.\d+){1,3}", tag or ""):
        raise UpdateError(f"Unexpected version name {tag!r}; update cancelled.")
    return tag


def _get(url: str, version: str, extra_headers: dict | None = None):
    headers = {"User-Agent": f"LocalRCA/{version}"}
    headers.update(extra_headers or {})
    request = urllib.request.Request(url, headers=headers, method="GET")
    return urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS)


def _expected_sha256(tag: str, version: str) -> str:
    _, sha_url = asset_urls(tag)
    try:
        with _get(sha_url, version) as response:
            text = response.read(4096).decode("utf-8", "replace")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise UpdateError(f"Couldn't download the checksum file ({exc}). Nothing was changed.") from exc
    match = re.search(r"\b([0-9a-fA-F]{64})\b", text)
    if not match:
        raise UpdateError("The published checksum file was unreadable. Nothing was changed.")
    return match.group(1).lower()


def download(tag: str, version: str,
             progress: Callable[[int, int], None] | None = None,
             cancelled: Callable[[], bool] | None = None) -> Path:
    """Download and verify the release ZIP; return its path."""
    tag = _valid_tag(tag)
    expected = _expected_sha256(tag, version)
    target_dir = updates_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    final = target_dir / asset_name(tag)
    partial = final.with_suffix(".zip.part")

    if final.exists() and _sha256(final) == expected:
        return final                                    # already downloaded

    zip_url, _ = asset_urls(tag)
    total = 0
    failures = 0
    last_size = -1
    # GitHub's CDN drops long downloads now and then ("connection forcibly
    # closed"), so a 270 MB file over a slow link must survive that: resume
    # from the bytes already on disk with a Range request, a few times.
    if partial.exists() and not resume_ok(partial):
        partial.unlink(missing_ok=True)
    while True:
        done = partial.stat().st_size if partial.exists() else 0
        try:
            headers = {"Range": f"bytes={done}-"} if done else None
            with _get(zip_url, version, headers) as response:
                status = getattr(response, "status", 200)
                if done and status != 206:          # server ignored Range: start over
                    done = 0
                length = int(response.headers.get("Content-Length") or 0)
                total = (done + length) if length else total
                with open(partial, "ab" if done else "wb") as out:
                    while True:
                        if cancelled and cancelled():
                            raise UpdateError("Update cancelled. Nothing was changed.")
                        chunk = response.read(CHUNK)
                        if not chunk:
                            break
                        out.write(chunk)
                        done += len(chunk)
                        if progress:
                            progress(done, total)
            if total and done < total:
                raise ConnectionResetError("download ended early")
            break
        except UpdateError:
            partial.unlink(missing_ok=True)
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            # Only stalls count toward giving up. A slow link that keeps
            # moving -- even 20 KB/s, measured on this project's own Wi-Fi --
            # is making progress and should be allowed to finish.
            now_have = partial.stat().st_size if partial.exists() else 0
            failures = 0 if now_have > last_size else failures + 1
            last_size = now_have
            _LOGGER.info("Update download interrupted at %d bytes (%s); stalls %d", now_have, exc, failures)
            if failures > MAX_RETRIES:
                # Keep what arrived: pressing Update again resumes from here.
                raise UpdateError(
                    f"The download stalled ({exc}) at {now_have / 1e6:.0f} MB. Press Update "
                    f"again to resume from there, or download it from {RELEASES_PAGE}. "
                    "Nothing was changed.") from exc
            time.sleep(min(2 * failures, 10))

    if _sha256(partial) != expected:
        partial.unlink(missing_ok=True)
        raise UpdateError("The download didn't match its published checksum, so it was "
                          "discarded. Nothing was changed.")
    os.replace(partial, final)
    return final


def resume_ok(partial: Path) -> bool:
    """A leftover partial file is only reused from the same day's attempt."""
    try:
        return (time.time() - partial.stat().st_mtime) < 24 * 3600
    except OSError:
        return False


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stage(zip_path: Path, tag: str) -> Path:
    """Extract the ZIP and return the folder holding both app folders."""
    target = updates_dir() / f"staged-{_valid_tag(tag)}"
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    try:
        with zipfile.ZipFile(zip_path) as archive:
            for member in archive.namelist():
                # Never let an entry escape the staging folder.
                resolved = (target / member).resolve()
                if not str(resolved).startswith(str(target.resolve())):
                    raise UpdateError("The update archive contained an unsafe path. Nothing was changed.")
            archive.extractall(target)
    except zipfile.BadZipFile as exc:
        raise UpdateError("The update archive was damaged. Nothing was changed.") from exc

    for candidate in [target, *[p for p in target.iterdir() if p.is_dir()]]:
        if ((candidate / DESKTOP_DIR / "RCA-Desktop.exe").is_file()
                and (candidate / COLLECTOR_DIR / "RCA-Collector.exe").is_file()):
            return candidate
    raise UpdateError("The update archive didn't contain the application. Nothing was changed.")


def prepare(tag: str, version: str, progress=None, cancelled=None) -> Prepared:
    root = install_root()
    if root is None:
        raise UpdateError(f"This copy can't update itself. Download the new version from {RELEASES_PAGE}")
    zip_path = download(tag, version, progress, cancelled)
    return Prepared(tag=tag, staged_root=stage(zip_path, tag), install_root=root)


def _ps(value: Path | str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def write_swap_script(prepared: Prepared, app_pid: int) -> Path:
    """The script that replaces the files once this process has exited."""
    log = updates_dir() / "update.log"
    supervisor = config.app_dir() / "supervise.ps1"
    desktop_exe = prepared.install_root / DESKTOP_DIR / "RCA-Desktop.exe"
    lines = [
        "$ErrorActionPreference = 'Continue'",
        f"$log = {_ps(log)}",
        "function Log($m) { Add-Content -Path $log -Value (\"{0}  {1}\" -f (Get-Date -Format s), $m) }",
        f"Log 'Updating to {prepared.tag}'",
        f"$appPid = {int(app_pid)}",
        # Wait for the running application to close (it quits right after starting us).
        "for ($i = 0; $i -lt 120; $i++) { if (-not (Get-Process -Id $appPid -ErrorAction SilentlyContinue)) { break }; Start-Sleep -Milliseconds 500 }",
        "Get-Process -Id $appPid -ErrorAction SilentlyContinue | Stop-Process -Force",
        # Stop the supervisor first so it can't relaunch the collector mid-copy.
        "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*\\RCA\\supervise.ps1*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }",
        "Get-Process RCA-Collector, RCA-Desktop -ErrorAction SilentlyContinue | Stop-Process -Force",
        "Start-Sleep -Seconds 2",
        "$ok = $true",
    ]
    for folder in (DESKTOP_DIR, COLLECTOR_DIR):
        src = prepared.staged_root / folder
        dst = prepared.install_root / folder
        lines += [
            f"robocopy {_ps(src)} {_ps(dst)} /MIR /R:5 /W:2 /NFL /NDL /NJH /NJS /NP | Out-Null",
            f"if ($LASTEXITCODE -ge 8) {{ $ok = $false; Log 'robocopy {folder} failed: ' + $LASTEXITCODE }}",
        ]
    for extra in ("START-HERE.txt", "INSTALL.md", "README.md", "Install LocalRCA.bat"):
        src = prepared.staged_root / extra
        lines.append(f"if (Test-Path {_ps(src)}) {{ Copy-Item {_ps(src)} {_ps(prepared.install_root / extra)} -Force }}")
    lines += [
        "if ($ok) { Log 'Files replaced' } else { Log 'Update incomplete' }",
        f"if (Test-Path {_ps(supervisor)}) {{ Start-Process -WindowStyle Hidden powershell -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-WindowStyle','Hidden','-File',{_ps(supervisor)}) }}",
        f"Start-Process -FilePath {_ps(desktop_exe)}",
        f"if ($ok) {{ Remove-Item -Recurse -Force {_ps(updates_dir() / ('staged-' + prepared.tag))} -ErrorAction SilentlyContinue; Remove-Item -Force {_ps(updates_dir() / asset_name(prepared.tag))} -ErrorAction SilentlyContinue }}",
        "Log 'Done'",
    ]
    script = updates_dir() / "apply_update.ps1"
    script.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8-sig")
    return script


def launch_swap(prepared: Prepared, app_pid: int | None = None) -> None:
    """Start the swap script detached; the caller must then quit the app."""
    script = write_swap_script(prepared, app_pid or os.getpid())
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0) \
        | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    subprocess.Popen(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden",
         "-File", str(script)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
        creationflags=flags, close_fds=True,
    )
    _LOGGER.info("Update to %s staged; swap script started", prepared.tag)
