"""The things LocalRCA can do about a program. Nothing here decides to act."""

import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import psutil

from telemetry import config
from telemetry.logsetup import get_logger

from .programs import Program, protection, windows_of

try:
    import winreg

    import win32con
    import win32gui
except ImportError:
    winreg = win32con = win32gui = None

_LOGGER = get_logger(__name__)
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

#: Linux and macOS let anyone lower a program's priority, but only an
#: administrator raise it again. What can't be undone isn't offered.
CAN_SLOW_DOWN = config.WINDOWS

#: Temporary files younger than this may still be wanted.
TEMP_AGE_DAYS = 7


class Refused(Exception):
    """The action was not carried out; the message says why, for the user."""


@dataclass(frozen=True)
class Done:
    message: str
    #: Whether whatever was using the resource is gone, so a check means something.
    finished: bool = True
    undo: str = ""                      # JSON for `undo`, or "" if it can't be


def _still_allowed(program: Program) -> list[psutil.Process]:
    """Check again at the last moment, and drop processes that have gone.

    The list on screen can be a minute old. A process number is reused once its
    program exits, so each is matched on its start time too.
    """
    alive = [p for p in program.processes if p.is_running()]
    if not alive:
        raise Refused(f"{program.name} is no longer running.")
    try:
        owner, path = alive[0].username(), alive[0].exe()
    except Exception:  # noqa: BLE001 - unreadable is refused by protection()
        owner, path = None, ""
    if reason := protection(program.exe, path, owner, {p.pid for p in alive}):
        raise Refused(f"{program.name} was left alone: {reason}.")
    return alive


# --- slowing down, which can be undone ----------------------------------------------------

def slow_down(program: Program) -> Done:
    """Let every other program go first for the processor and the disk."""
    if not CAN_SLOW_DOWN:
        raise Refused(f"Slowing a program down can't be undone on {config.OS_NAME}, so it isn't done.")
    changed = []
    for process in _still_allowed(program):
        try:
            was = {"pid": process.pid, "made": process.create_time(),
                   "nice": int(process.nice()), "io": int(process.ionice())}
            if was["nice"] in (psutil.IDLE_PRIORITY_CLASS, psutil.BELOW_NORMAL_PRIORITY_CLASS):
                continue                # already gives way; nothing to undo either
            process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
            changed.append(was)
            process.ionice(psutil.IOPRIO_LOW)
        except (psutil.Error, OSError) as exc:
            _LOGGER.info("Could not slow down pid %s: %r", process.pid, exc)
    if not changed:
        raise Refused(f"{program.name} already gives way to other programs, or Windows refused.")
    return Done(f"{program.name} now gives way to everything else. It keeps running.",
                undo=json.dumps({"kind": "slow", "at": time.time(), "was": changed}))


def gives_way(program: Program) -> bool:
    try:
        return program.processes[0].nice() in (
            psutil.IDLE_PRIORITY_CLASS, psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except (psutil.Error, OSError):
        return True                     # gone, or not ours to change: nothing to do


def _undo_slow(was: list[dict], since: float) -> int:
    restored = []
    for old in was:
        try:
            process = psutil.Process(old["pid"])
            if abs(process.create_time() - old["made"]) > 0.01:
                continue                # another program has that number now
            process.nice(old["nice"])
            process.ionice(old["io"])
            restored.append(process)
        except (psutil.Error, OSError):
            continue                    # it has exited, and its priority with it
    # Windows hands a low priority down to whatever a program starts, so a
    # browser tab opened meanwhile was born slow and is not on the list.
    for parent in restored:
        try:
            for child in parent.children(recursive=True):
                if (child.create_time() >= since and child.name() == parent.name()
                        and child.nice() == psutil.BELOW_NORMAL_PRIORITY_CLASS):
                    child.nice(psutil.NORMAL_PRIORITY_CLASS)
                    child.ionice(psutil.IOPRIO_NORMAL)
        except (psutil.Error, OSError):
            continue
    return len(restored)


# --- closing ---------------------------------------------------------------------------------

def _wait_gone(processes, seconds: float) -> bool:
    return not psutil.wait_procs(processes, timeout=seconds)[1]


def close(program: Program, wait_s: float = 12.0) -> Done:
    """Close its windows, as if the X had been clicked, so it can ask to save."""
    processes = _still_allowed(program)
    windows = windows_of({p.pid for p in processes})
    if not windows:
        raise Refused(f"{program.name} has no window to close.")
    for handle in windows:
        try:
            win32gui.PostMessage(handle, win32con.WM_CLOSE, 0, 0)
        except Exception as exc:  # noqa: BLE001 - it runs as administrator, or just closed
            _LOGGER.info("Could not close a window of %s: %r", program.exe, exc)
    if _wait_gone(processes, wait_s):
        return Done(f"{program.name} was closed.")
    if windows_of({p.pid for p in processes if p.is_running()}):
        return Done(f"{program.name} is still open. It may be asking whether to save.", finished=False)
    return Done(f"{program.name} closed its window but keeps running in the background.", finished=False)


def end(program: Program) -> Done:
    """Stop it. On Windows that is at once, and anything unsaved is lost. Linux
    and macOS tell it to stop, and a program may tidy up first."""
    processes = _still_allowed(program)
    for process in reversed(processes):             # helpers first, so none is restarted
        try:
            process.terminate()
        except psutil.NoSuchProcess:
            continue
        except (psutil.Error, OSError) as exc:
            raise Refused(f"{config.OS_NAME} would not end {program.name} ({type(exc).__name__}).") from exc
    if not _wait_gone(processes, 8.0):
        return Done(f"{program.name} has not stopped yet.", finished=False)
    return Done(f"{program.name} was ended.")


def shut_down_wsl() -> Done:
    try:
        result = subprocess.run(["wsl.exe", "--shutdown"], capture_output=True, timeout=60,
                                creationflags=_NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise Refused(f"WSL did not shut down ({type(exc).__name__}).") from exc
    if result.returncode:
        raise Refused(f"WSL did not shut down (code {result.returncode}).")
    return Done("Linux (WSL) was shut down, along with anything running in it.")


# --- starting with Windows ---------------------------------------------------------------------

_RUN = r"Software\Microsoft\Windows\CurrentVersion\Run"
_SWITCH = r"Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\Run"


def _values(path: str) -> dict:
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, path) as key:
            return {name: value for name, value, _ in
                    (winreg.EnumValue(key, i) for i in range(winreg.QueryInfoKey(key)[1]))}
    except (OSError, AttributeError):
        return {}


def _starts(command: str, path: str) -> bool:
    """Whether a startup command launches the program at ``path``."""
    match = re.match(r'\s*(?:"([^"]+)"|(.+?\.exe)\b)', command, re.IGNORECASE)
    if not match or not path:
        return False
    launched = os.path.normcase(os.path.expandvars(match.group(1) or match.group(2)))
    path = os.path.normcase(path)
    # Discord and others start through an updater one folder up:
    #   ...\Discord\Update.exe --processStart Discord.exe
    return launched == path or (
        os.path.basename(launched) == "update.exe"
        and path.startswith(os.path.dirname(launched) + os.sep)
        and os.path.basename(path) in command.lower())


def startup_entry(program: Program) -> str | None:
    """The name of this user's startup entry for the program, if it is switched on."""
    switches = _values(_SWITCH)
    for name, command in _values(_RUN).items():
        if isinstance(command, str) and _starts(command, program.path):
            state = switches.get(name)
            if not (isinstance(state, bytes) and state and state[0] % 2):
                return name
    return None


def _set_switch(name: str, value: bytes | None) -> None:
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, _SWITCH) as key:
        if value is None:
            try:
                winreg.DeleteValue(key, name)
            except FileNotFoundError:
                pass
        else:
            winreg.SetValueEx(key, name, 0, winreg.REG_BINARY, value)


def stop_starting(program: Program) -> Done:
    """The same switch as Task Manager's Startup apps page. The entry itself stays."""
    name = startup_entry(program)
    if name is None:
        raise Refused(f"{program.name} no longer starts with Windows.")
    old = _values(_SWITCH).get(name)
    try:
        _set_switch(name, bytes([3]) + bytes(11))
    except OSError as exc:
        raise Refused("Windows did not accept the change.") from exc
    return Done(f"{program.name} will no longer start with Windows.",
                undo=json.dumps({"kind": "startup", "name": name, "was": old.hex() if old else None}))


def undo(record: str) -> str:
    """Put back what an earlier `Done.undo` describes."""
    old = json.loads(record)
    if old["kind"] == "slow":
        return "Back to normal speed." if _undo_slow(old["was"], old["at"]) else "It has already closed."
    if old["kind"] == "startup":
        try:
            _set_switch(old["name"], bytes.fromhex(old["was"]) if old["was"] else None)
        except OSError as exc:
            raise Refused("Windows did not accept the change.") from exc
        return "It starts with Windows again."
    raise Refused("This can't be undone.")


# --- temporary files -----------------------------------------------------------------------------

def temp_folder() -> Path | None:
    """This user's temporary folder, or None if the setting points anywhere else.

    Always None on Linux and macOS, which clear theirs out by themselves.

    Everything old inside it gets deleted, so a TEMP pointed at the
    root of a drive, or at the user's own profile, must never be believed.
    """
    local = os.environ.get("LOCALAPPDATA")
    if not local:
        return None
    folder = Path(local) / "Temp"
    return folder if folder.is_dir() and not folder.is_symlink() else None


def _size_if_old(path: Path, cutoff: float) -> int | None:
    """Bytes under ``path``, or None if anything there is recent or unreadable."""
    try:
        info = path.lstat()
        # Unpacked files keep the date they were made elsewhere; the creation
        # time says when they arrived here.
        if max(info.st_mtime, info.st_ctime) > cutoff or path.is_symlink() or path.is_junction():
            return None
        if not path.is_dir():
            return info.st_size
        total = 0
        for child in path.iterdir():
            size = _size_if_old(child, cutoff)
            if size is None:
                return None
            total += size
        return total
    except OSError:
        return None


def old_temp_files(folder: Path | None = None, now: float | None = None) -> list[tuple[Path, int]]:
    """Things in the temporary folder that nothing has touched for a week.

    Each is taken whole or not at all. Deleting only the old half of a folder
    can break the program still using the other half.
    """
    folder = folder or temp_folder()
    if folder is None:
        return []
    cutoff = (now or time.time()) - TEMP_AGE_DAYS * 86400
    sized = ((path, _size_if_old(path, cutoff)) for path in folder.iterdir())
    return [(path, size) for path, size in sized if size is not None]


def clear_temp_files(folder: Path | None = None, now: float | None = None) -> Done:
    freed = count = 0
    for path, size in old_temp_files(folder, now):
        aside = path.with_name(path.name + ".localrca-old")
        try:
            # Windows refuses to rename something that is open, which makes
            # this the test for "is a program still using it?".
            path.rename(aside)
        except OSError:
            continue
        try:
            shutil.rmtree(aside) if aside.is_dir() else aside.unlink()
            freed, count = freed + size, count + 1
        except OSError as exc:
            _LOGGER.info("Could not delete a temporary item: %r", exc)
    if not count:
        raise Refused("There were no old temporary files to clear.")
    return Done(f"Cleared {count} old temporary item{'s' if count != 1 else ''}, {freed / 1e6:,.0f} MB.")


def open_storage_settings() -> None:
    """The system's own page on what is filling the drive. Linux has no common one."""
    if config.WINDOWS:
        os.startfile("ms-settings:storagesense")
    elif config.MACOS:
        subprocess.Popen(["open", "x-apple.systempreferences:com.apple.settings.Storage"],
                         env=config.system_env())
