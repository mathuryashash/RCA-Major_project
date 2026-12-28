"""Starting the recorder at login on Linux and macOS.

Linux gets a systemd user service and macOS a launch agent. Both are per-user,
need no administrator rights, and bring the recorder back if it crashes, which
on Windows takes a script of our own (see schedule.py). The recorder ends with
code 0 when it is paused or when another copy is running, and neither system
restarts it after that.
"""

import os
import plistlib
import shlex
import subprocess
import time
from pathlib import Path

from . import config
from .logsetup import get_logger

_LOGGER = get_logger(__name__)

UNIT = "localrca-collector.service"
LABEL = "io.github.mathuryashash.localrca"

#: Settings that decide where the data goes. The service does not inherit them
#: from the session, and would otherwise record into a different folder.
_KEPT = ("LOCALAPPDATA", "XDG_DATA_HOME")


def _run(*argv: str) -> bool:
    try:
        return subprocess.run(argv, env=config.system_env(), timeout=30, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _systemctl(*argv: str) -> bool:
    return _run("systemctl", "--user", *argv)


def _config_home() -> Path:
    base = Path(os.environ.get("XDG_CONFIG_HOME") or "")
    return base if base.is_absolute() else Path.home() / ".config"


def startup_dir() -> Path:
    return (Path.home() / "Library" / "LaunchAgents" if config.MACOS
            else _config_home() / "systemd" / "user")


def _entry() -> Path:
    return startup_dir() / (f"{LABEL}.plist" if config.MACOS else UNIT)


def _target() -> str:
    return f"gui/{os.getuid()}/{LABEL}"


# --- the entry itself ------------------------------------------------------------------------------

def _quoted(word: str) -> str:
    """One word of a systemd command line, with nothing in it left to expand."""
    for special, escaped in (("\\", "\\\\"), ('"', '\\"'), ("%", "%%"), ("$", "$$")):
        word = word.replace(special, escaped)
    return f'"{word}"'


def _contents(argv: list[str]) -> bytes:
    kept = {name: os.environ[name] for name in _KEPT if os.environ.get(name)}
    if config.MACOS:
        return plistlib.dumps({
            "Label": LABEL, "ProgramArguments": argv, "RunAtLoad": True,
            "KeepAlive": {"SuccessfulExit": False}, "ThrottleInterval": 15,
            "ProcessType": "Background", "EnvironmentVariables": kept,
        })
    # A value is no command, so "$" stays as it is there.
    settings = "".join(f"Environment={_quoted(f'{n}={v}').replace('$$', '$')}\n" for n, v in kept.items())
    return f"""# Written by LocalRCA. "RCA-Collector uninstall" removes it.
[Unit]
Description=LocalRCA recorder
# Twelve crashes within an hour is a bug, not bad luck: stop trying.
StartLimitIntervalSec=3600
StartLimitBurst=12

[Service]
ExecStart={" ".join(map(_quoted, argv))}
{settings}Restart=on-failure
RestartSec=15

[Install]
WantedBy=default.target
""".encode()


def _pinned() -> str | None:
    """The program the installed entry starts."""
    try:
        text = _entry().read_bytes()
        if config.MACOS:
            return plistlib.loads(text)["ProgramArguments"][0]
        line = next(line for line in text.decode().splitlines() if line.startswith("ExecStart="))
        return shlex.split(line.removeprefix("ExecStart="))[0].replace("%%", "%").replace("$$", "$")
    except (OSError, ValueError, KeyError, IndexError, StopIteration):
        return None


def _start(again: bool = False) -> bool:
    if config.MACOS:
        return _run("launchctl", "kickstart", *(["-k"] if again else []), _target())
    _systemctl("reset-failed", UNIT)                    # it may have used up its attempts
    return _systemctl("restart" if again else "start", UNIT)


def run_from_a_disk_image() -> bool:
    """macOS runs an app opened straight from Downloads from a random read-only
    copy. Registering that would point at a folder gone by the next login."""
    from . import schedule

    argv = schedule.default_argv() or [""]
    return config.MACOS and ("/AppTranslocation/" in argv[0] or argv[0].startswith("/Volumes/"))


def register(command: str | None = None) -> bool:
    from . import schedule

    argv = schedule.default_argv()
    if not argv or run_from_a_disk_image():
        _LOGGER.warning("Recorder not found, or in a place that won't last; nothing registered.")
        return False
    try:
        _entry().parent.mkdir(parents=True, exist_ok=True)
        _entry().write_bytes(_contents(argv))
    except OSError as exc:
        _LOGGER.warning("Could not write %s: %r", _entry(), exc)
        return False
    if config.MACOS:
        if _run("launchctl", "print", _target()):       # an older entry is loaded
            _run("launchctl", "bootout", _target())
        for _ in range(10):                             # unloading goes on after it returns
            if _run("launchctl", "bootstrap", f"gui/{os.getuid()}", str(_entry())):
                return True
            time.sleep(0.5)
    elif _systemctl("daemon-reload") and _systemctl("enable", "--now", UNIT):
        return True
    _LOGGER.warning("The system did not accept %s; recording ends with this session.", _entry())
    _entry().unlink(missing_ok=True)                    # or the app would report it as working
    return False


def unregister() -> bool:
    if not is_registered():
        return True
    if config.LINUX:
        _systemctl("disable", UNIT)
    try:
        _entry().unlink(missing_ok=True)
    except OSError:
        return False
    if config.LINUX:
        _systemctl("daemon-reload")
    else:
        _run("launchctl", "bootout", _target())
    return True


def is_registered() -> bool:
    return _entry().exists()


def startup_switched_off() -> bool:
    """Whether the entry is there but was disabled, as `systemctl --user disable` does."""
    return (config.LINUX and is_registered()
            and not (startup_dir() / "default.target.wants" / UNIT).is_symlink())


def switch_startup_on() -> bool:
    return _systemctl("enable", UNIT) and not startup_switched_off()


# --- running it --------------------------------------------------------------------------------------

def start_now(command: str | None = None) -> bool:
    """Start the recorder, through the system where it is registered.

    One started directly would hold the lock, the system's own would exit at
    once, and nothing would then bring it back after a crash.
    """
    from . import schedule

    if command is None and is_registered() and _start():
        return True
    argv = command or schedule.default_argv()
    if not argv:
        _LOGGER.warning("Collector executable not found; not starting one.")
        return False
    try:
        subprocess.Popen(argv, shell=isinstance(argv, str), start_new_session=True,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        return False
    return True


def ensure_supervised() -> bool:
    """Start the registered recorder, repointing it if the app was moved.

    A program that still exists belongs to another copy, and is left alone.
    """
    from . import schedule

    if schedule.collection_paused() or not is_registered():
        return False
    argv, pinned = schedule.default_argv(), _pinned()
    ours = argv and (pinned == argv[0] or not (pinned and Path(pinned).exists()))
    if ours and _entry().read_bytes() != _contents(argv):
        _LOGGER.info("Updating the login entry to %s", argv[0])
        return register()
    return _start()


def resume_collection() -> bool:
    config.stop_flag_path().unlink(missing_ok=True)
    return start_now()


def restart_collection() -> bool:
    config.stop_flag_path().unlink(missing_ok=True)
    return (is_registered() and _start(again=True)) or start_now()


# --- the applications menu ---------------------------------------------------------------------------
# macOS lists what is in the Applications folder by itself.

def _menu_entry() -> Path:
    base = Path(os.environ.get("XDG_DATA_HOME") or "")
    base = base if base.is_absolute() else Path.home() / ".local" / "share"
    return base / "applications" / "localrca.desktop"


def create_start_menu_shortcut() -> bool:
    from . import schedule

    target = schedule.desktop_executable()
    if config.MACOS or target is None:
        return False
    # Two rounds of escaping: the menu file's own, then the command line's.
    command = str(target)
    for special in ("\\", '"', "`", "$"):
        command = command.replace(special, "\\" + special)
    command = command.replace("\\", "\\\\").replace("%", "%%")
    icon = target.parent / "_internal" / "assets" / "logo.png"
    try:
        _menu_entry().parent.mkdir(parents=True, exist_ok=True)
        _menu_entry().write_text(
            "[Desktop Entry]\nType=Application\nName=LocalRCA\n"
            "Comment=Find out why this computer slowed down or crashed\n"
            f'Exec="{command}"\nIcon={icon}\nCategories=System;Monitor;\nTerminal=false\n',
            encoding="utf-8")
        return True
    except OSError:
        return False


def start_menu_shortcut_exists() -> bool:
    return config.MACOS or _menu_entry().exists()


def remove_start_menu_shortcut() -> bool:
    try:
        _menu_entry().unlink(missing_ok=True)
        return True
    except OSError:
        return False


def register_uninstall_entry() -> bool:
    return False                        # no list of installed programs to add it to


def remove_uninstall_entry() -> bool:
    return True
