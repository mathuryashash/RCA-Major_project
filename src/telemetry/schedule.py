"""Autostart registration for the collector.

Uses the per-user Startup folder rather than Task Scheduler. `schtasks /SC
ONLOGON` was tried first and fails with "Access is denied" without elevation:
creating a logon-triggered task is an administrative operation. Prompting for
UAC to run a diagnostic tool that only reads the local machine is a poor trade,
and the Startup folder achieves the same thing for the current user with no
privileges at all.

Everything is invoked through a generated .cmd wrapper. Passing the command
directly caused a real failure: the interpreter path and the launcher path both
need quoting, and a user profile containing a space (`C:\\Users\\yashash mathur`)
made the nested quotes split into separate arguments.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

from . import config
from .logsetup import get_logger

_LOGGER = get_logger(__name__)

_CMD_NAME = "rca-collector.cmd"


def build_command(executable: str, target: str | None) -> str:
    return f'"{executable}" run' if target is None else f'"{executable}" "{target}"'


def _source_launcher() -> Path:
    launcher = config.source_launcher_path()
    launcher.parent.mkdir(parents=True, exist_ok=True)
    source_root = Path(__file__).resolve().parents[1]
    launcher.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(source_root)!r})\n"
        "from telemetry.__main__ import main\n"
        "raise SystemExit(main(['run']))\n",
        encoding="utf-8",
    )
    return launcher


#: PyInstaller ships the collector as its own executable beside the GUI.
_SUFFIX = ".exe" if config.WINDOWS else ""
COLLECTOR_EXE = "RCA-Collector" + _SUFFIX
DESKTOP_EXE = "RCA-Desktop" + _SUFFIX

#: How many times the supervisor will restart a collector that stopped without
#: being asked to. With the backoff below this spans a little over an hour --
#: long enough to ride out a transient fault, short enough that a genuinely
#: broken collector stops relaunching and leaves its reason in the log.
MAX_RESTARTS = 12

#: How long the supervisor keeps waiting for a collector executable that has
#: disappeared. A missing file is not proof of an uninstall: a rebuild, or
#: extracting a new release over the old one, deletes the executable for
#: minutes at a time. Treating that as "uninstalled" once ended supervision for
#: good and collection silently stopped for an hour. A real uninstall deletes
#: the supervisor script and raises the stop flag, and the loop checks both,
#: so this bound only matters when someone deletes the folder by hand.
MISSING_COLLECTOR_GRACE_S = 3600

#: Poll interval while the executable is missing, or while a collector the
#: supervisor did not launch is already running.
SUPERVISOR_POLL_S = 15

#: A collector that ran this long was healthy, so its ending is a new fault
#: rather than the next step of a crash loop, and the restart budget starts
#: over. Otherwise twelve crashes spread across a fortnight would end
#: supervision just as surely as twelve in a minute.
HEALTHY_RUN_S = 600

#: Named so a second supervisor -- the logon one plus one relaunched by a
#: Restart or Resume click -- steps aside instead of racing the first.
SUPERVISOR_MUTEX = "Local\\RCACollectorSupervisor"


def collector_executable() -> Path | None:
    """Locate the packaged collector, or None when running from source.

    Never fall back to sys.executable. In a frozen build that is the desktop
    application, so "start the collector" launched a second GUI, which started
    a third on its own launch, and so on -- a fork bomb that opened windows
    until the machine was cleared.
    """
    if not getattr(sys, "frozen", False):
        return None
    running = Path(sys.executable)
    # The collector restarting itself is the one case where sys.executable is
    # the right answer, and it needs no existence check.
    if running.name.lower() == COLLECTOR_EXE.lower():
        return running
    here = running.parent
    for candidate in (
        here / COLLECTOR_EXE,                           # same folder
        here.parent / "RCA-Collector" / COLLECTOR_EXE,  # sibling dist folder
        here.parent / "Resources" / "RCA-Collector" / COLLECTOR_EXE,    # inside LocalRCA.app
    ):
        if candidate.exists():
            return candidate
    return None


def default_command() -> str | None:
    """Command that starts the collector, or None if it cannot be located."""
    if getattr(sys, "frozen", False):
        collector = collector_executable()
        return build_command(str(collector), None) if collector else None
    return build_command(sys.executable, str(_source_launcher()))


def default_argv() -> list[str] | None:
    """The same launch, as an argument vector rather than a shell string.

    The Startup wrapper has to be a string because a .cmd file is read by
    cmd.exe, but launching from inside the app does not: passing a list skips
    the shell entirely, so nothing in the profile path is ever interpreted.
    cmd.exe expands %NAME% even inside double quotes, which quoting cannot
    defend against.
    """
    if getattr(sys, "frozen", False):
        collector = collector_executable()
        return [str(collector), "run"] if collector else None
    return [sys.executable, str(_source_launcher())]


#: Where Windows lists installed programs for the current user. Per-user, so
#: no elevation is needed and nothing is written for other accounts.
_UNINSTALL_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\LocalRCA"


def register_uninstall_entry() -> bool:
    """List the app in Add/Remove Programs.

    A ZIP that registers itself to run at every logon, with no entry in the
    place Windows users look to remove things, is indistinguishable from
    something unwanted. The entry points at the collector's own uninstall.
    """
    collector = collector_executable()
    if collector is None:
        return False                    # running from source: nothing installed
    try:
        import winreg

        from . import config
        from version import __version__

        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, _UNINSTALL_KEY) as key:
            for name, value in (
                ("DisplayName", "LocalRCA — Local Root Cause Analysis"),
                ("DisplayVersion", __version__),
                ("Publisher", "LocalRCA"),
                ("InstallLocation", str(collector.parent.parent)),
                ("UninstallString", f'"{collector}" uninstall'),
                ("URLInfoAbout", "https://github.com/mathuryashash/RCA-Major_project"),
                ("Comments", f"Collected telemetry is stored at {config.app_dir()}"),
            ):
                winreg.SetValueEx(key, name, 0, winreg.REG_SZ, value)
            for name in ("NoModify", "NoRepair"):
                winreg.SetValueEx(key, name, 0, winreg.REG_DWORD, 1)
        return True
    except (ImportError, OSError):
        return False


def _start_menu_shortcut() -> Path:
    appdata = os.environ.get("APPDATA")
    base = Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
    return base / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "LocalRCA.lnk"


def desktop_executable() -> Path | None:
    """The GUI beside the collector, or None when running from source."""
    collector = collector_executable()
    if collector is None:
        return None
    candidate = collector.parent.parent / "RCA-Desktop" / DESKTOP_EXE
    return candidate if candidate.exists() else None


def create_start_menu_shortcut() -> bool:
    """Put the app where Windows search will find it.

    An Add/Remove Programs entry lists the app under Settings, but Start menu
    search indexes shortcuts -- so without one the application is installed,
    running at logon, and unfindable by name.
    """
    target = desktop_executable()
    if target is None:
        return False                    # source checkout: nothing to point at
    try:
        import win32com.client

        shell = win32com.client.Dispatch("WScript.Shell")
        link = shell.CreateShortCut(str(_start_menu_shortcut()))
        link.TargetPath = str(target)
        link.WorkingDirectory = str(target.parent)
        link.IconLocation = str(target)
        link.Description = "Local Root Cause Analysis"
        link.save()
        return _start_menu_shortcut().exists()
    except Exception:                   # noqa: BLE001 - a missing shortcut is cosmetic
        return False


def start_menu_shortcut_exists() -> bool:
    return _start_menu_shortcut().exists()


def heal_start_menu_shortcut() -> bool:
    """Recreate the Start menu shortcut if something removed it.

    Windows deletes shortcuts whose target has gone, as part of its own
    maintenance, and replacing the executable -- a rebuild, or extracting a
    new release over an old one -- removes the target for long enough to
    qualify. The desktop application already repairs this at launch, but that
    is circular: the shortcut is *how* the application gets launched, so once
    it disappears there is nothing left to trigger the repair. Measured on
    this machine, both the shortcut and the logon entry were gone while the
    collector was still running.

    The collector is the right place for it. It is packaged, it starts at
    logon, and it knows where the GUI lives, so a missing shortcut is back
    within one session without the user finding the executable by hand.

    Only the shortcut. Not the logon entry: `unregister` deliberately removes
    that without stopping the collector, and putting it back would overrule
    the user. `uninstall` removes the shortcut *and* stops the collector, so
    there is no running process left to resurrect it.

    Returns True when a shortcut was actually restored.
    """
    if start_menu_shortcut_exists():
        return False
    # create_start_menu_shortcut() already refuses when there is no packaged
    # GUI to point at, so a source checkout needs no separate guard here.
    created = create_start_menu_shortcut()
    if created:
        _LOGGER.info("Start menu shortcut was missing; recreated it.")
    return created


def remove_start_menu_shortcut() -> bool:
    try:
        _start_menu_shortcut().unlink(missing_ok=True)
        return True
    except OSError:
        return False


def remove_uninstall_entry() -> bool:
    """Take the Add/Remove Programs entry away again."""
    try:
        import winreg

        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, _UNINSTALL_KEY)
        return True
    except FileNotFoundError:
        return True                     # already absent is the desired state
    except (ImportError, OSError):
        return False


def startup_dir() -> Path:
    appdata = os.environ.get("APPDATA")
    base = Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
    return base / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"


def _shortcut_path() -> Path:
    return startup_dir() / _CMD_NAME


def supervisor_path() -> Path:
    return config.app_dir() / "supervise.ps1"


def _write_supervisor(collector: Path) -> Path | None:
    """A minder that restarts the collector if the process dies.

    Windows offers exactly one way to do this properly -- a scheduled task
    with restart-on-failure -- and registering one needs elevation, which a
    diagnostic tool has no business demanding. Measured: creating a logon task
    through the Task Scheduler COM API fails with E_ACCESSDENIED as a standard
    user.

    So the logon entry starts this instead: a hidden PowerShell loop that runs
    the collector, waits for it, and starts it again if it stops without being
    asked to. Backs off after each restart and gives up eventually, because a
    collector that dies instantly every time is a bug, and hammering it into a
    logon loop would only bury the evidence.

    It leaves on exactly two signals: the stop flag (pause, uninstall) and its
    own script being deleted (unregister, uninstall, delete-all-data). A
    missing collector executable is deliberately *not* one of them -- see
    MISSING_COLLECTOR_GRACE_S for the outage that caused.
    """
    script = supervisor_path()
    # PowerShell ends a single-quoted string at the first apostrophe and
    # escapes one by doubling it. Without this a user named O'Brien or
    # D'Angelo gets a supervisor that will not parse, so collection silently
    # never starts at logon -- the same class of failure as the space in
    # "yashash mathur" that broke the original schtasks registration.
    quoted = str(collector).replace("'", "''")
    body = f"""# Generated by LocalRCA. Restarts the collector if it stops unexpectedly.
$collector = '{quoted}'
$stop = Join-Path $env:LOCALAPPDATA 'RCA\\stop.flag'
$self = $PSCommandPath
$name = [IO.Path]::GetFileNameWithoutExtension($collector)
$session = [Diagnostics.Process]::GetCurrentProcess().SessionId
# One supervisor at a time: a second one would race the first to relaunch.
$mutex = New-Object System.Threading.Mutex($false, '{SUPERVISOR_MUTEX}')
try {{ $owned = $mutex.WaitOne(0) }}
catch [System.Threading.AbandonedMutexException] {{ $owned = $true }}
if (-not $owned) {{ exit }}
$attempt = 0
$missingSince = $null
while ($attempt -lt {MAX_RESTARTS}) {{
    # Asked to stop, or unregistered (which deletes this script): leave.
    if (Test-Path $stop) {{ break }}
    if ($self -and -not (Test-Path $self)) {{ break }}
    # A missing executable is usually a rebuild or an upgrade in progress,
    # not an uninstall. Wait for it to come back instead of quitting for good.
    if (-not (Test-Path $collector)) {{
        if ($null -eq $missingSince) {{ $missingSince = Get-Date }}
        if (((Get-Date) - $missingSince).TotalSeconds -ge {MISSING_COLLECTOR_GRACE_S}) {{ break }}
        Start-Sleep -Seconds {SUPERVISOR_POLL_S}
        continue
    }}
    $missingSince = $null
    # A collector started directly -- by the app, or by `install` -- is
    # already running. Launching another would exit at once on the singleton
    # mutex and spend a restart for nothing, so watch that one instead.
    # Same session only: the collector's mutex is per-session (Local\\), so
    # another user's collector on a shared PC is not ours to watch, and
    # counting it would keep this user's collection off indefinitely.
    if (Get-Process -Name $name -ErrorAction SilentlyContinue |
            Where-Object {{ $_.SessionId -eq $session }}) {{
        Start-Sleep -Seconds {SUPERVISOR_POLL_S}
        continue
    }}
    $started = Get-Date
    try {{
        Start-Process -FilePath $collector -ArgumentList 'run' `
            -WindowStyle Hidden -Wait -ErrorAction Stop
    }} catch {{
        # Usually the file vanished between the check above and the launch.
        # Go back to waiting, but count it so a launch that can never
        # succeed still ends rather than spinning for the whole session.
        $attempt++
        Start-Sleep -Seconds {SUPERVISOR_POLL_S}
        continue
    }}
    if (Test-Path $stop) {{ break }}
    if (((Get-Date) - $started).TotalSeconds -ge {HEALTHY_RUN_S}) {{ $attempt = 0 }}
    Start-Sleep -Seconds ([math]::Min(300, 15 * ($attempt + 1)))
    $attempt++
}}
$mutex.ReleaseMutex()
"""
    try:
        script.parent.mkdir(parents=True, exist_ok=True)
        # utf-8-sig: Windows PowerShell 5.1 reads a BOM-less script as ANSI,
        # so a non-ASCII profile path (C:\Users\José) arrived mangled, every
        # Test-Path was False, and supervision never launched a collector.
        script.write_text(body, encoding="utf-8-sig")
        return script
    except OSError:
        return None


def register(command: str | None = None) -> bool:
    """Write a startup wrapper that launches the collector at logon.

    Where a packaged collector exists the wrapper starts a supervisor rather
    than the collector directly, so a collector that dies mid-session comes
    back instead of staying dead until the next logon.
    """
    command = command or default_command()
    if not command:
        _LOGGER.warning("Collector executable not found; nothing registered.")
        return False

    collector = collector_executable()
    if collector is not None:
        script = _write_supervisor(collector)
        if script is not None:
            # -WindowStyle Hidden on the supervisor itself, and `start /min`
            # so the launching console closes immediately rather than sitting
            # in the taskbar for the whole session.
            command = (
                'powershell -NoProfile -ExecutionPolicy Bypass '
                f'-WindowStyle Hidden -File "{script}"'
            )

    path = _shortcut_path()
    try:
        # `start ""` detaches so the console window closes immediately, and
        # cmd.exe reads the batch file in the console (OEM) code page.
        # Encode before opening: write_text() truncates first and encodes
        # second, so a profile path outside the code page left an empty .cmd
        # that Windows would still run at logon.
        # ponytail: such a path cannot be registered at all; `chcp 65001` in
        # the wrapper would lift that ceiling.
        body = ("@echo off\r\n" f'start "" /min {command}\r\n').encode("oem")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    except (OSError, UnicodeError, LookupError):
        # LookupError: the "oem" codec exists only on Windows, and this
        # registers a Windows startup entry, so failing is the right answer.
        return False
    return path.exists()


def unregister() -> bool:
    try:
        _shortcut_path().unlink(missing_ok=True)
        # The supervisor is only meaningful with a logon entry to start it.
        supervisor_path().unlink(missing_ok=True)
    except OSError:
        return False
    return not _shortcut_path().exists()


def is_registered() -> bool:
    return _shortcut_path().exists()


#: Where Task Manager and Settings > Apps > Startup record their on/off switch.
#: The startup file itself stays in place either way, so `is_registered` cannot
#: see it: collection once stayed off after every reboot for a month while the
#: app reported it was scheduled.
_STARTUP_SWITCH_KEY = (
    r"Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\StartupFolder"
)


def startup_switched_off() -> bool:
    """Whether Windows will skip our logon entry because it was turned off there."""
    if not is_registered():
        return False
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _STARTUP_SWITCH_KEY) as key:
            state, _kind = winreg.QueryValueEx(key, _CMD_NAME)
        return bool(state) and state[0] % 2 == 1        # 02 = on, 03 = off
    except (ImportError, OSError, TypeError):
        return False                                    # no record means it is on


def switch_startup_on() -> bool:
    """Undo the Windows switch. Only ever called from a click that asks for it."""
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _STARTUP_SWITCH_KEY, 0,
                            winreg.KEY_SET_VALUE) as key:
            winreg.DeleteValue(key, _CMD_NAME)          # absent is the default: on
    except FileNotFoundError:
        pass
    except (ImportError, OSError):
        return False
    return not startup_switched_off()


def _supervised_collector() -> Path | None:
    """The collector path written into the installed supervisor script."""
    try:
        script = supervisor_path().read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError):
        return None
    match = re.search(r"^\$collector = '((?:[^']|'')*)'", script, re.MULTILINE)
    return Path(match.group(1).replace("''", "'")) if match else None


def ensure_supervised() -> bool:
    """Bring collection up under its supervisor when the app opens.

    Starting only the collector left it unsupervised until the next logon. The
    script also pins an absolute path, so a folder moved after installing kept
    a supervisor waiting for a file that would never return; repoint it, and
    the Windows entries that share the path. A path that still exists belongs
    to another copy of the app and is left alone.
    """
    if collection_paused() or not supervisor_path().exists():
        return False
    collector, pinned = collector_executable(), _supervised_collector()
    if collector is not None and pinned != collector and not (pinned and pinned.exists()):
        _LOGGER.info("The installed copy moved; repointing the supervisor to %s", collector)
        _write_supervisor(collector)
        register_uninstall_entry()
        create_start_menu_shortcut()
    elif pinned == collector:
        refresh_supervisor()
    return _launch_supervisor()


def collection_paused() -> bool:
    """Whether a stop has been requested and not yet lifted."""
    return config.stop_flag_path().exists()


def resume_collection() -> bool:
    """Lift a pause, restoring supervision rather than just the collector.

    The stop flag is honoured by the supervisor as well as the collector, so
    pausing ends the supervisor's loop. Resuming with `start_now()` alone
    would bring collection back unsupervised until the next logon -- working,
    but quietly weaker than before the pause, which is the kind of silent
    degradation this project keeps finding in its own fixes.
    """
    config.stop_flag_path().unlink(missing_ok=True)
    refresh_supervisor()

    if not supervisor_path().exists():
        return start_now()                  # source checkout: nothing to supervise
    return _launch_supervisor() or start_now()


def refresh_supervisor() -> bool:
    """Rewrite an installed supervisor script from the current template.

    The script is generated once, at registration, so a fix to the template
    never reached a machine that was already installed: the supervisor that
    quit for good when a rebuild removed the collector would have kept doing
    so on every such machine. Rewriting it whenever supervision is relaunched
    means the relaunch itself is what carries the fix.

    Only an existing script is rewritten. Its absence means the user
    unregistered, or this is a source checkout, and neither should be
    overruled by a click on Resume.
    """
    if not supervisor_path().exists():
        return False
    collector = collector_executable()
    if collector is None:
        return False
    return _write_supervisor(collector) is not None


def _launch_supervisor() -> bool:
    script = supervisor_path()
    if not script.exists():
        return False
    try:
        subprocess.Popen(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass",
             "-WindowStyle", "Hidden", "-File", str(script)],
            shell=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError:
        return False
    return True


def restart_collection() -> bool:
    """Bring a collector back that stopped without being asked to.

    Distinct from resuming: nothing was paused, so there may still be a
    supervisor alive in a five-minute backoff. Starting the collector
    directly as well means the click takes effect now rather than whenever
    that sleep ends. Duplicates are harmless -- the collector holds a
    singleton mutex, the supervisor holds its own, and a supervisor that
    finds a collector already running watches it instead of launching one.

    The stop flag is cleared too: the button is only offered when collection
    is not paused, so a flag present here is a leftover, and leaving it would
    make the restarted collector exit on its first check.
    """
    config.stop_flag_path().unlink(missing_ok=True)
    refresh_supervisor()
    supervised = _launch_supervisor()
    started = start_now()
    return supervised or started


def start_now(command: str | None = None) -> bool:
    """Launch the collector immediately, detached from this console."""
    # A caller-supplied string still goes through the shell, since that is what
    # it asked for; the default path builds an argument vector instead so the
    # profile path is never handed to cmd.exe to interpret.
    argv = command or default_argv()
    if not argv:
        # Better to collect nothing than to launch the wrong executable.
        _LOGGER.warning("Collector executable not found; not starting one.")
        return False
    try:
        subprocess.Popen(
            argv,
            shell=isinstance(argv, str),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError:
        return False
    return True


if not config.WINDOWS:
    # systemd and launchd restart a crashed recorder themselves, so none of the
    # supervisor above applies there. The names are the same for every caller,
    # including the functions above that use them.
    from .schedule_posix import (  # noqa: E402, F401, F811
        create_start_menu_shortcut, ensure_supervised, is_registered, register,
        register_uninstall_entry, remove_start_menu_shortcut, remove_uninstall_entry,
        restart_collection, resume_collection, start_menu_shortcut_exists, start_now,
        startup_dir, startup_switched_off, switch_startup_on, unregister,
    )
