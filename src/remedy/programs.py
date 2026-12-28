"""Which programs are running, what each is using, and which are off limits."""

import os
import re
import time
from dataclasses import dataclass, field
from functools import cache

import psutil

from telemetry import config
from telemetry.sampler import HAS_PROCESS_IO

try:
    import win32api
    import win32gui
    import win32process
except ImportError:
    win32api = win32gui = win32process = None

#: Never offered, whoever owns them and wherever they live.
_OURS = {"rca-desktop.exe", "rca-collector.exe", "rca-desktop", "rca-collector", "localrca"}
#: WSL's virtual machine. It can't be closed as a program, only shut down.
WSL = {"vmmem", "vmmemwsl"}
#: Programs that run other people's scripts, where the name alone says nothing.
_INTERPRETER = re.compile(r"(pythonw?|node|javaw?|ruby)[\d.]*(\.exe)?$", re.IGNORECASE)
#: Linux: run as the user, live beside ordinary programs, and take the desktop,
#: the sound or the login down with them.
_SESSION = re.compile(
    r"(gnome-(shell|session|keyring).*|gsd-.*|plasmashell|kwin.*|ksmserver|kded\d*|startplasma.*|"
    r"xfce4-(session|panel)|xfwm4|cinnamon.*|mate-session|marco|lxqt-session|lxsession|openbox|i3|"
    r"sway|hyprland|labwc|wayfire|weston|xorg|xwayland|systemd.*|dbus.*|at-spi.*|pipewire.*|"
    r"wireplumber|pulseaudio|xdg-.*|gvfs.*|ibus.*|fcitx.*|polkit.*|ssh-agent|gpg-agent|sshd.*|"
    r"login|gdm.*|sddm.*|lightdm.*|\(sd-pam\))$", re.IGNORECASE)
_MACOS_OWN = ("/System/", "/Library/Apple/", "/usr/bin/", "/usr/sbin/", "/usr/libexec/", "/bin/", "/sbin/")


@dataclass
class Program:
    """One running program: a process and the children that share its name.

    Not "every process with this name". Two unrelated scripts are both
    python.exe, and ending one must not end the other.
    """
    key: tuple
    exe: str                            # "chrome.exe": what gets written down
    name: str                           # "Google Chrome": what gets shown
    path: str
    processes: list = field(default_factory=list)       # the first is the root
    cpu_pct: float = 0.0                # of the whole PC
    memory: int = 0
    io_bps: float = 0.0
    protected: str = ""                 # why it can't be touched, or ""
    in_use: bool = False                # had the keyboard in the last few minutes

    def uses(self, resource: str) -> float:
        return {"cpu": self.cpu_pct, "memory": self.memory, "disk": self.io_bps}.get(resource, 0.0)

    @property
    def is_wsl(self) -> bool:
        return self.exe.lower() in WSL


def windows_of(pids: set[int]) -> list[int]:
    """The main windows these processes show, as opposed to pop-ups and helpers."""
    if win32gui is None:
        return []
    found = []

    def visit(handle, _):
        if (win32gui.IsWindowVisible(handle) and not win32gui.GetWindow(handle, 4)      # GW_OWNER
                and win32process.GetWindowThreadProcessId(handle)[1] in pids):
            found.append(handle)
        return True

    win32gui.EnumWindows(visit, None)
    return found


def foreground_pid() -> int | None:
    if win32gui is None:
        return None
    handle = win32gui.GetForegroundWindow()
    return win32process.GetWindowThreadProcessId(handle)[1] if handle else None


def _friendly_name(path: str, exe: str) -> str:
    """The name the program gives itself, as Task Manager shows it."""
    if win32api is None:
        return exe
    try:
        language, page = win32api.GetFileVersionInfo(path, "\\VarFileInfo\\Translation")[0]
        name = win32api.GetFileVersionInfo(
            path, f"\\StringFileInfo\\{language:04x}{page:04x}\\FileDescription")
        return (name or "").strip() or exe
    except Exception:  # noqa: BLE001 - many programs carry no description
        return exe


def _script(process) -> str:
    """The script an interpreter is running, by file name only."""
    try:
        arguments = process.cmdline()[1:]
    except (psutil.Error, OSError):
        return ""
    for index, argument in enumerate(arguments):
        if argument == "-m" and index + 1 < len(arguments):
            return arguments[index + 1]
        if argument in ("-c", "-e"):
            return ""
        if not argument.startswith("-"):
            return os.path.basename(argument)
    return ""


@cache
def _me() -> tuple[int, frozenset[int], str]:
    """This process, the ones it was started from, and its user. Asked once: finding
    a parent lists every process on the PC, which made one count take half a minute."""
    me = psutil.Process()
    return me.pid, frozenset(parent.pid for parent in me.parents()), me.username().lower()


def _keeps_the_session(exe: str, path: str, pids: set[int]) -> str:
    """Linux and macOS: why ending this would hurt more than one program, or ""."""
    if config.MACOS:
        return "part of macOS" if path.startswith(_MACOS_OWN) else ""
    if _SESSION.match(exe):
        return "the desktop needs it"
    for pid in pids:
        try:
            with open(f"/proc/{pid}/cgroup", encoding="utf-8") as handle:
                if re.search(r"/(session\.slice|init\.scope)(/|$)", handle.read(), re.MULTILINE):
                    return "the desktop needs it"
        except OSError:
            continue                        # gone since, or no /proc
    return ""


def protection(exe: str, path: str, owner: str | None, pids: set[int]) -> str:
    """Why this program must be left alone, or "" if it may be offered.

    Anything that can't be identified is refused: the safe answer to "whose is
    this?" is not to touch it.
    """
    my_pid, ancestors, my_user = _me()
    if exe.lower() in _OURS or my_pid in pids:
        return "this is LocalRCA"
    if pids & ancestors:
        return "LocalRCA was started from it"
    if exe.lower() in WSL:
        return ""
    if not config.WINDOWS:
        if my_user == "root":
            return "LocalRCA is running as root"
        if owner is None or owner.lower() != my_user:
            return "it runs as an administrator or another account"
    if not path:
        return f"{config.OS_NAME} won't say what it is"
    if not config.WINDOWS:
        return _keeps_the_session(exe, path, pids)
    windows = os.environ.get("SystemRoot", r"C:\Windows")
    if os.path.normcase(path).startswith(os.path.normcase(windows) + os.sep):
        return "part of Windows"
    if owner is None or owner.lower() != my_user:
        return "it runs as an administrator or another account"
    return ""


class Census:
    """Counts programs. Keep one: CPU and disk use are measured between calls."""

    def __init__(self):
        self._before: dict[tuple, tuple[float, int]] = {}
        self._before_at = 0.0
        self._known: dict[tuple, tuple[str, str | None]] = {}       # path, owner
        self._names: dict[str, str] = {}
        self._used: dict[int, float] = {}

    def note_foreground(self) -> None:
        pid = foreground_pid()
        if pid is not None and pid != os.getpid():
            self._used[pid] = time.monotonic()

    def _identify(self, process, key) -> tuple[str, str | None]:
        if key not in self._known:
            path, owner = "", None
            try:
                path = process.exe() or ""
            except Exception:  # noqa: BLE001 - see ProcessSampler: psutil raises MemoryError here
                pass
            try:
                owner = process.username()
            except Exception:  # noqa: BLE001 - the same
                pass
            self._known[key] = (path, owner)
        return self._known[key]

    def _family(self, process, name: str) -> str:
        """The name a program's processes have in common.

        On Windows that is the file name. Elsewhere a browser's helpers each
        call themselves something else ("Isolated Web Co"), but share a file on
        Linux and an app folder on macOS.
        """
        if config.WINDOWS:
            return name
        path, _ = self._identify(process, (process.pid, process.create_time()))
        if config.MACOS:
            inside = re.search(r"/([^/]+)\.app/", path)
            return inside.group(1) if inside else name
        return os.path.basename(path) or name

    def take(self, settle_s: float = 3.0) -> list[Program]:
        """Every program, biggest first in no particular resource."""
        if not self._before or time.monotonic() - self._before_at > 120:
            self._measure()
            time.sleep(settle_s)
        before, before_at = self._before, self._before_at
        rows = self._measure()
        elapsed = max(self._before_at - before_at, 0.1)
        cores = psutil.cpu_count() or 1
        parents = psutil._ppid_map()            # one call; Process.ppid() repeats it per process
        recent = {pid for pid, at in dict(self._used).items() if self._before_at - at < 300}

        def root_of(pid):
            seen = {pid}
            while True:
                parent = parents.get(pid)
                if (parent in seen or parent not in rows or rows[parent][1] != rows[pid][1]
                        or rows[parent][0].create_time() > rows[pid][0].create_time()):
                    return pid
                pid = parent
                seen.add(pid)

        programs: dict[tuple, Program] = {}
        for pid, (process, exe, memory, cpu, io) in rows.items():
            key = (exe, root := root_of(pid))
            program = programs.get(key)
            if program is None:
                process_key = (root, rows[root][0].create_time())
                path, _ = self._identify(rows[root][0], process_key)
                program = programs[key] = Program(key, exe, exe, path)
            identity = (pid, process.create_time())
            cpu_before, io_before = before.get(identity, (cpu, io))
            program.processes.insert(0 if pid == root else len(program.processes), process)
            program.memory += memory
            program.cpu_pct += 100 * max(0.0, cpu - cpu_before) / (elapsed * cores)
            program.io_bps += max(0, io - io_before) / elapsed
            program.in_use = program.in_use or pid in recent

        alive = {(p.pid, p.create_time()) for program in programs.values() for p in program.processes}
        self._known = {key: value for key, value in self._known.items() if key in alive}
        for program in programs.values():
            root = program.processes[0]
            _, owner = self._identify(root, (root.pid, root.create_time()))
            program.protected = protection(
                program.exe, program.path, owner, {p.pid for p in program.processes})
        return list(programs.values())

    def _measure(self) -> dict[int, tuple]:
        rows, seen = {}, {}
        for process in psutil.process_iter():
            try:
                info = process.as_dict(
                    ["name", "cpu_times", "memory_info"] + ["io_counters"] * HAS_PROCESS_IO)
                times, memory, io = info["cpu_times"], info["memory_info"], info.get("io_counters")
                if process.pid <= 4 or times is None or memory is None or not info["name"]:
                    continue
                cpu = times.user + times.system
                moved = io.read_bytes + io.write_bytes if io else 0
                # The smaller of what is resident and what is its own: resident
                # alone counts pages Chrome's forty processes share forty times.
                own = min(memory.rss, getattr(memory, "private", memory.rss - getattr(memory, "shared", 0)))
                rows[process.pid] = (process, self._family(process, info["name"]), own, cpu, moved)
                seen[(process.pid, process.create_time())] = (cpu, moved)
            except Exception:  # noqa: BLE001 - one unreadable process costs that process only
                continue
        self._before, self._before_at = seen, time.monotonic()
        return rows

    def describe(self, programs: list[Program]) -> list[Program]:
        """Fill in readable names. Only for the few about to be shown: it reads files."""
        for program in programs:
            if program.is_wsl:
                program.name = "Linux (WSL) and Docker"
                continue
            if program.path not in self._names:
                self._names[program.path] = _friendly_name(program.path, program.exe)
            program.name = self._names[program.path]
            if _INTERPRETER.match(program.exe) and (script := _script(program.processes[0])):
                program.name = f"{program.name}: {script}"
        return programs


def biggest(programs: list[Program], resource: str, count: int = 5) -> list[Program]:
    floor = {"cpu": 1.0, "memory": 100e6, "disk": 100e3}.get(resource, 0)
    ranked = sorted(programs, key=lambda p: p.uses(resource), reverse=True)
    return [p for p in ranked if p.uses(resource) >= floor][:count]


def to_slow_down(programs: list[Program], resource: str) -> Program | None:
    """The one background program worth slowing down unasked, if there is one."""
    total = sum(p.uses(resource) for p in programs) or 1
    for program in biggest(programs, resource, 3):
        large = (program.cpu_pct >= 25 if resource == "cpu"
                 else program.io_bps >= 20e6 and program.io_bps >= 0.4 * total)
        if large and not program.protected and not program.in_use and not program.is_wsl:
            return program
    return None
