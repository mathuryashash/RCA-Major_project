"""What is short on this PC right now, measured live rather than from the store."""

import ctypes
import time
from collections import deque
from dataclasses import dataclass

import psutil

from telemetry import config
from telemetry.sampler import disk_counters, system_drive

try:
    import win32pdh
except ImportError:                     # not Windows: no disk-busy reading
    win32pdh = None

#: Seconds between readings.
CADENCE_S = 10
#: Seconds without the condition before a problem counts as over.
CLEAR_S = 60

LABELS = {"cpu": "CPU", "memory": "Memory", "disk": "Disk", "space": "Drive"}

#: Which shortage a modelled metric belongs to. Speed, temperature and network
#: are absent on purpose: nothing here can act on them.
RESOURCE_OF = {
    "cpu_pct": "cpu", "cpu_pct_max_core": "cpu", "battery_drain_rate": "cpu",
    "mem_pct": "memory", "mem_available_mb": "memory", "swap_pct": "memory",
    "swap_used_bytes": "memory", "swap_used_delta": "memory",
    "disk_read_bps": "disk", "disk_write_bps": "disk", "disk_busy_pct": "disk",
    "disk_free_pct": "space",
}


@dataclass(frozen=True)
class Reading:
    at: float                           # time.monotonic()
    cpu_pct: float
    available: int                      # bytes of memory left
    total: int
    commit_pct: float | None            # promised memory, against the most Windows can give
    disk_busy_pct: float | None
    free_space: int
    drive_size: int

    def value(self, resource: str) -> float | None:
        """The one number each shortage is judged and compared by."""
        return {"cpu": self.cpu_pct, "memory": self.available,
                "disk": self.disk_busy_pct, "space": self.free_space}[resource]


def _short_of(reading: Reading) -> dict[str, bool]:
    """Which limits this one reading is past.

    Checked against 97 days of one PC. "Memory over 90% used" was true 70% of
    the time there, so it says nothing; under 200 MB left for five minutes
    happened about every four days, and CPU over 85% about every five.
    """
    return {
        "cpu": reading.cpu_pct >= 85,
        "memory": (reading.available < max(200e6, 0.012 * reading.total)
                   or (reading.commit_pct or 0) >= 96),
        "disk": (reading.disk_busy_pct or 0) >= 90,
        "space": reading.free_space < min(5e9, 0.03 * reading.drive_size),
    }


#: Seconds each must hold before it is called a problem.
HOLD_S = {"cpu": 90, "memory": 300, "disk": 90, "space": 0}


class Watch:
    """Turns readings into "this has been a problem for a while"."""

    def __init__(self):
        self.readings: deque[Reading] = deque(maxlen=60)
        self.active: dict[str, float] = {}          # resource -> when it began
        self._since: dict[str, float] = {}
        self._last_bad: dict[str, float] = {}

    def add(self, reading: Reading) -> list[str]:
        """Take a reading; return the problems that have just begun."""
        if self.readings and reading.at - self.readings[-1].at > 6 * CADENCE_S:
            self._since.clear()                     # asleep in between: start counting again
        self.readings.append(reading)
        begun = []
        for resource, short in _short_of(reading).items():
            if short:
                self._last_bad[resource] = reading.at
                since = self._since.setdefault(resource, reading.at)
                if resource not in self.active and reading.at - since >= HOLD_S[resource]:
                    self.active[resource] = since
                    begun.append(resource)
            else:
                self._since.pop(resource, None)
                if (resource in self.active
                        and reading.at - self._last_bad[resource] >= CLEAR_S):
                    del self.active[resource]
        return begun

    def average(self, resource: str, since: float = 0.0, last: int = 3) -> float | None:
        values = [r.value(resource) for r in self.readings if r.at >= since][-last:]
        values = [v for v in values if v is not None]
        return sum(values) / len(values) if values else None

    def headline(self) -> str:
        if not self.active or not self.readings:
            return ""
        now = self.readings[-1]
        said = {
            "memory": f"Memory has run out: {amount('memory', now.available)} left.",
            "cpu": f"The processor is flat out at {now.cpu_pct:.0f}%.",
            "disk": f"The disk can't keep up: busy {now.disk_busy_pct or 0:.0f}% of the time.",
            "space": f"The {'Windows' if config.WINDOWS else 'system'} drive is almost full: "
                     f"{amount('space', now.free_space)} left.",
        }
        return " ".join(said[r] for r in said if r in self.active)


def amount(resource: str, value: float | None) -> str:
    if value is None:
        return "unknown"
    if resource in ("cpu", "disk"):
        return f"{value:.0f}%"
    return f"{value / 1e9:.1f} GB" if value >= 1e9 else f"{value / 1e6:.0f} MB"


def judge(resource: str, before: float | None, after: float | None,
          was_problem: bool, still_problem: bool) -> str:
    """What the readings say about a fix: "fixed", "helped", "no change" or ""."""
    if before is None or after is None:
        return ""
    if resource in ("cpu", "disk"):
        better = before - after >= max(5.0, 0.15 * before)
    elif resource == "memory":
        better = after - before >= max(200e6, 0.05 * before)
    else:
        better = after - before >= 50e6
    if was_problem and not still_problem and better:
        return "fixed"
    return "helped" if better else "no change"


def is_short(reading: Reading, resource: str) -> bool:
    return _short_of(reading)[resource]


class _MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
        (name, ctypes.c_ulonglong) for name in (
            "total", "available", "commit_limit", "commit_available",
            "virtual", "virtual_available", "extended")]


def _commit_pct() -> float | None:
    if not hasattr(ctypes, "windll"):
        return None
    status = _MemoryStatus(length=ctypes.sizeof(_MemoryStatus))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None
    return 100.0 * (1 - status.commit_available / max(status.commit_limit, 1))


def _cpu_split() -> tuple[float, float]:
    """Processor seconds so far: idle, and altogether."""
    times = psutil.cpu_times()
    # Linux counts waiting for a disk apart from idling; the processor is free then too.
    idle = times.idle + getattr(times, "iowait", 0.0)
    return idle, idle + times.user + times.system + sum(
        getattr(times, name, 0.0) for name in ("nice", "irq", "softirq", "steal"))


class Meter:
    """Takes readings. Keep one: CPU and disk are measured since the last call."""

    def __init__(self):
        self._query = self._idle = None
        self._cpu = _cpu_split()
        self._disks, self._disks_at = disk_counters(), time.monotonic()
        try:
            self._query = win32pdh.OpenQuery()
            # Windows' own counter. psutil's read_time/write_time are seconds
            # on Windows, not the milliseconds it documents, so a busy
            # percentage worked out from them is a thousand times too small.
            self._idle = win32pdh.AddEnglishCounter(
                self._query, r"\PhysicalDisk(*)\% Idle Time")
            win32pdh.CollectQueryData(self._query)
        except Exception:  # noqa: BLE001 - counters can be missing or disabled
            self._idle = None

    def _disk_busy(self) -> float | None:
        if self._idle is None:
            return self._linux_disk_busy()
        try:
            win32pdh.CollectQueryData(self._query)
            idle = win32pdh.GetFormattedCounterArray(self._idle, win32pdh.PDH_FMT_DOUBLE)
        except Exception:  # noqa: BLE001 - a disk was unplugged, or too soon to say
            return None
        disks = [value for name, value in idle.items() if name != "_Total"]
        return min(100.0, max(0.0, 100.0 - min(disks))) if disks else None

    def _linux_disk_busy(self) -> float | None:
        """The busiest disk since the last look. None on macOS, which doesn't say."""
        before, before_at = self._disks, self._disks_at
        self._disks, self._disks_at = disk_counters(), time.monotonic()
        busy = [now.busy_time - before[name].busy_time
                for name, now in self._disks.items() if name in before]
        elapsed_ms = 1000 * (self._disks_at - before_at)
        return min(100.0, max(0.0, 100 * max(busy) / elapsed_ms)) if busy and elapsed_ms > 0 else None

    def _cpu_pct(self) -> float:
        """Not psutil.cpu_percent(): that remembers its last look per thread, and
        each reading is taken on a new one, so it answered 0% every time."""
        was, self._cpu = self._cpu, _cpu_split()
        idle, total = self._cpu[0] - was[0], self._cpu[1] - was[1]
        return min(100.0, max(0.0, 100.0 * (1 - idle / total))) if total > 0 else 0.0

    def read(self) -> Reading:
        memory, drive = psutil.virtual_memory(), psutil.disk_usage(system_drive())
        return Reading(time.monotonic(), self._cpu_pct(), memory.available, memory.total,
                       _commit_pct(), self._disk_busy(), drive.free, drive.total)
