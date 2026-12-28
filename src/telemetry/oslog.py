"""Crashes and faults, as Linux and macOS record them.

Each reader has the `channel` and `read_new` of eventlog.EventLogReader. The
watermark is a time in microseconds, which also serves as the record number:
neither system numbers its records.
"""

import json
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

from . import config, store
from .eventlog import save_events, watermark_key
from .logsetup import get_logger

_LOGGER = get_logger(__name__)

#: How far back the first look goes.
FIRST_LOOK_DAYS = 7
#: One failing disk or bad memory module writes the same line hundreds of times.
REPEAT_S = 60


def _record(kind: str, micros: int, data: str) -> dict:
    return {"ts": micros // 1_000_000, "record_id": micros, "provider": kind,
            "event_id": config.NATIVE_FAULTS[kind], "level": "Error", "data": data}


def _watermark(conn, channel: str) -> int:
    seen = int(store.get_meta(conn, watermark_key(channel), "0"))
    return seen or int((time.time() - FIRST_LOOK_DAYS * 86400) * 1_000_000)


# --- Linux ------------------------------------------------------------------------------------

_COREDUMP = "fc2e22bc6ee647b6b90729ab34a250b1"          # systemd-coredump: a program crashed
_OOMD_KILL = "d989611b15e44c9dbf31e3c81256e4ed"         # systemd-oomd ended something

#: The kernel's own wording. Ubuntu does not use systemd-coredump, so there the
#: "segfault" line is the only sign of a crash. A container hitting its own
#: limit says "Memory cgroup out of memory", which is not the PC running out.
_KERNEL = (
    ("Program crash", re.compile(r"\[\d+\]:? (?:segfault at|general protection|trap )")),
    ("Out of memory", re.compile(r"^Out of memory: Killed process")),
    ("Disk error", re.compile(
        r"I/O error|critical medium error|EXT4-fs error|BTRFS (?:error|critical)|"
        r"XFS .*(?:[Cc]orruption|shut ?down)|nvme\S*: .*(?:timeout|controller is down)")),
    ("Hardware error", re.compile(r"\[Hardware Error\]|Machine check")),
)


def journal_fault(entry: dict) -> str | None:
    """Which fault a journal entry reports, if any."""
    if entry.get("MESSAGE_ID") == _COREDUMP:
        return "Program crash"
    if entry.get("MESSAGE_ID") == _OOMD_KILL:
        return "Out of memory"
    message = entry.get("MESSAGE")                      # a list of bytes if it isn't text
    if entry.get("_TRANSPORT") != "kernel" or not isinstance(message, str):
        return None
    return next((kind for kind, pattern in _KERNEL if pattern.search(message)), None)


class JournalReader:
    """The systemd journal. An account outside the adm, wheel or systemd-journal
    groups sees only its own entries, which is less but not an error."""

    def __init__(self, channel: str) -> None:
        self.channel = channel

    def _entries(self, since_micros: int):
        """Entries after a time, oldest first."""
        process = subprocess.Popen(
            ["journalctl", "--output=json", "--quiet", "--no-pager",
             f"--since=@{since_micros // 1_000_000}",
             "--output-fields=MESSAGE,MESSAGE_ID,_TRANSPORT",
             "_TRANSPORT=kernel", "+", f"MESSAGE_ID={_COREDUMP}", "+", f"MESSAGE_ID={_OOMD_KILL}"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, errors="replace",
            env=config.system_env())
        try:
            for line in process.stdout:
                yield json.loads(line)
        finally:
            process.kill()                              # it may have more to say than was wanted
            process.stdout.close()
            process.wait()

    def read_new(self, conn, capture_messages: bool = False, limit: int = 500) -> int:
        since = highest = _watermark(conn, self.channel)
        records: list[dict] = []
        last: dict[str, int] = {}
        entries = self._entries(since)
        try:
            for entry in entries:
                micros = int(entry["__REALTIME_TIMESTAMP"])
                if micros <= since:
                    continue
                highest = max(highest, micros)
                kind = journal_fault(entry)
                if kind and micros - last.get(kind, 0) > REPEAT_S * 1_000_000:
                    last[kind] = micros
                    records.append(_record(kind, micros, entry.get("MESSAGE") or ""))
                    if len(records) >= limit:
                        break
        except (OSError, ValueError, KeyError) as exc:
            _LOGGER.warning("Could not read the journal; will try again: %r", exc)
            return 0
        finally:
            entries.close()
        return save_events(conn, self.channel, records, highest, capture_messages)


# --- macOS ------------------------------------------------------------------------------------

#: Apple's numbers for the kinds of report worth knowing about.
_REPORTS = {"309": "Program crash", "109": "Program crash", "298": "Out of memory", "210": "Kernel panic"}


def crash_report(path: Path) -> tuple[str, int, str] | None:
    """What a report is about, when it happened (microseconds) and to which program."""
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            header = json.loads(handle.readline())
        kind = _REPORTS.get(str(header["bug_type"]))
        moment = datetime.strptime(header["timestamp"], "%Y-%m-%d %H:%M:%S.%f %z")
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if kind is None:
        return None
    return kind, int(moment.timestamp() * 1_000_000), str(header.get("app_name") or header.get("name") or "")


class CrashReportReader:
    """The reports macOS writes when a program or the system itself fails."""

    folders = (Path.home() / "Library/Logs/DiagnosticReports", Path("/Library/Logs/DiagnosticReports"))

    def __init__(self, channel: str) -> None:
        self.channel = channel

    def read_new(self, conn, capture_messages: bool = False, limit: int = 500) -> int:
        since = _watermark(conn, self.channel)
        found = []
        for folder in self.folders:
            try:
                found += [(path.stat().st_mtime_ns // 1000, path) for path in folder.glob("*.ips")]
            except OSError:
                continue                                # not there, or not ours to read
        new = sorted(item for item in found if item[0] > since)[:limit]
        records = []
        for written, path in new:
            if report := crash_report(path):
                kind, micros, program = report
                # Numbered by when the file appeared, and never twice the same: two
                # reports written together would otherwise count as one.
                number = max(written, records[-1]["record_id"] + 1 if records else 0)
                records.append({**_record(kind, micros, program), "record_id": number})
        return save_events(conn, self.channel, records, new[-1][0] if new else since, capture_messages)
