"""Configuration constants for the telemetry collector."""

import os
from pathlib import Path

SCHEMA_VERSION = 1
SYSTEM_CADENCE_S = 30
PROCESS_CADENCE_S = 300
PROCESS_BURST_CADENCE_S = 30
EVENT_POLL_S = 300
GAP_FACTOR = 1.5
#: How far behind the newest sample the clock may read before it is distrusted,
#: and how long to wait for Windows to correct it. See Collector.clock_is_behind.
CLOCK_TOLERANCE_S = 120
CLOCK_GRACE_S = 1800

BURST_CPU_PCT = 80.0
BURST_MEM_PCT = 85.0
BURST_DISK_BUSY_PCT = 80.0
TOP_N = 15
PROC_RETENTION_DAYS = 30
EVENT_RETENTION_DAYS = 365
#: What the user asked LocalRCA to do, and whether it helped.
FIX_RETENTION_DAYS = 365
#: Metric history. Chosen to match the event window so an incident found in
#: the Event Log still has telemetry to explain it -- a shorter figure would
#: leave the app listing year-old faults it can no longer analyse. At the
#: measured 3.33 MB/day this bounds the database near 1.2 GB rather than
#: letting it grow for the life of the machine.
SAMPLE_RETENTION_DAYS = 365
#: The foreground application name, erased ahead of the row that carries it.
#: Paired with user_idle_sec it reconstructs when the machine was in use and
#: roughly what for, which makes it the most personal field collected and the
#: one that had the least protection: the opt-in and the redaction pass both
#: govern Event Log text, which is optional and expires, while this was on by
#: default and kept forever. Matched to the process-sample window because both
#: describe behaviour rather than machine state. Nothing in the model uses it
#: -- it is not in MODELLED_COLUMNS -- so expiring it costs display context
#: for old incidents and no accuracy at all.
FOREGROUND_APP_RETENTION_DAYS = 30
EVENT_CHANNELS = ("System", "Application")
# Only these event families are retained. The collector advances its watermark
# across every event, but discards all non-allowlisted records before storage.
EVENT_ALLOWLIST: dict[str, set[int] | None] = {
    "Microsoft-Windows-Kernel-Power": {41},
    "Application Error": {1000},
    "Application Hang": {1002},
    "disk": {7, 51, 153},
    "Microsoft-Windows-WHEA-Logger": None,
    "Microsoft-Windows-Resource-Exhaustion-Detector": {2004},
    "Microsoft-Windows-WindowsUpdateClient": None,
    "MsiInstaller": None,
}

MUTEX_NAME = "Local\\RCATelemetryCollector"
LOG_MAX_BYTES = 1_000_000
LOG_BACKUPS = 2
STOP_WAIT_S = 35


def gap_threshold_s() -> float:
    return SYSTEM_CADENCE_S * GAP_FACTOR


def app_dir() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    return Path(local_app_data) / "RCA" if local_app_data else Path.home() / ".rca"


def db_path() -> Path:
    return app_dir() / "telemetry.db"


def log_path() -> Path:
    return app_dir() / "collector.log"


def desktop_log_path() -> Path:
    """Separate file for the GUI process.

    Two processes cannot share one RotatingFileHandler on Windows: rollover
    renames the file, which fails while the other process holds it open, and
    logging swallows that error -- so records are dropped from both writers.
    """
    return app_dir() / "desktop.log"


def stop_flag_path() -> Path:
    return app_dir() / "stop.flag"


def source_launcher_path() -> Path:
    return app_dir() / "telemetry_launcher.py"
