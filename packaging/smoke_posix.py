"""Use a packaged Linux or macOS build the way a person would, and check what happens.

    python packaging/smoke_posix.py <folder of the unpacked release>

Registers, records, crashes, pauses and uninstalls the real service of the
account it runs under, so it is for a build machine and not for your own.
"""

import os
import signal
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

MAC = sys.platform == "darwin"
root = Path(sys.argv[1]).resolve()
inside = root / "LocalRCA.app/Contents" if MAC else root
collector = (inside / "Resources" if MAC else inside) / "RCA-Collector/RCA-Collector"
desktop = inside / ("MacOS/RCA-Desktop" if MAC else "RCA-Desktop/RCA-Desktop")
data = Path.home() / ("Library/Application Support/RCA" if MAC else ".local/share/RCA")


def run(*command):
    done = subprocess.run([str(collector), *command], capture_output=True, text=True, timeout=120)
    print(f"$ RCA-Collector {' '.join(command)} -> {done.returncode}\n{done.stdout}{done.stderr}", flush=True)
    return done


def recorders() -> list[int]:
    found = subprocess.run(["pgrep", "-f", "RCA-Collector run"], capture_output=True, text=True)
    return [int(pid) for pid in found.stdout.split()]


def ask(query):
    connection = sqlite3.connect(f"file:{data / 'telemetry.db'}?mode=ro", uri=True)
    try:
        return connection.execute(query).fetchall()
    finally:
        connection.close()


def wait(what, test, limit=90):
    start = time.monotonic()
    while time.monotonic() - start < limit:
        if result := test():
            print(f"ok: {what} ({time.monotonic() - start:.0f} s)", flush=True)
            return result
        time.sleep(1)
    log = data / "collector.log"
    print(log.read_text() if log.exists() else "no collector.log")
    if not MAC:
        subprocess.run(["systemctl", "--user", "status", "localrca-collector", "--no-pager"])
    sys.exit(f"FAILED: {what}")


assert collector.is_file() and desktop.is_file(), "the release does not hold both programs"
assert run("run").returncode == 1, "recorded without consent"
assert run("accept-consent").returncode == 0
assert run("install").returncode == 0
first = wait("one recorder is running", lambda: len(recorders()) == 1 and recorders())[0]
wait("it stores readings", lambda: ask("select count(*) from samples")[0][0] >= 2)
wait("and names programs", lambda: ask("select count(*) from proc_samples")[0][0] or None, 400)
row = ask("select cpu_pct, mem_pct, disk_free_pct, disk_busy_pct, disk_write_bps, process_count, battery_drain_rate"
          " from samples order by ts desc limit 1")[0]
print("newest reading: cpu, memory, disk free, busy, written/s, programs, drain =", row)
assert None not in row, "a channel is missing"
assert data.stat().st_mode & 0o077 == 0, "other accounts can open the data folder"
assert "scheduled: True" in run("status").stdout

os.kill(first, signal.SIGKILL)
wait("the system restarts it after a crash", lambda: [p for p in recorders() if p != first], 60)

# On the real screen, and on a Mac the way a double-click opens it.
window = subprocess.Popen(["open", "-W", "-n", str(root / "LocalRCA.app")] if MAC else [str(desktop)])
time.sleep(60)
assert window.poll() is None, f"the window closed by itself with code {window.returncode}"
subprocess.run(["screencapture", "-x", "window.png"] if MAC else ["import", "-window", "root", "window.png"])
log = (data / "desktop.log").read_text()
print(log)
assert "starting" in log and "ERROR" not in log and "Traceback" not in log
subprocess.run(["pkill", "-f", "RCA-Desktop$"])
window.wait(30)
assert len(recorders()) == 1, "opening the window started a second recorder"

(data / "stop.flag").touch()
wait("a pause stops it", lambda: not recorders())
time.sleep(25)
assert not recorders(), "it came back although paused"
assert run("install").returncode == 0
wait("installing again starts it", recorders)
assert run("uninstall").returncode == 0
wait("uninstalling stops it", lambda: not recorders())
time.sleep(20)
assert not recorders() and "scheduled: False" in run("status").stdout
assert ask("select count(*) from samples")[0][0] >= 2, "uninstalling erased what was collected"
print("ALL OK")
