"""Make a packaged app train a model and explain an incident whose cause is known.

    <build venv python> packaging/try_build.py <path of the RCA-Desktop program>

The readings are made up here, for the test only. In the last half hour the
disk fills up with work and drags the processor along, and a program crashes.
"""

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from telemetry import store  # noqa: E402


def make_store(folder: Path, quiet: int = 1500, bad: int = 60) -> None:
    rng = np.random.default_rng(0)
    (folder / "RCA").mkdir()
    connection = store.connect(folder / "RCA" / "telemetry.db")
    store.init_schema(connection)
    start, load = int(time.time()) - 30 * (quiet + bad), 0.0
    for index in range(quiet + bad):
        load = 0.8 * load + (rng.normal(9, 3) if index >= quiet else rng.normal(0, 1))
        store.insert_sample(connection, start + 30 * index, {
            "elapsed_ms": 30_000, "cpu_pct": 20 + 1.2 * load + rng.normal(0, 1),
            "mem_pct": 50 + rng.normal(0, 1), "mem_available_mb": 8000 + rng.normal(0, 80),
            "swap_pct": 5 + rng.normal(0, 0.2),
            "disk_write_bps": max(0.0, 1e6 * (3 + load + rng.normal(0, 0.3))),
            "disk_read_bps": max(0.0, 1e6 * (2 + rng.normal(0, 0.5))),
            "net_recv_bps": max(0.0, 1e5 * (3 + rng.normal(0, 1))),
            "process_count": 200 + int(rng.integers(-5, 5)), "battery_drain_rate": 0.0,
        })
    # Keeps the bad half hour out of what the model learns as normal.
    connection.execute("INSERT INTO events (ts, channel, record_id, provider, event_id, level) "
                       "VALUES (?, 'journal', 1, 'Program crash', 1, 'Error')",
                       (start + 30 * (quiet + bad - 2),))
    connection.commit()
    connection.close()


def check(answer: dict) -> None:
    print("self-test:", answer, flush=True)
    assert answer.get("incidents"), answer
    assert answer["cause"] in ("cpu_pct", "disk_write_bps"), "blamed something nothing happened to"


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as made:
        make_store(Path(made))
        done = subprocess.run([sys.argv[1], "--self-test", made], timeout=900)
        check(json.loads((Path(made) / "selftest.json").read_text()))
        assert done.returncode == 0
