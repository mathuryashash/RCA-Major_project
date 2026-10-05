import sqlite3

from telemetry import config, sampler, store
from telemetry.rates import CounterTracker
from telemetry.redaction import redact


def connection(tmp_path):
    conn = store.connect(tmp_path / "telemetry.db")
    store.init_schema(conn)
    return conn


def test_schema_wal_meta_and_channel_scoped_events(tmp_path):
    conn = connection(tmp_path)
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"samples", "proc_samples", "events", "collection_gaps", "meta"} <= tables
    assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    store.set_meta(conn, "x", "one")
    assert store.get_meta(conn, "x") == "one"
    conn.execute("INSERT INTO events(ts, channel, record_id) VALUES (1, 'System', 1)")
    conn.execute("INSERT INTO events(ts, channel, record_id) VALUES (1, 'Application', 1)")
    try:
        conn.execute("INSERT INTO events(ts, channel, record_id) VALUES (2, 'System', 1)")
    except sqlite3.IntegrityError:
        pass
    else:
        raise AssertionError("same record ID must be unique within a channel")


def test_rates_are_monotonic_and_reset_safe():
    tracker = CounterTracker()
    assert tracker.tick({"bytes": 10}, now=1.0) == (None, {"bytes": None})
    elapsed, deltas = tracker.tick({"bytes": 70}, now=3.5)
    assert (elapsed, deltas["bytes"]) == (2500, 60)
    _, deltas = tracker.tick({"bytes": 1}, now=4.5)
    assert deltas["bytes"] is None
    tracker.reset()
    assert tracker.tick({"bytes": 2}, now=5.0)[0] is None


def test_sample_schema_and_gap_detection(tmp_path):
    conn = connection(tmp_path)
    raw = sampler.sample_system_raw()
    row = sampler.build_sample_row(raw, None, {name: None for name in raw["counters"]})
    assert set(row) == set(sampler.SAMPLE_COLUMNS)
    assert row["disk_read_bps"] is None
    for timestamp in (0, 30, 90):
        store.insert_sample(conn, timestamp, row)
    assert store.find_gaps(conn) == [(30, 90)]
    assert config.gap_threshold_s() == 45


def test_redaction_removes_known_sensitive_forms():
    value = redact(r"C:\Users\alice\secret.txt \\server\share\x https://example.com/a a@b.test", "alice")
    assert "alice" not in value and "server" not in value and "example.com" not in value and "a@b.test" not in value


def test_gauge_decrease_is_signed_not_discarded():
    """Swap in use falls as pages are freed.

    Treating it as a monotonic counter returns None on every decrease, and
    downstream cleaning drops those rows -- which silently destroyed most of
    the collected history.
    """
    from telemetry.rates import CounterTracker

    tracker = CounterTracker(signed={"swap_used_bytes"})
    tracker.tick({"swap_used_bytes": 1000.0, "disk_read_bytes": 100.0}, now=0.0)
    _elapsed, deltas = tracker.tick(
        {"swap_used_bytes": 600.0, "disk_read_bytes": 50.0}, now=30.0
    )

    assert deltas["swap_used_bytes"] == -400.0      # signed gauge: kept
    assert deltas["disk_read_bytes"] is None        # counter reset: unknowable


def test_signed_gauge_still_reports_increases():
    from telemetry.rates import CounterTracker

    tracker = CounterTracker(signed={"swap_used_bytes"})
    tracker.tick({"swap_used_bytes": 100.0}, now=0.0)
    _elapsed, deltas = tracker.tick({"swap_used_bytes": 250.0}, now=30.0)
    assert deltas["swap_used_bytes"] == 150.0


def test_gpu_sampling_recovers_after_the_context_goes_stale(monkeypatch):
    """An Optimus dGPU sleeping invalidates the whole NVML context.

    Without a re-init the first sample succeeds and every later one records
    NULL forever, which is exactly what happened on real hardware.
    """
    from telemetry import sampler

    class _FakeNvml:
        def __init__(self):
            self.calls = 0
            self.inits = 0

        def nvmlInit(self):
            self.inits += 1

        def nvmlShutdown(self):
            pass

        def nvmlDeviceGetHandleByIndex(self, index):
            self.calls += 1
            # Fail until the context has been re-initialised.
            if self.inits == 0:
                raise RuntimeError("NVMLError_Unknown(999)")
            return object()

        def nvmlDeviceGetUtilizationRates(self, handle):
            return type("U", (), {"gpu": 7})()

        def nvmlDeviceGetMemoryInfo(self, handle):
            return type("M", (), {"used": 1234})()

        def nvmlDeviceGetTemperature(self, handle, sensor):
            return 51

        NVML_TEMPERATURE_GPU = 0

    fake = _FakeNvml()
    monkeypatch.setattr(sampler, "pynvml", fake)
    monkeypatch.setattr(sampler, "_NVML_READY", True)

    result = sampler.sample_gpu()

    assert fake.inits == 1, "a stale context must trigger exactly one re-init"
    assert result["gpu_temp_c"] == 51.0
    assert result["gpu_util_pct"] == 7.0


def test_gpu_sampling_returns_nulls_without_nvml(monkeypatch):
    from telemetry import sampler

    monkeypatch.setattr(sampler, "_NVML_READY", False)
    assert sampler.sample_gpu() == {
        "gpu_util_pct": None, "gpu_mem_used_bytes": None, "gpu_temp_c": None,
    }


class _Exploding:
    """A process whose attributes cannot be read at all."""

    pid = 4242

    def as_dict(self, attrs):
        raise MemoryError("proc_info failed")


class _Fine:
    pid = 7

    def as_dict(self, attrs):
        return {
            "name": "ok.exe",
            "create_time": 2.0,
            "cpu_times": type("T", (), {"user": 1.0, "system": 0.5})(),
            "memory_info": type("M", (), {"rss": 100})(),
            "io_counters": None,
        }


def test_process_sampling_survives_a_non_psutil_exception(monkeypatch):
    """psutil's Windows backend raises MemoryError, not psutil.Error.

    A narrow (psutil.Error, OSError, KeyError) guard let it escape and kill
    the collector; it then stayed dead until the next logon, and the baseline
    silently stopped growing.
    """
    from telemetry import sampler

    monkeypatch.setattr(sampler.psutil, "process_iter",
                        lambda *a, **k: iter([_Exploding(), _Fine()]))

    s = sampler.ProcessSampler()
    s.sample(top_n=5, elapsed_s=None)          # establish a baseline
    rows = s.sample(top_n=5, elapsed_s=30.0)   # must not raise
    assert [row["name"] for row in rows] == ["ok.exe"]


def test_process_sampling_survives_a_failure_raised_by_the_iterator(monkeypatch):
    """The real crash came from the `for` statement, not the loop body.

    psutil.process_iter(attrs=[...]) calls as_dict() *inside the generator*,
    so an unreadable process raises before any `except` in the body can see
    it. The previous test faked a list and could never reproduce that, which
    is why it passed while the packaged collector died with MemoryError at
    telemetry/sampler.py line 199 -- taking the already-collected system
    sample down with it.
    """
    from telemetry import sampler

    calls = []

    def recording_iter(*args, **kwargs):
        calls.append((args, kwargs))
        # Reproduce the eager form: asking for attrs makes psutil read every
        # process from inside the generator, which is where it exploded.
        if args or kwargs:
            raise MemoryError("proc_info failed inside process_iter")
        return iter([_Exploding(), _Fine()])

    monkeypatch.setattr(sampler.psutil, "process_iter", recording_iter)

    s = sampler.ProcessSampler()
    s.sample(top_n=5, elapsed_s=None)
    rows = s.sample(top_n=5, elapsed_s=30.0)

    assert calls, "process_iter was never called"
    assert all(not args and not kwargs for args, kwargs in calls), (
        "process_iter must be called bare so as_dict() runs inside the guard"
    )
    assert [row["name"] for row in rows] == ["ok.exe"]


def test_a_corrupt_database_is_moved_aside_and_replaced(tmp_path):
    """An unclean shutdown must not leave the app opening to a traceback."""

    from telemetry import store

    path = tmp_path / "telemetry.db"
    path.write_bytes(b"this is not a database, it is 40 bytes of junk")

    conn = store.connect(path)                 # must not raise
    store.init_schema(conn)
    assert conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0] == 0

    moved = list(tmp_path.glob("telemetry.db.corrupt-*"))
    assert len(moved) == 1, "the damaged file must be kept, not deleted"
    assert moved[0].read_bytes().startswith(b"this is not a database")


def test_a_locked_database_is_never_quarantined(tmp_path):
    """The dangerous failure mode: OperationalError subclasses DatabaseError.

    "database is locked" and "file is not a database" arrive as the same
    exception family. Treating contention as damage would move a healthy
    database aside whenever the collector held a write lock -- destroying the
    user's history to fix a crash that was not happening.
    """
    import sqlite3

    from telemetry import store

    path = tmp_path / "telemetry.db"
    good = store.connect(path)
    store.init_schema(good)
    good.execute("INSERT INTO meta (key, value) VALUES ('canary', '1')")

    assert store.is_corruption(sqlite3.OperationalError("database is locked")) is False
    assert store.is_corruption(sqlite3.OperationalError("unable to open database file")) is False
    assert store.is_corruption(sqlite3.DatabaseError("file is not a database")) is True

    # And the real file survives a reopen while the first handle is still held.
    store.connect(path)
    assert not list(tmp_path.glob("*.corrupt-*")), "a live database was quarantined"
    assert good.execute("SELECT value FROM meta WHERE key='canary'").fetchone()[0] == "1"


def _fill(conn, table, first_ts, count, step=30):
    """Insert `count` rows of bulk so the database has something to reclaim."""
    if table == "samples":
        conn.executemany(
            "INSERT INTO samples (ts, foreground_app) VALUES (?, ?)",
            [(first_ts + i * step, "x" * 200) for i in range(count)],
        )
    else:
        conn.executemany(
            "INSERT INTO proc_samples (ts, pid, create_time, name) VALUES (?, ?, ?, ?)",
            [(first_ts + i * step, i, 1.0, "y" * 200) for i in range(count)],
        )


def test_metric_history_expires_like_everything_else(tmp_path):
    """`samples` had no retention while every other table did.

    It was the largest permanent contributor to a database measured growing
    3.33 MB/day with no ceiling.
    """
    from telemetry import store

    conn = store.connect(tmp_path / "t.db")
    store.init_schema(conn)
    now = 1_800_000_000
    _fill(conn, "samples", now - 400 * 86400, 50)      # older than a year
    _fill(conn, "samples", now - 10 * 86400, 50)       # recent

    removed = store.purge_samples(conn, now - 365 * 86400)

    assert removed == 50
    assert store.sample_count(conn) == 50, "recent history must survive"


def test_vacuum_actually_returns_space_to_the_filesystem(tmp_path):
    """Deleting rows frees pages inside the file, not on the disk.

    Without VACUUM the retention rules delete hundreds of thousands of rows
    and the file does not shrink by one byte, so the purge looks like it did
    nothing. This is the test that would fail if reclaim() were removed.
    """
    from telemetry import store

    path = tmp_path / "t.db"
    conn = store.connect(path)
    store.init_schema(conn)
    _fill(conn, "proc_samples", 1_000_000, 40_000)

    def footprint():
        """Everything the purge is supposed to bound, as the UI counts it.

        Measuring the main file alone is how the first version of this test
        passed while production doubled its disk usage: VACUUM in WAL mode
        writes the whole new database into the WAL, so main shrinks and -wal
        grows by as much. The Captured Data tab sums main + wal + shm, and so
        does this.
        """
        return sum(
            path.with_name(path.name + suffix).stat().st_size
            for suffix in ("", "-wal", "-shm")
            if path.with_name(path.name + suffix).exists()
        )

    before = footprint()
    store.purge_proc_samples(conn, 2_000_000)
    after_delete = footprint()
    assert after_delete >= before * 0.9, "deleting alone should not shrink anything"
    assert store.reclaimable_bytes(conn) > 0

    # No checkpoint here. The previous version of this test issued
    # PRAGMA wal_checkpoint(TRUNCATE) between reclaim() and the measurement --
    # a statement that appears nowhere in src/ -- so it asserted a shrink the
    # application never performed.
    freed = store.reclaim(conn)
    after_vacuum = footprint()

    assert freed > 0
    assert after_vacuum < after_delete * 0.5, (
        f"footprint did not shrink: {after_delete} -> {after_vacuum}"
    )


def test_vacuum_is_skipped_when_there_is_little_to_reclaim(tmp_path):
    """A full rewrite every day for a few kilobytes is not worth the churn."""
    from telemetry import store

    conn = store.connect(tmp_path / "t.db")
    store.init_schema(conn)
    _fill(conn, "samples", 1_000_000, 20)

    assert store.reclaim(conn) == 0


def test_vacuum_refuses_when_the_disk_cannot_hold_the_copy(tmp_path, monkeypatch):
    """VACUUM builds a complete second copy before swapping it in.

    Starting one without room is how a cleanup task becomes the outage it was
    meant to prevent -- the same rule the memory fault harness had to learn.
    """
    import shutil

    from telemetry import store

    path = tmp_path / "t.db"
    conn = store.connect(path)
    store.init_schema(conn)
    _fill(conn, "proc_samples", 1_000_000, 40_000)
    store.purge_proc_samples(conn, 2_000_000)
    assert store.reclaimable_bytes(conn) > 0        # would otherwise vacuum

    monkeypatch.setattr(
        shutil, "disk_usage",
        lambda p: type("U", (), {"total": 0, "used": 0, "free": 1024})(),
    )

    assert store.reclaim(conn) == 0, "must not vacuum onto a full disk"
    assert store.reclaimable_bytes(conn) > 0, "space stays on the free list"


def test_the_focus_record_expires_before_the_readings_beside_it(tmp_path):
    """foreground_app describes a person; the metrics beside it describe a machine.

    It had the least protection of anything collected -- on by default, not
    covered by the opt-in that governs Event Log text, and kept forever --
    while being the most personal field in the schema. Paired with
    user_idle_sec it reconstructs when the machine was in use and for what.
    """
    from telemetry import config, store

    conn = store.connect(tmp_path / "t.db")
    store.init_schema(conn)
    now = 1_800_000_000
    old, recent = now - 90 * 86400, now - 5 * 86400
    conn.execute("INSERT INTO samples (ts, cpu_pct, foreground_app) VALUES (?, ?, ?)",
                 (old, 12.5, "private-app.exe"))
    conn.execute("INSERT INTO samples (ts, cpu_pct, foreground_app) VALUES (?, ?, ?)",
                 (recent, 30.0, "recent-app.exe"))

    blanked = store.purge_foreground_app(conn, now - config.FOREGROUND_APP_RETENTION_DAYS * 86400)

    assert blanked == 1
    rows = dict(conn.execute("SELECT ts, foreground_app FROM samples").fetchall())
    assert rows[old] is None, "the old focus record must be gone"
    assert rows[recent] == "recent-app.exe"

    # The row itself survives, so coverage and gap detection are unaffected,
    # and the metric the model actually trains on is untouched.
    assert store.sample_count(conn) == 2
    assert conn.execute("SELECT cpu_pct FROM samples WHERE ts=?", (old,)).fetchone()[0] == 12.5


def test_expiring_the_focus_record_touches_nothing_the_model_uses():
    """Guards the claim that this costs no accuracy."""
    from telemetry.analysis import MODELLED_COLUMNS

    assert "foreground_app" not in MODELLED_COLUMNS
    assert "user_idle_sec" not in MODELLED_COLUMNS


def test_expiring_the_focus_record_removes_it_from_the_file(tmp_path):
    """The consent dialog says "erased". A NULL is not an erasure.

    secure_delete defaulted to off, so UPDATE ... SET foreground_app = NULL
    unlinked the cell and left the text readable in the page. Measured before
    this was fixed: 745 copies of a test application name survived a purge
    that reported 2,000 rows blanked, and because an in-place shrink frees no
    pages, VACUUM was gated off and never compacted them away either.
    """
    from telemetry import store

    path = tmp_path / "t.db"
    conn = store.connect(path)
    store.init_schema(conn)
    conn.executemany(
        "INSERT INTO samples (ts, foreground_app) VALUES (?, ?)",
        [(1000 + i, "SuperSecretApp.exe") for i in range(500)],
    )
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    store.purge_foreground_app(conn, 999_999)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    assert conn.execute("SELECT COUNT(foreground_app) FROM samples").fetchone()[0] == 0
    assert path.read_bytes().count(b"SuperSecretApp.exe") == 0, (
        "the application name is still readable in the database file"
    )


def test_only_one_damaged_copy_is_kept(tmp_path):
    """A crash loop could leave twelve full-size copies of the database.

    The supervisor restarts the collector up to MAX_RESTARTS times, and each
    quarantine keeps a complete copy that no retention rule covers -- inside
    the change whose purpose is to stop the database filling the disk.
    """
    from telemetry import store

    path = tmp_path / "t.db"
    for _ in range(4):
        path.write_bytes(b"not a database at all, forty-odd bytes")
        conn = store.connect(path)        # quarantines, then opens fresh
        store.init_schema(conn)
        conn.close()

    assert len(store.quarantine_files(path)) == 1


def test_vacuum_does_not_rewrite_a_large_file_for_a_small_gain(tmp_path, monkeypatch):
    """An absolute floor is the wrong shape once the database is large.

    At the measured growth rate a daily purge frees roughly 8 MB, which clears
    the 2,000-page floor -- so on a 1.2 GB database VACUUM would rewrite the
    whole file every few days to recover 0.7% of it, which is the exact churn
    the floor exists to prevent.

    Reaching that window with real data needs an 80 MB database, so the
    absolute floor is lowered here and the proportional gate is left alone:
    the arithmetic under test is the ratio, not the constant.
    """
    from telemetry import store

    path = tmp_path / "t.db"
    conn = store.connect(path)
    store.init_schema(conn)
    _fill(conn, "proc_samples", 1_000_000, 60_000)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    monkeypatch.setattr(store, "VACUUM_MIN_FREE_PAGES", 8)      # ~32 KB
    store.purge_proc_samples(conn, 1_000_000 + 3_000 * 30)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    free, size = store.reclaimable_bytes(conn), path.stat().st_size
    assert free > store.VACUUM_MIN_FREE_PAGES * 4096, "must clear the absolute floor"
    assert free < size * store.VACUUM_MIN_FREE_FRACTION, "but stay under the fraction"
    assert store.reclaim(conn) == 0, "a small gain is not worth a full rewrite"

    # Once the free space is worth a tenth of the file, it runs.
    store.purge_proc_samples(conn, 9_999_999_999)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    assert store.reclaim(conn) > 0


def test_version_comparison_is_numeric_not_lexical():
    """"1.10.0" is newer than "1.9.0"; string comparison says otherwise.

    Getting this wrong tells everyone on the newest build to downgrade.
    """
    from telemetry.updates import _parse

    assert _parse("v1.10.0") > _parse("v1.9.0")
    assert _parse("1.4.1") > _parse("1.4.0")
    assert _parse("v2.0.0") > _parse("v1.99.99")
    assert _parse("nonsense") == (0,)


def test_update_check_does_nothing_until_switched_on(tmp_path):
    """The network must stay closed unless the user opened it."""
    from telemetry import store, updates

    conn = store.connect(tmp_path / "t.db")
    store.init_schema(conn)

    assert updates.is_enabled(conn) is False
    status = updates.check("1.0.0", conn=conn)
    assert status.checked is False
    assert "turned off" in status.reason

    updates.set_enabled(conn, True)
    assert updates.is_enabled(conn) is True


def test_a_failed_check_is_reported_not_raised(monkeypatch):
    """Offline is a normal state, not an error worth interrupting anyone for."""
    import urllib.error

    from telemetry import updates

    def refuse(*args, **kwargs):
        raise urllib.error.URLError("no route to host")

    monkeypatch.setattr(updates.urllib.request, "urlopen", refuse)
    status = updates.check("1.0.0", force=True)

    assert status.checked is False
    assert status.available is False          # never claim an update on failure
    assert "Couldn't reach GitHub" in status.reason
    assert updates.RELEASES_PAGE in status.reason   # always gives a manual route


def test_dns_failure_reads_as_a_network_problem_not_a_crash(monkeypatch):
    """A teammate on blocked Wi-Fi saw '<urlopen error [Errno 11001]
    getaddrinfo failed>' verbatim."""
    import socket
    import urllib.error

    from telemetry import updates

    def no_dns(*args, **kwargs):
        raise urllib.error.URLError(socket.gaierror(11001, "getaddrinfo failed"))

    monkeypatch.setattr(updates.urllib.request, "urlopen", no_dns)
    status = updates.check("1.5.3", force=True)
    assert status.checked is False
    assert "Errno" not in status.reason and "urlopen" not in status.reason
    assert "can't find github.com" in status.reason


def test_falls_back_to_the_release_page_when_the_api_is_blocked(monkeypatch):
    """api.github.com blocked or rate-limited, github.com reachable."""
    import urllib.error

    from telemetry import updates

    class _Redirected:
        def geturl(self):
            return f"{updates.RELEASES_PAGE}/tag/v1.6.0"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def route(request, timeout=None):
        if "api.github.com" in request.full_url:
            raise urllib.error.URLError("blocked")
        assert request.data is None
        return _Redirected()

    monkeypatch.setattr(updates.urllib.request, "urlopen", route)
    status = updates.check("1.5.4", force=True)
    assert status.checked and status.available and status.latest == "v1.6.0"


def test_the_request_sends_nothing_about_the_machine(monkeypatch):
    """A version check must not become telemetry by accident."""
    from telemetry import updates

    captured = {}

    class _Response:
        def read(self):
            return b'{"tag_name": "v9.9.9", "html_url": "https://example.invalid"}'

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def capture(request, timeout=None):
        captured["url"] = request.full_url
        captured["method"] = request.get_method()
        captured["body"] = request.data
        captured["headers"] = dict(request.header_items())
        return _Response()

    monkeypatch.setattr(updates.urllib.request, "urlopen", capture)
    status = updates.check("1.4.1", force=True)

    assert status.available is True and status.latest == "v9.9.9"
    assert captured["method"] == "GET"
    assert captured["body"] is None, "a version check must never have a request body"
    assert "?" not in captured["url"], "no query string, so nothing can ride along in one"
    # The User-Agent names the software and its version, and nothing else.
    agent = next(v for k, v in captured["headers"].items() if k.lower() == "user-agent")
    assert agent == "LocalRCA/1.4.1"
