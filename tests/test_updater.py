"""In-app updater: download -> verify -> stage -> swap after exit."""

import hashlib
import io
import subprocess
import sys
import zipfile

import pytest

from telemetry import updater


def _zip_bytes(tag="v9.9.9", payload=b"new"):
    buf = io.BytesIO()
    root = f"LocalRCA-{tag}-windows-x64"
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(f"{root}/RCA-Desktop/RCA-Desktop.exe", payload + b"-desktop")
        z.writestr(f"{root}/RCA-Desktop/_internal/lib.txt", payload)
        z.writestr(f"{root}/RCA-Collector/RCA-Collector.exe", payload + b"-collector")
        z.writestr(f"{root}/START-HERE.txt", f"LocalRCA {tag}")
    return buf.getvalue()


class _Resp:
    def __init__(self, data):
        self._b = io.BytesIO(data)
        self.headers = {"Content-Length": str(len(data))}

    def read(self, n=-1):
        return self._b.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


@pytest.fixture
def appdata(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    return tmp_path / "appdata"


def _serve(monkeypatch, zip_data, sha_text):
    seen = []

    def fake(request, timeout=None):
        seen.append((request.full_url, request.get_method(), request.data))
        if request.full_url.endswith(".sha256"):
            return _Resp(sha_text.encode())
        return _Resp(zip_data)

    monkeypatch.setattr(updater.urllib.request, "urlopen", fake)
    return seen


def test_download_verifies_the_published_checksum(appdata, monkeypatch):
    data = _zip_bytes()
    seen = _serve(monkeypatch, data, f"{hashlib.sha256(data).hexdigest().upper()}  x.zip\r\n")
    progress = []
    path = updater.download("v9.9.9", "1.5.4", progress=lambda d, t: progress.append((d, t)))
    assert path.read_bytes() == data
    assert progress[-1] == (len(data), len(data))
    # Plain GETs, no body, no query string: same privacy shape as the check.
    assert all(m == "GET" and body is None and "?" not in url for url, m, body in seen)


def test_a_tampered_download_is_discarded(appdata, monkeypatch):
    data = _zip_bytes()
    _serve(monkeypatch, data, "0" * 64)
    with pytest.raises(updater.UpdateError, match="didn't match"):
        updater.download("v9.9.9", "1.5.4")
    assert not list(updater.updates_dir().glob("*.zip*"))


def test_bad_version_names_are_refused(appdata):
    with pytest.raises(updater.UpdateError):
        updater.download("v1.0.0/../../evil", "1.5.4")


def test_stage_finds_both_apps_and_rejects_path_escape(appdata, tmp_path):
    good = tmp_path / "good.zip"
    good.write_bytes(_zip_bytes())
    root = updater.stage(good, "v9.9.9")
    assert (root / "RCA-Desktop" / "RCA-Desktop.exe").is_file()

    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as z:
        z.writestr("../../escape.txt", "x")
    with pytest.raises(updater.UpdateError, match="unsafe"):
        updater.stage(evil, "v9.9.8")


def test_a_dropped_connection_resumes_instead_of_failing(appdata, monkeypatch):
    """A real 270 MB download from GitHub was cut with WinError 10054."""
    data = _zip_bytes() * 50
    sha = hashlib.sha256(data).hexdigest()
    calls = []

    class _Cut(_Resp):
        def __init__(self, body, status, full):
            super().__init__(body)
            self.status = status
            self.headers = {"Content-Length": str(len(full))}
            self._sent = 0

        def read(self, n=-1):
            if self._sent > len(self._b.getvalue()) // 2:
                raise ConnectionResetError(10054, "forcibly closed")
            chunk = self._b.read(min(n if n > 0 else 1 << 30, 4096))
            self._sent += len(chunk)
            return chunk

    def fake(request, timeout=None):
        if request.full_url.endswith(".sha256"):
            return _Resp(sha.encode())
        rng = request.get_header("Range")
        calls.append(rng)
        if not rng:
            return _Cut(data, 200, data)                # drops halfway
        start = int(rng.split("=")[1].rstrip("-"))
        resp = _Resp(data[start:])
        resp.status = 206
        return resp

    monkeypatch.setattr(updater.urllib.request, "urlopen", fake)
    monkeypatch.setattr(updater.time, "sleep", lambda s: None)
    path = updater.download("v9.9.9", "1.5.5")
    assert path.read_bytes() == data
    assert calls[0] is None and calls[1].startswith("bytes=") and calls[1] != "bytes=0-"


def test_a_slow_link_that_keeps_moving_is_not_abandoned(appdata, monkeypatch):
    """Measured 20 KB/s on campus Wi-Fi: timeouts every few MB, but always progress.

    More interruptions than MAX_RETRIES must still finish, because each one
    made progress. Only stalls count."""
    data = bytes(range(256)) * 400                      # 100 KB
    sha = hashlib.sha256(data).hexdigest()
    step = len(data) // (updater.MAX_RETRIES + 5)       # more cuts than the retry limit

    class _Slow(_Resp):
        def __init__(self, start):
            super().__init__(data[start:start + step])
            self.status = 206 if start else 200
            self.headers = {"Content-Length": str(len(data) - start)}
            self._left = len(data) - start > step

        def read(self, n=-1):
            chunk = self._b.read(n)
            if not chunk and self._left:
                raise TimeoutError("The read operation timed out")
            return chunk

    def fake(request, timeout=None):
        if request.full_url.endswith(".sha256"):
            return _Resp(sha.encode())
        rng = request.get_header("Range")
        return _Slow(int(rng.split("=")[1].rstrip("-")) if rng else 0)

    monkeypatch.setattr(updater.urllib.request, "urlopen", fake)
    monkeypatch.setattr(updater.time, "sleep", lambda s: None)
    assert updater.download("v9.9.9", "1.5.6").read_bytes() == data


def test_a_stalled_download_keeps_its_progress_for_the_next_try(appdata, monkeypatch):
    data = bytes(range(256)) * 100
    sha = hashlib.sha256(data).hexdigest()
    served = {"first": True}

    class _Stall(_Resp):
        def __init__(self, body):
            super().__init__(body)
            self.headers = {"Content-Length": str(len(data))}

        def read(self, n=-1):
            chunk = self._b.read(n)
            if not chunk:
                raise TimeoutError("The read operation timed out")
            return chunk

    def fake(request, timeout=None):
        if request.full_url.endswith(".sha256"):
            return _Resp(sha.encode())
        if served["first"]:
            served["first"] = False
            return _Stall(data[:1000])                 # 1000 bytes, then nothing
        raise TimeoutError("The read operation timed out")

    monkeypatch.setattr(updater.urllib.request, "urlopen", fake)
    monkeypatch.setattr(updater.time, "sleep", lambda s: None)
    with pytest.raises(updater.UpdateError, match="Press Update again to resume"):
        updater.download("v9.9.9", "1.5.6")
    part = updater.updates_dir() / (updater.asset_name("v9.9.9") + ".part")
    assert part.stat().st_size == 1000                  # kept, so the next click resumes


def test_source_checkout_cannot_self_update():
    assert updater.can_self_update() is False


@pytest.mark.skipif(sys.platform != "win32", reason="swap script is PowerShell")
def test_swap_script_replaces_app_files_and_keeps_user_data(appdata, tmp_path):
    install = tmp_path / "LocalRCA"
    for folder, exe in (("RCA-Desktop", "RCA-Desktop.exe"), ("RCA-Collector", "RCA-Collector.exe")):
        (install / folder).mkdir(parents=True)
        (install / folder / exe).write_bytes(b"old")
        (install / folder / "stale.dll").write_bytes(b"old")
    user_db = appdata / "RCA" / "telemetry.db"
    user_db.parent.mkdir(parents=True)
    user_db.write_bytes(b"precious")

    z = tmp_path / "u.zip"
    z.write_bytes(_zip_bytes(payload=b"NEW"))
    staged = updater.stage(z, "v9.9.9")
    prepared = updater.Prepared(tag="v9.9.9", staged_root=staged, install_root=install)
    script = updater.write_swap_script(prepared, app_pid=999_999)   # pid that isn't running
    text = script.read_text(encoding="utf-8-sig")
    # Don't relaunch a fake exe, and don't touch the real collector/supervisor
    # on the machine running the tests.
    text = text.replace("Start-Process -FilePath", "Write-Output")
    text = "\r\n".join(
        line for line in text.splitlines()
        if "Stop-Process" not in line and "supervise.ps1" not in line
        or "$appPid" in line and "Get-Process -Id" in line
    )
    assert "RCA-Collector, RCA-Desktop" not in text and "Win32_Process" not in text
    script.write_text(text, encoding="utf-8-sig")

    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
                   check=True, timeout=120, capture_output=True)

    assert (install / "RCA-Desktop" / "RCA-Desktop.exe").read_bytes() == b"NEW-desktop"
    assert (install / "RCA-Collector" / "RCA-Collector.exe").read_bytes() == b"NEW-collector"
    assert (install / "RCA-Desktop" / "_internal" / "lib.txt").read_bytes() == b"NEW"
    assert not (install / "RCA-Desktop" / "stale.dll").exists()      # mirrored, not merged
    assert user_db.read_bytes() == b"precious"                      # data untouched
    assert "Files replaced" in (updater.updates_dir() / "update.log").read_text()


def test_check_offers_an_update_button_and_a_clickable_link(qtbot, monkeypatch, appdata):
    from desktop.views import data_view
    from telemetry import updates

    monkeypatch.setattr(updates, "is_enabled", lambda conn: True)
    monkeypatch.setattr(updates, "check", lambda v, **kw: updates.UpdateStatus(
        checked=True, available=True, latest="v9.9.9", current="1.5.4",
        url="https://github.com/mathuryashash/RCA-Major_project/releases/tag/v9.9.9"))
    view = data_view.DataView(None)
    qtbot.addWidget(view)
    view.show()
    view._check_for_update()
    assert not view.update_button.isEnabled(), "one check at a time"
    qtbot.waitUntil(view.install_update_button.isVisible, timeout=5000)
    assert view.install_update_button.text() == "Update to v9.9.9"
    assert 'href="https://github.com/' in view.update_state.text()
    assert view.update_state.openExternalLinks()
    # The periodic collection refresh must not wipe the update message.
    view.refresh()
    assert "v9.9.9" in view.update_state.text()
