"""Save a picture of every tab, to look at after changing the interface on a system you don't have.

    python packaging/screenshots.py <folder>
"""

import os
import sys
import tempfile
import time
from pathlib import Path

os.environ["LOCALAPPDATA"] = tempfile.mkdtemp()
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from telemetry import config, store  # noqa: E402
from telemetry.collector import Collector, grant_consent  # noqa: E402

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
connection = store.connect(config.db_path())
store.init_schema(connection)
grant_consent(connection)
recorder = Collector(connection)
for age in (90, 60, 30, 0):
    recorder.run_once(now=time.time() - age, mono_now=time.monotonic() - age)

app = QApplication([])
from desktop import main_window  # noqa: E402
from desktop.consent import ConsentDialog  # noqa: E402
from desktop.theme import apply_theme  # noqa: E402

apply_theme(app)
settings = QSettings(str(out / "settings.ini"), QSettings.IniFormat)
main_window.QSettings = lambda *_: settings
window = main_window.MainWindow()
window.resize(1280, 800)
window.show()
window.fix_view.start()
for index in range(window.tabs.count()):
    window.tabs.setCurrentIndex(index)
    end = time.monotonic() + 25
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)
    window.grab().save(str(out / f"{sys.platform}_{index}.png"))
print("fix tab says:", window.fix_view.headline.text(), "|",
      [button.text() for button in window.fix_view.resource_buttons.values()])
dialog = ConsentDialog()
dialog.resize(760, 1500)
dialog.show()
app.processEvents()
dialog.grab().save(str(out / f"{sys.platform}_consent.png"))
sys.stdout.flush()
os._exit(0)
