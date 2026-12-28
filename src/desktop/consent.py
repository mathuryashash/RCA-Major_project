"""First-run consent, asked in the interface rather than on a command line.

Consent existed only as `RCA-Collector.exe accept-consent`, so someone who
opened the desktop application and never read the README was never asked --
and collection silently never began. For a tool that records process names
and Event Log entries, the moment of asking belongs in front of the user.
"""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QDialog, QDialogButtonBox, QFrame, QLabel, QScrollArea,
    QVBoxLayout,
)

from telemetry import config, store
from telemetry.collector import consent_granted, grant_consent

#: What differs from one system to another. The rest of the disclosure is the same.
if config.WINDOWS:
    _READINGS = """CPU, memory, disk, network,
battery and GPU readings, <b>the name of the application you are currently
using</b>, and how long since you last touched the keyboard or mouse."""
    _FAULTS = """a fixed list of Windows Event Log entries — crashes, unexpected
shutdowns, disk errors and update activity"""
    _MEANING = f"""The application name and the idle
timer together form a record of when this machine was in use and roughly what
it was used for, and the busiest-program list says much the same. These are
the most personal things collected here, so they are also the shortest-lived:
both are removed after {config.FOREGROUND_APP_RETENTION_DAYS} days, while the
numeric readings beside them are kept longer."""
    _KEPT = f""", and the application-name record
{config.FOREGROUND_APP_RETENTION_DAYS} days"""
    _ACTS = """close or
slow down a program, stop one starting with Windows, or clear old temporary
files, but only when you press the button. One option there lets it slow down
background programs unasked; it is off until you turn it on."""
    _SETUP = """the collector is registered to start at every
logon, so recording continues while this window is closed — that is what makes
a usable baseline possible. The application is also added to your Start menu
and to Add&nbsp;/&nbsp;Remove&nbsp;Programs."""
    _UNDO = """removing <b>LocalRCA</b> from Add&nbsp;/&nbsp;Remove
Programs, or running <code>RCA-Collector.exe uninstall</code>, reverses all
three and stops collection while keeping what was collected."""
else:
    _READINGS = """CPU, memory, disk, network,
battery and GPU readings. The application in front of you and the time since
you last touched the keyboard are not recorded on this system."""
    _FAULTS = ("""the crash, memory and kernel panic
reports macOS writes, by program name and time""" if config.MACOS else """program crashes, running
out of memory, and disk and hardware errors, from the system journal""")
    _MEANING = f"""The busiest-program list says roughly
when this machine was in use and what for. It is the most personal thing
collected here, so it is also the shortest-lived: it is removed after
{config.PROC_RETENTION_DAYS} days, while the numeric readings are kept longer."""
    _KEPT = ""
    _ACTS = "end\na program, but only when you press the button."
    _SETUP = """the collector is registered to start at every
login, so recording continues while this window is closed — that is what makes
a usable baseline possible. """ + ("It is a launch agent in your Library folder." if config.MACOS else
                                   """It is a systemd user service, and the application is
also added to your applications menu.""")
    _UNDO = """running <code>RCA-Collector uninstall</code>
reverses this and stops collection while keeping what was collected."""

DISCLOSURE = f"""
<p><b>This application records what your computer is doing, so it can explain
a problem after it happens.</b></p>

<p><b>What is recorded, every 30 seconds:</b> {_READINGS}
<b>Every 5 minutes — and every 30 seconds whenever the machine is busy:</b> the
names of the busiest programs, with their CPU, memory and I/O. <b>As they
occur:</b> {_FAULTS}.</p>

<p><b>Be clear about what that means.</b> {_MEANING}</p>

<p><b>What is never recorded:</b> window titles, page addresses, keystrokes,
file contents, browsing history, or the text of documents. Knowing a browser
was {"in focus" if config.WINDOWS else "busy"} does not record which site was open. {"Event Log" if config.WINDOWS else "Fault"} message text is
stored only if you ask for it, and is redacted for paths, usernames, URLs and
email addresses first.</p>

<p><b>Where it goes:</b> a database on this machine at
<code>{config.db_path()}</code>. Nothing is uploaded, and the recorder never uses
the network. The app contacts github.com only if you press <b>Check for
updates</b>, and asks you first. Readings are kept {config.SAMPLE_RETENTION_DAYS} days,
process samples {config.PROC_RETENTION_DAYS} days, events
{config.EVENT_RETENTION_DAYS} days{_KEPT}. Reports you generate name the
programs that were running and are kept until you delete them.</p>

<p><b>It changes nothing by itself.</b> The <b>Fix Problems</b> tab can {_ACTS} What was done, to
which program, and whether it helped is kept {config.FIX_RETENTION_DAYS} days.</p>

<p><b>One honest caveat about those limits.</b> Old data is removed by the
collector while it runs. If you stop it — with <code>uninstall</code>, which
keeps what was already collected — nothing expires after that, and what is on
disk stays until you erase it with <code>delete-all-data</code>. If a database
is ever found damaged it is renamed aside rather than deleted, and that copy
is not covered by the limits above either; both are reported in the
<b>Captured Data</b> tab.</p>

<p><b>What agreeing sets up:</b> {_SETUP} No administrator rights are used,
and nothing is written outside your own user profile.</p>

<p><b>Undoing this:</b> {_UNDO}
<code>delete-all-data</code> erases the database, the trained model, generated
reports and logs as well. Reports you export yourself go wherever you save
them and are not tracked.</p>

<p>Nothing is collected and nothing is registered unless you agree.</p>
"""


class ConsentDialog(QDialog):
    """The disclosure, with agreeing as a deliberate act."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Before collection begins")

        layout = QVBoxLayout(self)
        disclosure = QLabel(DISCLOSURE)
        disclosure.setWordWrap(True)                # QLabel detects the markup
        disclosure.setTextInteractionFlags(Qt.TextSelectableByMouse)
        disclosure.setContentsMargins(4, 0, 12, 0)
        # The disclosure scrolls; the checkbox and buttons sit outside the
        # scroll area. As one tall label, the dialog grew past the bottom of a
        # 1366x768 laptop at 125% scaling and pushed "Start collecting" off
        # screen, so a first-time user had no way to agree.
        self.scroll = QScrollArea()
        self.scroll.setWidget(disclosure)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        layout.addWidget(self.scroll, stretch=1)

        self.capture_messages = QCheckBox(
            f"Also store {'Event Log' if config.WINDOWS else 'fault'} message text (redacted). "
            "Off by default."
        )
        layout.addWidget(self.capture_messages)

        buttons = QDialogButtonBox()
        # Not "OK": the button should say what it agrees to.
        buttons.addButton("Start collecting", QDialogButtonBox.AcceptRole)
        buttons.addButton("Not now", QDialogButtonBox.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.buttons = buttons
        self._size_to_screen()

    def _size_to_screen(self) -> None:
        """Open as a compact window that fits the screen; the text scrolls."""
        self.setMinimumSize(420, 320)
        width, height = 760, 560
        screen = QApplication.primaryScreen()
        if screen is not None:
            available = screen.availableGeometry()   # excludes the taskbar
            width = min(width, int(available.width() * 0.8))
            height = min(height, int(available.height() * 0.8))
            self.resize(max(width, 420), max(height, 320))
            self.move(
                available.x() + (available.width() - self.width()) // 2,
                available.y() + (available.height() - self.height()) // 2,
            )
        else:
            self.resize(width, height)


def ensure_consent(parent=None) -> bool:
    """Return whether collection may proceed, asking once if never asked.

    Declining is remembered only in the sense that nothing is recorded; the
    question is asked again next launch rather than being silently final.
    """
    try:
        connection = store.connect(config.db_path())
        # A first run has no database at all, so the consent flag lives in a
        # table that does not exist yet. Without this the lookup raises on
        # exactly the install this dialog exists to handle, and the caller's
        # broad handler swallows it -- never asking, never collecting.
        store.init_schema(connection)
    except Exception:                               # noqa: BLE001 - GUI must open
        return False

    try:
        if consent_granted(connection):
            return True

        dialog = ConsentDialog(parent)
        if dialog.exec() != QDialog.Accepted:
            return False

        grant_consent(connection)
        if dialog.capture_messages.isChecked():
            store.set_meta(connection, "capture_messages", "1")
        return True
    finally:
        connection.close()
