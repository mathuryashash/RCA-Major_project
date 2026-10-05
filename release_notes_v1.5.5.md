LocalRCA v1.5.5 — one-click updates

Download LocalRCA-v1.5.5-windows-x64.zip, extract it, and run "Install LocalRCA.bat".

## What changed

- **Update from inside the app.** After "Check for updates" finds a newer release, an **Update to vX.Y.Z** button appears. It downloads the release with a progress bar (cancellable), checks it against the published SHA-256, then closes LocalRCA, replaces the application files, restarts the collector and reopens on the new version. Your collected data, trained model and settings in `%LOCALAPPDATA%\RCA` are never touched. A download that fails or doesn't match its checksum is discarded and nothing changes.
- **The release link is clickable and copyable.** Update results now have their own line under the buttons. Before, the link sat in the collection status, which refreshes every 30 seconds and wiped it.

Nothing is downloaded unless you press the update button. The check itself still only reads the newest version number.

**Upgrading from 1.5.4 or older:** this one last time, install by hand (below). From 1.5.5 on, use the in-app button.

Tests: all passing, including 7 new updater tests (checksum mismatch rejected, unsafe archive paths blocked, file swap keeps user data).

## Install

Windows 10 or 11, 64-bit. No administrator rights needed.

1. Download `LocalRCA-v1.5.5-windows-x64.zip` and verify it in PowerShell:
   `Get-FileHash LocalRCA-v1.5.5-windows-x64.zip -Algorithm SHA256`
   The result must match the SHA256 published beside the download.
2. Right-click the ZIP and choose **Extract All**. Do not drag single files out of it.
3. Double-click **Install LocalRCA.bat**. The build is self-signed, so Windows shows "Windows protected your PC"; choose **More info → Run anyway**. The first launch takes about a minute.
4. Agree on the consent screen. Roughly 21 hours of collection are needed before you can train a model.

Upgrading by hand: close LocalRCA, extract the new ZIP over the old folder (or to a new one) and launch it. Your data and model are kept.
