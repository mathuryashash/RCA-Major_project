LocalRCA v1.5.4 — fits small and scaled laptop screens

Download LocalRCA-v1.5.4-windows-x64.zip, extract it, and run "Install LocalRCA.bat".

## What changed

- **Opens as a normal window, not full screen.** On a 1366x768 laptop at 125-150% display scaling the app used to maximise and fill the whole screen. It now opens centred at about 85% of the usable screen (at most 1280x800), and every tab scrolls inside the window.
- **The first-run consent screen fits the screen.** The disclosure text now scrolls inside a compact dialog, and the "Start collecting" / "Not now" buttons always stay visible at the bottom. Before, on small screens the dialog ran off the bottom and hid the buttons.

- **"Check for updates" works on more networks and explains failures.** It used to show raw errors like `<urlopen error [Errno 11001] getaddrinfo failed>`. If api.github.com is blocked or rate-limited it now falls back to github.com, and if GitHub is unreachable it says so in plain words with the releases link.

No change to collection, training or analysis. Tests: 204 passed.

## Install

Windows 10 or 11, 64-bit. No administrator rights needed.

1. Download `LocalRCA-v1.5.4-windows-x64.zip` and verify it in PowerShell:
   `Get-FileHash LocalRCA-v1.5.4-windows-x64.zip -Algorithm SHA256`
   The result must match the SHA256 published beside the download.
2. Right-click the ZIP and choose **Extract All**. Do not drag single files out of it.
3. Double-click **Install LocalRCA.bat**. The build is self-signed, so Windows shows "Windows protected your PC"; choose **More info → Run anyway**. The first launch takes about a minute.
4. Agree on the consent screen. Roughly 21 hours of collection are needed before you can train a model.

Upgrading from 1.5.x: close LocalRCA, extract the new ZIP over the old folder (or to a new one) and launch it. Your collected data and trained model in `%LOCALAPPDATA%\RCA` are kept.
