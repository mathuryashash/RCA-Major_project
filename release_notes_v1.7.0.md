LocalRCA v1.7.0 — it can now help fix the problem

Download LocalRCA-v1.7.0-windows-x64.zip, extract it, and run "Install LocalRCA.bat".
From v1.5.5 or v1.6.0 you can use **Check for updates** in the app instead.

## New: the Fix Problems tab

- **Shows what is short right now**, and which programs are using the most processor, memory and disk.
- **Buttons to do something about it:** slow a program down, close it, end it, stop it starting with Windows, shut down WSL, or clear temporary files nothing has touched for a week.
- **Finds the cause first, if it can.** It runs the causal analysis on the last 20 minutes. If the evidence supports a starting point, the list switches to that.
- **Checks whether it worked.** About a minute after a program is closed, it compares readings from before and after, and tells you: back to normal, helped, or no change. Next time it shows how often stopping that program has helped.

## What it will not do

- Nothing is closed without asking you first. Closing works like clicking the X, so the program can offer to save.
- Windows' own parts, programs run by an administrator or another account, and LocalRCA itself are never offered.
- It does nothing by itself unless you turn that on. The one automatic option slows down a heavy background program while the app is open, never the one you are using, and undoes it when things calm down.

## Good to know

- Slowing a program down lets other programs go first. It does not lower the total processor use, so no before-and-after is claimed for it.
- Other programs change at the same time, so one "Helped" proves little. The count over several tries says more.
- Screen readers can read the program list, but not yet the buttons inside it.
- What was done is kept on this PC for a year, like the readings, and removed with them.

Your data, model and settings are kept.

## Install

Windows 10 or 11, 64-bit. No administrator rights needed.

1. Download `LocalRCA-v1.7.0-windows-x64.zip` and verify it in PowerShell:
   `Get-FileHash LocalRCA-v1.7.0-windows-x64.zip -Algorithm SHA256`
   The result must match the SHA256 published beside the download.
2. Right-click the ZIP and choose **Extract All**. Do not drag single files out of it.
3. Double-click **Install LocalRCA.bat**. The build is self-signed, so Windows shows "Windows protected your PC"; choose **More info → Run anyway**. The first launch takes about a minute.
4. Agree on the consent screen. The Fix Problems tab works straight away; finding causes needs a trained model, which takes about 10.5 hours of collection.
