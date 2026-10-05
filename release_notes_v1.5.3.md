LocalRCA v1.5.3 — names the right culprit more often

Download LocalRCA-v1.5.3-windows-x64.zip, extract it, and run "Install LocalRCA.bat".

## What changed

**The process ranking now points at the program that is actually slowing the machine down.**
- CPU is now summed across every running copy of a program. Before, it was averaged per copy, so a 24-process CPU burn using 47% of the machine showed up as just 1.6%.
- Processes are now also ranked by disk I/O. A program writing 99 GB at only ~2% CPU used to surface only by luck; now it is listed as a likely cause.
- Both bugs were found by injecting real faults (a CPU burn and a 1 GB disk burst) on a live machine. A regression test now covers this case.

**Analysis reports explain themselves accurately.**
- When no causal chain is found, the report now says how many metric pairs were actually compared. Before, it always said "0 metric pair(s) were tested".
- The count of links removed by the system-topology check now includes only those links. Before, it also counted links removed while breaking cycles.
- The model status screen now reads the encrypted (DPAPI) model correctly, and ranking runs on the topology-refined causal graph.

Verdicts, edge counts and explained-variance figures for normal-length analysis windows are unchanged.

## Install

Windows 10 or 11, 64-bit. No administrator rights needed.

1. Download `LocalRCA-v1.5.3-windows-x64.zip` (about 270 MB) and verify it in PowerShell:
   `Get-FileHash LocalRCA-v1.5.3-windows-x64.zip -Algorithm SHA256`
   The result must match the SHA256 published beside the download.
2. Right-click the ZIP and choose **Extract All**. Do not drag single files out of it.
3. Double-click **Install LocalRCA.bat**. The build is self-signed, so Windows shows "Windows protected your PC"; choose **More info → Run anyway**. The first launch takes about a minute.
4. Agree on the consent screen. Roughly 21 hours of collection are needed before you can train a model.

Upgrading from 1.5.x: close LocalRCA, extract the new ZIP over the old folder (or to a new one) and launch it. Your collected data and trained model in `%LOCALAPPDATA%\RCA` are kept.

Full guide: INSTALL.md. Tests: 200 passed.
