LocalRCA v1.6.0 — works on laptops, no more freezing, more careful answers

Download LocalRCA-v1.6.0-windows-x64.zip, extract it, and run "Install LocalRCA.bat".
From v1.5.5 you can use **Check for updates** in the app instead.

## What changed

- **Laptops can train.** On a PC with a battery nearly every reading was thrown away, so the Train button stayed grey for good. Readings you already have are repaired the first time the new version runs.
- **The window no longer freezes.** History is read in the background. With four months of recordings on a busy PC, the app opened in 21-37 seconds instead of 86-99, and the 12-14 second freezes afterwards are gone.
- **Fewer false links.** The causal test now pays for trying several delays. On 20-minute stretches of unrelated random data it finds a link 3% of the time instead of 20%. The cost: in stretches that short it also misses more real ones (69% found instead of 84%). From 30 minutes up almost nothing is lost.
- **Short incidents are analysed.** They now include the 20 minutes leading up to them. Before, about half were "too short to test".
- **Clearer wording.** Local times, incidents described by what stood out, the busiest programs beside the verdict, and no more "directly caused".
- **It tells you if recording will stop.** If Windows has LocalRCA switched off under Startup apps, Captured Data says so and can switch it back on.
- Training uses about 1 GB of memory instead of 5, and gives the same model from the same data.

Your data, model and settings are kept. Training again is optional, but recommended. Measurements are in `docs/AUDIT_2026-12.md`.

## Install

Windows 10 or 11, 64-bit. No administrator rights needed.

1. Download `LocalRCA-v1.6.0-windows-x64.zip` and verify it in PowerShell:
   `Get-FileHash LocalRCA-v1.6.0-windows-x64.zip -Algorithm SHA256`
   The result must match the SHA256 published beside the download.
2. Right-click the ZIP and choose **Extract All**. Do not drag single files out of it.
3. Double-click **Install LocalRCA.bat**. The build is self-signed, so Windows shows "Windows protected your PC"; choose **More info → Run anyway**. The first launch takes about a minute.
4. Agree on the consent screen. About 10.5 hours of collection are needed before you can train a model.
