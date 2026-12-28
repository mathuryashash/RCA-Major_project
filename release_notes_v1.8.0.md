LocalRCA v1.8.0 — now on Linux and macOS

## New: Linux and macOS

- **Linux** (64-bit Intel/AMD, Ubuntu 22.04 or newer and similar): `LocalRCA-v1.8.0-linux-x64.tar.gz`
- **macOS** (Apple silicon, macOS 14 or newer): `LocalRCA-v1.8.0-macos-arm64.zip`

Both record in the background, learn what is normal, find incidents, look for the cause, and can end a program that is causing trouble. If the recorder crashes, the system brings it back.

Please treat these two as a first version. They were tested on GitHub's Ubuntu 22.04 and macOS 15 machines, not yet on many people's own computers.

**What they can't do yet, compared with Windows:** slow a program down, update themselves, or record which app is in front. macOS also doesn't say how busy the disk is. Intel Macs are not supported.

## Windows

- On a first install, the recorder is protected against crashes straight away. Before, that only began after the next restart.

Your data, model and settings are kept. You can use **Check for updates** in the app.

## Install

[INSTALL.md](https://github.com/mathuryashash/RCA-Major_project/blob/main/INSTALL.md) has the steps for each system. The builds are not signed with a paid certificate, so Windows and macOS both warn the first time. Compare the SHA256 published beside the download before you go on.
