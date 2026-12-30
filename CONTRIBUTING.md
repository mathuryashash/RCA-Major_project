# Contributing to LocalRCA

LocalRCA works out why a laptop slowed down, using only what it recorded on that
laptop. So far nearly all of its testing has been on one machine, so the most
useful thing you can do is run it on yours.

You don't need to write code to help.

## Try it and tell us where it was wrong

1. Install it with [INSTALL.md](INSTALL.md). It runs on Windows 10 and 11, on
   Linux (Ubuntu 22.04 or newer) and on Macs with Apple chips (macOS 14 or newer).
2. Use your computer normally. It needs about 10.5 hours of recording before it
   can explain anything, and that can be spread over several days.
3. When it names a cause you know is wrong, or misses a slowdown you noticed,
   open a [wrong or missing explanation](https://github.com/mathuryashash/RCA-Major_project/issues/new?template=wrong_explanation.md)
   issue.

"No supported causal chain" is not a bug by itself. It means the statistics did
not support a cause, and that happens more often than not.

For crashes and anything else that is broken, use the
[bug report](https://github.com/mathuryashash/RCA-Major_project/issues/new?template=bug_report.md).

**Before you share anything:** issues here are public. An exported report lists
the programs that were running. The file from **Export diagnostics…** leaves out
your recorded data and replaces your username and computer name, but it is plain
text, so look through it first.

## Suggest something

Open a normal issue and describe the problem you had, not only the feature you
want. For anything bigger than a small fix, please wait for a reply before you
write the code.

## Change the code

You need Git and [uv](https://docs.astral.sh/uv/). These are the same steps the
automatic checks run.

**Windows** (PowerShell, in the repository folder)

```powershell
.\packaging\make_venv.ps1
.venv-build\Scripts\python.exe -m pytest tests -q
.venv-build\Scripts\python.exe -m ruff check src tests
```

**Linux and macOS** (on a Mac, use `requirements-dev.macos.lock`)

```bash
uv venv .venv-build --python 3.13
uv pip sync --python .venv-build/bin/python --index-strategy unsafe-best-match --require-hashes requirements-dev.linux.lock
.venv-build/bin/python -m pytest tests -q
.venv-build/bin/python -m ruff check src tests
```

The tests take a few minutes. They use a temporary data folder, so they leave an
installed copy of LocalRCA and its recordings alone. On a computer without a
display, set `QT_QPA_PLATFORM=offscreen` first.

To run the app from source, see [Install from source](README.md#install-from-source).

### What a pull request needs

- One change, with a sentence on what was wrong and how you know it is fixed.
- A test that fails without your change, when it fixes a bug.
- A screenshot, when it changes how something looks. Passing tests say nothing
  about that.
- If you used an AI tool, say for which part. Only send code you have run and can
  explain.

### What won't be merged

- Anything that sends data off the computer. The recorder must not open a network
  connection at all.
- Made-up data under `src/`. Test data belongs in `tests/`.
- Wording that claims more than the statistics showed.

### Known gaps, if you want somewhere to start

- On Linux and macOS, LocalRCA can't slow a program down, update itself or record
  which program is in front.
- On macOS it can't tell how busy the disk is.
- Screen readers can't reach the buttons inside the program list on *Fix Problems*.

## Licence

LocalRCA is under the [MIT licence](LICENSE), and what you contribute will be too.
