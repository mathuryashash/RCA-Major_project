# Build the RCA Desktop app and collector companion into distributable folders.
# Run from the repository root: .\packaging\build.ps1
#
# Builds from the dedicated .venv-build environment, never the global Python:
# PyInstaller bundles whatever that interpreter can import, and a global CUDA
# torch once put 2.6 GB of NVIDIA DLLs into the release. make_venv.ps1 syncs
# the venv to requirements-dev.lock (CPU-only torch) before every build; it is
# a no-op when nothing changed.
#
#   -SkipSync   build with .venv-build as it is (offline rebuilds)
#   -NoInstall  build only. Without it, a machine that has LocalRCA installed is
#               re-registered to run from this folder and its collector starts,
#               which is wrong for a trial build in a second checkout.

param([switch]$SkipSync, [switch]$NoInstall)

$ErrorActionPreference = "Stop"

$venvPython = (Join-Path (Get-Location) '.venv-build\Scripts\python.exe')
if (-not $SkipSync) {
    & (Join-Path $PSScriptRoot 'make_venv.ps1')
} elseif (-not (Test-Path $venvPython)) {
    throw ".venv-build does not exist. Run .\packaging\make_venv.ps1 first, or drop -SkipSync."
}

# A previously built app still running holds its own _internal DLLs open, and
# Windows refuses to delete those, so the clean step failed with "Access is
# denied" for anyone who had the app open -- which is the normal case.
$running = Get-Process -Name RCA-Desktop, RCA-Collector -ErrorAction SilentlyContinue
if ($running) {
    Write-Host "Stopping running build: $(($running | ForEach-Object { $_.ProcessName }) -join ', ')"
    # SilentlyContinue: a process that exits on its own between the two calls
    # would otherwise abort the build, since $ErrorActionPreference escalates
    # Stop-Process's error to terminating.
    $running | Stop-Process -Force -ErrorAction SilentlyContinue
    # Wait for teardown rather than guessing: unmapping torch's DLLs can take
    # longer than a fixed sleep allows, and costs nothing when it is quick.
    $running | Wait-Process -Timeout 30 -ErrorAction SilentlyContinue
}

Write-Host "Cleaning previous build..."
# Windows does not release a memory-mapped DLL the instant its process exits,
# so the first delete after stopping the app can still fail even though
# nothing is really holding the file. Retry briefly before giving up: a single
# attempt failed the build, and simply removing again a moment later worked.
foreach ($leftover in 'build', 'dist') {
    for ($attempt = 1; $attempt -le 20 -and (Test-Path $leftover); $attempt++) {
        Remove-Item -Recurse -Force $leftover -ErrorAction SilentlyContinue
        if (Test-Path $leftover) { Start-Sleep -Milliseconds 500 }
    }
    if (Test-Path $leftover) {
        # Name the culprit rather than guessing: the retry has already proven
        # this is not a transient handle.
        Remove-Item -Recurse -Force $leftover -ErrorAction Stop
    }
}

# PyInstaller logs everything to stderr. Under $ErrorActionPreference = "Stop",
# Windows PowerShell 5.1 turns that stderr into a terminating error the moment
# output is redirected -- a logged or unattended build, CI -- so the build
# "failed" on its first INFO line. Run native tools with Continue, and judge
# them by exit code, which is the only reliable signal.
function Invoke-Native([string]$What, [scriptblock]$Command) {
    $saved = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $Command 2>&1 | ForEach-Object { Write-Host "$_" }
        $code = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $saved
    }
    if ($code -ne 0) { throw "$What failed (exit $code)" }
}

Write-Host "Running PyInstaller..."
Invoke-Native "Desktop build" { & $venvPython -m PyInstaller packaging\rca_desktop.spec --noconfirm }

$collectorArgs = @(
    'src\telemetry\collector_entry.py',
    '--name', 'RCA-Collector',
    '--console',
    '--onedir',
    '--noconfirm',
    '--distpath', 'dist',
    '--workpath', 'build\collector',
    '--specpath', 'build\collector',
    '--paths', 'src',
    '--additional-hooks-dir', 'packaging\hooks',
    '--hidden-import', 'win32evtlog',
    # Absolute: --specpath sends the spec to build\collector, and PyInstaller
    # resolves a relative --icon against the spec directory rather than the
    # working directory, so 'assets\logo.ico' became
    # 'build\collector\assets\logo.ico' and the build died looking for it.
    '--icon', (Resolve-Path 'assets\logo.ico').Path
)

$collectorArgs += Get-Content 'packaging\excludes.txt' |
    Where-Object { $_ -and -not $_.StartsWith('#') } |
    ForEach-Object { '--exclude-module', $_ }

Invoke-Native "Collector build" { & $venvPython -m PyInstaller @collectorArgs }

# The regression this venv exists to prevent. make_venv.ps1 already refuses a
# CUDA torch, but catch it on the output too: a hook or a stray path could
# still pull GPU runtimes in, and nobody notices until the zip is 2 GB.
$cudaDlls = Get-ChildItem -Recurse -File dist\RCA-Desktop, dist\RCA-Collector -Include '*.dll' |
    Where-Object { $_.Name -match '^(cublas|cudnn|cufft|curand|cusolver|cusparse|cudart|nccl|nvrtc|nvJitLink|torch_cuda|c10_cuda|caffe2_nvrtc)' }
if ($cudaDlls) {
    $cudaMb = ($cudaDlls | Measure-Object -Property Length -Sum).Sum / 1MB
    throw ("Build contains {0:N0} MB of CUDA libraries ({1} ...). The app is CPU-only; rebuild with the CPU torch wheel." -f $cudaMb, $cudaDlls[0].Name)
}

# Cleaning dist removes the target of the Start menu shortcut, and Windows
# deletes shortcuts whose target has gone as part of its own maintenance -- so
# every rebuild silently un-listed an installed application. The desktop app
# repairs this at launch too; doing it here closes the window in between.
$arp = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\LocalRCA'
if ((Test-Path $arp) -and -not $NoInstall) {
    Write-Host "Restoring the Start menu shortcut..."
    # Cosmetic: a failure here must not fail a build that has already succeeded.
    $ErrorActionPreference = "Continue"
    & .\dist\RCA-Collector\RCA-Collector.exe install 2>&1 | Out-Null
    $ErrorActionPreference = "Stop"
}

Write-Host "Build complete: dist\RCA-Desktop\RCA-Desktop.exe and dist\RCA-Collector\RCA-Collector.exe"
$size = (Get-ChildItem -Recurse dist\RCA-Desktop, dist\RCA-Collector | Measure-Object -Property Length -Sum).Sum / 1MB
Write-Host ("Total distribution size: {0:N0} MB" -f $size)
