#!/usr/bin/env bash
# Build, check and package LocalRCA on Linux or macOS. Run from the repository root:
#   ./packaging/build_posix.sh
# Needs uv. The result is one file and its .sha256 in dist/.
set -euo pipefail

case "$(uname -s)" in
  Linux)  lock=requirements-dev.linux.lock; platform=linux-x64 ;;
  Darwin) lock=requirements-dev.macos.lock; platform=macos-arm64 ;;
  *) echo "Use packaging/build.ps1 on Windows." >&2; exit 1 ;;
esac
python=.venv-build/bin/python
[ -x "$python" ] || uv venv .venv-build --python 3.13
uv pip sync --python "$python" --index-strategy unsafe-best-match --require-hashes "$lock"

rm -rf build dist
"$python" -m PyInstaller packaging/rca_desktop.spec --noconfirm

excluded=()
while IFS= read -r name; do
  name="${name%$'\r'}"
  case "$name" in ""|\#*) ;; *) excluded+=(--exclude-module "$name") ;; esac
done < packaging/excludes.txt
"$python" -m PyInstaller src/telemetry/collector_entry.py --name RCA-Collector --console --onedir \
  --noconfirm --distpath dist --workpath build/collector --specpath build/collector \
  --paths src --additional-hooks-dir packaging/hooks "${excluded[@]}"

version=$("$python" -c 'import sys; sys.path.insert(0, "src"); import version; print(version.__version__)')
name="LocalRCA-v$version-$platform"
stage="build/release/$name"
mkdir -p "$stage"
cp LICENSE THIRD-PARTY-NOTICES.md INSTALL.md README.md "$stage"/

if [ "$platform" = macos-arm64 ]; then
  start="Drag LocalRCA.app to your Applications folder and open it from there."
else
  start="Run RCA-Desktop/RCA-Desktop. Keep both folders together, somewhere they can stay."
fi
cat > "$stage/START-HERE.txt" <<EOF
LocalRCA v$version

$start

The first start is slow. Nothing is recorded until you agree, and nothing is
ever uploaded. INSTALL.md has the details, including what your system may say
about a program from an unknown developer and how to remove LocalRCA again.
EOF

if [ "$platform" = macos-arm64 ]; then
  # One app to drag to Applications, with the recorder inside it.
  mv dist/RCA-Collector dist/LocalRCA.app/Contents/Resources/RCA-Collector
  # Adding a folder broke the seal PyInstaller put on the bundle. "-" signs it
  # as it is, without an Apple certificate; macOS still warns on first opening.
  codesign --force --deep --sign - dist/LocalRCA.app
  codesign --verify --deep --strict dist/LocalRCA.app
  cp -R dist/LocalRCA.app "$stage"/
  file="$name.zip"
  # ditto, not zip: it keeps the links inside the bundle.
  ditto -c -k --keepParent "$stage" "dist/$file"
  (cd dist && shasum -a 256 "$file" > "$file.sha256")
else
  cp -R dist/RCA-Desktop dist/RCA-Collector "$stage"/
  file="$name.tar.gz"
  tar -C build/release -czf "dist/$file" "$name"
  (cd dist && sha256sum "$file" > "$file.sha256")
fi
ls -l dist
cat "dist/$file.sha256"
