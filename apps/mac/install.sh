#!/bin/bash
# Murmur for Mac: one-time setup for local, on-device live meeting transcription.
#
#   apps/mac/install.sh                  install everything and build Murmur.app into ~/Applications
#   apps/mac/install.sh --update         first pull the latest Murmur from GitHub (this checkout), then reinstall
#   apps/mac/install.sh --backend-only   skip building the app (used by the app's "Check for Updates…")
#   apps/mac/install.sh --no-models      don't pre-download model weights (they download on first Record)
#
# Murmur is installed from this repository checkout. Runtime files go in ~/Library/Application Support/Murmur;
# transcripts in ~/Documents/Murmur. Nothing here opens a network port; the app talks to its engine over pipes.
set -euo pipefail

UPDATE=0; BACKEND_ONLY=0; MODELS=1
for a in "$@"; do
  case "$a" in
    --update) UPDATE=1 ;;
    --backend-only) BACKEND_ONLY=1 ;;
    --no-models) MODELS=0 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done

# The MOSS MLX runtime is a git dependency, so it can't be a pyproject extra (same as docs/install/mlx.md).
MOSS_MLX="moss-transcribe-diarize[mlx-runtime] @ git+https://github.com/vanch007/mlx-MOSS-Transcribe-Diarize.git@d2546316f76e93947e8d99a17fb88652f8ad6ab2"

ROOT="$HOME/Library/Application Support/Murmur"
APP="$HOME/Applications/Murmur.app"
# apps/mac inside the checkout. The copy of this script in ROOT (used by the app's updater) reads it from source_dir.
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ -f "$HERE/engine/engine.py" ]; then SRC="$HERE"
elif [ -f "$ROOT/source_dir" ]; then SRC="$(cat "$ROOT/source_dir")"
else echo "Can't find apps/mac (engine/engine.py)." >&2; exit 1; fi
REPO="$(cd "$SRC/../.." && pwd)"
[ -f "$REPO/pyproject.toml" ] || { echo "$REPO doesn't look like a Murmur checkout." >&2; exit 1; }

step() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }

step "Checking this Mac"
[ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ] || { echo "Murmur for Mac needs Apple Silicon." >&2; exit 1; }
if [ "$BACKEND_ONLY" = 0 ]; then
  command -v swift >/dev/null || { echo "Swift is missing. Run: xcode-select --install" >&2; exit 1; }
fi
if ! command -v uv >/dev/null; then
  step "Installing uv (Python package manager)"
  if command -v brew >/dev/null; then brew install uv
  else curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; fi
fi

mkdir -p "$ROOT" "$HOME/Documents/Murmur"
echo "$SRC" > "$ROOT/source_dir"

if [ "$UPDATE" = 1 ]; then
  step "Updating Murmur from GitHub"
  PREV="$(git -C "$REPO" rev-parse --short HEAD)"
  git -C "$REPO" pull --ff-only
  echo "Murmur $PREV -> $(git -C "$REPO" rev-parse --short HEAD). To go back: git -C \"$REPO\" checkout $PREV"
fi
echo "Murmur at $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo '?') ($REPO)"

step "Setting up Python environment"
[ -x "$ROOT/.venv/bin/python" ] || uv venv --quiet --python 3.12 "$ROOT/.venv"
uv pip install --quiet --python "$ROOT/.venv/bin/python" -e "$REPO[mlx-live]" "$MOSS_MLX"

step "Installing the engine"
mkdir -p "$ROOT/engine"
cp "$SRC"/engine/*.py "$ROOT/engine/"
cp "$SRC/install.sh" "$ROOT/install.sh"; chmod +x "$ROOT/install.sh"
"$ROOT/.venv/bin/python" -c "import sys; sys.path.insert(0, '$ROOT/engine'); import engine" \
  || { echo "Engine failed to import." >&2; exit 1; }

if [ "$MODELS" = 1 ]; then
  step "Downloading models (~2 GB, first time only)"
  "$ROOT/.venv/bin/python" - <<'PY'
from huggingface_hub import snapshot_download
from murmur.diarization.nemotron_mlx import MLXNemotronDiarizer as N
for repo, rev in [("efficient-speech/MOSS-Transcribe-Diarize-MLX-BF16", None),
                  ("efficient-speech/Pyannote-Diarization-3.1-MLX-FP32", None),
                  (N.MODEL, N.REVISION),
                  ("mlx-community/silero-vad", None), ("mlx-community/smart-turn-v3", None)]:
    print("  ", repo, flush=True)
    snapshot_download(repo, revision=rev)
PY
fi

if [ "$BACKEND_ONLY" = 0 ]; then
  step "Building Murmur.app"
  (cd "$SRC/MurmurApp" && swift build -c release --quiet)
  BIN="$(cd "$SRC/MurmurApp" && swift build -c release --show-bin-path)/MurmurApp"
  rm -rf "$APP.new"; mkdir -p "$APP.new/Contents/MacOS" "$APP.new/Contents/Resources"
  cp "$BIN" "$APP.new/Contents/MacOS/Murmur"
  cp "$SRC/MurmurApp/Info.plist" "$APP.new/Contents/Info.plist"
  cp "$SRC/assets/AppIcon.icns" "$APP.new/Contents/Resources/"
  codesign --force --sign - "$APP.new" >/dev/null 2>&1 || true   # ad-hoc signature, local use
  rm -rf "$APP"; mv "$APP.new" "$APP"
  /System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$APP" || true
  echo "Installed $APP"
fi

step "Done"
echo "Open Murmur from Spotlight (Cmd+Space, \"Murmur\") or ~/Applications."
[ "$UPDATE" = 1 ] && echo "Restart Murmur to use the update."
exit 0
