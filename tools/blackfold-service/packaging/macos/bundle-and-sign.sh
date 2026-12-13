#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
REPO_ROOT="$(cd "$ROOT_DIR/../.." && pwd)"
APP_DEST="${BLACKFOLD_APP_DEST:-$HOME/Applications/BlackfoldService.app}"
BIN_DEST="${BLACKFOLD_BIN_DEST:-$HOME/.local/bin}"
SIGN_IDENTITY="${BLACKFOLD_SIGN_IDENTITY:-}"

echo "==> Building release binaries (blackfold, blackfoldd, blackfold-menubar)..."
cargo build --manifest-path "$ROOT_DIR/Cargo.toml" --release

RELEASE_DIR="$ROOT_DIR/target/release"
PLIST_DEST="$HOME/Library/LaunchAgents/dev.blackfold.service.plist"

# Gracefully stop any running LaunchAgent / menubar before replacing signed Mach-O inodes
if [[ -f "$PLIST_DEST" ]]; then
    launchctl bootout "gui/$(id -u)" "$PLIST_DEST" 2>/dev/null || true
fi
pkill -TERM -x blackfold-menubar 2>/dev/null || true

# Stage into a fresh temporary .app bundle and swap atomically (never overwrite running Mach-O inodes!)
STAGE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/blackfold-app.XXXXXX")"
trap 'rm -rf "$STAGE_DIR"' EXIT
STAGE_APP="$STAGE_DIR/BlackfoldService.app"

mkdir -p "$STAGE_APP/Contents/MacOS" "$STAGE_APP/Contents/Resources" "$BIN_DEST" "$HOME/.blackfold/logs"
cp "$SCRIPT_DIR/Info.plist" "$STAGE_APP/Contents/Info.plist"
cp "$RELEASE_DIR/blackfold-menubar" "$STAGE_APP/Contents/MacOS/blackfold-menubar"
cp "$RELEASE_DIR/blackfoldd" "$STAGE_APP/Contents/MacOS/blackfoldd"
cp "$RELEASE_DIR/blackfold" "$STAGE_APP/Contents/MacOS/blackfold"

# Bundle blackfold-router & blackfold-worker if already built in repo build-mac/
for bf_bin in blackfold-router blackfold-worker; do
    if [[ -x "$REPO_ROOT/build-mac/$bf_bin" ]]; then
        cp "$REPO_ROOT/build-mac/$bf_bin" "$STAGE_APP/Contents/MacOS/$bf_bin"
    fi
done
chmod +x "$STAGE_APP/Contents/MacOS/"*

# Auto-detect first valid local code-signing identity from the keychain; fall back to ad-hoc `-`.
# Override explicitly with BLACKFOLD_SIGN_IDENTITY="Your Signing Identity".
if [[ -z "$SIGN_IDENTITY" ]]; then
    SIGN_IDENTITY="$(security find-identity -v -p codesigning 2>/dev/null | sed -n 's/^[[:space:]]*[0-9]*) [0-9A-F]\{40\} "\(.*\)"/\1/p' | head -n 1 || true)"
    if [[ -z "$SIGN_IDENTITY" ]]; then
        SIGN_IDENTITY="-"
    fi
fi

echo "==> Signing staged bundle with identity: $SIGN_IDENTITY"
# Sign all helper executables BEFORE signing the main bundle executable (blackfold-menubar)
for bin in "$STAGE_APP/Contents/MacOS/"*; do
    if [[ "$(basename "$bin")" != "blackfold-menubar" ]]; then
        codesign --force --sign "$SIGN_IDENTITY" "$bin"
    fi
done
codesign --force --sign "$SIGN_IDENTITY" "$STAGE_APP"

echo "==> Verifying codesign signature..."
codesign --verify --deep --strict --verbose=2 "$STAGE_APP"

# Atomic replace of APP_DEST
mkdir -p "$(dirname "$APP_DEST")"
rm -rf "$APP_DEST"
mv "$STAGE_APP" "$APP_DEST"

# Install CLI symlinks into ~/.local/bin
ln -sf "$APP_DEST/Contents/MacOS/blackfold" "$BIN_DEST/blackfold"
ln -sf "$APP_DEST/Contents/MacOS/blackfoldd" "$BIN_DEST/blackfoldd"

# Generate LaunchAgent plist safely with XML escaping via Python
mkdir -p "$(dirname "$PLIST_DEST")"
python3 - "$SCRIPT_DIR/dev.blackfold.service.plist.template" "$PLIST_DEST" "$APP_DEST" "$HOME" <<'PY'
import sys, xml.sax.saxutils as x
tmpl_path, out_path, app_bundle, home = sys.argv[1:5]
with open(tmpl_path, "r", encoding="utf-8") as f:
    text = f.read()
text = text.replace("__APP_BUNDLE__", x.escape(app_bundle)).replace("__HOME__", x.escape(home))
with open(out_path, "w", encoding="utf-8") as f:
    f.write(text)
PY

if ! command -v llama-server >/dev/null 2>&1 && [[ ! -x /opt/homebrew/bin/llama-server ]]; then
    echo "NOTE: llama-server not detected. Install via \`brew install llama.cpp\` for GGUF inference."
fi

echo "==> Installed:"
echo "    App Bundle:   $APP_DEST"
echo "    CLI Binaries: $BIN_DEST/blackfold, $BIN_DEST/blackfoldd"
echo "    LaunchAgent:  $PLIST_DEST"
echo ""
echo "To start now and at login:"
echo "    launchctl bootstrap gui/$(id -u) \"$PLIST_DEST\""
echo "Or launch the menu bar app directly:"
echo "    open \"$APP_DEST\""
