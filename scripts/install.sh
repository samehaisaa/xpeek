#!/usr/bin/env sh
set -eu

REPO="samehaisaa/xpeek"
INSTALL_DIR="${XPEEK_INSTALL_DIR:-$HOME/.local/bin}"

OS="$(uname -s)"
ARCH="$(uname -m)"

case "$OS" in
  Linux)
    case "$ARCH" in
      x86_64|amd64) TARGET="x86_64-unknown-linux-gnu" ;;
      aarch64|arm64) TARGET="aarch64-unknown-linux-gnu" ;;
      *) echo "Unsupported Linux arch: $ARCH" >&2; exit 1 ;;
    esac
    ;;
  Darwin)
    case "$ARCH" in
      x86_64) TARGET="x86_64-apple-darwin" ;;
      arm64) TARGET="aarch64-apple-darwin" ;;
      *) echo "Unsupported macOS arch: $ARCH" >&2; exit 1 ;;
    esac
    ;;
  *)
    echo "Unsupported OS: $OS (use install.ps1 on Windows)" >&2
    exit 1
    ;;
esac

VERSION="${XPEEK_VERSION:-latest}"
if [ "$VERSION" = "latest" ]; then
  URL="https://github.com/$REPO/releases/latest/download/xpeek-$TARGET.tgz"
else
  URL="https://github.com/$REPO/releases/download/$VERSION/xpeek-$TARGET.tgz"
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "Downloading $URL..."
curl -fsSL "$URL" -o "$TMP/xpeek.tgz"
tar -xzf "$TMP/xpeek.tgz" -C "$TMP"
mkdir -p "$INSTALL_DIR"
install -m 755 "$TMP/xpeek" "$INSTALL_DIR/xpeek"
echo "Installed xpeek to $INSTALL_DIR/xpeek"
case ":$PATH:" in
  *":$INSTALL_DIR:"*) ;;
  *) echo "Add $INSTALL_DIR to your PATH to run xpeek from anywhere." ;;
esac
