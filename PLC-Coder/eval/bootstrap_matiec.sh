#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TARGET_DIR="${MATIEC_DIR:-$REPO_ROOT/.tools/matiec}"
COMMIT="3a41303bcb4e50403417bc39c63f88981d7d961e"

if [ ! -d "$TARGET_DIR/.git" ]; then
  mkdir -p "$(dirname "$TARGET_DIR")"
  git clone https://github.com/beremiz/matiec.git "$TARGET_DIR"
fi

actual="$(git -C "$TARGET_DIR" rev-parse HEAD)"
if [ "$actual" != "$COMMIT" ]; then
  git -C "$TARGET_DIR" checkout "$COMMIT"
fi

cd "$TARGET_DIR"
autoreconf -i
./configure
make -j4
echo "Built MatIEC at $TARGET_DIR (commit $COMMIT)"
