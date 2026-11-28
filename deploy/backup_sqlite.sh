#!/usr/bin/env bash
set -euo pipefail

DB_PATH="${1:-/opt/depression-system/data/product_app.sqlite3}"
BACKUP_DIR="${2:-/opt/depression-system/backups}"
mkdir -p "$BACKUP_DIR"

if [ ! -f "$DB_PATH" ]; then
  echo "Database not found: $DB_PATH" >&2
  exit 1
fi

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
TARGET="$BACKUP_DIR/product_app_${STAMP}.sqlite3"

if command -v sqlite3 >/dev/null 2>&1; then
  sqlite3 "$DB_PATH" ".backup '$TARGET'"
else
  python3 - "$DB_PATH" "$TARGET" <<'PY'
import sqlite3, sys
src = sqlite3.connect(sys.argv[1])
dst = sqlite3.connect(sys.argv[2])
src.backup(dst)
dst.close()
src.close()
PY
fi

find "$BACKUP_DIR" -name 'product_app_*.sqlite3' -mtime +14 -delete
echo "Backup created: $TARGET"
