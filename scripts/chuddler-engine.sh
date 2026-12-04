#!/bin/sh
set -eu
CHUDDLER_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
exec "${CHUDDLER_PYTHON:-$CHUDDLER_ROOT/.venv/bin/python}" \
  "$CHUDDLER_ROOT/scripts/uci_engine.py" \
  --config "${CHUDDLER_CONFIG:-$CHUDDLER_ROOT/configs/uci-r1-mix.json}" "$@"
