#!/bin/sh
# Starts Splicewell from its source on a Mac or Linux. The first run sets it up, which takes a few minutes.
#   scripts/run.sh                      open the editor
#   scripts/run.sh "My film.splicewell" open a project
#   scripts/run.sh --self-test          check that it works on this computer
set -eu
HERE=$(cd "$(dirname "$0")/.." && pwd)
VENV="$HERE/.venv"

if [ ! -x "$VENV/bin/python" ]; then
  PY=""
  for p in python3.13 python3.12 python3.14 python3.11 python3; do
    if command -v "$p" >/dev/null 2>&1 && "$p" -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then PY=$p; break; fi
  done
  if [ -z "$PY" ]; then
    echo "Splicewell needs Python 3.11 or newer. Get it from https://www.python.org/downloads/ and run this again." >&2
    exit 1
  fi
  echo "Setting up with $($PY --version). This happens once."
  "$PY" -m venv "$VENV" || { rm -rf "$VENV"; echo "Could not make the environment. On Ubuntu or Debian, install python3-venv first." >&2; exit 1; }
fi

# Install again when the list of packages has changed since last time.
if ! cmp -s "$HERE/pyproject.toml" "$VENV/installed.toml"; then
  "$VENV/bin/python" -m pip install --quiet --upgrade pip
  "$VENV/bin/python" -m pip install --quiet -e "$HERE"
  cp "$HERE/pyproject.toml" "$VENV/installed.toml"
fi
exec "$VENV/bin/python" -m splicewell "$@"
