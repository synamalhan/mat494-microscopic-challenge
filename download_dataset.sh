#!/usr/bin/env bash
# Download the FMD dataset (confocal, twophoton, widefield) into this repo.
# Usage: bash download_dataset.sh
# Extra arguments are passed through, e.g. bash download_dataset.sh --out /data/fmd
set -euo pipefail

cd "$(dirname "$0")"

# Use whichever Python 3.9+ is installed (python3 on macOS/Linux, often python on Windows)
PYTHON=""
for cmd in python3 python py; do
  if command -v "$cmd" >/dev/null 2>&1 &&
     "$cmd" -c 'import sys; sys.exit(sys.version_info < (3, 9))' >/dev/null 2>&1; then
    PYTHON=$cmd
    break
  fi
done
if [ -z "$PYTHON" ]; then
  echo "Python 3.9 or newer is required: https://www.python.org/downloads/" >&2
  exit 1
fi

"$PYTHON" download_dataset.py confocal twophoton widefield "$@"
