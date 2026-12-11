#!/bin/bash
# Makes the Python environment of ti_arbor1800.py at $VENV (config.sh) with the package versions of requirements.txt.
# Run it once on a login node, from this folder: ./setup_env.sh
set -eo pipefail
PKG="$(cd "$(dirname "$0")" && pwd)"
source "$PKG/config.sh"
if [ -n "$PY_MODULE" ]; then module load "$PY_MODULE"; fi
PY="${PYTHON:-python3}"
"$PY" -c 'import sys; v = sys.version_info; sys.exit(0 if v >= (3, 11) else
          f"Python 3.11 or newer is needed (scipy 1.16); this one is {sys.version.split()[0]}. Set PY_MODULE in config.sh.")'
if [ -e "$VENV" ]; then echo "$VENV exists; remove it or set VENV in config.sh to a new path"; exit 1; fi
"$PY" -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install -r "$PKG/requirements.txt"
"$VENV/bin/python" -c "import numpy, scipy, matplotlib, numba, numba_cuda
print('environment ready: Python', __import__('platform').python_version(), '| numpy', numpy.__version__,
      '| scipy', scipy.__version__, '| matplotlib', matplotlib.__version__, '| numba', numba.__version__)"
echo "Next: ./submit.sh check"
