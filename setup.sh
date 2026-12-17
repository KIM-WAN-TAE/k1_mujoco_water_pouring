#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${K1_PYTHON:-python3.12}"
if ! command -v "${python_bin}" >/dev/null 2>&1; then
  printf '%s\n' 'Python 3.12 is required. Ubuntu 24.04: sudo apt-get install python3.12' >&2
  exit 1
fi
"${python_bin}" -S -c 'import sys,platform; assert sys.version_info[:2] == (3,12), sys.version; assert platform.machine() == "x86_64", platform.machine()'
exec "${project_root}/run.sh" doctor "$@"
