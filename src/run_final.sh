#!/bin/sh
# Usage: sh src/run_final.sh SCRIPT_NAME. Saves reports/final_2025-26/SCRIPT_NAME.txt.
set -euC  # -C: redirecting onto an existing file fails, and the script is not run
root=$(cd "$(dirname "$0")/.." && pwd)
out_dir=${OUT_DIR:-$root/reports/final_2025-26}
mkdir -p "$out_dir"
"${PYTHON:-$root/.venv/bin/python}" -u "$root/src/$1.py" --final > "$out_dir/$1.txt" 2>&1
