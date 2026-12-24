#!/usr/bin/env bash
# Verify the four archived Kaggle runs and regenerate the summary tables.
set -euo pipefail
input=$(realpath "${1:?provide the folder containing the four evidence ZIPs}")
output=$(realpath -m "${2:?provide a new output directory}")
if [[ -e "$output" ]]; then
    echo 'Use a new directory to preserve the original results.' >&2
    exit 1
fi
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src"
mkdir -p "$output"
x="$input/xjtu-evidence.zip"
v="$input/xjtu-v2-evidence.zip"
p="$input/pronostia-evidence.zip"
h="$input/horizons-evidence.zip"
(cd experiments/xjtu && python audit_xjtu.py "$x" "$output/baselines")
(cd experiments/xjtu && python audit_v2.py "$x" "$v" "$output/factorial")
(cd experiments/pronostia && python audit.py "$p" "$v" "$output/regression")
python experiments/horizons/audit.py "$h" "$v" "$p" "$output/warnings"
