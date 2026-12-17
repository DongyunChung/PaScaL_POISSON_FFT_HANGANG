#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SWEEP_ID="${1:-${SWEEP_ID:-}}"
if [[ -z "${SWEEP_ID}" ]]; then
    SWEEP_ID="$(find "${ROOT}/results_hangang" -mindepth 2 -maxdepth 2 -name rolling_state.json -printf '%T@ %h\n' 2>/dev/null | sort -nr | awk 'NR==1 {sub(".*/", "", $2); print $2}')"
fi
[[ -n "${SWEEP_ID}" ]] || {
    echo '[ERROR] No production sweep found. Pass the sweep ID as the first argument.' >&2
    exit 2
}
python3 "${ROOT}/tools/summarize_hangang.py" --root "${ROOT}" --sweep-id "${SWEEP_ID}"
printf '[INFO] %s\n' "${ROOT}/results_hangang/${SWEEP_ID}/summary_all.md"
