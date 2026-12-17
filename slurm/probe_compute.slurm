#!/bin/bash
set -euo pipefail

: "${SUITE_ROOT:?SUITE_ROOT is required}"
: "${HANGANG_PROBE_OUTPUT:?HANGANG_PROBE_OUTPUT is required}"

cd "${SUITE_ROOT}"
bash ./scripts/probe_hangang_env.sh --output "${HANGANG_PROBE_OUTPUT}"

grep -Fq '[PASS] aarch64/Grace environment identified' "${HANGANG_PROBE_OUTPUT}"
grep -Fq '[PASS] GH200 identified' "${HANGANG_PROBE_OUTPUT}"
grep -Fq '[PASS] compute capability 9.0' "${HANGANG_PROBE_OUTPUT}"
grep -Fq '[PASS] expected HBM visible' "${HANGANG_PROBE_OUTPUT}"
printf 'PASS\n' > "${HANGANG_PROBE_OUTPUT}.accepted"
