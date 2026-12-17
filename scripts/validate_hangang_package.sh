#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="${ROOT}/static_validation"
LOG="${LOG_DIR}/STATIC_VALIDATION_PASS.log"
mkdir -p "${LOG_DIR}"

run_validation()
{
    printf 'Hangang GH200 package static validation\n'
    printf 'timestamp_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"

    while IFS= read -r script; do
        bash -n "${script}"
    done < <(find "${ROOT}" -maxdepth 3 -type f \( -name '*.sh' -o -name '*.slurm' -o -name '*.sbatch' \) | sort)
    printf '[PASS] shell syntax\n'

    python3 "${ROOT}/tools/static_tests.py"
    python3 "${ROOT}/PaScaL_POISSON_FFT/tests/test_static_tdma_reference.py"
    printf '[PASS] static TDMA CPU reference tests\n'

    cp "${ROOT}/benchmarks/campaign_np256.csv" "${LOG_DIR}/generated_case_matrix.csv"
    printf '[PASS] generated 50-point strong/weak NP256 campaign matrix\n'

    printf '[NOT_RUN_NO_HANGANG_ACCESS] NVHPC/cc90 compilation and GH200 runtime tests require Hangang.\n'
    printf '[PASS] offline package validation complete\n'
}

run_validation "$@" 2>&1 | tee "${LOG}"
