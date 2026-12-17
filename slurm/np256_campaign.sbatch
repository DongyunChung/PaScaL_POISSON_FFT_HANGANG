#!/bin/bash
#SBATCH --job-name=hg_np256
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=slurm_np256_%j.log

set -euo pipefail
# Slurm copies this file into /var/spool/slurmd/job*/slurm_script.
# Thus BASH_SOURCE[0] inside a batch job is NOT the project's slurm/ path.
# Resolve from the explicit suite root or Slurm's real submission directory.
ROOT=""
for candidate in "${SUITE_ROOT:-}" "${SLURM_SUBMIT_DIR:-}" "${SLURM_JOB_WORK_DIR:-}"; do
    if [[ -n "${candidate}" && -f "${candidate}/tools/common.sh" \
        && -f "${candidate}/tools/np256_campaign_chain.py" ]]; then
        ROOT="$(cd "${candidate}" && pwd -P)"
        break
    fi
done
if [[ -z "${ROOT}" ]]; then
    # Allows local non-Slurm invocation from this source tree.
    candidate="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
    if [[ -f "${candidate}/tools/common.sh" \
        && -f "${candidate}/tools/np256_campaign_chain.py" ]]; then
        ROOT="${candidate}"
    fi
fi
if [[ -z "${ROOT}" ]]; then
    printf '[ERROR] Cannot locate NP256 suite root. SLURM_SUBMIT_DIR=%s SUITE_ROOT=%s\n' \
        "${SLURM_SUBMIT_DIR:-<unset>}" "${SUITE_ROOT:-<unset>}" >&2
    exit 2
fi
export SUITE_ROOT="${ROOT}"
printf '[HANGANG-SLURM] job=%s project_root=%s\n' "${SLURM_JOB_ID:-local}" "${ROOT}"
# For subsequent jobs, prefer the exact account/partition granted by Slurm.
export HANGANG_ACCOUNT="${SLURM_JOB_ACCOUNT:-${HANGANG_ACCOUNT:-}}"
export HANGANG_PARTITION="${SLURM_JOB_PARTITION:-${HANGANG_PARTITION:-gpu}}"
export HANGANG_QOS="${SLURM_JOB_QOS:-${HANGANG_QOS:-normal}}"
# Common.sh loads operator configuration and resource defaults.
source "${ROOT}/tools/common.sh"
# Jobs source the existing tested runtime environment; build remains Makefile-only.
source "${ROOT}/scripts/load_hangang_env.sh"
bash "${ROOT}/tools/assert_cuda128_runtime.sh"
# Batch jobs run on compute nodes with a potentially different default PATH.
# Select and pin a Python >= 3.10 before any campaign output is created.
source "${ROOT}/tools/ensure_python.sh"
cd "${ROOT}"
python3 -c 'import sys; assert sys.version_info >= (3, 10)'
python3 "${ROOT}/tools/np256_campaign_chain.py" plan > /dev/null
exec python3 "${ROOT}/tools/np256_campaign_chain.py" run
