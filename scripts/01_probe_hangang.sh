#!/bin/bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SUITE_ROOT="${ROOT}"
# shellcheck disable=SC1091
source "${ROOT}/tools/common.sh"

mkdir -p "${ROOT}/site_probes"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
login_report="${ROOT}/site_probes/site_probe_${stamp}_login.txt"
"${ROOT}/scripts/probe_hangang_env.sh" --output "${login_report}"

if ! command -v sbatch >/dev/null 2>&1; then
    printf '%s\n' "${login_report}" > "${ROOT}/site_probes/LATEST_SITE_PROBE"
    printf '[NOT_RUN_NO_HANGANG_ACCESS] Slurm sbatch is unavailable; login probe saved.\n'
    exit 0
fi

resolve_submission_site
compute_report="${ROOT}/site_probes/site_probe_${stamp}_compute.txt"
slurm_log="${ROOT}/site_probes/site_probe_${stamp}_slurm.log"
args=(--parsable --wait --job-name=hangang_probe --output="${slurm_log}" --error="${slurm_log}")
append_site_sbatch_args args
append_resource_sbatch_args args 1 "${HANGANG_WALLTIME_SMALL}"
args+=(--export="ALL,SUITE_ROOT=${ROOT},HANGANG_PROBE_OUTPUT=${compute_report}")

hangang_log "Submitting one-GPU GH200 compute-node probe."
sbatch "${args[@]}" "${ROOT}/slurm/probe_compute.slurm"
[[ -f "${compute_report}.accepted" ]] \
    || hangang_die "Compute-node probe did not satisfy GH200 acceptance criteria; see ${slurm_log}."
printf '%s\n' "${compute_report}" > "${ROOT}/site_probes/LATEST_SITE_PROBE"
detected="$(sed -n 's/^\[INFO\] detected_gpus_per_node=//p' "${compute_report}" | tail -n 1)"
if [[ "${detected}" =~ ^[1-9][0-9]*$ ]]; then
    printf '%s\n' "${detected}" > "${ROOT}/site_probes/DETECTED_GPUS_PER_NODE"
    if [[ "${detected}" != "${HANGANG_GPUS_PER_NODE}" ]]; then
        printf '[WARN] Probe found %s GPUs/node; configured value is %s. Update hangang_site.conf.\n' \
            "${detected}" "${HANGANG_GPUS_PER_NODE}"
    fi
else
    printf '[WARN] Scheduler node GPU count was not published; keeping HANGANG_GPUS_PER_NODE=%s.\n' \
        "${HANGANG_GPUS_PER_NODE}"
fi
printf '[PASS] Hangang compute probe: %s\n' "${compute_report}"
