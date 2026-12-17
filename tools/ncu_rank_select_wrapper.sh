#!/bin/bash
set -euo pipefail

: "${PROFILE_TOOL:?PROFILE_TOOL is required}"
: "${PROFILE_RANK:?PROFILE_RANK is required}"
: "${NCU_REPORT_PREFIX:?NCU_REPORT_PREFIX is required}"
: "${SUITE_ROOT:?SUITE_ROOT is required}"

rank="${SLURM_PROCID:-${PMI_RANK:-${MPI_RANK:-}}}"
[[ "${rank}" =~ ^[0-9]+$ ]] || {
    echo '[ERROR] Cannot determine global MPI rank for NCU selective profiling.' >&2
    exit 7301
}

if [[ "${rank}" != "${PROFILE_RANK}" ]]; then
    exec "$@"
fi

command -v ncu >/dev/null 2>&1 || {
    echo '[ERROR] ncu is unavailable on the selected profile rank.' >&2
    exit 7302
}

profiler=(
    ncu
    --profile-from-start off
    --replay-mode kernel
    --target-processes all
    --import-source yes
    --source-folders "${SUITE_ROOT}"
    --force-overwrite
)

case "${PROFILE_TOOL}" in
    ncu_basic)
        profiler+=(--set basic)
        ;;
    ncu_hotspot)
        profiler+=(
            --section SpeedOfLight
            --section MemoryWorkloadAnalysis
            --section Occupancy
            --section SourceCounters
            --kernel-name-base function
            --kernel-name "regex:${NCU_HOTSPOT_KERNEL_REGEX}"
        )
        if [[ "${NCU_HOTSPOT_LAUNCH_COUNT:-0}" =~ ^[1-9][0-9]*$ ]]; then
            profiler+=(--launch-count "${NCU_HOTSPOT_LAUNCH_COUNT}")
        fi
        ;;
    *)
        echo "[ERROR] unsupported PROFILE_TOOL=${PROFILE_TOOL}" >&2
        exit 7303
        ;;
esac

profiler+=(--export "${NCU_REPORT_PREFIX}_rank${rank}")
printf '[NCU-RANK] profiling rank=%s tool=%s report=%s_rank%s.ncu-rep\n' \
    "${rank}" "${PROFILE_TOOL}" "${NCU_REPORT_PREFIX}" "${rank}" >&2
exec "${profiler[@]}" "$@"
