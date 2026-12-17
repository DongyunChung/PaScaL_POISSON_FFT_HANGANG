#!/bin/bash

if [[ -n "${HANGANG_COMMON_LOADED:-}" ]]; then
    return 0 2>/dev/null || exit 0
fi
HANGANG_COMMON_LOADED=1

TOOLS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUITE_ROOT="${SUITE_ROOT:-$(cd "${TOOLS_DIR}/.." && pwd)}"
export SUITE_ROOT

if [[ -f "${SUITE_ROOT}/hangang_site.conf" ]]; then
    # shellcheck disable=SC1091
    source "${SUITE_ROOT}/hangang_site.conf"
fi

if [[ -z "${HANGANG_GPUS_PER_NODE:-}" \
      && -f "${SUITE_ROOT}/site_probes/DETECTED_GPUS_PER_NODE" ]]; then
    HANGANG_GPUS_PER_NODE="$(sed -n '1p' "${SUITE_ROOT}/site_probes/DETECTED_GPUS_PER_NODE")"
fi

: "${HANGANG_ACCOUNT:=}"
: "${HANGANG_PARTITION:=}"
: "${HANGANG_QOS:=}"
: "${HANGANG_COMMENT:=}"
: "${HANGANG_GPU_TYPE_CONSTRAINT:=}"
: "${HANGANG_GPUS_PER_NODE:=4}"
: "${HANGANG_CPUS_PER_TASK:=8}"
: "${HANGANG_WALLTIME_SMALL:=01:00:00}"
: "${HANGANG_WALLTIME_LARGE:=04:00:00}"
: "${MAX_ACTIVE_JOBS:=3}"
: "${MAX_ACTIVE_GPUS:=256}"
: "${STOP_ON_FAILURE:=1}"
: "${POLL_SECONDS:=30}"
: "${HANGANG_MODULES:=}"
: "${HANGANG_TOOLCHAIN:=auto}"
: "${HANGANG_GPU_REQUEST_STYLE:=auto}"
: "${HANGANG_GPU_BIND_MODE:=auto}"
: "${HANGANG_PARTIAL_GPU_ALLOC:=1}"
: "${HANGANG_EXCLUSIVE:=1}"
: "${CANS_WARMUP:=5}"
: "${CANS_ITERS:=20}"
: "${POISSON_WARMUP:=5}"
: "${POISSON_ITERS:=20}"
: "${COMPARE_PERF_REPEATS:=3}"

export HANGANG_ACCOUNT HANGANG_PARTITION HANGANG_QOS HANGANG_COMMENT
export HANGANG_GPU_TYPE_CONSTRAINT HANGANG_GPUS_PER_NODE
export HANGANG_CPUS_PER_TASK HANGANG_WALLTIME_SMALL HANGANG_WALLTIME_LARGE
export MAX_ACTIVE_JOBS MAX_ACTIVE_GPUS STOP_ON_FAILURE POLL_SECONDS
export HANGANG_MODULES HANGANG_TOOLCHAIN HANGANG_GPU_REQUEST_STYLE
export HANGANG_GPU_BIND_MODE HANGANG_PARTIAL_GPU_ALLOC HANGANG_EXCLUSIVE
export CANS_WARMUP CANS_ITERS POISSON_WARMUP POISSON_ITERS
export COMPARE_PERF_REPEATS

hangang_log()
{
    printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

hangang_die()
{
    printf '[ERROR] %s\n' "$*" >&2
    return 1
}

require_positive_integer()
{
    local name="$1" value="$2"
    [[ "${value}" =~ ^[1-9][0-9]*$ ]] || hangang_die "${name} must be a positive integer; got '${value}'."
}

discover_partition()
{
    local candidate
    command -v sinfo >/dev/null 2>&1 || return 1
    candidate="$(sinfo -h -o '%P|%G' 2>/dev/null | awk -F'|' '
        {
            raw = $1
            name = raw
            sub(/\*$/, "", name)
            gpu = (tolower($2) ~ /gpu/ || tolower(name) ~ /gpu|gh/)
            if (gpu && raw ~ /\*$/) {
                print name
                selected = 1
                exit
            }
            if (gpu && first == "") first = name
        }
        END {
            if (!selected && first != "") print first
        }
    ')"
    [[ -n "${candidate}" ]] || return 1
    printf '%s\n' "${candidate}"
}

discover_account()
{
    local candidate current_user
    command -v sacctmgr >/dev/null 2>&1 || return 1
    current_user="${USER:-$(id -un)}"
    candidate="$(sacctmgr -nP show assoc where user="${current_user}" format=Account 2>/dev/null | awk -F'|' 'NF && $1 != "" {print $1; exit}')"
    [[ -n "${candidate}" ]] || return 1
    printf '%s\n' "${candidate}"
}

resolve_submission_site()
{
    if [[ -z "${HANGANG_PARTITION}" ]]; then
        HANGANG_PARTITION="$(discover_partition || true)"
        export HANGANG_PARTITION
    fi
    if [[ -z "${HANGANG_ACCOUNT}" ]]; then
        HANGANG_ACCOUNT="$(discover_account || true)"
        export HANGANG_ACCOUNT
    fi
    if [[ -z "${HANGANG_PARTITION}" ]]; then
        hangang_die "Cannot detect a Slurm partition; set HANGANG_PARTITION in hangang_site.conf."
        return 1
    fi
    if [[ -z "${HANGANG_ACCOUNT}" ]]; then
        hangang_die "Cannot detect a Slurm account; set HANGANG_ACCOUNT in hangang_site.conf."
        return 1
    fi
}

append_site_sbatch_args()
{
    local array_name="$1"
    local -n output_ref="${array_name}"
    output_ref+=(--account="${HANGANG_ACCOUNT}" --partition="${HANGANG_PARTITION}")
    if [[ -n "${HANGANG_COMMENT}" ]]; then
        output_ref+=(--comment="${HANGANG_COMMENT}")
    fi
    if [[ -n "${HANGANG_QOS}" ]]; then
        output_ref+=(--qos="${HANGANG_QOS}")
    fi
    if [[ -n "${HANGANG_GPU_TYPE_CONSTRAINT}" ]]; then
        output_ref+=(--constraint="${HANGANG_GPU_TYPE_CONSTRAINT}")
    fi
    return 0
}

resolve_gpu_request_style()
{
    case "${HANGANG_GPU_REQUEST_STYLE}" in
        gpus-per-node|gres)
            printf '%s\n' "${HANGANG_GPU_REQUEST_STYLE}"
            ;;
        auto)
            if sbatch --help 2>&1 | grep -q -- '--gpus-per-node'; then
                printf '%s\n' gpus-per-node
            else
                printf '%s\n' gres
            fi
            ;;
        *)
            hangang_die "HANGANG_GPU_REQUEST_STYLE must be auto, gpus-per-node, or gres."
            ;;
    esac
}

compute_resources()
{
    local np="$1"
    require_positive_integer NP "${np}"
    if (( np > 256 )); then
        hangang_die "NP=${np} exceeds the NP256 campaign hard ceiling."
        return 1
    fi
    require_positive_integer HANGANG_GPUS_PER_NODE "${HANGANG_GPUS_PER_NODE}"
    if (( np <= HANGANG_GPUS_PER_NODE )); then
        HANGANG_NODES=1
        HANGANG_TASKS_PER_NODE="${np}"
        if (( HANGANG_PARTIAL_GPU_ALLOC == 1 )); then
            HANGANG_REQUEST_GPUS_PER_NODE="${np}"
        else
            HANGANG_REQUEST_GPUS_PER_NODE="${HANGANG_GPUS_PER_NODE}"
        fi
    else
        if (( np % HANGANG_GPUS_PER_NODE != 0 )); then
            hangang_die "NP=${np} is not divisible by HANGANG_GPUS_PER_NODE=${HANGANG_GPUS_PER_NODE}."
            return 1
        fi
        HANGANG_NODES=$((np / HANGANG_GPUS_PER_NODE))
        HANGANG_TASKS_PER_NODE="${HANGANG_GPUS_PER_NODE}"
        HANGANG_REQUEST_GPUS_PER_NODE="${HANGANG_GPUS_PER_NODE}"
    fi
    HANGANG_ALLOCATED_GPUS=$((HANGANG_NODES * HANGANG_REQUEST_GPUS_PER_NODE))
    export HANGANG_NODES HANGANG_TASKS_PER_NODE
    export HANGANG_REQUEST_GPUS_PER_NODE HANGANG_ALLOCATED_GPUS
}

append_resource_sbatch_args()
{
    local array_name="$1" np="$2" walltime="$3" style
    local -n output_ref="${array_name}"
    compute_resources "${np}"
    style="$(resolve_gpu_request_style)"
    output_ref+=(
        --nodes="${HANGANG_NODES}"
        --ntasks="${np}"
        --ntasks-per-node="${HANGANG_TASKS_PER_NODE}"
        --cpus-per-task="${HANGANG_CPUS_PER_TASK}"
        --time="${walltime}"
    )
    if [[ "${style}" == gpus-per-node ]]; then
        output_ref+=(--gpus-per-node="${HANGANG_REQUEST_GPUS_PER_NODE}")
    else
        output_ref+=(--gres="gpu:${HANGANG_REQUEST_GPUS_PER_NODE}")
    fi
    if (( HANGANG_EXCLUSIVE == 1 )); then
        output_ref+=(--exclusive)
    fi
    return 0
}

read_locked_backend()
{
    local lock_file="${1:-${SUITE_ROOT}/BACKEND_LOCKED.txt}" backend
    if [[ ! -f "${lock_file}" ]]; then
        hangang_die "Backend lock is missing: ${lock_file}. Run ./scripts/03_backend_bakeoff.sh."
        return 1
    fi
    backend="$(sed -n 's/^backend=//p' "${lock_file}" | head -n 1)"
    case "${backend}" in
        mpi_p2p|mpi_p2p_pl|mpi_a2a|nccl|nccl_pl|nvshmem|nvshmem_pl|nvshmem_sm)
            printf '%s\n' "${backend}"
            ;;
        *) hangang_die "Invalid backend lock in ${lock_file}." ;;
    esac
}

latest_probe_path()
{
    local pointer="${SUITE_ROOT}/site_probes/LATEST_SITE_PROBE"
    [[ -f "${pointer}" ]] || return 1
    local path
    path="$(sed -n '1p' "${pointer}")"
    [[ -f "${path}" ]] || return 1
    printf '%s\n' "${path}"
}

copy_immutable_metadata()
{
    local source="$1" target="$2" label="$3"
    if [[ -f "${target}" ]]; then
        cmp -s "${source}" "${target}" || {
            hangang_die "${label} changed inside an existing sweep: ${target}"
            return 1
        }
        return 0
    fi
    cp "${source}" "${target}"
}

copy_setup_metadata()
{
    local destination="$1" probe
    mkdir -p "${destination}"
    if probe="$(latest_probe_path)"; then
        copy_immutable_metadata "${probe}" "${destination}/site_probe.txt" "site probe"
    else
        if [[ ! -f "${destination}/site_probe.txt" ]]; then
            printf 'NOT_RUN_NO_HANGANG_ACCESS\n' > "${destination}/site_probe.txt"
        fi
    fi
    if [[ -f "${SUITE_ROOT}/build_manifest.txt" ]]; then
        copy_immutable_metadata "${SUITE_ROOT}/build_manifest.txt" \
            "${destination}/build_manifest.txt" "build manifest"
    else
        if [[ ! -f "${destination}/build_manifest.txt" ]]; then
            printf 'NOT_RUN_NO_HANGANG_ACCESS\n' > "${destination}/build_manifest.txt"
        fi
    fi
    if [[ -f "${SUITE_ROOT}/BACKEND_LOCKED.txt" ]]; then
        copy_immutable_metadata "${SUITE_ROOT}/BACKEND_LOCKED.txt" \
            "${destination}/BACKEND_LOCKED.txt" "backend lock"
    fi
}
