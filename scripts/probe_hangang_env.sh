#!/bin/bash
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
OUTPUT="${ROOT}/site_probes/site_probe_${TIMESTAMP}.txt"
if [[ "${1:-}" == --output ]]; then
    [[ -n "${2:-}" ]] || { echo "[ERROR] --output requires a path." >&2; exit 2; }
    OUTPUT="$2"
fi
mkdir -p "$(dirname "${OUTPUT}")"

run_probe()
{

run_optional()
{
    local label="$1"
    shift
    printf '\n[%s]\n' "${label}"
    "$@" || printf '[NOT_AVAILABLE] %s\n' "${label}"
}

command_version()
{
    local name="$1" path
    printf '\n[command:%s]\n' "${name}"
    path="$(command -v "${name}" 2>/dev/null || true)"
    if [[ -z "${path}" ]]; then
        printf 'NOT_FOUND\n'
        return
    fi
    printf 'path=%s\n' "${path}"
    "${path}" --version 2>&1 | head -n 5 || true
}

printf 'HANGANG_SITE_PROBE_VERSION=1\n'
printf 'timestamp_utc=%s\n' "${TIMESTAMP}"
printf 'host=%s\n' "$(hostname)"
printf 'pwd=%s\n' "$(pwd)"
printf 'slurm_job_id=%s\n' "${SLURM_JOB_ID:-NOT_IN_ALLOCATION}"

run_optional uname uname -a
run_optional uname_m uname -m
run_optional lscpu lscpu

if command -v module >/dev/null 2>&1; then
    printf '\n[module_list]\n'
    module list 2>&1 || true
    printf '\n[module_candidates]\n'
    module -t avail 2>&1 | grep -iE 'PrgEnv|nvidia|nvhpc|cuda|cudatoolkit|cray-mpich|craype-accel|nccl|nvshmem|cmake' | head -n 300 || true
    if command -v modulecmd >/dev/null 2>&1; then
        printf '\n[module_spider_candidates]\n'
        module spider 2>&1 | grep -iE 'PrgEnv|nvidia|nvhpc|cuda|cudatoolkit|cray-mpich|craype-accel|nccl|nvshmem|cmake' | head -n 300 || true
    fi
else
    printf '\n[module]\nNOT_FOUND\n'
fi

for name in nvfortran nvc++ nvcc ftn CC cc mpif90 mpifort mpirun srun sbatch cmake; do
    command_version "${name}"
done

run_optional nvidia_smi nvidia-smi
run_optional nvidia_smi_list nvidia-smi -L
run_optional nvidia_smi_topology nvidia-smi topo -m
run_optional nvidia_smi_query nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,compute_cap,memory.total,memory.free --format=csv,noheader
run_optional sinfo sinfo
run_optional scontrol_config scontrol show config
run_optional scontrol_partition scontrol show partition
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    run_optional scontrol_job scontrol show job "${SLURM_JOB_ID}"
fi

arch="$(uname -m 2>/dev/null || true)"
gpu_query="$(nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader,nounits 2>/dev/null || true)"
visible_gpu_count="$(nvidia-smi -L 2>/dev/null | awk 'NF {n++} END {print n+0}')"

# A one-GPU probe allocation may expose only one device through the Slurm
# cgroup, so nvidia-smi visibility is not a reliable GPUs-per-node value.
# Prefer the node's configured generic GPU TRES from scontrol and leave the
# value unknown if the scheduler does not publish it.
node_record=""
node_gpu_count=""
if command -v scontrol >/dev/null 2>&1; then
    node_record="$(scontrol show node "$(hostname -s)" -o 2>/dev/null || true)"
    if [[ -z "${node_record}" ]]; then
        node_record="$(scontrol show node "$(hostname)" -o 2>/dev/null || true)"
    fi
    node_gpu_count="$(awk '
        {
            for (i = 1; i <= NF; ++i) {
                if ($i ~ /^CfgTRES=/) {
                    sub(/^CfgTRES=/, "", $i)
                    count = split($i, item, ",")
                    for (j = 1; j <= count; ++j) {
                        if (item[j] ~ /^gres\/gpu=[0-9]+$/) {
                            split(item[j], value, "=")
                            print value[2]
                            found = 1
                            exit
                        }
                    }
                }
                if ($i ~ /^Gres=/) {
                    gres = $i
                    sub(/^Gres=/, "", gres)
                }
            }
        }
        END {
            if (!found && gres != "") {
                count = split(gres, item, ",")
                total = 0
                for (j = 1; j <= count; ++j) {
                    if (item[j] ~ /^gpu:/) {
                        sub(/\(.*/, "", item[j])
                        fields = split(item[j], value, ":")
                        if (value[fields] ~ /^[0-9]+$/) total += value[fields]
                    }
                }
                if (total > 0) print total
            }
        }
    ' <<< "${node_record}")"
fi

printf '\n[acceptance]\n'
if [[ "${arch}" == aarch64 || "${arch}" == arm64 ]]; then
    printf '[PASS] aarch64/Grace environment identified\n'
else
    printf '[FAIL] expected aarch64/arm64, detected %s\n' "${arch:-unknown}"
fi

if grep -qiE 'GH200|Grace Hopper' <<< "${gpu_query}"; then
    printf '[PASS] GH200 identified\n'
else
    printf '[NOT_RUN_OR_FAIL] GH200 not visible in this shell\n'
fi

if awk -F',' '{gsub(/[[:space:]]/,"",$2); if ($2 == "9.0") ok=1} END {exit !ok}' <<< "${gpu_query}"; then
    printf '[PASS] compute capability 9.0\n'
else
    printf '[NOT_RUN_OR_FAIL] compute capability 9.0 not observed\n'
fi

if awk -F',' '{gsub(/[^0-9.]/,"",$3); if (($3+0) >= 80000) ok=1} END {exit !ok}' <<< "${gpu_query}"; then
    printf '[PASS] expected HBM visible\n'
else
    printf '[NOT_RUN_OR_FAIL] expected GH200 HBM capacity not observed\n'
fi
printf '[INFO] visible_gpus_in_probe_allocation=%s\n' "${visible_gpu_count}"
printf '[INFO] detected_gpus_per_node=%s\n' "${node_gpu_count:-UNKNOWN}"
printf '[INFO] report=%s\n' "${OUTPUT}"
}

# Keep the report complete before a caller checks its acceptance markers.
run_probe 2>&1 | tee "${OUTPUT}"
