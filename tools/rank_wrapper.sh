#!/bin/bash
set -euo pipefail

if [[ "${HANGANG_GPU_BIND_MODE_RESOLVED:-native}" == fallback ]]; then
    local_rank="${SLURM_LOCALID:-${MPI_LOCALRANKID:-${OMPI_COMM_WORLD_LOCAL_RANK:-}}}"
    [[ "${local_rank}" =~ ^[0-9]+$ ]] || {
        echo '[ERROR] Cannot determine node-local rank for fallback GPU binding.' >&2
        exit 7201
    }
    gpus_per_node="${HANGANG_GPUS_PER_NODE:-4}"
    (( local_rank < gpus_per_node )) || {
        echo "[ERROR] local_rank=${local_rank} exceeds GPUs/node=${gpus_per_node}." >&2
        exit 7202
    }

    # Preserve scheduler-assigned IDs (including GPU UUIDs and nonzero device
    # indices).  If Slurm exposes a list to every task, select this task's
    # element; if it already exposes one GPU per task, keep that assignment.
    current_visible="${CUDA_VISIBLE_DEVICES:-}"
    if [[ -n "${current_visible}" ]]; then
        IFS=',' read -r -a visible_ids <<< "${current_visible}"
        if (( ${#visible_ids[@]} == 1 )); then
            assigned_gpu="${visible_ids[0]}"
        elif (( local_rank < ${#visible_ids[@]} )); then
            assigned_gpu="${visible_ids[local_rank]}"
        else
            echo "[ERROR] local_rank=${local_rank} exceeds scheduler GPU list '${current_visible}'." >&2
            exit 7203
        fi
    else
        assigned_gpu="${local_rank}"
    fi
    export CUDA_VISIBLE_DEVICES="${assigned_gpu}"
fi

exec "$@"
