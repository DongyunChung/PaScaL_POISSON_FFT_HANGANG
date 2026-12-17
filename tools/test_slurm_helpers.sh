#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SUITE_ROOT="$ROOT"
# Avoid site discovery; test argument construction only.
export HANGANG_ACCOUNT=testacct
export HANGANG_PARTITION=gpu
export HANGANG_QOS=normal
export HANGANG_COMMENT=inhouse
export HANGANG_GPU_TYPE_CONSTRAINT=""
export HANGANG_GPUS_PER_NODE=4
export HANGANG_CPUS_PER_TASK=8
export HANGANG_PARTIAL_GPU_ALLOC=1
export HANGANG_EXCLUSIVE=0
export HANGANG_GPU_REQUEST_STYLE=gres
source "$ROOT/tools/common.sh"
args=()
append_site_sbatch_args args
append_resource_sbatch_args args 1 00:10:00
printf '%s\n' "${args[@]}" | grep -Fx -- '--account=testacct' >/dev/null
printf '%s\n' "${args[@]}" | grep -Fx -- '--partition=gpu' >/dev/null
printf '%s\n' "${args[@]}" | grep -Fx -- '--comment=inhouse' >/dev/null
printf '%s\n' "${args[@]}" | grep -Fx -- '--qos=normal' >/dev/null
printf '%s\n' "${args[@]}" | grep -Fx -- '--nodes=1' >/dev/null
printf '%s\n' "${args[@]}" | grep -Fx -- '--ntasks=1' >/dev/null
printf '%s\n' "${args[@]}" | grep -Fx -- '--gres=gpu:1' >/dev/null
if printf '%s\n' "${args[@]}" | grep -Fx -- '--exclusive' >/dev/null; then
  echo '[FAIL] --exclusive present while HANGANG_EXCLUSIVE=0' >&2
  exit 1
fi
echo '[PASS] Slurm helper functions are safe under set -e with empty constraint and exclusive=0.'
