#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export SUITE_ROOT="$ROOT"
source "$ROOT/tools/common.sh"
[[ -f "$ROOT/BUILD_COMPLETED" ]] || hangang_die "Build is incomplete; run make from the package root."
command -v sbatch >/dev/null 2>&1 || hangang_die "Slurm sbatch is unavailable."
resolve_submission_site
BACKEND="${BACKEND:-mpi_a2a}"
PROFILE_SMOKE_PROBLEM="${PROFILE_SMOKE_PROBLEM:-weak256}"
SMOKE_ID="${SMOKE_ID:-smoke_ncu_hotspot_$(date -u +%Y%m%dT%H%M%SZ)}"
LOG_DIR="$ROOT/slurm_logs_hangang/$SMOKE_ID"
mkdir -p "$LOG_DIR"
args=(--parsable --job-name=hg_smoke_ncu_hot --output="$LOG_DIR/ncu_hotspot_%j.log" --error="$LOG_DIR/ncu_hotspot_%j.log")
append_site_sbatch_args args
append_resource_sbatch_args args 1 "$HANGANG_WALLTIME_LARGE"
args+=(--export="ALL,SUITE_ROOT=$ROOT,SMOKE_ID=$SMOKE_ID,PROFILE_SMOKE_PROBLEM=$PROFILE_SMOKE_PROBLEM,BACKEND=$BACKEND,PROFILE_TOOL=ncu_hotspot,NCU_HOTSPOT_LAUNCH_COUNT=${NCU_HOTSPOT_LAUNCH_COUNT:-12}")
echo "[SUBMITTING] NCU hotspot smoke problem=$PROFILE_SMOKE_PROBLEM NP=1 backend=$BACKEND launch_count=${NCU_HOTSPOT_LAUNCH_COUNT:-12}"
jobid="$(sbatch "${args[@]}" "$ROOT/slurm/run_profiler_smoke_1gpu.slurm")"
jobid="${jobid%%;*}"
echo "[SUBMITTED] job_id=$jobid"
echo "[LOG] $LOG_DIR/ncu_hotspot_${jobid}.log"
echo "[RESULT] $ROOT/profiler_smoke_hangang/$SMOKE_ID/ncu_hotspot"
