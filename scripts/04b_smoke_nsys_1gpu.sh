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
SMOKE_ID="${SMOKE_ID:-smoke_nsys_$(date -u +%Y%m%dT%H%M%SZ)}"
LOG_DIR="$ROOT/slurm_logs_hangang/$SMOKE_ID"
mkdir -p "$LOG_DIR"
args=(--parsable --job-name=hg_smoke_nsys --output="$LOG_DIR/nsys_%j.log" --error="$LOG_DIR/nsys_%j.log")
append_site_sbatch_args args
append_resource_sbatch_args args 1 "$HANGANG_WALLTIME_SMALL"
args+=(--export="ALL,SUITE_ROOT=$ROOT,SMOKE_ID=$SMOKE_ID,PROFILE_SMOKE_PROBLEM=$PROFILE_SMOKE_PROBLEM,BACKEND=$BACKEND,PROFILE_TOOL=nsys")
echo "[SUBMITTING] NSYS smoke problem=$PROFILE_SMOKE_PROBLEM NP=1 backend=$BACKEND"
jobid="$(sbatch "${args[@]}" "$ROOT/slurm/run_profiler_smoke_1gpu.slurm")"
jobid="${jobid%%;*}"
echo "[SUBMITTED] job_id=$jobid"
echo "[LOG] $LOG_DIR/nsys_${jobid}.log"
echo "[RESULT] $ROOT/profiler_smoke_hangang/$SMOKE_ID/nsys"
