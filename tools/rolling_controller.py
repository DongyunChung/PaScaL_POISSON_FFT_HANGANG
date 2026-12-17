#!/usr/bin/env python3
"""Resource-aware Slurm controller for paired Hangang benchmark cases."""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


TERMINAL_OK = {"COMPLETED"}
ACTIVE_STATES = {
    "PENDING",
    "RUNNING",
    "RUNNING_OR_PENDING",
    "CONFIGURING",
    "COMPLETING",
    "RESIZING",
}
QOS_RETRY = re.compile(
    r"QOSMaxSubmitJobPerUserLimit|Job violates accounting/QOS policy|AssocMaxSubmitJobLimit|Socket timed out",
    re.I,
)


@dataclasses.dataclass
class Case:
    problem: str
    np: int

    @property
    def key(self) -> str:
        return f"{self.problem}/np{self.np}"


@dataclasses.dataclass
class Job:
    case: Case
    job_id: str
    nodes: int
    tasks_per_node: int
    allocated_gpus: int
    state: str
    submitted_utc: str
    outcome: str = ""


class ControllerError(RuntimeError):
    pass


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def run(command: list[str], check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=check)


def positive(name: str, value: int) -> int:
    if value < 1:
        raise ControllerError(f"{name} must be positive; got {value}")
    return value


def resources(np: int, gpus_per_node: int, partial: bool) -> tuple[int, int, int, int]:
    if np <= gpus_per_node:
        nodes = 1
        tasks_per_node = np
        request_per_node = np if partial else gpus_per_node
    else:
        if np % gpus_per_node:
            raise ControllerError(f"NP={np} is not divisible by GPUs/node={gpus_per_node}")
        nodes = np // gpus_per_node
        tasks_per_node = gpus_per_node
        request_per_node = gpus_per_node
    return nodes, tasks_per_node, request_per_node, nodes * request_per_node


def gpu_request_style() -> str:
    configured = os.environ.get("HANGANG_GPU_REQUEST_STYLE", "auto")
    if configured in {"gpus-per-node", "gres"}:
        return configured
    if configured != "auto":
        raise ControllerError("HANGANG_GPU_REQUEST_STYLE must be auto, gpus-per-node, or gres")
    help_text = run(["sbatch", "--help"]).stdout
    return "gpus-per-node" if "--gpus-per-node" in help_text else "gres"


def active_user_jobs(user: str) -> int:
    result = run(["squeue", "-h", "-u", user, "-o", "%A"])
    if result.returncode:
        raise ControllerError(f"squeue failed while enforcing the job limit: {result.stdout.strip()}")
    return len({line.strip() for line in result.stdout.splitlines() if line.strip()})


def job_active(job_id: str) -> bool:
    result = run(["squeue", "-h", "-j", job_id, "-o", "%T"])
    return result.returncode == 0 and bool(result.stdout.strip())


def final_state(job_id: str) -> str:
    state = "UNKNOWN"
    for _ in range(30):
        result = run(["sacct", "-n", "-X", "-P", "-j", job_id, "--format=State"])
        if result.returncode == 0:
            lines = [line.split("|", 1)[0].strip() for line in result.stdout.splitlines() if line.strip()]
            if lines:
                state = lines[0].split("+", 1)[0]
        if state not in ACTIVE_STATES | {"UNKNOWN", ""}:
            return state
        time.sleep(2)
    return state or "UNKNOWN"


def marker_outcome(result_root: Path, case: Case) -> str:
    directory = result_root / case.problem / f"np{case.np}"
    if (directory / "CASE_COMPLETED").is_file():
        return "COMPLETED"
    if (directory / "CASE_NOT_FIT").is_file():
        return "NOT_FIT"
    return ""


def capture_sacct(result_root: Path, job: Job) -> None:
    directory = result_root / job.case.problem / f"np{job.case.np}"
    directory.mkdir(parents=True, exist_ok=True)
    report = run(
        [
            "sacct",
            "-j",
            job.job_id,
            "-P",
            "--format=JobID,JobName,State,ExitCode,Elapsed,AllocNodes,AllocTRES,NodeList",
        ]
    )
    (directory / "sacct.txt").write_text(report.stdout, encoding="utf-8")


def save_state(path: Path, jobs: list[Job], pending: list[Case]) -> None:
    payload = {
        "updated_utc": now(),
        "jobs": [
            {
                **dataclasses.asdict(job),
                "case": dataclasses.asdict(job.case),
            }
            for job in jobs
        ],
        "pending": [dataclasses.asdict(case) for case in pending],
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def submit_job(
    root: Path,
    result_root: Path,
    log_root: Path,
    sweep_id: str,
    backend: str,
    case: Case,
    gpus_per_node: int,
    partial: bool,
    style: str,
) -> Job:
    nodes, tasks_per_node, request_per_node, allocated_gpus = resources(
        case.np, gpus_per_node, partial
    )
    walltime = (
        os.environ.get("HANGANG_WALLTIME_SMALL", "01:00:00")
        if case.np <= 64
        else os.environ.get("HANGANG_WALLTIME_LARGE", "04:00:00")
    )
    job_name = f"hg_{case.problem}_n{case.np}"
    log_root.mkdir(parents=True, exist_ok=True)
    command = [
        "sbatch",
        "--parsable",
        f"--job-name={job_name}",
        f"--account={os.environ['HANGANG_ACCOUNT']}",
        f"--partition={os.environ['HANGANG_PARTITION']}",
        f"--comment={os.environ.get('HANGANG_COMMENT', 'inhouse')}",
        f"--nodes={nodes}",
        f"--ntasks={case.np}",
        f"--ntasks-per-node={tasks_per_node}",
        f"--cpus-per-task={os.environ.get('HANGANG_CPUS_PER_TASK', '8')}",
        f"--time={walltime}",
        f"--output={log_root}/{job_name}_%j.log",
        f"--error={log_root}/{job_name}_%j.log",
    ]
    if style == "gpus-per-node":
        command.append(f"--gpus-per-node={request_per_node}")
    else:
        command.append(f"--gres=gpu:{request_per_node}")
    if os.environ.get("HANGANG_QOS"):
        command.append(f"--qos={os.environ['HANGANG_QOS']}")
    if os.environ.get("HANGANG_GPU_TYPE_CONSTRAINT"):
        command.append(f"--constraint={os.environ['HANGANG_GPU_TYPE_CONSTRAINT']}")
    if os.environ.get("HANGANG_EXCLUSIVE", "1") == "1":
        command.append("--exclusive")

    exports = {
        "SUITE_ROOT": str(root),
        "SWEEP_ID": sweep_id,
        "PROBLEM": case.problem,
        "NP": str(case.np),
        "BACKEND": backend,
        "RUN_MODE": "full",
        "EXPECTED_NODES": str(nodes),
        "EXPECTED_TASKS_PER_NODE": str(tasks_per_node),
        "CANS_WARMUP": os.environ.get("CANS_WARMUP", "5"),
        "CANS_ITERS": os.environ.get("CANS_ITERS", "20"),
        "POISSON_WARMUP": os.environ.get("POISSON_WARMUP", "5"),
        "POISSON_ITERS": os.environ.get("POISSON_ITERS", "20"),
        "COMPARE_PERF_REPEATS": os.environ.get("COMPARE_PERF_REPEATS", "3"),
    }
    export_text = ",".join(f"{key}={value}" for key, value in exports.items())
    command.append(f"--export=ALL,{export_text}")
    command.extend([str(root / "slurm/run_paired_case.slurm"), case.problem, str(case.np)])

    result = run(command)
    if result.returncode:
        raise ControllerError(f"sbatch failed: {result.stdout.strip()}")
    job_id = result.stdout.strip().split(";", 1)[0]
    if not job_id.isdigit():
        raise ControllerError(f"unexpected sbatch response: {result.stdout.strip()}")
    return Job(
        case=case,
        job_id=job_id,
        nodes=nodes,
        tasks_per_node=tasks_per_node,
        allocated_gpus=allocated_gpus,
        state="SUBMITTED",
        submitted_utc=now(),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-root", required=True, type=Path)
    parser.add_argument("--sweep-id", required=True)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--phase", choices=("strong", "weak", "mixed"), required=True)
    parser.add_argument("--problems", nargs="+")
    parser.add_argument("--mpi-sizes", nargs="+", type=int)
    parser.add_argument(
        "--cases",
        nargs="+",
        help="Explicit problem:NP pairs. When supplied, --problems/--mpi-sizes are ignored.",
    )
    parser.add_argument("--max-active-jobs", type=int, required=True)
    parser.add_argument("--max-active-gpus", type=int, required=True)
    parser.add_argument("--poll-seconds", type=int, required=True)
    parser.add_argument("--stop-on-failure", choices=(0, 1), type=int, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.suite_root.resolve()
    result_root = root / "results_hangang" / args.sweep_id
    log_root = root / "slurm_logs_hangang" / args.sweep_id
    result_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    result_lock = result_root / "BACKEND_LOCKED.txt"
    if not result_lock.is_file():
        raise ControllerError(f"sweep backend lock is missing: {result_lock}")
    locked_backend = ""
    for line in result_lock.read_text(encoding="utf-8").splitlines():
        if line.startswith("backend="):
            locked_backend = line.split("=", 1)[1]
            break
    if locked_backend != args.backend:
        raise ControllerError(
            f"sweep backend lock mismatch: file={locked_backend!r}, requested={args.backend!r}"
        )
    global_lock_path = root / "results_hangang/.production_controller.lock"
    lock_handle = global_lock_path.open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise ControllerError("another Hangang production controller is active") from exc

    max_jobs = positive("max-active-jobs", args.max_active_jobs)
    max_gpus = positive("max-active-gpus", args.max_active_gpus)
    if max_gpus > 256:
        raise ControllerError("MAX_ACTIVE_GPUS > 256 is not permitted in this package")
    poll_seconds = positive("poll-seconds", args.poll_seconds)
    gpus_per_node = positive(
        "HANGANG_GPUS_PER_NODE", int(os.environ.get("HANGANG_GPUS_PER_NODE", "4"))
    )
    partial = os.environ.get("HANGANG_PARTIAL_GPU_ALLOC", "1") == "1"
    large_threshold = int(os.environ.get("LARGE_JOB_GPU_THRESHOLD", "1024"))
    style = gpu_request_style()
    user = os.environ.get("USER") or run(["id", "-un"], check=True).stdout.strip()

    if args.cases:
        requested = []
        seen: set[tuple[str, int]] = set()
        for token in args.cases:
            if ":" not in token:
                raise ControllerError(f"invalid --cases token {token!r}; expected problem:NP")
            problem, np_text = token.rsplit(":", 1)
            try:
                np = int(np_text)
            except ValueError as exc:
                raise ControllerError(f"invalid NP in --cases token {token!r}") from exc
            positive("case NP", np)
            if np > 256:
                raise ControllerError(f"case NP={np} exceeds this package's 256-GPU ceiling")
            key = (problem, np)
            if key in seen:
                continue
            seen.add(key)
            requested.append(Case(problem, np))
    else:
        if not args.problems or not args.mpi_sizes:
            raise ControllerError("provide either --cases or both --problems and --mpi-sizes")
        requested = [Case(problem, np) for problem in args.problems for np in args.mpi_sizes]
    if any(case.np > 256 for case in requested):
        raise ControllerError("NP256 package refuses any run with NP > 256")
    pending = [case for case in requested if not marker_outcome(result_root, case)]
    skipped = len(requested) - len(pending)
    if skipped:
        log(f"Skipping {skipped} cases that already have terminal markers.")
    for case in pending:
        _, _, _, allocated = resources(case.np, gpus_per_node, partial)
        if allocated > max_gpus:
            raise ControllerError(
                f"{case.key} allocates {allocated} GPUs, above MAX_ACTIVE_GPUS={max_gpus}"
            )
    jobs: list[Job] = []
    failures: list[str] = []
    state_path = result_root / "rolling_state.json"
    phase_status_path = result_root / f"{args.phase.upper()}_SWEEP_STATUS"
    phase_status_path.write_text(f"RUNNING\nstarted_utc={now()}\n", encoding="utf-8")
    log(
        f"Sweep={args.sweep_id}; cases={len(pending)}; max_jobs={max_jobs}; "
        f"max_gpus={max_gpus}; backend={args.backend}"
    )

    while pending or any(job.state in ACTIVE_STATES | {"SUBMITTED"} for job in jobs):
        active: list[Job] = []
        for job in jobs:
            if job.state not in ACTIVE_STATES | {"SUBMITTED"}:
                continue
            if job_active(job.job_id):
                job.state = "RUNNING_OR_PENDING"
                active.append(job)
                continue
            scheduler_state = final_state(job.job_id)
            outcome = marker_outcome(result_root, job.case)
            capture_sacct(result_root, job)
            if scheduler_state in TERMINAL_OK and outcome in {"COMPLETED", "NOT_FIT"}:
                job.state = scheduler_state
                job.outcome = outcome
                log(f"Finished {job.case.key}: job={job.job_id}, outcome={outcome}")
            else:
                job.state = scheduler_state
                job.outcome = outcome or "FAILED_MISSING_MARKER"
                failures.append(f"{job.case.key}: state={scheduler_state}, outcome={job.outcome}")
                log(f"[ERROR] {failures[-1]}")

        if failures and args.stop_on_failure:
            pending.clear()

        tracked_jobs = [job for job in jobs if job.state in ACTIVE_STATES | {"SUBMITTED", "RUNNING_OR_PENDING"}]
        tracked_gpus = sum(job.allocated_gpus for job in tracked_jobs)
        tracked_large = sum(job.allocated_gpus >= large_threshold for job in tracked_jobs)
        user_jobs = active_user_jobs(user)

        while pending and len(tracked_jobs) < max_jobs and user_jobs < max_jobs:
            case = pending[0]
            _, _, _, requested = resources(case.np, gpus_per_node, partial)
            if tracked_gpus + requested > max_gpus:
                break
            if requested >= large_threshold and tracked_large >= 1:
                break
            try:
                job = submit_job(
                    root,
                    result_root,
                    log_root,
                    args.sweep_id,
                    args.backend,
                    case,
                    gpus_per_node,
                    partial,
                    style,
                )
            except ControllerError as exc:
                if QOS_RETRY.search(str(exc)):
                    log(f"Submission limit reached; retrying after {poll_seconds}s.")
                    break
                raise
            pending.pop(0)
            jobs.append(job)
            tracked_jobs.append(job)
            tracked_gpus += job.allocated_gpus
            tracked_large += int(job.allocated_gpus >= large_threshold)
            user_jobs += 1
            log(
                f"Submitted {case.key}: job={job.job_id}, nodes={job.nodes}, "
                f"allocated_gpus={job.allocated_gpus}"
            )

        save_state(state_path, jobs, pending)
        if not pending and not tracked_jobs:
            break
        log(
            f"Pool: tracked_jobs={len(tracked_jobs)}, tracked_gpus={tracked_gpus}, "
            f"pending_cases={len(pending)}, total_user_jobs={user_jobs}"
        )
        time.sleep(poll_seconds)

    save_state(state_path, jobs, pending)
    if failures:
        (result_root / "SWEEP_FAILED.txt").write_text("\n".join(failures) + "\n", encoding="utf-8")
        phase_status_path.write_text(
            f"FAIL\nfinished_utc={now()}\n", encoding="utf-8"
        )
        return 4

    summary = run(
        [sys.executable, str(root / "tools/summarize_hangang.py"), "--root", str(root), "--sweep-id", args.sweep_id]
    )
    print(summary.stdout, end="")
    if summary.returncode:
        phase_status_path.write_text(
            f"FAIL\nreason=summary\nfinished_utc={now()}\n", encoding="utf-8"
        )
        return summary.returncode
    (result_root / "SWEEP_COMPLETED").write_text("PASS\n", encoding="utf-8")
    phase_status_path.write_text(
        f"PASS\nfinished_utc={now()}\n", encoding="utf-8"
    )
    log(f"[PASS] Sweep complete: {result_root}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ControllerError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        raise SystemExit(2)
