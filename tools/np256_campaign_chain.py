#!/usr/bin/env python3
"""One-command Slurm chain: probe -> bake-off -> smoke -> strong -> weak.

Each completed GPU job submits only its successor with afterok dependency.
No long-lived supervisory GPU allocation or login-node nohup controller.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import os
from pathlib import Path
import re
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "slurm/np256_campaign.sbatch"
BACKENDS = ("mpi_a2a", "mpi_p2p_pl", "nccl_pl")
BAKEOFF_NPS = (4, 64, 256)
STRONG = tuple(
    (problem, np)
    for problem, counts in (
        ("strong256", (1, 2, 4, 8, 16, 32, 64, 128, 256)),
        ("strong512", (1, 2, 4, 8, 16, 32, 64, 128, 256)),
        ("strong1024", (2, 4, 8, 16, 32, 64, 128, 256)),
        ("strong2048", (16, 32, 64, 128, 256)),
    )
    for np in counts
)
WEAK = tuple(
    (problem, np)
    for problem, counts in (
        ("weak128", (1, 4, 16, 64, 256)),
        ("weak192", (1, 4, 16, 64, 256)),
        ("weak256", (1, 4, 16, 64, 256)),
        ("weak512", (1, 4, 16, 64)),
    )
    for np in counts
)
STAGES = (
    [("probe", "GH200", 1)]
    + [("bakeoff", "strong512", np) for np in BAKEOFF_NPS]
    + [("smoke", "strong512", 4)]
    + [("strong", problem, np) for problem, np in STRONG]
    + [("weak", problem, np) for problem, np in WEAK]
)
assert len(STRONG) == 31 and len(WEAK) == 19 and len(STAGES) == 55


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def report(message: str) -> None:
    print(f"[{stamp()}] {message}", flush=True)


def run(command: list[str], *, env: dict[str, str] | None = None) -> None:
    report("RUN: " + " ".join(command))
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def required_file(path: Path, expected_first_line: str) -> None:
    if not path.is_file():
        raise RuntimeError(f"Missing file: {path}")
    first_line = path.read_text(encoding="utf-8").splitlines()[0].strip()
    if first_line != expected_first_line:
        raise RuntimeError(f"Expected {expected_first_line!r} in {path}, got {first_line!r}")


def phase_root(campaign_id: str, phase: str) -> Path:
    return ROOT / "results_hangang" / f"{campaign_id}_{phase}"


def resources(np: int) -> tuple[int, int, int]:
    if np < 1 or np > 256:
        raise RuntimeError(f"NP out of range: {np}")
    gpn = int(os.environ.get("HANGANG_GPUS_PER_NODE", "4"))
    if gpn != 4:
        raise RuntimeError("Expected exactly 4 GH200 GPUs per node; inspect site configuration")
    if np <= gpn:
        gpus = np if os.environ.get("HANGANG_PARTIAL_GPU_ALLOC", "1") == "1" else gpn
        return 1, np, gpus
    if np % gpn:
        raise RuntimeError(f"NP={np} is not divisible by 4")
    return np // gpn, gpn, gpn


def setup_phase(campaign_id: str, phase: str, backend: str) -> Path:
    root = phase_root(campaign_id, phase)
    root.mkdir(parents=True, exist_ok=True)
    lock_src = ROOT / "BACKEND_LOCKED.txt"
    lock_dst = root / "BACKEND_LOCKED.txt"
    if lock_dst.exists():
        if lock_dst.read_bytes() != lock_src.read_bytes():
            raise RuntimeError(f"Backend lock changed during {phase}: {lock_dst}")
    else:
        lock_dst.write_bytes(lock_src.read_bytes())
    # Preserve provenance alongside every strong/weak result group.
    for source, dest in (
        (ROOT / "build_manifest.txt", root / "build_manifest.txt"),
        (ROOT / "PREFLIGHT_ACCEPTANCE.txt", root / "PREFLIGHT_ACCEPTANCE.txt"),
    ):
        if source.is_file() and not dest.is_file():
            shutil.copy2(source, dest)
    manifest = root / f"submission_manifest_{phase}.txt"
    if not manifest.exists():
        tokens = STRONG if phase == "strong" else WEAK
        manifest.write_text(
            f"campaign={campaign_id}\nphase={phase}\nbackend={backend}\n"
            + "\n".join(f"case={p}:{np}" for p, np in tokens)
            + "\nwarmup=5\ntimed_solves=20\nrepeats=3\n"
            + "representative=median_of_three_rankmax_steady_state_averages\n",
            encoding="utf-8",
        )
    return root


def backend() -> str:
    lock = ROOT / "BACKEND_LOCKED.txt"
    if not lock.is_file():
        raise RuntimeError("BACKEND_LOCKED.txt was not generated")
    match = re.search(r"^backend=(\S+)$", lock.read_text(), flags=re.M)
    if not match or match.group(1) not in BACKENDS:
        raise RuntimeError(f"Invalid backend lock: {lock}")
    return match.group(1)


def validate_phase_results(root: Path, phase: str) -> None:
    expected = STRONG if phase == "strong" else WEAK
    for problem, np in expected:
        case = root / problem / f"np{np}"
        if not ((case / "CASE_COMPLETED").is_file() or (case / "CASE_NOT_FIT").is_file()):
            raise RuntimeError(f"Missing terminal marker: {case}")
    run([
        sys.executable, str(ROOT / "tools/summarize_hangang.py"),
        "--root", str(ROOT), "--sweep-id", root.name,
    ])
    # Validate the produced summaries, not merely summarize_hangang.py's exit code.
    for problem in sorted({name for name, _ in expected}):
        path = root / f"summary_{problem}.csv"
        if not path.exists():
            raise RuntimeError(f"Missing summary: {path}")
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        actual = {int(row["NP"]): row["validation"] for row in rows}
        for name, np in expected:
            if name != problem:
                continue
            if actual.get(np) not in ("PASS", "NOT_FIT"):
                raise RuntimeError(f"Invalid or missing summary row: {problem} NP{np}: {actual.get(np)}")
    (root / "SWEEP_COMPLETED").write_text("PASS\n", encoding="utf-8")
    (root / f"{phase.upper()}_SWEEP_STATUS").write_text(
        f"PASS\nfinished_utc={stamp()}\n", encoding="utf-8"
    )
    report(f"[PASS] {phase.upper()} {len(expected)} cases: {root}")


def execute_stage(campaign_id: str, index: int) -> None:
    kind, problem, np = STAGES[index]
    e = dict(os.environ)
    e["SUITE_ROOT"] = str(ROOT)
    e["NP"] = str(np)
    nodes, tasks_per_node, _ = resources(np)
    e["EXPECTED_NODES"] = str(nodes)
    e["EXPECTED_TASKS_PER_NODE"] = str(tasks_per_node)
    if int(e.get("SLURM_NTASKS", "0")) != np or int(e.get("SLURM_NNODES", "0")) != nodes:
        raise RuntimeError(
            f"Slurm allocation mismatch at {kind} {problem} NP{np}: "
            f"NTASKS={e.get('SLURM_NTASKS')} NNODES={e.get('SLURM_NNODES')}, "
            f"expected tasks={np} nodes={nodes}"
        )
    report(f"START stage {index+1}/{len(STAGES)}: {kind} {problem} NP{np}")
    if kind == "probe":
        report_path = ROOT / "site_probes" / f"probe_{campaign_id}_compute.txt"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        e["HANGANG_PROBE_OUTPUT"] = str(report_path)
        run(["bash", str(ROOT / "slurm/probe_compute.slurm")], env=e)
        required_file(report_path.with_suffix(report_path.suffix + ".accepted"), "PASS")
        (ROOT / "site_probes/LATEST_SITE_PROBE").write_text(f"{report_path}\n")
        report("[PASS] GH200 probe accepted")
    elif kind == "bakeoff":
        bakeoff_id = f"{campaign_id}_bakeoff"
        e.update({
            "BAKEOFF_ID": bakeoff_id,
            "BAKEOFF_NP": str(np),
            "BAKEOFF_BACKENDS": ":".join(BACKENDS),
            "BAKEOFF_WARMUP": "2",
        })
        run(["bash", str(ROOT / "slurm/run_backend_bakeoff.slurm")], env=e)
        for candidate in BACKENDS:
            result = phase_root(campaign_id, "bakeoff") / "backend_bakeoff" / f"np{np}" / "backend" / candidate
            status = result / "BAKEOFF_STATUS"
            if not status.is_file():
                raise RuntimeError(f"No bakeoff record: {result}")
        if np == BAKEOFF_NPS[-1]:
            bakeoff_root = phase_root(campaign_id, "bakeoff") / "backend_bakeoff"
            run([
                sys.executable, str(ROOT / "tools/select_backend.py"),
                "--root", str(bakeoff_root),
                "--points", " ".join(map(str, BAKEOFF_NPS)),
                "--candidates", " ".join(BACKENDS),
                "--output", str(ROOT / "BACKEND_LOCKED.txt"),
            ], env=e)
            report(f"[PASS] Backend selected: {backend()}")
    elif kind == "smoke":
        bk = backend()
        e.update({
            "SWEEP_ID": f"{campaign_id}_smoke", "PROBLEM": problem,
            "BACKEND": bk, "RUN_MODE": "smoke", "COMPARE_PERF_REPEATS": "1",
            "CANS_WARMUP": "2", "CANS_ITERS": "3", "POISSON_DEBUG_WARMUP": "2",
            "POISSON_WARMUP": "2", "POISSON_ITERS": "3",
        })
        run(["bash", str(ROOT / "slurm/run_paired_case.slurm"), problem, str(np)], env=e)
        case_dir = phase_root(campaign_id, "smoke") / problem / f"np{np}"
        required_file(case_dir / "CASE_COMPLETED", "PASS")
        rank_map = (case_dir / "rank_gpu_map.txt").read_text(errors="replace")
        for marker in ("[PASS] 1 rank / 1 GPU mapping", "[PASS] CUDA-aware MPI device-buffer test"):
            if marker not in rank_map:
                raise RuntimeError(f"Missing {marker} in {case_dir}/rank_gpu_map.txt")
        acceptance = ROOT / "PREFLIGHT_ACCEPTANCE.txt"
        acceptance.write_text(
            f"status=PASS\ntimestamp_utc={stamp()}\n"
            f"smoke_result={case_dir}\nbackend={bk}\n"
            "[PASS] GH200 compute probe\n"
            "[PASS] 1 rank / 1 GPU mapping\n"
            "[PASS] CUDA-aware MPI device-buffer test\n"
            "[PASS] CaNS and PaScaL paired smoke validation\n",
            encoding="utf-8",
        )
        report("[PASS] Runtime acceptance")
    else:
        required_file(ROOT / "PREFLIGHT_ACCEPTANCE.txt", "status=PASS")
        bk = backend()
        sweep = phase_root(campaign_id, kind)
        setup_phase(campaign_id, kind, bk)
        case = sweep / problem / f"np{np}"
        if (case / "CASE_COMPLETED").is_file() or (case / "CASE_NOT_FIT").is_file():
            report(f"[SKIP] Terminal marker already exists for {case}")
        else:
            e.update({
                "SWEEP_ID": sweep.name, "PROBLEM": problem, "BACKEND": bk,
                "RUN_MODE": "full", "COMPARE_PERF_REPEATS": "3",
                "CANS_WARMUP": "5", "CANS_ITERS": "20",
                "POISSON_WARMUP": "5", "POISSON_ITERS": "20",
            })
            run(["bash", str(ROOT / "slurm/run_paired_case.slurm"), problem, str(np)], env=e)
        if not ((case / "CASE_COMPLETED").is_file() or (case / "CASE_NOT_FIT").is_file()):
            raise RuntimeError(f"Case did not produce a terminal marker: {case}")
        if kind == "strong" and index == 4 + len(STRONG):
            validate_phase_results(sweep, "strong")
        elif kind == "weak" and index == len(STAGES) - 1:
            validate_phase_results(sweep, "weak")


def submit_successor(campaign_id: str, index: int, current_job: str) -> str:
    kind, problem, np = STAGES[index]
    nodes, tpn, gpn = resources(np)
    e = os.environ
    site_partition = e.get("HANGANG_PARTITION") or e.get("SLURM_JOB_PARTITION") or "gpu"
    site_account = e.get("HANGANG_ACCOUNT") or e.get("SLURM_JOB_ACCOUNT")
    if not site_account:
        raise RuntimeError("Missing HANGANG_ACCOUNT and SLURM_JOB_ACCOUNT. Set the Slurm account.")
    log_dir = ROOT / "slurm_logs_hangang" / campaign_id
    log_dir.mkdir(parents=True, exist_ok=True)
    time_limit = e.get("HANGANG_WALLTIME_SMALL", "01:00:00") if np <= 64 else e.get("HANGANG_WALLTIME_LARGE", "04:00:00")
    # The .sbatch file itself has a --gres directive. Keep the same one-style
    # resource contract for every chain job, regardless of sbatch --help.
    style = e.get("HANGANG_GPU_REQUEST_STYLE", "auto")
    if style == "auto":
        style = "gres"
    command = [
        "sbatch", "--parsable", f"--dependency=afterok:{current_job}",
        f"--job-name=hg_{kind}_{np}",
        f"--account={site_account}", f"--partition={site_partition}",
        f"--nodes={nodes}", f"--ntasks={np}", f"--ntasks-per-node={tpn}",
        f"--cpus-per-task={e.get('HANGANG_CPUS_PER_TASK','8')}",
        f"--time={time_limit}",
        f"--output={log_dir}/{index:02d}_{kind}_{problem}_np{np}_%j.log",
        f"--error={log_dir}/{index:02d}_{kind}_{problem}_np{np}_%j.log",
    ]
    if style == "gpus-per-node":
        # Avoid mixing GRES in the batch file with a second GPU-specification style.
        # The top-level .sbatch file requests GPU through --gres; keep one style.
        raise RuntimeError("For this job-chain use HANGANG_GPU_REQUEST_STYLE=gres")
    if style != "gres":
        raise RuntimeError(f"Invalid GPU request style: {style}")
    command.append(f"--gres=gpu:{gpn}")
    if e.get("HANGANG_COMMENT"):
        command.append(f"--comment={e['HANGANG_COMMENT']}")
    if e.get("HANGANG_QOS"):
        command.append(f"--qos={e['HANGANG_QOS']}")
    if e.get("HANGANG_GPU_TYPE_CONSTRAINT"):
        command.append(f"--constraint={e['HANGANG_GPU_TYPE_CONSTRAINT']}")
    if e.get("HANGANG_EXCLUSIVE", "0") == "1":
        command.append("--exclusive")
    command.append(f"--export=ALL,NP256_CHAIN_ID={campaign_id},NP256_CHAIN_STEP={index}")
    command.append(str(SCRIPT))
    response = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if response.returncode:
        raise RuntimeError(
            f"Next-stage sbatch rejected (rc={response.returncode}): "
            f"stdout={response.stdout.strip()} stderr={response.stderr.strip()}"
        )
    job_id = response.stdout.strip().split(";", 1)[0]
    if not job_id.isdigit():
        raise RuntimeError(f"Unexpected Slurm job ID: {response.stdout!r}")
    report(f"[SUBMITTED] Next {kind} {problem} NP={np}: Slurm job={job_id} afterok:{current_job}")
    return job_id


def run_chain() -> None:
    current_job = os.environ.get("SLURM_JOB_ID", "")
    if not current_job.isdigit():
        raise RuntimeError("Must be started by sbatch (SLURM_JOB_ID missing)")
    index = int(os.environ.get("NP256_CHAIN_STEP", "0"))
    if index < 0 or index >= len(STAGES):
        raise RuntimeError(f"Invalid chain step {index}")
    campaign_id = os.environ.get("NP256_CHAIN_ID") or f"np256_{current_job}"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", campaign_id):
        raise RuntimeError(f"Invalid chain ID {campaign_id!r}")
    campaign_root = ROOT / "results_hangang" / campaign_id
    campaign_root.mkdir(parents=True, exist_ok=True)
    stage_list = campaign_root / "campaign_plan.json"
    if not stage_list.is_file():
        if index != 0:
            raise RuntimeError("Missing campaign_plan.json for continuation")
        required_file(ROOT / "BUILD_COMPLETED", "PASS")
        for name in ("cans_perf", "cans_profile", "pascal_perf", "pascal_profile", "gpu_mpi_preflight"):
            if not (ROOT / "_install/bin" / name).is_file():
                raise RuntimeError(f"Missing built binary: _install/bin/{name}")
        stage_list.write_text(json.dumps({
            "campaign_id": campaign_id, "created_utc": stamp(), "gpu_ceiling": 256,
            "strong_cases": len(STRONG), "weak_cases": len(WEAK),
            "stages": [dict(index=i, kind=s[0], problem=s[1], np=s[2]) for i, s in enumerate(STAGES)],
        }, indent=2) + "\n")
    current_status = campaign_root / "CAMPAIGN_STATUS"
    if index == 0:
        if (ROOT / "PREFLIGHT_ACCEPTANCE.txt").exists():
            (ROOT / "PREFLIGHT_ACCEPTANCE.txt").unlink()
        if (ROOT / "BACKEND_LOCKED.txt").exists():
            (ROOT / "BACKEND_LOCKED.txt").unlink()
    current_status.write_text(f"RUNNING\nstage={index}\njob={current_job}\nupdated={stamp()}\n")
    try:
        execute_stage(campaign_id, index)
        if index + 1 == len(STAGES):
            required_file(phase_root(campaign_id, "strong") / "STRONG_SWEEP_STATUS", "PASS")
            required_file(phase_root(campaign_id, "weak") / "WEAK_SWEEP_STATUS", "PASS")
            current_status.write_text(f"PASS\nfinished_utc={stamp()}\nstrong={campaign_id}_strong\nweak={campaign_id}_weak\n")
            report(f"[PASS] All 50 NP256 paired cases complete. Campaign={campaign_id}")
        else:
            successor = submit_successor(campaign_id, index + 1, current_job)
            (campaign_root / "latest_successor.txt").write_text(
                f"current={current_job}\nnext={successor}\nnext_stage={index+1}\n"
            )
    except Exception as exc:
        current_status.write_text(
            f"FAIL\nstage={index}\njob={current_job}\nerror={exc}\nupdated={stamp()}\n"
        )
        raise


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "plan"))
    args = parser.parse_args()
    if args.action == "plan":
        print(f"GPU cap 256 | strong={len(STRONG)} | weak={len(WEAK)} | batch stages={len(STAGES)}")
        for i, (kind, problem, np) in enumerate(STAGES):
            nodes, _, gpn = resources(np)
            print(f"{i:02d} {kind:7} {problem:10} NP={np:4d} nodes={nodes:2d} GPUs/node={gpn}")
        return 0
    run_chain()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        print(f"[ERROR] NP256 campaign: {exc}", file=sys.stderr)
        raise SystemExit(2)
