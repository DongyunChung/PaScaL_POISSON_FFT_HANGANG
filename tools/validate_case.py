#!/usr/bin/env python3
"""Validate one paired runtime case before it can be marked complete."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path


CANS_RMS = re.compile(
    r"\[CANS-CORRECTNESS\] RMS error against analytic solution:\s*([+\-0-9.EeDd]+)"
)
PASCAL_RMS = re.compile(r"RMS error against analytic solution:\s*([+\-0-9.EeDd]+)")
CANS_PERF = re.compile(
    r"\[CANS-PERF\]\s+Steady-state average\s+"
    r"([+\-0-9.EeDd]+)\s+([+\-0-9.EeDd]+)\s+([+\-0-9.EeDd]+)"
)
PASCAL_PERF = re.compile(
    r"\[PERF\]\s+Steady-state average\s+"
    r"([+\-0-9.EeDd]+)\s+([+\-0-9.EeDd]+)\s+([+\-0-9.EeDd]+)"
)
NONFINITE = re.compile(r"(?<![A-Za-z])(nan|[+\-]?inf(?:inity)?)(?![A-Za-z])", re.I)
STRONG512_REFERENCE = {
    "cans": 4.4370756514e-6,
    "pascal": 4.4370760e-6,
}
STRONG512_RELATIVE_TOLERANCE = 0.05


class ValidationError(RuntimeError):
    pass


def number(text: str) -> float:
    return float(text.replace("D", "E").replace("d", "e"))


def read_log(path: Path) -> str:
    if not path.is_file():
        raise ValidationError(f"missing log: {path}")
    text = path.read_text(encoding="utf-8", errors="replace")
    match = NONFINITE.search(text)
    if match:
        raise ValidationError(f"non-finite token '{match.group(0)}' in {path}")
    return text


def last_rms(text: str, pattern: re.Pattern[str], path: Path) -> float:
    values = pattern.findall(text)
    if not values:
        raise ValidationError(f"RMS marker missing: {path}")
    value = number(values[-1])
    if not math.isfinite(value) or value < 0.0:
        raise ValidationError(f"invalid RMS in {path}: {value}")
    return value


def require(text: str, marker: str, path: Path) -> None:
    if marker not in text:
        raise ValidationError(f"required marker missing in {path}: {marker}")


def validate_solver_log(
    path: Path, solver: str, config: dict[str, object], performance: bool
) -> tuple[float, tuple[float, float, float] | None]:
    exit_code_path = path.parent / "exit_code.txt"
    if not exit_code_path.is_file():
        raise ValidationError(f"solver exit-code marker missing: {exit_code_path}")
    if exit_code_path.read_text(encoding="utf-8").strip() != "0":
        raise ValidationError(f"solver exit code is nonzero: {exit_code_path}")
    if not (path.parent / "COMPLETED").is_file():
        raise ValidationError(f"solver completion marker missing: {path.parent / 'COMPLETED'}")

    text = read_log(path)
    backend = str(config["backend"])
    np2 = int(config["np2"])
    np3 = int(config["np3"])
    expected_grid = (
        int(config["global_nx"]),
        int(config["global_ny"]),
        int(config["global_nz"]),
    )
    expected_cells = int(config["global_cells"])

    if solver == "cans":
        require(text, "[CANS-BENCH] Driver: senior standalone cans_poisson_bench", path)
        require(text, f"[CANS-BENCH] cuDecomp backend: {backend}", path)
        grid = re.search(r"\[CANS-BENCH\] cuDecomp process grid:\s*(\d+)\s+(\d+)", text)
        if not grid or (int(grid.group(1)), int(grid.group(2))) != (np2, np3):
            raise ValidationError(f"CaNS process-grid mismatch in {path}")
        global_grid = re.search(
            r"\[CANS-BENCH\] Global cells:\s*(\d+)\s+(\d+)\s+(\d+)", text
        )
        if not global_grid or tuple(map(int, global_grid.groups())) != expected_grid:
            raise ValidationError(f"CaNS global-grid mismatch in {path}")
        require(
            text,
            f"[CANS-BENCH] Global cell count int64: {expected_cells}",
            path,
        )
        require(text, f"[CANS-BENCH] MPI ranks:{config['np']}", path)
        rms = last_rms(text, CANS_RMS, path)
        perf_pattern = CANS_PERF
        profile_marker = "CaNS phase profile"
    else:
        for marker in (
            "[C2I-BUILD] direct: Cube-to-X writes FFT_x1; dcopy removed.",
            "[PTDMA-STATIC] Operator factors prepared before timed solves.",
            "[TDMA-Z] Stage-4 complex solve: shared operator + 2 RHS",
            "[TDMA-Z] Static operator apply: RHS-only kernels + 2 collectives",
            f"[CUDECOMP] Backend        : {backend}",
            "[OUTPUT] Solution dump disabled; RMS correctness only.",
            "[CONTRACT] P-P-N uniform manufactured solution: PASS",
        ):
            require(text, marker, path)
        grid = re.search(
            r"MPI Procs \(np1, np2, np3\):\s*(\d+)\s+(\d+)\s+(\d+)", text
        )
        if not grid or tuple(map(int, grid.groups())) != (1, np2, np3):
            raise ValidationError(f"PaScaL np1/np2/np3 mismatch in {path}")
        global_grid = re.search(
            r"Grid Points \(n1m, n2m, n3m\):\s*(\d+)\s+(\d+)\s+(\d+)",
            text,
        )
        if not global_grid or tuple(map(int, global_grid.groups())) != expected_grid:
            raise ValidationError(f"PaScaL global-grid mismatch in {path}")
        require(text, f"Global cell count int64:{expected_cells}", path)
        rms = last_rms(text, PASCAL_RMS, path)
        perf_pattern = PASCAL_PERF
        profile_marker = "Poisson phase profile"

    if performance:
        matches = perf_pattern.findall(text)
        if not matches:
            raise ValidationError(f"steady-state performance marker missing: {path}")
        values = tuple(number(item) for item in matches[-1])
        if any(not math.isfinite(item) or item <= 0.0 for item in values):
            raise ValidationError(f"invalid performance values in {path}: {values}")
        return rms, values  # type: ignore[return-value]

    require(text, profile_marker, path)
    return rms, None


def validate_pair(cans_rms: float, pascal_rms: float, problem: str) -> None:
    if problem == "strong512":
        for key, solver, value in (
            ("cans", "CaNS", cans_rms),
            ("pascal", "PaScaL", pascal_rms),
        ):
            reference = STRONG512_REFERENCE[key]
            relative = abs(value - reference) / reference
            if relative > STRONG512_RELATIVE_TOLERANCE:
                raise ValidationError(
                    f"{solver} strong512 RMS regression: {value:.12e} "
                    f"(reference={reference:.12e}, relative={relative:.3e})"
                )
    if max(cans_rms, pascal_rms) > 5.0e-3:
        raise ValidationError(
            f"analytic RMS is outside the sanity bound: {cans_rms:.12e}, {pascal_rms:.12e}"
        )
    scale = max(cans_rms, pascal_rms, 1.0e-15)
    if abs(cans_rms - pascal_rms) / scale > 0.05:
        raise ValidationError(
            f"cross-solver RMS disagreement: {cans_rms:.12e} vs {pascal_rms:.12e}"
        )


def validate_rank_gpu_map(path: Path, expected_ranks: int) -> None:
    text = read_log(path)
    require(text, "[PASS] 1 rank / 1 GPU mapping", path)
    require(text, "[PASS] CUDA-aware MPI device-buffer test", path)
    records = [
        line for line in text.splitlines() if line.startswith("[RANK-GPU-MAP] ")
    ]
    if len(records) != expected_ranks:
        raise ValidationError(
            f"rank/GPU record count mismatch in {path}: "
            f"expected {expected_ranks}, got {len(records)}"
        )
    assignments: set[tuple[str, str]] = set()
    for record in records:
        fields = {}
        for token in record.split()[1:]:
            if "=" in token:
                key, value = token.split("=", 1)
                fields[key] = value
        required = (
            "rank",
            "host",
            "local_rank",
            "CUDA_VISIBLE_DEVICES",
            "cuda_device",
            "uuid",
            "cc",
        )
        missing = [key for key in required if not fields.get(key)]
        if missing:
            raise ValidationError(f"rank/GPU fields missing in {path}: {missing}")
        if fields["cc"] != "9.0":
            raise ValidationError(f"non-GH200 compute capability in {path}: {fields['cc']}")
        assignment = (fields["host"], fields["uuid"])
        if assignment in assignments:
            raise ValidationError(f"duplicate rank/GPU assignment in {path}: {assignment}")
        assignments.add(assignment)


def validate_case(case_dir: Path, mode: str, repeats: int) -> dict[str, object]:
    config_path = case_dir / "case_config.json"
    if not config_path.is_file():
        raise ValidationError(f"missing case metadata: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if int(config["np1"]) != 1:
        raise ValidationError("PaScaL np1 is not one")
    if int(config["np2"]) * int(config["np3"]) != int(config["np"]):
        raise ValidationError("process-grid product mismatch")
    if str(config["local_grid"]) != (
        f"{config['local_nx']}x{config['local_ny']}x{config['local_nz']}"
    ):
        raise ValidationError("local-grid metadata mismatch")

    run_config_path = case_dir / "run_config.txt"
    if not run_config_path.is_file():
        raise ValidationError(f"run configuration missing: {run_config_path}")
    run_config = {}
    for line in run_config_path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            run_config[key] = value
    for key, expected in (
        ("problem", str(config["problem"])),
        ("np", str(config["np"])),
        ("backend", str(config["backend"])),
    ):
        if run_config.get(key) != expected:
            raise ValidationError(f"run_config {key} mismatch")
    if run_config.get("managed_memory") != "FORBIDDEN":
        raise ValidationError("managed-memory prohibition marker missing")
    if run_config.get("run_mode") == "full":
        required_timing = {
            "cans_warmup": "5",
            "cans_iters": "20",
            "pascal_warmup": "5",
            "pascal_iters": "20",
            "repeats": "3",
        }
        for key, expected in required_timing.items():
            if run_config.get(key) != expected:
                raise ValidationError(
                    f"official timing contract mismatch: {key}={run_config.get(key)}"
                )

    validate_rank_gpu_map(case_dir / "rank_gpu_map.txt", int(config["np"]))

    result: dict[str, object] = {
        "status": "PASS",
        "mode": mode,
        "problem": config["problem"],
        "np": config["np"],
        "backend": config["backend"],
    }

    # Diagnostic/full smoke modes include the detailed profile phase. Official
    # production timing mode intentionally does not create or require it.
    if mode in {"profile", "full"}:
        cans_profile_rms, _ = validate_solver_log(
            case_dir / "cans/profile/solver.log", "cans", config, False
        )
        pascal_profile_rms, _ = validate_solver_log(
            case_dir / "pascal/profile/solver.log", "pascal", config, False
        )
        validate_pair(cans_profile_rms, pascal_profile_rms, str(config["problem"]))
        result.update({"cans_rms": cans_profile_rms, "pascal_rms": pascal_profile_rms})

    if mode in {"timing", "full"}:
        if repeats < 1:
            raise ValidationError("repeat count must be positive")
        cans_rms_values: list[float] = []
        pascal_rms_values: list[float] = []
        cans_times: list[float] = []
        pascal_times: list[float] = []
        for repeat in range(1, repeats + 1):
            crms, cperf = validate_solver_log(
                case_dir / f"cans/perf/repeat_{repeat}/solver.log",
                "cans",
                config,
                True,
            )
            prms, pperf = validate_solver_log(
                case_dir / f"pascal/perf/repeat_{repeat}/solver.log",
                "pascal",
                config,
                True,
            )
            validate_pair(crms, prms, str(config["problem"]))
            cans_rms_values.append(crms)
            pascal_rms_values.append(prms)
            cans_times.append(cperf[2])  # type: ignore[index]
            pascal_times.append(pperf[2])  # type: ignore[index]
        result.update(
            {
                "cans_perf_rankmax": cans_times,
                "pascal_perf_rankmax": pascal_times,
                "cans_rms": cans_rms_values[-1],
                "pascal_rms": pascal_rms_values[-1],
            }
        )

    if "cans_rms" not in result or "pascal_rms" not in result:
        raise ValidationError(f"validation mode produced no RMS result: {mode}")

    dumps = list(case_dir.rglob("P_*.PLT"))
    if dumps:
        raise ValidationError(f"unexpected solution dump: {dumps[0]}")

    (case_dir / "rms_gate.txt").write_text(
        "validation=PASS\n"
        f"problem={config['problem']}\n"
        f"backend={config['backend']}\n"
        f"cans_rms={float(result['cans_rms']):.16e}\n"
        f"pascal_rms={float(result['pascal_rms']):.16e}\n"
        "cross_solver_relative_tolerance=5.0e-2\n"
        + (
            "strong512_reference_relative_tolerance=5.0e-2\n"
            "strong512_cans_reference=4.4370756514e-6\n"
            "strong512_pascal_reference=4.4370760e-6\n"
            if config["problem"] == "strong512"
            else ""
        ),
        encoding="utf-8",
    )
    (case_dir / "validation.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-dir", required=True, type=Path)
    parser.add_argument("--mode", choices=("profile", "timing", "full"), default="full")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    try:
        result = validate_case(args.case_dir.resolve(), args.mode, args.repeats)
    except ValidationError as exc:
        print(f"[FAIL] {exc}")
        return 1
    print(
        f"[PASS] {result['problem']} NP={result['np']} backend={result['backend']} "
        f"CaNS_RMS={float(result['cans_rms']):.6e} "
        f"PaScaL_RMS={float(result['pascal_rms']):.6e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
