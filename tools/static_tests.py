#!/usr/bin/env python3
"""Offline unit and contract tests for the Hangang package."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

from generate_case import BACKEND_IDS, GRID_TABLE, PROBLEMS, make_spec, validate_catalog, write_case  # noqa: E402
from rolling_controller import resources  # noqa: E402
from select_backend import transpose_rankmax  # noqa: E402
from summarize_hangang import summarize  # noqa: E402
from validate_case import ValidationError, validate_case  # noqa: E402


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def test_np256_chain_contract() -> None:
    from np256_campaign_chain import STAGES, STRONG, WEAK, resources as chain_resources

    require(len(STAGES) == 55, "NP256 Slurm chain stage count")
    require(len(STRONG) == 31 and len(WEAK) == 19, "NP256 paired case counts")
    require(max(np for _, _, np in STAGES) == 256, "NP256 chain ceiling")
    require(STAGES[:5] == [("probe", "GH200", 1), ("bakeoff", "strong512", 4),
                                  ("bakeoff", "strong512", 64), ("bakeoff", "strong512", 256),
                                  ("smoke", "strong512", 4)], "NP256 preflight order")
    require(chain_resources(256) == (64, 4, 4), "NP256 64-node request")
    strong_script = (ROOT / "scripts/08a_production_timing_strong.sh").read_text(encoding="utf-8")
    weak_script = (ROOT / "scripts/08b_production_timing_weak.sh").read_text(encoding="utf-8")
    for problem, np in STRONG:
        require(f"{problem}:{np}" in strong_script, f"missing strong case {problem}:{np}")
    for problem, np in WEAK:
        require(f"{problem}:{np}" in weak_script, f"missing weak case {problem}:{np}")
    slurm_entry = (ROOT / "slurm/np256_campaign.sbatch").read_text(encoding="utf-8")
    require("#SBATCH --gres=gpu:1" in slurm_entry, "NP256 initial GPU request")
    require("np256_campaign_chain.py" in slurm_entry, "NP256 Slurm chain entrypoint")
    print("[PASS] 3-step Slurm chain: 55 ordered jobs, 50 paired cases, 256-GPU cap")


def test_python_syntax() -> None:
    for path in sorted(TOOLS.glob("*.py")):
        compile(path.read_text(encoding="utf-8"), str(path), "exec")


def test_case_generation() -> None:
    validate_catalog()
    for problem in PROBLEMS:
        for np in GRID_TABLE:
            for backend in ("mpi_a2a", "mpi_p2p_pl", "nccl_pl"):
                spec = make_spec(problem, np, backend, 4)
                require(spec.np1 == 1, "PaScaL np1 invariant")
                require(spec.np2 * spec.np3 == np, "process-grid product")
                require(spec.global_ny % spec.np2 == 0, "Ny divisibility")
                require(spec.global_nz % spec.np3 == 0, "Nz divisibility")
                require(spec.global_cells == spec.local_cells_per_gpu * np, "int64 cell accounting")
                require(spec.nodes == (np + 3) // 4, "node accounting")
                if problem.startswith("weak"):
                    require(spec.local_default_integer_count_ok, "weak local count exceeds INT_MAX")

    weak = make_spec("weak512", 8192, "mpi_a2a", 4)
    require(weak.global_cells == 512**3 * 8192, "weak512 NP8192 global count")
    require(weak.global_cells > 2**31 - 1, "int64 overflow test did not cross int32")
    require(
        weak.pascal_pp_x_pencil_elements < 2**31
        and weak.pascal_pp_y_pencil_max_elements < 2**31,
        "weak512 local pencil workspace exceeds INT_MAX",
    )
    require(
        make_spec("strong1024", 1, "mpi_a2a", 4).local_default_integer_count_ok,
        "strong1024 NP1 local element counts exceed INT_MAX",
    )
    require(
        not make_spec("strong2048", 4, "mpi_a2a", 4).local_default_integer_count_ok,
        "strong2048 low-NP count-limit sentinel is not exercised",
    )
    require(
        make_spec("strong2048", 8, "mpi_a2a", 4).local_default_integer_count_ok,
        "strong2048 NP8 should enter the runtime fit test",
    )

    with tempfile.TemporaryDirectory() as temporary:
        out = Path(temporary)
        spec = make_spec("weak512", 2048, "mpi_p2p_pl", 4)
        write_case(spec, out)
        cans = (out / "cans_input.nml").read_text(encoding="utf-8")
        pascal = (out / "PARA_INPUT_2048.dat").read_text(encoding="utf-8")
        require("dims(1:2) = 32, 64" in cans, "CaNS NP2048 process grid")
        require("cudecomp_t_comm_backend = 2" in cans, "CaNS MPI_P2P_PL backend")
        require("np1 = 1" in pascal and "np2 = 32" in pascal and "np3 = 64" in pascal, "PaScaL decomposition")
        require("n1m = 512" in pascal and "n2m = 16384" in pascal and "n3m = 32768" in pascal, "weak512 grid")
        require("L1 = 2.0d0" in pascal and "L2 = 64.0d0" in pascal and "L3 = 128.0d0" in pascal, "weak domain")

    require(resources(1, 4, True) == (1, 1, 1, 1), "partial-node NP1 resources")
    require(resources(2, 4, False) == (1, 2, 4, 4), "whole-node NP2 resources")
    require(resources(2048, 4, True) == (512, 4, 4, 2048), "NP2048 resources")
    require(resources(8192, 4, True) == (2048, 4, 4, 8192), "NP8192 resources")



def test_np256_production_timing_plan() -> None:
    """Official sweeps must match NP256 manifest exactly (and never submit >256)."""
    import csv
    strong = (ROOT / 'scripts/08a_production_timing_strong.sh').read_text(encoding='utf-8')
    weak = (ROOT / 'scripts/08b_production_timing_weak.sh').read_text(encoding='utf-8')
    controller = (ROOT / 'tools/rolling_controller.py').read_text(encoding='utf-8')
    for text, expected in [(strong, {
        'strong256': [1,2,4,8,16,32,64,128,256],
        'strong512': [1,2,4,8,16,32,64,128,256],
        'strong1024': [2,4,8,16,32,64,128,256],
        'strong2048': [16,32,64,128,256],
    }), (weak, {
        'weak128': [1,4,16,64,256],
        'weak192': [1,4,16,64,256],
        'weak256': [1,4,16,64,256],
        'weak512': [1,4,16,64],
    })]:
        m = re.search(r'(?ms)^cases=\(\s*(.*?)^\)', text)
        require(m is not None, 'cases array missing')
        tokens = re.findall(r'\b(?:strong|weak)\d+:\d+\b', m.group(1))
        actual = [f'{problem}:{np}' for problem, ns in expected.items() for np in ns]
        require(tokens == actual, 'NP256 case plan mismatch')
        require(max(int(x.rsplit(':',1)[1]) for x in tokens) <= 256, 'NP256 hard ceiling violated')
        require('--cases' in text, 'explicit-case controller missing')
    require('if any(case.np > 256 for case in requested)' in controller, 'controller NP256 hard guard missing')
    require('if max_gpus > 256:' in controller, 'controller active GPU ceiling missing')
    path = ROOT / 'benchmarks/campaign_np256.csv'
    with path.open(newline='', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    require(len(rows) == 50, 'input campaign must contain exactly 50 points')
    require(sum(r['scaling'] == 'strong' for r in rows) == 31, 'strong count should be 31')
    require(sum(r['scaling'] == 'weak' for r in rows) == 19, 'weak count should be 19')
    require(all(1 <= int(r['np']) <= 256 for r in rows), 'input matrix includes NP >256')
    for row in rows:
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            write_case(make_spec(row['problem'], int(row['np']), 'nccl_pl', 4), folder)
            config = json.loads((folder / 'case_config.json').read_text(encoding='utf-8'))
            require(config['np'] == int(row['np']) and config['global_grid'] == row['global_grid'], 'input mismatch')


def test_source_provenance() -> None:
    senior = ROOT / "CaNS/src/main.f90.senior_original"
    require(
        sha256(senior) == "85c7723a66d96c94f5a5cd235fc59671247af7022e67df68d0946c4e9d69178e",
        "senior CaNS driver checksum changed",
    )
    active = (ROOT / "CaNS/src/main.f90").read_text(encoding="utf-8")
    require("program cans_poisson_bench" in active, "senior standalone driver marker")
    require("integer(int64) :: global_cells" in active, "CaNS int64 audit")
    require("product(ng)" not in active, "CaNS 32-bit product remains")
    require(not (ROOT / "CaNS/src/poisson_benchmark.f90").exists(), "obsolete wrapper present")

    for relative in ("configs/libs.mk", "configs/defaults/libs-default.mk"):
        config = (ROOT / "CaNS" / relative).read_text(encoding="utf-8")
        require("CUDECOMP_HOME" in config, f"shared cuDecomp path missing in CaNS/{relative}")
        require("DECOMP2D_HOME" in config, f"shared 2DECOMP path missing in CaNS/{relative}")
    for relative in ("configs/flags.mk", "configs/defaults/flags-default.mk"):
        config = (ROOT / "CaNS" / relative).read_text(encoding="utf-8")
        require("GPU_ARCH_FLAGS" in config, f"dynamic GPU flags missing in CaNS/{relative}")
        require("CANS_DETAILED_PROFILE" in config, f"profile define missing in CaNS/{relative}")
        require("-Mlarge_arrays" in config, f"large-array support missing in CaNS/{relative}")

    pascal_main = (ROOT / "PaScaL_POISSON_FFT/examples/main.f90").read_text(encoding="utf-8")
    require("int(n1m,int64)*int(n2m,int64)*int(n3m,int64)" in pascal_main, "PaScaL int64 RMS denominator")
    bridge = (ROOT / "PaScaL_POISSON_FFT/src/fft_cudecomp_bridge.f90").read_text(encoding="utf-8")
    require("CUDECOMP_TRANSPOSE_COMM_MPI_P2P_PL" in bridge, "MPI_P2P_PL bridge support")
    require("CUDECOMP_TRANSPOSE_COMM_NVSHMEM_PL" in bridge, "optional NVSHMEM bridge support")
    fft_source = (ROOT / "PaScaL_POISSON_FFT/src/fft_3d_poisson.f90").read_text(
        encoding="utf-8"
    )
    require("checked_local_count2" in fft_source, "MPI local-count guard missing")
    require("P-P Y-pencil workspace" in fft_source, "local P-P workspace sizing missing")

    preflight = (ROOT / "tools/gpu_mpi_preflight.cpp").read_text(encoding="utf-8")
    require("CUDA_VISIBLE_DEVICES=%s" in preflight, "GPU mapping omits scheduler-visible ID")
    rank_wrapper = (ROOT / "tools/rank_wrapper.sh").read_text(encoding="utf-8")
    require("visible_ids[local_rank]" in rank_wrapper, "fallback binding ignores scheduler GPU list")
    probe = (ROOT / "scripts/probe_hangang_env.sh").read_text(encoding="utf-8")
    require("CfgTRES=" in probe, "node GPU count is inferred only from allocation visibility")
    bakeoff_submit = (ROOT / "scripts/03_backend_bakeoff.sh").read_text(encoding="utf-8")
    bakeoff_batch = (ROOT / "slurm/run_backend_bakeoff.slurm").read_text(encoding="utf-8")
    require(
        "BAKEOFF_BACKENDS_EXPORT=\"${BAKEOFF_BACKENDS// /:}\"" in bakeoff_submit,
        "backend list is unsafe for Slurm --export",
    )
    require(
        'backend_list="${BAKEOFF_BACKENDS//:/ }"' in bakeoff_batch,
        "batch script does not restore exported backend list",
    )
    build_script = (ROOT / "PaScaL_POISSON_FFT/vendor/cuDecomp/hangang.mk").read_text(encoding="utf-8")
    require(
        "-DCMAKE_Fortran_FLAGS=-Mlarge_arrays" in build_script,
        "cuDecomp Fortran binding lacks large-array addressing",
    )
    d2d_flags = (
        ROOT / "CaNS/dependencies/2decomp-fft/cmake/compilers/D2D_flags_nvidia.cmake"
    ).read_text(encoding="utf-8")
    require("-march=native" not in d2d_flags, "2DECOMP retains a nonportable CPU flag")
    require("-Mlarge_arrays" in d2d_flags, "2DECOMP lacks large-array addressing")
    environment_loader = (ROOT / "scripts/load_hangang_env.sh").read_text(encoding="utf-8")
    require("major == 3 && minor >= 20" in environment_loader, "CMake gate is below 2DECOMP minimum")
    require("NVFORTRANFLAGS" in environment_loader, "inherited compiler flags bypass memory-mode gate")
    common_shell = (ROOT / "tools/common.sh").read_text(encoding="utf-8")
    require("sinfo -h -o '%P|%G'" in common_shell, "partition discovery can select a CPU-only default")
    require("copy_immutable_metadata" in common_shell, "sweep metadata can be silently replaced")
    controller = (ROOT / "tools/rolling_controller.py").read_text(encoding="utf-8")
    require(
        'scheduler_state == "UNKNOWN" and outcome' not in controller,
        "controller can accept a completion marker without sacct confirmation",
    )
    paired_batch = (ROOT / "slurm/run_paired_case.slurm").read_text(encoding="utf-8")
    require(
        '"local_default_integer_count_ok"' in paired_batch
        and "LOCAL_DEFAULT_INTEGER_COUNT_LIMIT" in paired_batch,
        "unsafe oversized local-count cases are launched",
    )

    primary = ROOT / "PaScaL_POISSON_FFT/vendor/cuDecomp"
    mirror = ROOT / "CaNS/dependencies/cuDecomp"
    compared = 0
    for source in primary.rglob("*"):
        if not source.is_file():
            continue
        relative = source.relative_to(primary)
        other = mirror / relative
        if other.is_file():
            require(sha256(source) == sha256(other), f"cuDecomp mirror mismatch: {relative}")
            compared += 1
    require(compared > 20, "too few shared cuDecomp files compared")

    cudecomp_cmake = (primary / "CMakeLists.txt").read_text(encoding="utf-8")
    require(
        'if (NOT CMAKE_CXX_COMPILER)' in cudecomp_cmake
        and 'if (NOT CMAKE_Fortran_COMPILER)' in cudecomp_cmake,
        "vendored cuDecomp overwrites externally selected Cray CC/ftn compilers",
    )
    require(
        'list(PREPEND CMAKE_PREFIX_PATH ${NVHPC_CMAKE_DIR})' in cudecomp_cmake,
        "vendored cuDecomp discards existing site/Cray CMAKE_PREFIX_PATH",
    )
    require(
        'CUDECOMP_MPI_INCLUDE_DIR' in cudecomp_cmake
        and '${CUDECOMP_MPI_INCLUDE_DIR}' in cudecomp_cmake,
        "vendored cuDecomp does not propagate explicit Cray MPI headers to nvcc CUDA compilation",
    )
    build_driver = (ROOT / "PaScaL_POISSON_FFT/vendor/cuDecomp/hangang.mk").read_text(encoding="utf-8")
    require(
        '-DCUDECOMP_MPI_INCLUDE_DIR=$$HANGANG_CRAY_MPI_INCLUDE' in build_driver
        and 'probe_cuda_mpi.cu' in build_driver,
        "Hangang build driver lacks the nvcc Cray-MPI header probe/path",
    )


def test_no_old_production_strings() -> None:
    forbidden = (
        "cc80",
        "amd_a100nv_8",
        "8 GPUs/node",
        "targets/x86_64-linux",
        "nvhpc/25.11_cuda12",
        "cuda/12.9.1",
    )
    production = []
    production.extend(ROOT.glob("*.sh"))
    production.extend((ROOT / "scripts").glob("*.sh"))
    production.extend((ROOT / "tools").glob("*.sh"))
    production.extend((ROOT / "tools").glob("*.py"))
    production.extend((ROOT / "slurm").glob("*.slurm"))
    for path in production:
        if path.resolve() == Path(__file__).resolve():
            continue
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            require(token not in text, f"old Neuron-only token '{token}' in {path.relative_to(ROOT)}")


def synthetic_cans(profile: bool, time_value: float = 1.0) -> str:
    body = """[CANS-BENCH] Driver: senior standalone cans_poisson_bench (matched adapter)
[CANS-BENCH] cuDecomp backend: mpi_a2a
[CANS-BENCH] cuDecomp process grid: 1 1
[CANS-BENCH] Global cells: 512 512 512
[CANS-BENCH] Global cell count int64: 134217728
[CANS-BENCH] MPI ranks:1
[CANS-CORRECTNESS] RMS error against analytic solution: 4.4370756514E-06
"""
    if profile:
        return body + "CaNS phase profile\n[CANS-PROFILE] 03 cuDecomp X to Y transpose 1.0E-4 2.0E-4 3.0E-4\n"
    return body + f"[CANS-PERF] Steady-state average {time_value:.6E} {time_value:.6E} {time_value:.6E}\n"


def synthetic_pascal(profile: bool, time_value: float = 2.0) -> str:
    body = """[C2I-BUILD] direct: Cube-to-X writes FFT_x1; dcopy removed.
[PTDMA-STATIC] Operator factors prepared before timed solves.
[TDMA-Z] Stage-4 complex solve: shared operator + 2 RHS
[TDMA-Z] Static operator apply: RHS-only kernels + 2 collectives
[CUDECOMP] Backend        : mpi_a2a
  - MPI Procs (np1, np2, np3):           1           1           1
  - Grid Points (n1m, n2m, n3m):         512         512         512
  - Global cell count int64:134217728
  - [CONTRACT] P-P-N uniform manufactured solution: PASS
[OUTPUT] Solution dump disabled; RMS correctness only.
RMS error against analytic solution: 4.4370760E-06
"""
    if profile:
        return body + "Poisson phase profile\n[PROFILE] 06 PP FWD I2J cuDecomp XToY 2.0E-4 3.0E-4 4.0E-4\n"
    return body + f"[PERF] Steady-state average {time_value:.6E} {time_value:.6E} {time_value:.6E}\n"


def test_synthetic_parsers() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        case = root / "results_hangang/synthetic/strong512/np1"
        inputs = case / "inputs"
        spec = make_spec("strong512", 1, "mpi_a2a", 4)
        write_case(spec, inputs)
        case.mkdir(parents=True, exist_ok=True)
        shutil.copy2(inputs / "case_config.json", case / "case_config.json")
        (case / "cans/profile").mkdir(parents=True)
        (case / "pascal/profile").mkdir(parents=True)
        (case / "cans/profile/solver.log").write_text(synthetic_cans(True), encoding="utf-8")
        (case / "pascal/profile/solver.log").write_text(synthetic_pascal(True), encoding="utf-8")
        for solver in ("cans", "pascal"):
            (case / solver / "profile/exit_code.txt").write_text("0\n", encoding="utf-8")
            (case / solver / "profile/COMPLETED").write_text("PASS\n", encoding="utf-8")
        (case / "run_config.txt").write_text(
            "problem=strong512\n"
            "np=1\n"
            "backend=mpi_a2a\n"
            "run_mode=full\n"
            "cans_warmup=5\n"
            "cans_iters=20\n"
            "pascal_warmup=5\n"
            "pascal_iters=20\n"
            "repeats=3\n"
            "managed_memory=FORBIDDEN\n",
            encoding="utf-8",
        )
        (case / "rank_gpu_map.txt").write_text(
            "[RANK-GPU-MAP] rank=0 host=node0 local_rank=0 local_size=1 "
            "CUDA_VISIBLE_DEVICES=GPU-test visible=1 cuda_device=0 "
            "uuid=00000000-0000-0000-0000-000000000000 name=GH200 cc=9.0\n"
            "[PASS] 1 rank / 1 GPU mapping\n"
            "[PASS] CUDA-aware MPI device-buffer test\n",
            encoding="utf-8",
        )
        cans_times = (1.0, 0.8, 0.9)
        pascal_times = (2.0, 1.8, 1.9)
        for repeat, (cans_time, pascal_time) in enumerate(zip(cans_times, pascal_times), start=1):
            cdir = case / f"cans/perf/repeat_{repeat}"
            pdir = case / f"pascal/perf/repeat_{repeat}"
            cdir.mkdir(parents=True)
            pdir.mkdir(parents=True)
            (cdir / "solver.log").write_text(synthetic_cans(False, cans_time), encoding="utf-8")
            (pdir / "solver.log").write_text(synthetic_pascal(False, pascal_time), encoding="utf-8")
            (cdir / "exit_code.txt").write_text("0\n", encoding="utf-8")
            (pdir / "exit_code.txt").write_text("0\n", encoding="utf-8")
            (cdir / "COMPLETED").write_text("PASS\n", encoding="utf-8")
            (pdir / "COMPLETED").write_text("PASS\n", encoding="utf-8")
        validation = validate_case(case, "full", 3)
        require(validation["status"] == "PASS", "synthetic validation failed")

        timing_case = root / "timing_only_case"
        shutil.copytree(case, timing_case)
        shutil.rmtree(timing_case / "cans/profile")
        shutil.rmtree(timing_case / "pascal/profile")
        timing_validation = validate_case(timing_case, "timing", 3)
        require(timing_validation["status"] == "PASS", "timing-only validation failed")
        require(not (timing_case / "cans/profile").exists(), "timing-only validator recreated profile data")

        (case / "CASE_COMPLETED").write_text("PASS\n", encoding="utf-8")
        output = summarize(root, "synthetic")
        with (output / "summary_strong512.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        require(len(rows) == 1, "synthetic summary row count")
        require(abs(float(rows[0]["CaNS_median_sec"]) - 0.9) < 1.0e-12, "CaNS median parser")
        require(abs(float(rows[0]["PaScaL_median_sec"]) - 1.9) < 1.0e-12, "PaScaL median parser")
        require(rows[0]["validation"] == "PASS", "synthetic summary validation")

        profile_sum = transpose_rankmax(case / "cans/profile/solver.log")
        require(abs(profile_sum - 3.0e-4) < 1.0e-12, "backend profile parser")
        pascal_profile_sum = transpose_rankmax(case / "pascal/profile/solver.log")
        require(abs(pascal_profile_sum - 4.0e-4) < 1.0e-12, "PaScaL backend profile parser")

        bad_log = case / "cans/profile/solver.log"
        original = bad_log.read_text(encoding="utf-8")
        bad_log.write_text(original.replace("mpi_a2a", "nccl_pl"), encoding="utf-8")
        try:
            validate_case(case, "full", 3)
        except ValidationError:
            pass
        else:
            raise AssertionError("backend mismatch was not rejected")



def test_profiler_smoke_contract() -> None:
    required = [
        ROOT / "scripts/04a_smoke_timing_1gpu.sh",
        ROOT / "scripts/04b_smoke_nsys_1gpu.sh",
        ROOT / "scripts/04c_smoke_ncu_basic_1gpu.sh",
        ROOT / "scripts/04d_smoke_ncu_hotspot_1gpu.sh",
        ROOT / "slurm/run_timing_smoke_1gpu.slurm",
        ROOT / "slurm/run_profiler_smoke_1gpu.slurm",
    ]
    for path in required:
        require(path.is_file(), f"missing profiler smoke script: {path}")

    build = (ROOT / "PaScaL_POISSON_FFT/vendor/cuDecomp/hangang.mk").read_text(encoding="utf-8")
    require(all('GPU_PROFILE_FLAGS="$${HANGANG_GPU_FLAGS},lineinfo"' in (ROOT / part / 'hangang.mk').read_text(encoding='utf-8') for part in ('CaNS', 'PaScaL_POISSON_FFT')),
            "profile binaries are missing lineinfo")
    require('-DCMAKE_CUDA_FLAGS=-lineinfo' in build,
            "cuDecomp CUDA source correlation lineinfo is missing")

    cans = (ROOT / "CaNS/src/main.f90").read_text(encoding="utf-8")
    pascal = (ROOT / "PaScaL_POISSON_FFT/examples/main.f90").read_text(encoding="utf-8")
    require('call cudaProfilerStart()' in cans and
            'call cudaProfilerStop()' in cans and
            '= cudaProfilerStart()' not in cans and
            '= cudaProfilerStop()' not in cans,
            "CaNS CUDA profiler API bracket must use CUDA Fortran subroutine calls")
    require('call cudaProfilerStart()' in pascal and
            'call cudaProfilerStop()' in pascal and
            '= cudaProfilerStart()' not in pascal and
            '= cudaProfilerStop()' not in pascal,
            "PaScaL CUDA profiler API bracket must use CUDA Fortran subroutine calls")

    worker = (ROOT / "slurm/run_profiler_smoke_1gpu.slurm").read_text(encoding="utf-8")
    require('--capture-range=cudaProfilerApi' in worker,
            "Nsight Systems is not scoped to CUDA profiler API range")
    require('--capture-range-end=stop' in worker,
            "Nsight Systems would terminate the target after cudaProfilerStop")
    require('--cuda-event-trace=false' in worker,
            "Nsight Systems smoke still enables device-side CUDA event tracing")
    require('--profile-from-start off' in worker,
            "Nsight Compute is not scoped to CUDA profiler API range")
    require('--import-source yes' in worker,
            "Nsight Compute source import is disabled")
    require('SpeedOfLight' in worker and 'MemoryWorkloadAnalysis' in worker and
            'Occupancy' in worker and 'SourceCounters' in worker,
            "NCU hotspot section set is incomplete")


def test_production_four_way_contract() -> None:
    required = [
        ROOT / "scripts/08a_production_timing_strong.sh",
        ROOT / "scripts/08b_production_timing_weak.sh",
        ROOT / "production_profile_case.conf",
        ROOT / "tools/submit_production_profile.sh",
        ROOT / "tools/ncu_rank_select_wrapper.sh",
        ROOT / "slurm/run_production_profile_case.slurm",
    ]
    for path in required:
        require(path.is_file(), f"missing production experiment script: {path}")

    paired = (ROOT / "slurm/run_paired_case.slurm").read_text(encoding="utf-8")
    require('if [[ "${RUN_MODE}" != full ]]; then' in paired,
            "production timing still executes detailed-profile binaries")
    require('validation_mode=timing' in paired,
            "production timing does not use timing-only validation")

    validator = (ROOT / "tools/validate_case.py").read_text(encoding="utf-8")
    require('mode in {"profile", "full"}' in validator and
            'mode in {"timing", "full"}' in validator,
            "validator does not separate timing-only and profile workflows")

    config = (ROOT / "production_profile_case.conf").read_text(encoding="utf-8")
    require('PROFILE_PROBLEM="${PROFILE_PROBLEM:-strong2048}"' in config,
            "production profile default problem is not strong2048")
    require('PROFILE_NP="${PROFILE_NP:-64}"' in config,
            "production profile default NP is not 64")
    require('PROFILE_BACKEND="${PROFILE_BACKEND:-nccl}"' in config,
            "production profile default backend is not NCCL")
    require('PROFILE_PRE_SOLVES="${PROFILE_PRE_SOLVES:-24}"' in config,
            "profiled solve is not positioned as solve 25 = final 5+20 iteration")

    worker = (ROOT / "slurm/run_production_profile_case.slurm").read_text(encoding="utf-8")
    require('--capture-range=cudaProfilerApi' in worker and
            '--capture-range-end=stop' in worker and
            '--cuda-event-trace=false' in worker,
            "production NSYS capture contract is incomplete")
    require('%q{SLURM_PROCID}' in worker,
            "multi-rank NSYS reports are not rank-unique")
    require('ncu_rank_select_wrapper.sh' in worker,
            "production NCU does not use selective-rank profiling")
    require('PROFILE_PRE_SOLVES' in worker and 'captured_solve_count=1' in worker,
            "production profiler does not capture exactly one final solve")

    ncu_wrapper = (ROOT / "tools/ncu_rank_select_wrapper.sh").read_text(encoding="utf-8")
    require('--profile-from-start off' in ncu_wrapper and
            '--replay-mode kernel' in ncu_wrapper and
            '--source-folders "${SUITE_ROOT}"' in ncu_wrapper,
            "production NCU source/range/replay contract is incomplete")
    require('SpeedOfLight' in ncu_wrapper and
            'MemoryWorkloadAnalysis' in ncu_wrapper and
            'Occupancy' in ncu_wrapper and
            'SourceCounters' in ncu_wrapper,
            "production NCU hotspot sections are incomplete")

    strong = (ROOT / "scripts/08a_production_timing_strong.sh").read_text(encoding="utf-8")
    weak = (ROOT / "scripts/08b_production_timing_weak.sh").read_text(encoding="utf-8")
    require("--cases" in strong and "strong2048:256" in strong,
            "V11 strong timing explicit-case plan is missing")
    require("--cases" in weak and "weak192:256" in weak,
            "V11 weak timing explicit-case plan is missing")

def main() -> int:
    tests = (
        ("Python syntax", test_python_syntax),
        ("three-step self-chaining Slurm campaign contract", test_np256_chain_contract),
        ("NP=1..8192 case/input/resource generation", test_case_generation),
        ("NP256 memory-aware 50-point timing plan", test_np256_production_timing_plan),
        ("senior driver, shared cuDecomp, int64 audit", test_source_provenance),
        ("old Neuron-only production strings", test_no_old_production_strings),
        ("synthetic runtime/result parsers", test_synthetic_parsers),
        ("1-GPU timing/NSYS/NCU smoke contract", test_profiler_smoke_contract),
        ("production timing/NSYS/NCU four-way contract", test_production_four_way_contract),
    )
    results = []
    for name, function in tests:
        function()
        print(f"[PASS] {name}")
        results.append({"test": name, "status": "PASS"})
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
