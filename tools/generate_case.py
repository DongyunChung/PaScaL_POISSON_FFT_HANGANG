#!/usr/bin/env python3
"""Generate matched CaNS/PaScaL inputs and resource metadata."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


GRID_TABLE: dict[int, tuple[int, int]] = {
    1: (1, 1),
    2: (1, 2),
    4: (2, 2),
    8: (2, 4),
    16: (4, 4),
    32: (4, 8),
    64: (8, 8),
    128: (8, 16),
    256: (16, 16),
    512: (16, 32),
    1024: (32, 32),
    2048: (32, 64),
    4096: (64, 64),
    8192: (64, 128),
}

BACKEND_IDS: dict[str, int] = {
    "mpi_p2p": 1,
    "mpi_p2p_pl": 2,
    "mpi_a2a": 3,
    "nccl": 4,
    "nccl_pl": 5,
    "nvshmem": 6,
    "nvshmem_pl": 7,
    "nvshmem_sm": 8,
}

PROBLEMS = ("strong256", "strong512", "strong1024", "strong2048", "weak128", "weak192", "weak256", "weak512")


@dataclass(frozen=True)
class CaseSpec:
    problem: str
    scaling: str
    np: int
    np1: int
    np2: int
    np3: int
    global_nx: int
    global_ny: int
    global_nz: int
    local_nx: int
    local_ny: int
    local_nz: int
    length_x: float
    length_y: float
    length_z: float
    global_cells: int
    local_cells_per_gpu: int
    pascal_pp_x_pencil_elements: int
    pascal_pp_y_pencil_max_elements: int
    local_default_integer_count_ok: bool
    backend: str
    backend_id: int
    nodes: int
    gpus_per_node: int

    @property
    def global_grid(self) -> str:
        return f"{self.global_nx}x{self.global_ny}x{self.global_nz}"

    @property
    def local_grid(self) -> str:
        return f"{self.local_nx}x{self.local_ny}x{self.local_nz}"


def make_spec(problem: str, np: int, backend: str, gpus_per_node: int) -> CaseSpec:
    if problem not in PROBLEMS:
        raise ValueError(f"unsupported problem: {problem}")
    if np not in GRID_TABLE:
        raise ValueError(f"unsupported NP={np}; expected one of {sorted(GRID_TABLE)}")
    if backend not in BACKEND_IDS:
        raise ValueError(f"unsupported backend: {backend}")
    if gpus_per_node < 1:
        raise ValueError("gpus_per_node must be positive")

    np2, np3 = GRID_TABLE[np]
    if problem.startswith("strong"):
        base = int(problem.removeprefix("strong"))
        nx = ny = nz = base
        lx = ly = lz = 2.0
        scaling = "strong"
    else:
        local = int(problem.removeprefix("weak"))
        nx, ny, nz = local, local * np2, local * np3
        lx, ly, lz = 2.0, 2.0 * np2, 2.0 * np3
        scaling = "weak"

    if np2 * np3 != np:
        raise AssertionError(f"process-grid product mismatch for NP={np}")
    if ny % np2 or nz % np3:
        raise ValueError(f"global grid is not divisible by process grid for {problem}/NP={np}")

    local_grid = (nx, ny // np2, nz // np3)
    if min(local_grid) <= 0:
        raise ValueError("local dimensions must be positive")
    pascal_local = (nx, ny // np2, nz // np3)  # np1 is fixed to one.
    if local_grid != pascal_local:
        raise AssertionError("CaNS and PaScaL initial local grids differ")
    if max(nx, ny, nz) > 2_147_483_647:
        raise OverflowError("a global dimension exceeds the solver's 32-bit dimension type")

    global_cells = int(nx) * int(ny) * int(nz)
    local_cells = int(local_grid[0]) * int(local_grid[1]) * int(local_grid[2])
    if global_cells != local_cells * np:
        raise AssertionError("global/local cell accounting mismatch")
    spectral_x = (nx // 2 + 1) * (ny // np2) * (nz // np3)
    spectral_y_max = math.ceil((nx // 2 + 1) / np2) * ny * (nz // np3)
    local_count_ok = max(local_cells, spectral_x, spectral_y_max) <= 2_147_483_647

    return CaseSpec(
        problem=problem,
        scaling=scaling,
        np=np,
        np1=1,
        np2=np2,
        np3=np3,
        global_nx=nx,
        global_ny=ny,
        global_nz=nz,
        local_nx=local_grid[0],
        local_ny=local_grid[1],
        local_nz=local_grid[2],
        length_x=lx,
        length_y=ly,
        length_z=lz,
        global_cells=global_cells,
        local_cells_per_gpu=local_cells,
        pascal_pp_x_pencil_elements=spectral_x,
        pascal_pp_y_pencil_max_elements=spectral_y_max,
        local_default_integer_count_ok=local_count_ok,
        backend=backend,
        backend_id=BACKEND_IDS[backend],
        nodes=math.ceil(np / gpus_per_node),
        gpus_per_node=gpus_per_node,
    )


def _bool(value: bool) -> str:
    return "T" if value else "F"


def cans_input(spec: CaseSpec) -> str:
    nccl = spec.backend.startswith("nccl")
    nvshmem = spec.backend.startswith("nvshmem")
    return f"""&dns
ng(1:3) = {spec.global_nx}, {spec.global_ny}, {spec.global_nz}
l(1:3)  = {spec.length_x:.1f}, {spec.length_y:.1f}, {spec.length_z:.1f}
gtype = 1, gr = 0.0
cbcpre(0:1,1:3) = 'P','P', 'P','P', 'N','N'
bcpre(0:1,1:3)  = 0.,0., 0.,0., 0.,0.
dims(1:2) = {spec.np2}, {spec.np3}, ipencil_axis = 1
/

&cudecomp
cudecomp_t_comm_backend = {spec.backend_id}, cudecomp_is_t_enable_nccl = {_bool(nccl)}, cudecomp_is_t_enable_nvshmem = {_bool(nvshmem)}
cudecomp_h_comm_backend = 1, cudecomp_is_h_enable_nccl = F, cudecomp_is_h_enable_nvshmem = F
/

&numerics
is_impdiff = F, is_impdiff_1d = F
is_poisson_pcr_tdma = F
/

&other_options
is_debug = F, is_debug_poisson = F, is_timing = F
/

&io
io_backend = 'mpiio'
/
"""


def pascal_input(spec: CaseSpec) -> str:
    return f"""&domain_size
L1 = {spec.length_x:.1f}d0
L2 = {spec.length_y:.1f}d0
L3 = {spec.length_z:.1f}d0
/

&mesh
n1m = {spec.global_nx}
n2m = {spec.global_ny}
n3m = {spec.global_nz}
/

&grid_style
pbc1 = .true.
pbc2 = .true.
pbc3 = .false.
uniform1 = 1
uniform2 = 1
uniform3 = 1
gamma1 = 3.0d0
gamma2 = 3.0d0
gamma3 = 3.0d0
/

&MPI_procs
np1 = 1
np2 = {spec.np2}
np3 = {spec.np3}
/

&cuda_thread
thread_in_x = 32
thread_in_y = 8
thread_in_z = 1
/

&cuda_pascal_tdma_thread
thread_in_x_pascal = 32
thread_in_y_pascal = 8
thread_in_fft_pascal = 1
/

&Poisson
Poisson_model = 1
/

&post_option
ContinueFilein = .false.
ContinueFileout = .false.
/

&directories
dir_cont_filein = './data/1_continue/MPI_IO/'
dir_cont_fileout = './data/1_continue/'
dir_instantfield = './data/2_instantfield/'
/
"""


def write_case(spec: CaseSpec, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    metadata = asdict(spec)
    metadata["global_grid"] = spec.global_grid
    metadata["local_grid"] = spec.local_grid
    (out / "cans_input.nml").write_text(cans_input(spec), encoding="utf-8")
    (out / f"PARA_INPUT_{spec.np}.dat").write_text(pascal_input(spec), encoding="utf-8")
    (out / "case_config.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def iter_specs(problems: Iterable[str], backend: str, gpus_per_node: int) -> Iterable[CaseSpec]:
    for problem in problems:
        for np in GRID_TABLE:
            yield make_spec(problem, np, backend, gpus_per_node)


def write_matrix(path: Path, specs: Iterable[CaseSpec]) -> None:
    rows = []
    for spec in specs:
        row = asdict(spec)
        row["global_grid"] = spec.global_grid
        row["local_grid"] = spec.local_grid
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate_catalog() -> None:
    specs = list(iter_specs(PROBLEMS, "mpi_a2a", 4))
    assert len(specs) == len(PROBLEMS) * len(GRID_TABLE)
    for spec in specs:
        assert spec.np1 == 1
        assert spec.np2 * spec.np3 == spec.np
        assert spec.local_cells_per_gpu * spec.np == spec.global_cells
        assert spec.nodes == math.ceil(spec.np / 4)
        assert spec.global_cells <= 2**63 - 1
    assert make_spec("weak512", 2048, "mpi_a2a", 4).global_cells > 2**31 - 1
    assert make_spec("weak512", 8192, "mpi_a2a", 4).global_cells > 2**31 - 1


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(description=__doc__)
    sub = top.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="write one matched case")
    gen.add_argument("--problem", required=True, choices=PROBLEMS)
    gen.add_argument("--np", required=True, type=int, choices=tuple(GRID_TABLE))
    gen.add_argument("--backend", required=True, choices=tuple(BACKEND_IDS))
    gen.add_argument("--gpus-per-node", type=int, default=4)
    gen.add_argument("--out", required=True, type=Path)

    matrix = sub.add_parser("matrix", help="write the complete static case matrix")
    matrix.add_argument("--output", required=True, type=Path)
    matrix.add_argument("--backend", default="mpi_a2a", choices=tuple(BACKEND_IDS))
    matrix.add_argument("--gpus-per-node", type=int, default=4)

    sub.add_parser("validate", help="validate all process grids and int64 counts")
    return top


def main() -> int:
    args = parser().parse_args()
    if args.command == "generate":
        spec = make_spec(args.problem, args.np, args.backend, args.gpus_per_node)
        write_case(spec, args.out)
        print(json.dumps(asdict(spec), sort_keys=True))
    elif args.command == "matrix":
        validate_catalog()
        write_matrix(args.output, iter_specs(PROBLEMS, args.backend, args.gpus_per_node))
        print(args.output)
    else:
        validate_catalog()
        print("[PASS] case catalog: NP=1..8192, strong/weak grids, np1=1, int64 counts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
