# Hangang GH200 Poisson Solver Benchmark

A reproducible GPU benchmark comparing the FFT-based Poisson solvers in **CaNS** and **PaScaL_POISSON_FFT** on KISTI Hangang. Both implementations use a shared cuDecomp build, a matched process decomposition and communication backend, and one MPI rank per GH200 GPU.

## Requirements

- KISTI Hangang (Grace ARM64 + NVIDIA GH200, four GPUs per node), Slurm allocation supporting up to 256 GPUs.
- Site-native `PrgEnv-nvidia`, NVHPC 25.3, CUDA 12.8, Cray MPICH 9.0.1 with CUDA-12-compatible GPU Transport Layer (GTL), NCCL and libfabric.
- GNU Make, CMake (site configuration uses 4.2.3), and Python 3.10 or newer.

The environment script deliberately pins the CUDA-12 stack to match the November 2026 driver environment. Do not mix CUDA 13 and CUDA 12 GTL/runtime libraries. The site software stack and allocation policies may change.

## Quick start

From the repository root on the Hangang login node:

```bash
cp hangang_site.conf.example hangang_site.conf
# Edit the local configuration and enter the approved allocation and comment.
# The site-specific config is ignored by Git.
source ./hangang_env.sh
make BUILD_JOBS=8
make verify
```

Check that each step succeeds before continuing. Use a fresh shell if changing toolchains. To submit the complete benchmark (set the values to your own approved Slurm allocation; consult `showappl` for the comment):

```bash
export HANGANG_ACCOUNT='<your account>'
export HANGANG_PARTITION=natStr
export HANGANG_COMMENT='<approved comment>'
sbatch --exclusive --partition="$HANGANG_PARTITION" \
  --account="$HANGANG_ACCOUNT" --comment="$HANGANG_COMMENT" \
  --export=ALL slurm/np256_campaign.sbatch
```

The single submission starts the probe; each successful job submits its successor with an `afterok` dependency. The chain contains 55 stages: one hardware probe, three backend bake-offs (4/64/256 GPUs), one paired smoke test (4 GPUs), 31 strong-scaling cases and 19 weak-scaling cases. It stops on failure. The allocation must permit submitting the successor while the current job is running.

## Benchmark matrix

| Scaling | Grid | GPU counts |
|---|---|---|
| Strong | 256³, 512³ global | 1, 2, 4, 8, 16, 32, 64, 128, 256 |
| Strong | 1024³ global | 2, 4, 8, 16, 32, 64, 128, 256 |
| Strong | 2048³ global | 16, 32, 64, 128, 256 |
| Weak | 128³, 192³, 256³ per GPU | 1, 4, 16, 64, 256 |
| Weak | 512³ per GPU | 1, 4, 16, 64 |

The exact archived campaign is retained in [`benchmarks/campaign_np256.csv`](benchmarks/campaign_np256.csv). Inputs are generated at runtime. Each paired timing uses five warm-ups, 20 measured solves per repeat, and three repeats. The representative time is the median of the three repeat means of per-solve rank-max elapsed times. `CASE_NOT_FIT` is a memory-fit outcome, not a timing measurement. See [benchmark methodology](docs/benchmark-method.md).

This source snapshot's campaign is **not** identical to the later report's weak-scaling data set. In particular, the archived `weak512` campaign stops at 64 GPUs. No campaign points have been silently added or changed.

## Results

For initial Slurm job ID `<id>`:

- `results_hangang/np256_<id>/CAMPAIGN_STATUS`: overall status.
- `results_hangang/np256_<id>_strong/summary_all.md`: strong-scaling summary.
- `results_hangang/np256_<id>_weak/summary_all.md`: weak-scaling summary.
- `slurm_logs_hangang/np256_<id>/`: chained job logs.

Check `squeue -u "$USER"` and the status files. The initial submission is not a success indication. Output directories and local configurations are excluded from Git.

## Optional workflows

The standard workflow needs only the environment script, Makefile and campaign submission above. For debugging, manual sweeps or independent profiling, see [advanced usage](docs/advanced.md). To list the campaign without submitting jobs:

```bash
python3 tools/np256_campaign_chain.py plan
```

Offline checks (no Slurm, GPU or compilation required):

```bash
bash scripts/validate_hangang_package.sh
bash tools/test_slurm_helpers.sh
```

## Repository layout

```text
CaNS/                   CaNS benchmark and upstream dependencies
PaScaL_POISSON_FFT/     FFT Poisson solver, TDMA and shared cuDecomp
benchmarks/             Archived NP256 campaign matrix
scripts/                Optional manual workflows and environment helpers
slurm/                  Internal job entrypoints and workers
tools/                  Case generation, validation, reporting and controllers
docs/                   Benchmark methodology and advanced usage
Makefile                Hierarchical build
hangang_env.sh           Site toolchain setup
```

## Provenance and licensing

This is a source-only cleanup of the 2026-11-10 Hangang NP256 backup. Solver sources and the active build and automated experiment logic are preserved; generated binaries, caches, logs and account-specific configuration are not distributed. Offline checks were run after the cleanup; the GH200 build and runtime have **not** been rerun for this reorganized tree.

Existing third-party license and attribution files remain in their respective source directories (including CaNS, 2DECOMP&FFT, cuDecomp and diezDecomp). The supplied backup does not establish a repository-wide license or a license grant for all PaScaL and project-specific code. Confirm publication rights and the appropriate project license before making the repository public.
