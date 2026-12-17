# Advanced usage

Run commands from the repository root after `source ./hangang_env.sh` and a successful build. The normal workflow is the self-chaining Slurm campaign in the main README. Do not run a manual sweep concurrently with that campaign.

## Manual preparation and timing

```bash
bash scripts/01_probe_hangang.sh
bash scripts/03_backend_bakeoff.sh
bash scripts/04_validation_smoke.sh
CONTROLLER_FOREGROUND=1 bash scripts/08a_production_timing_strong.sh
CONTROLLER_FOREGROUND=1 bash scripts/08b_production_timing_weak.sh
```

Rebuild an existing sweep summary with `bash scripts/07_summarize_all.sh <SWEEP_ID>`. The manual scripts and automatic chain preserve the original NP256 campaign.

## Profiling

Profiling is separate from the official timing experiment. After manual preflight, use the common profile submission tool with one of the existing modes:

```bash
bash tools/submit_production_profile.sh nsys
bash tools/submit_production_profile.sh ncu_basic
bash tools/submit_production_profile.sh ncu_hotspot
```

The configuration `production_profile_case.conf` defaults to strong2048, NP64, NCCL, 24 preliminary solves, and one captured solve (the 25th). Override the profile options via environment variables. Optional one-GPU smoke scripts in `scripts/` exercise timing and the three profiler modes.

## Environment and recovery

If `source ./hangang_env.sh` fails, inspect the loaded site modules; do not force a mixed CUDA runtime. Check `readelf -d "$HANGANG_MPI_GTL_SO"` for `libcudart.so.12`, and `make verify` after building. `make clean-build` removes shared build/install outputs; application Makefiles clean their own targets during a new build.

Scripts transferred via Windows may lose execute permissions. From Linux, restore them with `find scripts tools slurm -type f \( -name '*.sh' -o -name '*.slurm' -o -name '*.sbatch' \) -exec chmod u+x {} +` and `chmod u+x tools/python_runtime/bin/python3`.
