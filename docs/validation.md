# Cleanup validation

The following checks passed on the reorganized source tree:

- Shell syntax checks and nine Python offline contract/unit test groups.
- Static TDMA CPU reference tests (2 and 4 ranks, 25 RHS; maximum errors 2.22e-16 and 3.33e-16 respectively).
- Slurm argument helper test.
- 55-stage campaign plan generation (31 strong and 19 weak timing cases).
- Byte-for-byte comparison of retained Fortran, C, C++ and CUDA source files against the original backup.

These tests do not compile GPU code or establish GH200 runtime correctness. Rerun `source ./hangang_env.sh`, `make`, `make verify`, and the actual Slurm campaign on Hangang for runtime verification.
