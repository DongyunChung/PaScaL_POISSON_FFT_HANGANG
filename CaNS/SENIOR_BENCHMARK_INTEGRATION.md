# CaNS benchmark source used in this comparison

The executable entry point is based on the senior-provided standalone
`program cans_poisson_bench`, not on the full CFD `program cans` and not on the
previous `mod_poisson_benchmark` wrapper.

Audit copies are included:

- `src/main.f90.senior_original`: exact senior-provided N-N-N benchmark.
- `src/main.f90.ns`: original upstream full-CFD main retained by the senior.
- `src/solver_gpu.f90.senior_original`: exact senior GPU solver before profile hooks.
- `main_poisson_bench.senior_original.f90`: senior's earlier periodic benchmark.

Changes in the active `src/main.f90` are limited to the comparison contract:

1. Generated even strong/weak grids and even-integer domains, with periodic
   x/y and homogeneous Neumann z. The original 512^3, [0,2]^3 case is
   unchanged and remains the regression reference.
2. Continuous manufactured RHS `-3*pi^2*cos(pi*x)cos(pi*y)cos(pi*z)`, matching
   the PaScaL driver exactly.
3. Same warm-up count and timed-iteration count from environment variables.
4. RHS generation and RHS boundary contribution outside the solver timer.
5. Timed API includes spectral solve, null-space mean removal, physical BCs,
   and halo update, matching the operations inside PaScaL's timed routine.
6. Separate performance and detailed-profile executables.  The performance
   executable contains no phase-timing calls in `solver_gpu.f90`.
7. 64-bit global-cell arithmetic, input-contract assertions, and an explicit
   machine-readable cuDecomp backend marker for large-scale validation.

No FFT, cuDecomp transpose, tridiagonal, eigenvalue, or normalization
numerical statement from the senior CaNS solver was changed.
