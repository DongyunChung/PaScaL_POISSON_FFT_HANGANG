# 한강 CaNS–PaScaL 비교 계약

## 수치 문제

- 좌표: cell-centred uniform grid.
- 경계조건: x/y periodic, z homogeneous Neumann (`P-P-N`).
- 해: `cos(pi*x) cos(pi*y) cos(pi*z)`.
- 연속 manufactured RHS: `-3*pi^2*u_exact`.
- domain 길이는 양의 짝수 정수다. 따라서 weak scaling으로 domain을 늘려도
  해와 경계조건이 일관된다.
- CaNS senior standalone driver의 FFT/transpose/tridiagonal/normalization
  수치 커널은 유지한다.

NP256 실행 계획의 Strong 문제는 `256^3`, `512^3`, `1024^3`, `2048^3`이다.
Weak 문제는 GPU당 local grid가 각각 `128^3`, `192^3`, `256^3`, `512^3`이고 전역 y/z grid와
domain 길이가 `(np2,np3)`에 따라 늘어난다. 실제 실행 범위는 [campaign matrix](../benchmarks/campaign_np256.csv)를 따른다. 아래 process-grid 표는 입력 생성기의 지원 범위이며, 이 백업의 공식 캠페인은 NP256까지다.

## 고정 process grid

PaScaL은 항상 `np1=1`이다. 두 solver의 `(np2,np3)`는 다음과 같다.

| NP | np2 | np3 |
|---:|---:|---:|
| 1 | 1 | 1 |
| 2 | 1 | 2 |
| 4 | 2 | 2 |
| 8 | 2 | 4 |
| 16 | 4 | 4 |
| 32 | 4 | 8 |
| 64 | 8 | 8 |
| 128 | 8 | 16 |
| 256 | 16 | 16 |
| 512 | 16 | 32 |
| 1024 | 32 | 32 |
| 2048 | 32 | 64 |
| 4096 | 64 | 64 |
| 8192 | 64 | 128 |

각 rank는 GPU 하나를 사용한다. 실행 전 hostname/local-rank/device UUID를
모아 중복을 검사하고 실제 CUDA device-buffer `MPI_Allreduce`를 통과해야 한다.

## cuDecomp와 backend

두 solver는 `PaScaL_POISSON_FFT/vendor/cuDecomp`에서 한 번만 빌드한 동일
shared install을 링크한다. 기본 bake-off 후보는 `mpi_a2a`, `mpi_p2p_pl`,
`nccl_pl`; NVSHMEM build를 명시적으로 활성화한 경우 `nvshmem_pl`도 후보가
된다. NP 4/64/256의 두 solver transpose rank-max phase 합의 geometric mean이
가장 작은, 모든 대표점에서 correctness를 통과한 backend 하나를
`BACKEND_LOCKED.txt`에 고정한다.

## Timing

- profile과 performance binary를 분리한다.
- 공식 repeat마다 warm-up 5회, timed solve 20회.
- 각 solve의 rank-min/rank-average/rank-max를 reduction한다.
- repeat 값은 20개 rank-max의 평균이다.
- 독립 repeat 세 개의 median이 공식 seconds/solve다.
- initialization, RHS 생성, analytic RMS, 파일 출력은 timer 밖이다.

## Validation gate

공식 완료에는 다음이 모두 필요하다.

1. solver exit code 0, NaN/Inf 없음.
2. 실제 global grid, rank 수, decomposition, backend가 generated metadata와 일치.
3. PaScaL direct-C2I, static operator, 2-RHS optimized markers 존재.
4. 두 analytic RMS의 상대 차이 5% 이하.
5. strong512 RMS가 각 기준값(`4.4370756514e-6`, `4.4370760e-6`)의 5% 이내.
6. rank/GPU mapping과 CUDA-aware MPI preflight PASS.
7. `P_*.PLT` full solution dump 없음.

Managed/unified memory는 공식 build에서 금지한다. HBM OOM 또는 로컬 MPI
count 표현 한계는 `NOT_FIT`으로 기록하고 더 큰 NP를 계속 시험한다. 다른
backend의 diagnostic 결과는 official curve에 합치지 않는다.
