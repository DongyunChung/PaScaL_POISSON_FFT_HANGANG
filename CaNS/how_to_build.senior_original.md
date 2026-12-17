neuron amd_a100nv_8에서 빌드방법.

  ---
  GPU 빌드 순서

  1단계: 모듈 로드

  module load nvhpc/25.11_cuda12    # NVIDIA HPC SDK (nvfortran 컴파일러)

  2단계: 서브모듈 초기화 (의존성 가지는 라이브러리 clone)

  cd /scratch/<path>/CaNS
  git submodule update --init --recursive

  3단계: build.conf 수정

  CaNS디렉토리에 생성.

  cat > build.conf << 'EOF'
  FCOMP=NVIDIA
  FFLAGS_OPT=1
  FFLAGS_OPT_MAX=0
  FFLAGS_DEBUG=0
  FFLAGS_DEBUG_MAX=0
  SINGLE_PRECISION=0
  GPU=1
  USE_DIEZDECOMP=0
  USE_HDF5=0
  USE_ADIOS2=0
  EOF

  - FCOMP=NVIDIA → nvfortran 사용
  - GPU=1 → OpenACC 활성화 (-acc -cuda -gpu=cc60,cc70,cc80)
  - USE_DIEZDECOMP=0 → cuDecomp 사용 (NVIDIA GPU용, 기본값)

  4단계: 외부 라이브러리 빌드

  make libs

  2decomp-fft + cuDecomp를 빌드합니다 (cuDecomp는 CMake 사용).

  ** 실패했을 경우
  ```
  dependencies/external.mk 11번째 줄을:
  cd $(LIBS_DIR)/cuDecomp && mkdir -p build && cd build && cmake .. && make -j
  아래처럼 수정:
  cd $(LIBS_DIR)/cuDecomp && mkdir -p build && cd build && cmake .. -DNVHPC_CUDA_VERSION=12.9 && make -j

  그 후:
  make libsclean
  make libs
  ```

  5단계: CaNS 빌드

  make

  빌드 성공 시 run/cans 실행파일이 생성됩니다.

  6단계: 실행 전 환경 설정

  cuDecomp는 동적 링크이므로 매번 실행 전에 설정 필요합니다:

  export LD_LIBRARY_PATH=$PWD/dependencies/cuDecomp/build/lib:$LD_LIBRARY_PATH

  7단계 빌드 확인 예제 실행
  # cuDecomp 동적 라이브러리 경로 설정 (실행마다 필요)
  export LD_LIBRARY_PATH=$PWD/dependencies/cuDecomp/build/lib:$LD_LIBRARY_PATH

  # 실행 디렉토리에 실행파일 복사
  make run

  # taylor_green_vortex_2d input으로 교체
  cp examples/taylor_green_vortex_2d/input.nml run/

  # 실행 (GPU 1장, MPI 1프로세스)
  cd run
  mpirun -n 1 ./cans


--- 

poisson scalability test

  # 기존 main.f90 백업 및 벤치마크 버전으로 교체
  cp src/main.f90 src/main.f90.ns
  cp src/main_poisson_bench.f90 src/main.f90
  mv src/main_poisson_bench.f90 main_poisson_bench.f90 
  
  # 빌드
  make clean && make

  # 복원할 때:
  cp src/main.f90.ns src/main.f90
  mv main_poisson_bench.f90 src/main_poisson_bench.f90   # 돌려놓기
  make clean && make

  # run/ 디렉토리에 복사
  make run  

  그리고 run/input.nml을 triperiodic 설정으로 맞춥니다:
  
  &dns
  ng(1:3) = 128, 128, 128          ! 벤치마크할 격자 크기
  l(1:3)  = 6.283185307179586, 6.283185307179586, 6.283185307179586  ! 2π
  gtype = 1, gr = 0.               ! 균일 격자 (필수)
  cbcpre(0:1,1:3) = 'P','P', 'P','P', 'P','P'
  bcpre(0:1,1:3)  = 0.,0., 0.,0., 0.,0.
  dims(1:2) = 0, 0
  /
  &numerics
  is_poisson_pcr_tdma = F
  /

  실행:
  cd run
  export LD_LIBRARY_PATH=../dependencies/cuDecomp/build/lib:$LD_LIBRARY_PATH
  mpirun -n 1 ./cans

  출력 예시:
  *** CaNS Poisson Solver Benchmark ***
  Grid        :  128  x  128  x  128
  MPI ranks   :  1  x  1  =  1
  N solves    :  100
  ...
  --- Verification ---
  L2   error:  1.23E-14
  Linf error:  2.45E-14

  --- Timing ( 100 solves) ---
  Per-solve wall time (s): avg =  0.0045 ...
  Grid pts/s (avg)       :  4.7E+08
  
  scalability 테스트는 dims(1:2) = 2, 2 (4 GPU) 식으로 바꾸고 mpirun -n 4로 실행하면 됩니다. 원본 복원은:
  cp src/main.f90.ns src/main.f90