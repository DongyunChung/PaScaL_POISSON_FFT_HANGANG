! -
!
! Matched CaNS/PaScaL Poisson benchmark.
!
! BASE: senior-provided standalone program `cans_poisson_bench`.
! The CaNS solver and numerical kernels are unchanged.  This driver changes
! only the manufactured problem, timing protocol, and machine-readable output
! so the same generated P-P-N problem and timed API are used by PaScaL.
!
! Problem:
!   domain       [0,Lx] x [0,Ly] x [0,Lz], with even-integer lengths
!   BC           periodic x/y, homogeneous Neumann z
!   exact        cos(pi*x) cos(pi*y) cos(pi*z)
!   RHS          -3*pi^2 * exact  (continuous manufactured RHS)
!   grid         uniform cell-centred strong/weak-scaling mesh
!
program cans_poisson_bench
  use, intrinsic :: iso_c_binding, only: C_PTR
  use, intrinsic :: iso_fortran_env, only: int64
  use mpi
  use decomp_2d
  use mod_bound          , only: boundp,updt_rhs_b
  use mod_common_mpi     , only: myid,ierr,dinfo_ptdma
  use mod_fft            , only: fftend
  use mod_initgrid       , only: initgrid
  use mod_initmpi        , only: initmpi
  use mod_initsolver     , only: initsolver
  use mod_param          , only: ng,l,dl,dli,gtype,gr,cbcpre,bcpre,dims, &
                                 nb,is_bound,is_poisson_pcr_tdma,read_input, &
                                 cudecomp_t_comm_backend
  use mod_solve_helmholtz, only: rhs_bound
#if !defined(_OPENACC)
  use mod_solver         , only: solver
#else
  use mod_solver_gpu     , only: solver => solver_gpu
  use mod_workspaces     , only: init_wspace_arrays,set_cufft_wspace,cudecomp_finalize
  use mod_common_cudecomp, only: istream_acc_queue_1,ap_z_ptdma
#endif
#if defined(_CANS_DETAILED_PROFILE)
  use mod_cans_phase_profile, only: cans_profile_enable,cans_profile_reset, &
                                    cans_phase_begin,cans_phase_end, &
                                    cans_profile_report
#if defined(_OPENACC)
  use cudafor, only: cudaProfilerStart,cudaProfilerStop
#endif
#endif
  use mod_types
  implicit none

  integer, dimension(3) :: lo,hi,n,n_x_fft,n_y_fft,lo_z,hi_z,n_z
  real(rp), allocatable, dimension(:,:,:) :: pp
  real(rp), allocatable, dimension(:,:)   :: lambdaxyp
  real(rp), allocatable, dimension(:)     :: ap,bp,cp
  integer, dimension(3) :: n_z_d
  real(rp), allocatable, dimension(:,:,:) :: ap_d,cp_d
  logical :: is_ptdma_update_p
  real(rp) :: normfftp
  type(rhs_bound) :: rhsbp
#if !defined(_OPENACC) || defined(_USE_HIP)
  type(C_PTR), dimension(2,2) :: arrplanp
#else
  integer, dimension(2,2) :: arrplanp
#endif
  real(rp), allocatable, dimension(:) :: dzc,dzf,zc,zf,dzci,dzfi, &
                                         dzc_g,dzf_g,zc_g,zf_g,dzci_g,dzfi_g

  integer :: warmup_solves,timed_solves,iter,nprocs
  integer(int64) :: global_cells
  real(rp), parameter :: pi_bench = acos(-1._rp)
  real(rp) :: rms_error,linf_error
  double precision :: t0,batch_start,batch_elapsed_local,batch_elapsed_max
  double precision, allocatable :: elapsed(:),time_min(:),time_sum(:),time_max(:)
  double precision :: avg_min,avg_rank,avg_max

  call MPI_INIT(ierr)
  call MPI_COMM_RANK(MPI_COMM_WORLD,myid,ierr)
  call MPI_COMM_SIZE(MPI_COMM_WORLD,nprocs,ierr)
  call read_input(myid)
  call validate_contract()
  global_cells = product(int(ng,int64))
  call read_env_int('CANS_WARMUP',5,0,warmup_solves)
  call read_env_int('CANS_ITERS',20,1,timed_solves)

  call initmpi(ng,dims,cbcpre,lo,hi,n,n_x_fft,n_y_fft,lo_z,hi_z,n_z,nb,is_bound)

  allocate(pp(0:n(1)+1,0:n(2)+1,0:n(3)+1))
  allocate(lambdaxyp(n_z(1),n_z(2)))
  allocate(ap(n_z(3)),bp(n_z(3)),cp(n_z(3)))
  if(is_poisson_pcr_tdma) then
#if defined(_OPENACC)
    n_z_d(:) = ap_z_ptdma%shape(:)
#else
    n_z_d(:) = dinfo_ptdma%zsz(:)
#endif
    allocate(ap_d(n_z_d(1),n_z_d(2),n_z_d(3)), &
             cp_d(n_z_d(1),n_z_d(2),n_z_d(3)))
  end if
  allocate(dzc(0:n(3)+1),dzf(0:n(3)+1),zc(0:n(3)+1),zf(0:n(3)+1), &
           dzci(0:n(3)+1),dzfi(0:n(3)+1))
  allocate(dzc_g(0:ng(3)+1),dzf_g(0:ng(3)+1),zc_g(0:ng(3)+1),zf_g(0:ng(3)+1), &
           dzci_g(0:ng(3)+1),dzfi_g(0:ng(3)+1))
  allocate(rhsbp%x(n(2),n(3),0:1),rhsbp%y(n(1),n(3),0:1),rhsbp%z(n(1),n(2),0:1))

  call initgrid(gtype,ng(3),gr,l(3),dzc_g,dzf_g,zc_g,zf_g, &
                cbcpre(0,3)//cbcpre(1,3) == 'PP')
  call validate_uniform_z(dzf_g)

  !$acc enter data copyin(lo,hi,n) async(1)
  !$acc enter data copyin(dl,dli,l) async(1)
  !$acc enter data copyin(zc_g,zf_g,dzc_g,dzf_g) async(1)
  !$acc enter data create(zc,zf,dzc,dzf,dzci,dzfi,dzci_g,dzfi_g) async(1)
  call initialize_local_grid()

  call initsolver(ng,n_x_fft,n_y_fft,lo_z,hi_z,dli,dzci_g,dzfi_g, &
                  cbcpre,bcpre(:,:),lambdaxyp,['c','c','c'],ap,bp,cp, &
                  arrplanp,normfftp,rhsbp%x,rhsbp%y,rhsbp%z)
  !$acc enter data copyin(lambdaxyp,ap,bp,cp) async(1)
  !$acc enter data copyin(rhsbp,rhsbp%x,rhsbp%y,rhsbp%z) async(1)
  if(is_poisson_pcr_tdma) then
    !$acc enter data create(ap_d,cp_d) async(1)
  end if
  !$acc wait(1)
#if defined(_OPENACC)
  call init_wspace_arrays()
  call set_cufft_wspace(pack(arrplanp,.true.),istream_acc_queue_1)
#endif
  !$acc enter data create(pp)
  is_ptdma_update_p = .true.

  if(myid == 0) then
    write(*,'(/,A)') '================ CaNS matched Poisson benchmark ================'
    write(*,'(A,3(1X,I0))') '[CANS-BENCH] Global cells:',ng
    write(*,'(A,1X,I0)') '[CANS-BENCH] Global cell count int64:',global_cells
    write(*,'(A,3(1X,F8.3))') '[CANS-BENCH] Domain lengths:',l
    write(*,'(A,2(1X,I0))') '[CANS-BENCH] cuDecomp process grid:',dims
    write(*,'(A,1X,A)') '[CANS-BENCH] cuDecomp backend:', &
                         trim(cudecomp_backend_name(cudecomp_t_comm_backend))
    write(*,'(A,I0)') '[CANS-BENCH] MPI ranks:',nprocs
    write(*,'(A)') '[CANS-BENCH] Driver: senior standalone cans_poisson_bench (matched adapter)'
    write(*,'(A)') '[CANS-BENCH] BC: P-P-N; exact = cos(pi*x)cos(pi*y)cos(pi*z)'
    write(*,'(A)') '[CANS-BENCH] RHS: continuous -3*pi^2*u_exact'
    write(*,'(A)') '[CANS-BENCH] RHS generation/RHS-BC update/final RMS are outside timers.'
    write(*,'(A)') '[CANS-BENCH] Timed API: spectral solve + mean elimination + BC/halo.'
#if defined(_CANS_DETAILED_PROFILE)
    write(*,'(A)') '[CANS-BUILD] detailed profile'
#else
    write(*,'(A)') '[CANS-BUILD] performance'
#endif
    write(*,'(A,I0)') '[CANS-BENCH] Warm-up solves:',warmup_solves
    write(*,'(A,I0)') '[CANS-BENCH] Timed solves:',timed_solves
    write(*,'(A,/)') '=================================================================='
  end if

#if defined(_CANS_DETAILED_PROFILE)
  call cans_profile_enable(.false.)
#endif
  do iter=1,warmup_solves
    call prepare_rhs()
    call solve_complete()
  end do
  !$acc wait
  call MPI_BARRIER(MPI_COMM_WORLD,ierr)

#if defined(_CANS_DETAILED_PROFILE)
  call cans_profile_reset()
  call cans_profile_enable(.true.)
  call prepare_rhs()
  call MPI_BARRIER(MPI_COMM_WORLD,ierr)
  t0 = MPI_WTIME()
#if defined(_OPENACC)
  call cudaProfilerStart()
#endif
  call solve_complete()
  !$acc wait
#if defined(_OPENACC)
  call cudaProfilerStop()
#endif
  t0 = MPI_WTIME()-t0
  call cans_profile_enable(.false.)
  call cans_profile_report()
  call MPI_REDUCE(t0,avg_max,1,MPI_DOUBLE_PRECISION,MPI_MAX,0,MPI_COMM_WORLD,ierr)
  if(myid == 0) write(*,'(A,1X,ES13.6)') &
       '[CANS-DEBUG] Warmed profiled end-to-end solve',avg_max
#else
  allocate(elapsed(timed_solves),time_min(timed_solves), &
           time_sum(timed_solves),time_max(timed_solves))
  elapsed = 0.d0
  time_min = 0.d0
  time_sum = 0.d0
  time_max = 0.d0

  call MPI_BARRIER(MPI_COMM_WORLD,ierr)
  batch_start = MPI_WTIME()
  do iter=1,timed_solves
    call prepare_rhs()
    t0 = MPI_WTIME()
    call solve_complete()
    !$acc wait
    elapsed(iter) = MPI_WTIME()-t0
  end do
  batch_elapsed_local = MPI_WTIME()-batch_start

  call MPI_REDUCE(elapsed,time_min,timed_solves,MPI_DOUBLE_PRECISION,MPI_MIN,0, &
                  MPI_COMM_WORLD,ierr)
  call MPI_REDUCE(elapsed,time_sum,timed_solves,MPI_DOUBLE_PRECISION,MPI_SUM,0, &
                  MPI_COMM_WORLD,ierr)
  call MPI_REDUCE(elapsed,time_max,timed_solves,MPI_DOUBLE_PRECISION,MPI_MAX,0, &
                  MPI_COMM_WORLD,ierr)
  call MPI_REDUCE(batch_elapsed_local,batch_elapsed_max,1,MPI_DOUBLE_PRECISION,MPI_MAX,0, &
                  MPI_COMM_WORLD,ierr)
  if(myid == 0) then
    avg_min  = sum(time_min)/dble(timed_solves)
    avg_rank = sum(time_sum)/dble(timed_solves*nprocs)
    avg_max  = sum(time_max)/dble(timed_solves)
    write(*,'(/,A)') '================ CaNS Poisson performance ================='
    write(*,'(A)') 'Columns: rank-min / rank-avg / rank-max [seconds/solve]'
    write(*,'(A,3(1X,ES13.6))') '[CANS-PERF] Steady-state average', &
                                 avg_min,avg_rank,avg_max
    write(*,'(A,1X,ES13.6)') '[CANS-PERF] Best critical-path solve',minval(time_max)
    write(*,'(A,1X,ES13.6)') '[CANS-PERF] Worst critical-path solve',maxval(time_max)
    write(*,'(A,1X,ES13.6)') '[CANS-PERF] Critical-path solves/second',1.d0/avg_max
    write(*,'(A,1X,ES13.6)') '[CANS-PERF] Batch wall/solve including RHS reset', &
                              batch_elapsed_max/dble(timed_solves)
    write(*,'(A,/)') '============================================================'
  end if
  deallocate(elapsed,time_min,time_sum,time_max)
#endif

  ! Recompute one final solution after all timing/profile intervals.
#if defined(_CANS_DETAILED_PROFILE)
  call cans_profile_enable(.false.)
#endif
  call prepare_rhs()
  call solve_complete()
  !$acc wait
  call compute_errors(rms_error,linf_error)
  if(myid == 0) then
    write(*,'(A,1X,ES18.10)') &
      '[CANS-CORRECTNESS] RMS error against analytic solution:',rms_error
    write(*,'(A,1X,ES18.10)') &
      '[CANS-CORRECTNESS] Linf error against analytic solution:',linf_error
  end if

  call fftend(arrplanp)
  call decomp_2d_finalize
#if defined(_OPENACC)
  call cudecomp_finalize
#endif
  call MPI_FINALIZE(ierr)

contains

  subroutine read_env_int(name,default_value,min_value,value)
    character(len=*), intent(in) :: name
    integer, intent(in) :: default_value,min_value
    integer, intent(out) :: value
    character(len=64) :: text
    integer :: length,status,ios,tmp
    value = default_value
    text = ''
    call get_environment_variable(name,text,length,status)
    if(status == 0 .and. length > 0) then
      read(text(1:length),*,iostat=ios) tmp
      if(ios == 0 .and. tmp >= min_value) value = tmp
    end if
  end subroutine read_env_int

  subroutine validate_contract()
    real(rp), parameter :: tol = 100._rp*epsilon(1._rp)
    logical :: ok
    ok = all(ng > 0) .and. all(mod(ng,2) == 0) .and. &
         all(l > 0._rp) .and. &
         maxval(abs(0.5_rp*l-real(nint(0.5_rp*l),rp))) <= tol .and. &
         abs(gr) <= tol .and. &
         (.not.is_poisson_pcr_tdma) .and. &
         product(dims) == nprocs .and. &
         all(cbcpre(:,1) == ['P','P']) .and. &
         all(cbcpre(:,2) == ['P','P']) .and. &
         all(cbcpre(:,3) == ['N','N'])
    if(.not.ok) then
      if(myid == 0) then
        write(*,'(A)') '[CANS-BENCH][ERROR] Input violates matched comparison contract.'
        write(*,'(A)') '[CANS-BENCH][ERROR] Required: positive even grid, even-integer L, gr=0, P-P-N.'
        write(*,'(A)') '[CANS-BENCH][ERROR] Also requires regular Z solve and product(dims)=MPI ranks.'
      end if
      call MPI_ABORT(MPI_COMM_WORLD,91,ierr)
    end if
  end subroutine validate_contract

  subroutine validate_uniform_z(dzf_global)
    real(rp), intent(in), dimension(0:) :: dzf_global
    real(rp) :: error,tol
    error = maxval(abs(dzf_global(1:ng(3))-dl(3)))
    tol = 100._rp*epsilon(1._rp)*max(1._rp,abs(dl(3)))
    if(error > tol) then
      if(myid == 0) write(*,'(A,1X,ES18.10)') &
        '[CANS-BENCH][ERROR] Nonuniform z grid; max |dz-dl(3)|:',error
      call MPI_ABORT(MPI_COMM_WORLD,92,ierr)
    end if
  end subroutine validate_uniform_z

  subroutine initialize_local_grid()
    integer :: kk,k_local
    !$acc parallel loop default(present) private(k_local) async(1)
    do kk=lo(3)-1,hi(3)+1
      k_local = kk-(lo(3)-1)
      zc(k_local) = zc_g(kk)
      zf(k_local) = zf_g(kk)
      dzc(k_local) = dzc_g(kk)
      dzf(k_local) = dzf_g(kk)
      dzci(k_local) = 1._rp/dzc_g(kk)
      dzfi(k_local) = 1._rp/dzf_g(kk)
    end do
    !$acc data copy(ng) async(1)
    !$acc parallel loop default(present) async(1)
    do kk=0,ng(3)+1
      dzci_g(kk) = 1._rp/dzc_g(kk)
      dzfi_g(kk) = 1._rp/dzf_g(kk)
    end do
    !$acc end data
    !$acc update self(zc,dzc,dzci_g,dzfi_g) async(1)
    !$acc wait(1)
  end subroutine initialize_local_grid

  subroutine prepare_rhs()
    integer :: i,j,k
    real(rp) :: x,y,z
    !$acc parallel loop collapse(3) default(present) private(x,y,z) async(1)
    do k=1,n(3)
      do j=1,n(2)
        do i=1,n(1)
          x = (real(lo(1)+i-1,rp)-0.5_rp)*dl(1)
          y = (real(lo(2)+j-1,rp)-0.5_rp)*dl(2)
          z = zc(k)
          pp(i,j,k) = -3._rp*pi_bench*pi_bench &
                      *cos(pi_bench*x)*cos(pi_bench*y)*cos(pi_bench*z)
        end do
      end do
    end do
    !$acc wait(1)
    call updt_rhs_b(['c','c','c'],cbcpre,n,is_bound, &
                    rhsbp%x,rhsbp%y,rhsbp%z,pp)
    !$acc wait(1)
  end subroutine prepare_rhs

  subroutine eliminate_mean_device()
    real(rp) :: local_sum,global_sum,mean_value
    integer :: i,j,k
    ! solver_gpu enqueues its final inverse/copy on queue 1.  The explicit wait
    ! is required before the reduction and is part of the timed solver API.
    !$acc wait(1)
    local_sum = 0._rp
    !$acc parallel loop collapse(3) default(present) reduction(+:local_sum)
    do k=1,n(3)
      do j=1,n(2)
        do i=1,n(1)
          local_sum = local_sum + pp(i,j,k)
        end do
      end do
    end do
    call MPI_ALLREDUCE(local_sum,global_sum,1,MPI_REAL_RP,MPI_SUM, &
                       MPI_COMM_WORLD,ierr)
    mean_value = global_sum/real(global_cells,rp)
    !$acc parallel loop collapse(3) default(present) firstprivate(mean_value) async(1)
    do k=1,n(3)
      do j=1,n(2)
        do i=1,n(1)
          pp(i,j,k) = pp(i,j,k)-mean_value
        end do
      end do
    end do
  end subroutine eliminate_mean_device

  subroutine solve_complete()
    if(is_poisson_pcr_tdma) then
      call solver(n,ng,arrplanp,normfftp,lambdaxyp,ap,bp,cp,cbcpre, &
                  ['c','c','c'],pp,is_ptdma_update_p,ap_d,cp_d)
    else
      call solver(n,ng,arrplanp,normfftp,lambdaxyp,ap,bp,cp,cbcpre, &
                  ['c','c','c'],pp,is_ptdma_update_p)
    end if
#if defined(_CANS_DETAILED_PROFILE)
    call cans_phase_begin(12)
#endif
    call eliminate_mean_device()
#if defined(_CANS_DETAILED_PROFILE)
    call cans_phase_end(12)
    call cans_phase_begin(13)
#endif
    call boundp(cbcpre,n,bcpre,nb,is_bound,dl,dzc,pp)
#if defined(_CANS_DETAILED_PROFILE)
    call cans_phase_end(13)
#endif
  end subroutine solve_complete

  subroutine compute_errors(rms,linf)
    real(rp), intent(out) :: rms,linf
    real(rp) :: local_sq,global_sq,local_inf,global_inf
    real(rp) :: x,y,z,exact_value,difference
    integer :: i,j,k
    !$acc update self(pp)
    local_sq = 0._rp
    local_inf = 0._rp
    do k=1,n(3)
      z = zc(k)
      do j=1,n(2)
        y = (real(lo(2)+j-1,rp)-0.5_rp)*dl(2)
        do i=1,n(1)
          x = (real(lo(1)+i-1,rp)-0.5_rp)*dl(1)
          exact_value = cos(pi_bench*x)*cos(pi_bench*y)*cos(pi_bench*z)
          difference = pp(i,j,k)-exact_value
          local_sq = local_sq+difference*difference
          local_inf = max(local_inf,abs(difference))
        end do
      end do
    end do
    call MPI_ALLREDUCE(local_sq,global_sq,1,MPI_REAL_RP,MPI_SUM,MPI_COMM_WORLD,ierr)
    call MPI_ALLREDUCE(local_inf,global_inf,1,MPI_REAL_RP,MPI_MAX,MPI_COMM_WORLD,ierr)
    rms = sqrt(global_sq/real(global_cells,rp))
    linf = global_inf
  end subroutine compute_errors

  function cudecomp_backend_name(backend) result(name)
    integer, intent(in) :: backend
    character(len=16) :: name
    select case(backend)
    case(1)
      name = 'mpi_p2p'
    case(2)
      name = 'mpi_p2p_pl'
    case(3)
      name = 'mpi_a2a'
    case(4)
      name = 'nccl'
    case(5)
      name = 'nccl_pl'
    case(6)
      name = 'nvshmem'
    case(7)
      name = 'nvshmem_pl'
    case(8)
      name = 'nvshmem_sm'
    case default
      name = 'unknown'
    end select
  end function cudecomp_backend_name

end program cans_poisson_bench
