! -
!
! CaNS Poisson solver benchmark
!
! Solves ∇²p = f with analytic RHS and verifies against exact solution.
! Reports L2/Linf errors and wall-clock time per solve.
!
! Recommended input.nml settings (triperiodic):
!   ng(1:3) = 128, 128, 128   (or whatever grid size to benchmark)
!   l(1:3)  = 6.283185307179586, 6.283185307179586, 6.283185307179586  (2π each)
!   gtype = 1, gr = 0.         (uniform grid)
!   cbcpre(0:1,1:3) = 'P','P', 'P','P', 'P','P'
!   bcpre(0:1,1:3)  = 0., 0.,  0., 0.,  0., 0.
!   dims(1:2) = 0, 0           (auto MPI decomposition)
!   is_poisson_pcr_tdma = F
!
! -
program cans_poisson_bench
  use, intrinsic :: iso_fortran_env, only: compiler_version
  use, intrinsic :: iso_c_binding  , only: C_PTR
  use mpi
  use decomp_2d
  use mod_bound          , only: updt_rhs_b
  use mod_common_mpi     , only: myid,ierr,dinfo_ptdma
  use mod_fft            , only: fftini,fftend
  use mod_initgrid       , only: initgrid
  use mod_initmpi        , only: initmpi
  use mod_initsolver     , only: initsolver
  use mod_param          , only: ng,l,dl,dli, &
                                 gtype,gr, &
                                 cbcpre,bcpre, &
                                 dims, &
                                 nb,is_bound, &
                                 is_poisson_pcr_tdma, &
                                 read_input
  use mod_solve_helmholtz, only: rhs_bound
#if !defined(_OPENACC)
  use mod_solver         , only: solver
#else
  use mod_solver_gpu     , only: solver => solver_gpu
  use mod_workspaces     , only: init_wspace_arrays,set_cufft_wspace,cudecomp_finalize
  use mod_common_cudecomp, only: istream_acc_queue_1,ap_z_ptdma
#endif
  use mod_types
  implicit none
  !
  integer , dimension(3) :: lo,hi,n,n_x_fft,n_y_fft,lo_z,hi_z,n_z
  real(rp), allocatable, dimension(:,:,:) :: pp
  real(rp), allocatable, dimension(:,:)   :: lambdaxyp
  real(rp), allocatable, dimension(:)     :: ap,bp,cp
  integer , dimension(3) :: n_z_d
  real(rp), allocatable, dimension(:,:,:) :: ap_d,cp_d
  logical  :: is_ptdma_update_p
  real(rp) :: normfftp
  type(rhs_bound) :: rhsbp
#if !defined(_OPENACC) || defined(_USE_HIP)
  type(C_PTR), dimension(2,2) :: arrplanp
#else
  integer  , dimension(2,2) :: arrplanp
#endif
  real(rp), allocatable, dimension(:) :: dzc,dzf,zc,zf,dzci,dzfi, &
                                         dzc_g,dzf_g,zc_g,zf_g,dzci_g,dzfi_g
  !
  real(rp), parameter :: pi = acos(-1._rp)
  integer  :: i,j,k,kk,isolve,nsolve
  real(rp) :: xc,yc,kx,ky,kz,rhs_factor
  real(rp) :: p_exact,err_l2_local,err_linf_local,err_l2,err_linf
  real(rp) :: t_start,t_end,t_solve,t_min,t_max,t_avg
  !
  nsolve = 100  ! number of timed solver calls
  !
  call MPI_INIT(ierr)
  call MPI_COMM_RANK(MPI_COMM_WORLD,myid,ierr)
  !
  call read_input(myid)
  !
  call initmpi(ng,dims,cbcpre,lo,hi,n,n_x_fft,n_y_fft,lo_z,hi_z,n_z,nb,is_bound)
  !
  ! --- allocate ---
  !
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
  !
  ! --- grid initialization ---
  !
  call initgrid(gtype,ng(3),gr,l(3),dzc_g,dzf_g,zc_g,zf_g,cbcpre(0,3)//cbcpre(1,3) == 'PP')
  !$acc enter data copyin(lo,hi,n) async(1)
  !$acc enter data copyin(dl,dli,l) async(1)
  !$acc enter data copyin(zc_g,zf_g,dzc_g,dzf_g) async(1)
  !$acc enter data create(zc,zf,dzc,dzf,dzci,dzfi,dzci_g,dzfi_g) async(1)
  !
  !$acc parallel loop default(present) private(k) async(1)
  do kk=lo(3)-1,hi(3)+1
    k = kk-(lo(3)-1)
    zc( k) = zc_g(kk)
    zf( k) = zf_g(kk)
    dzc(k) = dzc_g(kk)
    dzf(k) = dzf_g(kk)
    dzci(k) = 1._rp/dzc_g(kk)
    dzfi(k) = 1._rp/dzf_g(kk)
  end do
  !$acc data copy(ng) async(1)
  !$acc parallel loop default(present) async(1)
  do k=0,ng(3)+1
    dzci_g(k) = 1._rp/dzc_g(k)
    dzfi_g(k) = 1._rp/dzf_g(k)
  end do
  !$acc end data
  !$acc update self(zc,dzci_g,dzfi_g) async(1)
  !$acc wait(1)
  !
  ! --- Poisson solver initialization ---
  !
  call initsolver(ng,n_x_fft,n_y_fft,lo_z,hi_z,dli,dzci_g,dzfi_g,cbcpre,bcpre(:,:), &
                  lambdaxyp,['c','c','c'],ap,bp,cp,arrplanp,normfftp, &
                  rhsbp%x,rhsbp%y,rhsbp%z)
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
  !
  ! --- analytic test problem setup ---
  ! p_exact = sin(kx*x) * sin(ky*y) * sin(kz*z)
  ! f = ∇²p = -(kx²+ky²+kz²) * sin(kx*x) * sin(ky*y) * sin(kz*z)
  !
  kx = 2._rp*pi/l(1)  ! first harmonic (one period per domain length)
  ky = 2._rp*pi/l(2)
  kz = 2._rp*pi/l(3)
  rhs_factor = -(kx**2 + ky**2 + kz**2)
  !
  if(myid == 0) then
    print*, ''
    print*, '*** CaNS Poisson Solver Benchmark ***'
    print*, 'Grid        : ', ng(1),' x ',ng(2),' x ',ng(3)
    print*, 'MPI ranks   : ', dims(1),' x ',dims(2),' = ',product(dims)
    print*, 'N solves    : ', nsolve
    print*, 'kx, ky, kz  : ', kx, ky, kz
    print*, ''
  end if
  !
  is_ptdma_update_p = .true.
  !
  ! === 1. Verification solve ===
  !
  !$acc parallel loop collapse(3) default(present) async(1)
  do k=1,n(3)
    do j=1,n(2)
      do i=1,n(1)
        xc = (real(lo(1)+i-1,rp)-0.5_rp)*dl(1)
        yc = (real(lo(2)+j-1,rp)-0.5_rp)*dl(2)
        pp(i,j,k) = rhs_factor*sin(kx*xc)*sin(ky*yc)*sin(kz*zc(k))
      end do
    end do
  end do
  !$acc wait(1)
  call updt_rhs_b(['c','c','c'],cbcpre,n,is_bound,rhsbp%x,rhsbp%y,rhsbp%z,pp)
  call solver(n,ng,arrplanp,normfftp,lambdaxyp,ap,bp,cp,cbcpre,['c','c','c'],pp, &
              is_ptdma_update_p,ap_d,cp_d)
  !$acc wait
  !$acc update self(pp)
  !
  ! compute errors on CPU
  err_l2_local   = 0._rp
  err_linf_local = 0._rp
  do k=1,n(3)
    do j=1,n(2)
      do i=1,n(1)
        xc = (real(lo(1)+i-1,rp)-0.5_rp)*dl(1)
        yc = (real(lo(2)+j-1,rp)-0.5_rp)*dl(2)
        p_exact = sin(kx*xc)*sin(ky*yc)*sin(kz*zc(k))
        err_l2_local   = err_l2_local + (pp(i,j,k)-p_exact)**2
        err_linf_local = max(err_linf_local, abs(pp(i,j,k)-p_exact))
      end do
    end do
  end do
  call MPI_ALLREDUCE(err_l2_local, err_l2,   1,MPI_REAL_RP,MPI_SUM,MPI_COMM_WORLD,ierr)
  call MPI_ALLREDUCE(err_linf_local,err_linf, 1,MPI_REAL_RP,MPI_MAX,MPI_COMM_WORLD,ierr)
  err_l2 = sqrt(err_l2/real(ng(1)*ng(2)*ng(3),rp))
  if(myid == 0) then
    print*, '--- Verification ---'
    print*, 'L2   error: ', err_l2
    print*, 'Linf error: ', err_linf
    print*, ''
  end if
  !
  ! === 2. Benchmark timing loop ===
  !
  !$acc wait
  t_start = MPI_WTIME()
  do isolve=1,nsolve
    !$acc parallel loop collapse(3) default(present) async(1)
    do k=1,n(3)
      do j=1,n(2)
        do i=1,n(1)
          xc = (real(lo(1)+i-1,rp)-0.5_rp)*dl(1)
          yc = (real(lo(2)+j-1,rp)-0.5_rp)*dl(2)
          pp(i,j,k) = rhs_factor*sin(kx*xc)*sin(ky*yc)*sin(kz*zc(k))
        end do
      end do
    end do
    !$acc wait(1)
    call updt_rhs_b(['c','c','c'],cbcpre,n,is_bound,rhsbp%x,rhsbp%y,rhsbp%z,pp)
    call solver(n,ng,arrplanp,normfftp,lambdaxyp,ap,bp,cp,cbcpre,['c','c','c'],pp, &
                is_ptdma_update_p,ap_d,cp_d)
  end do
  !$acc wait
  t_end = MPI_WTIME()
  !
  t_solve = (t_end-t_start)/real(nsolve,rp)
  call MPI_ALLREDUCE(t_solve,t_avg,1,MPI_REAL_RP,MPI_SUM,MPI_COMM_WORLD,ierr)
  call MPI_ALLREDUCE(t_solve,t_min,1,MPI_REAL_RP,MPI_MIN,MPI_COMM_WORLD,ierr)
  call MPI_ALLREDUCE(t_solve,t_max,1,MPI_REAL_RP,MPI_MAX,MPI_COMM_WORLD,ierr)
  t_avg = t_avg/real(max(1,product(dims)),rp)
  if(myid == 0) then
    print*, '--- Timing (', nsolve, 'solves) ---'
    print*, 'Per-solve wall time (s): avg =', t_avg, ' | min =', t_min, ' | max =', t_max
    print*, 'Grid pts/s (avg)       :', real(ng(1)*ng(2)*ng(3),rp)/t_avg
    print*, ''
  end if
  !
  call fftend(arrplanp)
  call decomp_2d_finalize
#if defined(_OPENACC)
  call cudecomp_finalize
#endif
  call MPI_FINALIZE(ierr)
end program cans_poisson_bench
