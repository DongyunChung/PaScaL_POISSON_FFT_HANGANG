! CaNS/PaScaL comparison-only profiler.
! This file is an additive benchmark patch; the numerical kernels are unchanged.
module mod_cans_phase_profile
#if defined(_OPENACC)
  use openacc
#endif
  use mpi
  use mod_common_mpi, only: myid,ierr
  use mod_types, only: rp,MPI_REAL_RP
  implicit none
  private

  integer, parameter, public :: CANS_NPHASE = 13
  logical :: profile_enabled = .false.
  real(rp) :: phase_started = 0._rp
  real(rp), dimension(CANS_NPHASE) :: phase_elapsed = 0._rp
  integer, dimension(CANS_NPHASE) :: phase_calls = 0

  character(len=42), parameter, dimension(CANS_NPHASE) :: phase_label = [ &
    character(len=42) :: &
    '01 input field to X-pencil copy          ', &
    '02 forward X FFT                         ', &
    '03 cuDecomp X to Y transpose             ', &
    '04 forward Y FFT                         ', &
    '05 cuDecomp Y to Z transpose             ', &
    '06 Z tridiagonal solve                   ', &
    '07 cuDecomp Z to Y transpose             ', &
    '08 inverse Y FFT                         ', &
    '09 cuDecomp Y to X transpose             ', &
    '10 inverse X FFT                         ', &
    '11 X-pencil to output field copy         ', &
    '12 solution mean elimination             ', &
    '13 pressure BC and halo update            '  &
  ]

  public :: cans_profile_enable,cans_profile_reset
  public :: cans_phase_begin,cans_phase_end,cans_profile_report

contains

  subroutine cans_profile_enable(enabled)
    logical, intent(in) :: enabled
    profile_enabled = enabled
  end subroutine cans_profile_enable

  subroutine cans_profile_reset()
    phase_elapsed = 0._rp
    phase_calls = 0
    phase_started = 0._rp
  end subroutine cans_profile_reset

  subroutine cans_phase_begin(iphase)
    integer, intent(in) :: iphase
    if(.not.profile_enabled) return
#if defined(_OPENACC)
    !$acc wait
#endif
    phase_started = MPI_WTIME()
  end subroutine cans_phase_begin

  subroutine cans_phase_end(iphase)
    integer, intent(in) :: iphase
    if(.not.profile_enabled) return
#if defined(_OPENACC)
    !$acc wait
#endif
    phase_elapsed(iphase) = phase_elapsed(iphase) + &
                            (MPI_WTIME()-phase_started)
    phase_calls(iphase) = phase_calls(iphase) + 1
  end subroutine cans_phase_end

  subroutine cans_profile_report()
    real(rp), dimension(CANS_NPHASE) :: tmin,tmax,tsum
    integer, dimension(CANS_NPHASE) :: cmin,cmax
    integer :: i,nprocs

    call MPI_COMM_SIZE(MPI_COMM_WORLD,nprocs,ierr)
    call MPI_REDUCE(phase_elapsed,tmin,CANS_NPHASE,MPI_REAL_RP, &
                    MPI_MIN,0,MPI_COMM_WORLD,ierr)
    call MPI_REDUCE(phase_elapsed,tsum,CANS_NPHASE,MPI_REAL_RP, &
                    MPI_SUM,0,MPI_COMM_WORLD,ierr)
    call MPI_REDUCE(phase_elapsed,tmax,CANS_NPHASE,MPI_REAL_RP, &
                    MPI_MAX,0,MPI_COMM_WORLD,ierr)
    call MPI_REDUCE(phase_calls,cmin,CANS_NPHASE,MPI_INTEGER, &
                    MPI_MIN,0,MPI_COMM_WORLD,ierr)
    call MPI_REDUCE(phase_calls,cmax,CANS_NPHASE,MPI_INTEGER, &
                    MPI_MAX,0,MPI_COMM_WORLD,ierr)

    if(myid == 0) then
      write(*,'(/,A)') '================ CaNS phase profile ================='
      write(*,'(A)') 'GPU work is synchronized at each debug boundary.'
      write(*,'(A)') 'Columns: rank-min / rank-avg / rank-max [seconds]'
      do i=1,CANS_NPHASE
        if(cmin(i) > 0) then
          write(*,'(A,A,3(1X,ES13.6))') '[CANS-PROFILE] ', &
            phase_label(i),tmin(i)/real(cmin(i),rp), &
            tsum(i)/(real(nprocs,rp)*real(cmin(i),rp)), &
            tmax(i)/real(cmin(i),rp)
        end if
        if(cmin(i) /= cmax(i)) then
          write(*,'(A,I0,A,2(1X,I0))') '[CANS-PROFILE-WARN] phase ',i, &
            ' rank call-count min/max:',cmin(i),cmax(i)
        end if
      end do
      write(*,'(A,/)') '====================================================='
    end if
  end subroutine cans_profile_report

end module mod_cans_phase_profile
