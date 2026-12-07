! The sums of movie frames (mvframe, mvfrstd, mvfrstep); the Python
! versions, with the same results, are in solpsviewer/engine/movieframes.py.

subroutine accumulate(n, ncol, s, s2, frame, sign, snew, s2new)
  !f2py threadsafe
  ! A frame added to (sign 1) or removed from (sign -1) the running sums
  ! of the values and of their squares.
  implicit none
  integer, intent(in) :: n, ncol
  real(8), intent(in) :: s(n, ncol), s2(n, ncol), frame(n, ncol), sign
  real(8), intent(out) :: snew(n, ncol), s2new(n, ncol)
  integer :: i, k
  !$omp parallel do private(i) if (n * ncol > 100000)
  do k = 1, ncol
    do i = 1, n
      snew(i, k) = s(i, k) + sign * frame(i, k)
      s2new(i, k) = s2(i, k) + sign * (frame(i, k) * frame(i, k))
    end do
  end do
end subroutine accumulate


subroutine add_frame(n, ncol, s, frame, snew)
  !f2py threadsafe
  implicit none
  integer, intent(in) :: n, ncol
  real(8), intent(in) :: s(n, ncol), frame(n, ncol)
  real(8), intent(out) :: snew(n, ncol)
  integer :: i, k
  !$omp parallel do private(i) if (n * ncol > 100000)
  do k = 1, ncol
    do i = 1, n
      snew(i, k) = s(i, k) + frame(i, k)
    end do
  end do
end subroutine add_frame


subroutine finish(n, ncol, s, s2, nmean, std, mean)
  !f2py threadsafe
  ! The mean s / nmean, or for std = 1 the standard deviation
  ! sqrt(max(0, s2 / nmean - mean^2)), the square subtracted in one
  ! rounding as b2pl.exe computes it.
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none
  integer, intent(in) :: n, ncol, nmean, std
  real(8), intent(in) :: s(n, ncol), s2(n, ncol)
  real(8), intent(out) :: mean(n, ncol)
  integer :: i, k
  real(8) :: a
  !$omp parallel do private(i, a) if (n * ncol > 100000)
  do k = 1, ncol
    do i = 1, n
      a = s(i, k) / nmean
      if (std == 1) a = sqrt(max(0d0, ieee_fma(-a, a, s2(i, k) / nmean)))
      mean(i, k) = a
    end do
  end do
end subroutine finish
