! Elementwise operations as b2pl.exe's compiled code does them: a
! product and a sum in one rounding, real powers by the C library; the
! Python versions, with the same results, are in
! solpsviewer/engine/arith.py.

subroutine fma(n, a, b, c, out)
  !f2py threadsafe
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: a(n), b(n), c(n)
  real(8), intent(out) :: out(n)
  integer :: i
  !$omp parallel do if (n > 100000)
  do i = 1, n
    out(i) = ieee_fma(a(i), b(i), c(i))
  end do
end subroutine fma


subroutine power(n, a, e, out)
  !f2py threadsafe
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: a(n), e
  real(8), intent(out) :: out(n)
  integer :: i
  !$omp parallel do if (n > 100000)
  do i = 1, n
    out(i) = a(i) ** e
  end do
end subroutine power
