! The safety factor of the flux tubes on closed surfaces and their mean
! distance from the centre of the first closed tube; the Python version,
! with the same results, is the tubes quantity in
! solpsviewer/engine/state.py.

subroutine safety(ncv, nft, nlc, nci, ftcvp, ftcv, closed, x, y, hx, b0, b3, &
                  r0, z0, q, rave)
  !f2py threadsafe
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none
  integer, intent(in) :: ncv, nft, nlc, nci, ftcvp(nft, 2), ftcv(nlc)
  integer, intent(in) :: closed(ncv)
  real(8), intent(in) :: x(ncv), y(ncv), hx(ncv), b0(ncv), b3(ncv)
  real(8), intent(out) :: r0, z0, q(nft), rave(nft)
  real(8), parameter :: pi = 3.141592653589793238462643383280d0
  real(8) :: t0, s, t2, ra, dy
  integer :: t, i, c

  ! the centre: the hx-weighted mean position of the first closed tube
  r0 = 0d0
  z0 = 0d0
  t0 = 0d0
  if (any(closed(1:nci) /= 0)) then
    do t = 1, nft
      if (t0 /= 0d0) exit
      if (closed(ftcv(ftcvp(t, 1))) == 0) cycle
      do i = ftcvp(t, 1), ftcvp(t, 1) + ftcvp(t, 2) - 1
        c = ftcv(i)
        r0 = ieee_fma(x(c), hx(c), r0)
        z0 = ieee_fma(y(c), hx(c), z0)
        t0 = t0 + hx(c)
      end do
    end do
  end if
  if (t0 > 0d0) then
    r0 = r0 / t0
    z0 = z0 / t0
  else
    r0 = x(1)
    z0 = y(1)
  end if
  q = 0d0
  rave = 0d0
  !$omp parallel do private(t, i, c, s, t2, ra, dy)
  do t = 1, nft
    if (closed(ftcv(ftcvp(t, 1))) == 0) cycle
    s = 0d0
    t2 = 0d0
    ra = 0d0
    do i = ftcvp(t, 1), ftcvp(t, 1) + ftcvp(t, 2) - 1
      c = ftcv(i)
      s = ieee_fma(b3(c) / b0(c) / x(c), hx(c), s)
      t2 = t2 + hx(c)
      dy = y(c) - z0
      ra = ieee_fma(sqrt(ieee_fma(x(c) - r0, x(c) - r0, dy * dy)), hx(c), ra)
    end do
    q(t) = s / 2d0 / pi
    rave(t) = ra / t2
  end do
end subroutine safety
