! Cubic splines through table values as the ADAS atomic data are
! interpolated (end condition at the first knot: opt 0 second derivative
! zero, opt 4 first derivative zero; the last end from the data; linear
! beyond the first and the last knot); the Python version, with the same
! results, is solpsviewer/engine/splines.py.

subroutine spline_setup(n, x, opt, h, q, d1, d2, d3)
  !f2py threadsafe
  ! the knot quantities of the spline through the knots x
  implicit none
  integer, intent(in) :: n, opt
  real(8), intent(in) :: x(*)
  real(8), intent(out) :: h(*), q(*), d1(*), d2(*), d3(*)
  real(8) :: t1, t2, t3, t4
  integer :: i
  h(1) = 0d0
  d1(1) = 0d0
  h(2) = x(2) - x(1)
  if (opt == 4) then
    q(1) = 0d0
    d2(1) = 0d0 / h(2)
  else
    q(1) = -0.5d0
    d2(1) = 1.5d0 / h(2)
  end if
  d3(1) = 0d0
  do i = 2, n - 1
    h(i + 1) = x(i + 1) - x(i)
    t1 = 1d0 / (h(i + 1) + h(i))
    t2 = h(i + 1) * t1
    t3 = 1d0 - t2
    t4 = 1d0 / ((t2 * q(i - 1)) + 2d0)
    q(i) = -(t3 * t4)
    d1(i) = ((3d0 * t4) * t2) / h(i)
    d2(i) = ((3d0 * t4) * t3) / h(i + 1)
    d3(i) = t2 * t4
  end do
  t4 = 1d0 / (q(n - 1) + 2d0)
  d1(n) = (3d0 * t4) / h(n)
  d3(n) = t4
end subroutine spline_setup


subroutine spline_slopes(n, q, d1, d2, d3, y, dy)
  !f2py threadsafe
  ! the derivatives at the knots of the spline through y
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: q(*), d1(*), d2(*), d3(*), y(*)
  real(8), intent(out) :: dy(*)
  real(8) :: dely(n), u(n)
  integer :: i
  dely(2) = y(2) - y(1)
  u(1) = (d2(1) * dely(2)) + d3(1)
  do i = 2, n - 1
    dely(i + 1) = y(i + 1) - y(i)
    u(i) = ((d1(i) * dely(i)) + (d2(i) * dely(i + 1))) - (d3(i) * u(i - 1))
  end do
  u(n) = (d1(n) * dely(n)) - (d3(n) * u(n - 1))
  dy(n) = u(n)
  do i = n - 1, 1, -1
    dy(i) = (q(i) * dy(i + 1)) + u(i)
  end do
end subroutine spline_slopes


real(8) function spline_eval(n, x, h, y, dy, xk)
  !f2py threadsafe
  ! the spline at xk
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: x(*), h(*), y(*), dy(*), xk
  real(8) :: a1, a2, a3, a4, dl1, dl2, dl3
  integer :: i, inter
  inter = n
  if (xk >= x(n)) then
    a1 = 0d0
    a3 = 0d0
    a4 = 1d0
    if (xk == x(n)) then
      a2 = 0d0
    else
      a2 = xk - x(n)
    end if
  else if (xk <= x(1)) then
    inter = 2
    a2 = 0d0
    a4 = 0d0
    a3 = 1d0
    if (xk == x(1)) then
      a1 = 0d0
    else
      a1 = xk - x(1)
    end if
  else
    do i = n, 1, -1
      if (xk < x(i)) inter = i
    end do
    dl1 = (x(inter) - xk) / h(inter)
    dl2 = 1d0 - dl1
    dl3 = (h(inter) * dl1) * dl2
    a1 = dl1 * dl3
    a2 = -(dl2 * dl3)
    a3 = (dl1 * dl1) * ((1d0 + dl2) + dl2)
    a4 = 1d0 - a3
  end if
  spline_eval = (((a1 * dy(inter - 1)) + (a2 * dy(inter))) + &
                 (a3 * y(inter - 1))) + (a4 * y(inter))
end function spline_eval


subroutine spline_table2d(nt, nd, xt, xd, tab, opt, n, at, ad, out)
  !f2py threadsafe
  ! the table tab(temperature, density) at (at, ad) of the cells: a
  ! spline in the first variable at each density, then in the second
  implicit none
  integer, intent(in) :: nt, nd, opt, n
  real(8), intent(in) :: xt(nt), xd(nd), tab(nt, nd), at(n), ad(n)
  real(8), intent(out) :: out(n)
  real(8), external :: spline_eval
  real(8) :: ht(nt), qt(nt), d1t(nt), d2t(nt), d3t(nt), dyt(nt, nd)
  real(8) :: hd(nd), qd(nd), d1d(nd), d2d(nd), d3d(nd), ypass(nd), dyd(nd)
  integer :: i, k
  call spline_setup(nt, xt, opt, ht, qt, d1t, d2t, d3t)
  do k = 1, nd
    call spline_slopes(nt, qt, d1t, d2t, d3t, tab(:, k), dyt(:, k))
  end do
  call spline_setup(nd, xd, opt, hd, qd, d1d, d2d, d3d)
  !$omp parallel do private(ypass, dyd, k) if (n > 1000)
  do i = 1, n
    do k = 1, nd
      ypass(k) = spline_eval(nt, xt, ht, tab(:, k), dyt(:, k), at(i))
    end do
    call spline_slopes(nd, qd, d1d, d2d, d3d, ypass, dyd)
    out(i) = spline_eval(nd, xd, hd, ypass, dyd, ad(i))
  end do
end subroutine spline_table2d
