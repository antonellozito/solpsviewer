! EIRENE database fits on the cells: a polynomial in ln T or a double
! polynomial in ln T and ln n (ln E), continued beyond the validity
! ranges as the database says; the Python version, with the same
! results, is solpsviewer/engine/amjuel.py (rates).

subroutine amjuel_rates(ncv, te, ne, qe, kind, cross, unit, creac, earrh, &
                        ranges, flags, fps, out)
  !f2py threadsafe
  ! kind 1: fit in ln T (column 1 of creac, 0 for a cross-section),
  ! 2: fit in ln T and ln n ([power of ln T + 1, power of ln n + 2]),
  ! 0: none; unit /= 0: cm to m (cm2 with cross /= 0, else cm3);
  ! ranges: ln of the limits (T min, T max, n min, n max in cm-3);
  ! flags, fps: the continuation at each limit and its coefficients
  use, intrinsic :: ieee_arithmetic
  implicit none
  integer, intent(in) :: ncv, kind, cross, unit, flags(4)
  real(8), intent(in) :: te(ncv), ne(ncv), qe, creac(9, 0:9), earrh
  real(8), intent(in) :: ranges(4), fps(3, 4)
  real(8), intent(out) :: out(ncv)
  real(8) :: d1(0:8), d2(0:8, 0:8), demin, demax, tef, def, dnnn
  real(8), external :: amjuel_single, amjuel_double
  integer :: i
  if (cross /= 0) then
    d1 = creac(:, 0)
  else
    d1 = creac(:, 1)
  end if
  d2 = creac(:, 1:9)
  demin = -huge(1d0)
  demax = huge(1d0)
  if (ranges(3) /= -huge(1d0)) demin = ranges(3) + log(1.0d-8)
  if (ranges(4) /= huge(1d0)) demax = ranges(4) + log(1.0d-8)
  !$omp parallel do private(tef, def, dnnn) if (ncv > 5000)
  do i = 1, ncv
    tef = log(te(i) / qe)
    def = log(ne(i) * 1.0d-8 * 1.0d-6)
    if (kind == 1) then
      dnnn = amjuel_single(d1, tef, ranges, flags, fps)
      if (earrh > 0d0) dnnn = dnnn - earrh / (te(i) / qe)
    else if (kind == 2) then
      dnnn = amjuel_double(d2, tef, def, ranges(1), ranges(2), demin, &
                           demax, flags, fps)
    else
      dnnn = 0d0
    end if
    if (unit /= 0) then
      if (cross /= 0) then
        dnnn = dnnn + log(1.0d-4)
      else
        dnnn = dnnn + log(1.0d-6)
      end if
    end if
    if (dnnn > log(1.0d30)) then
      out(i) = 1.0d30
    else if (dnnn < log(1.0d-30)) then
      out(i) = 1.0d-30
    else
      out(i) = exp(dnnn)
    end if
  end do
end subroutine amjuel_rates


real(8) function amjuel_single(d, tef, ranges, flags, fps)
  !f2py threadsafe
  ! ln of the fit in ln T with its continuations
  implicit none
  real(8), intent(in) :: d(0:8), tef, ranges(4), fps(3, 4)
  integer, intent(in) :: flags(4)
  real(8), external :: amjuel_poly, amjuel_horner, amjuel_linear, &
                       amjuel_extrap
  real(8) :: lim, s02
  integer :: k
  if (tef < ranges(1)) then
    k = 1
  else if (tef > ranges(2)) then
    k = 2
  else
    amjuel_single = amjuel_poly(d, tef)
    return
  end if
  lim = ranges(k)
  if (flags(k) < 0) then
    if (k == 1) then
      s02 = log(1.25d0) + lim
    else
      s02 = log(0.75d0) + lim
    end if
    amjuel_single = amjuel_linear(amjuel_horner(d, lim), &
                                  amjuel_horner(d, s02), lim, s02, tef)
  else if (flags(k) > 0) then
    amjuel_single = amjuel_extrap(flags(k), tef, amjuel_horner(d, lim), &
                                  fps(:, k))
  else
    amjuel_single = amjuel_poly(d, lim)
  end if
end function amjuel_single


real(8) function amjuel_double(d, tef, def, t1, t2, n1, n2, flags, fps)
  !f2py threadsafe
  ! ln of the fit in ln T and ln n with its continuations: at the
  ! temperature limits first, then at the density limits
  implicit none
  real(8), intent(in) :: d(0:8, 0:8), tef, def, t1, t2, n1, n2, fps(3, 4)
  integer, intent(in) :: flags(4)
  real(8), external :: amjuel_poly2, amjuel_poly2b, amjuel_linear, &
                       amjuel_extrap
  real(8) :: lim, s02, step
  integer :: k
  if (tef < t1) then
    k = 1
    lim = t1
  else if (tef > t2) then
    k = 2
    lim = t2
  else if (def < n1) then
    k = 3
    lim = n1
  else if (def > n2) then
    k = 4
    lim = n2
  else
    amjuel_double = amjuel_poly2(d, tef, def)
    return
  end if
  if (k == 1 .or. k == 3) then
    step = log(1.25d0)
  else
    step = log(0.75d0)
  end if
  s02 = step + lim
  if (k <= 2) then
    if (flags(k) == 0) then
      amjuel_double = amjuel_poly2(d, lim, def)
    else if (flags(k) < 0) then
      amjuel_double = amjuel_linear(amjuel_poly2b(d, lim, def), &
                                    amjuel_poly2b(d, s02, def), lim, s02, &
                                    tef)
    else
      amjuel_double = amjuel_extrap(flags(k), tef, &
                                    amjuel_poly2(d, lim, def), fps(:, k))
    end if
  else
    if (flags(k) == 0) then
      amjuel_double = amjuel_poly2(d, tef, lim)
    else if (flags(k) < 0) then
      amjuel_double = amjuel_linear(amjuel_poly2b(d, tef, lim), &
                                    amjuel_poly2b(d, tef, s02), lim, s02, &
                                    def)
    else
      amjuel_double = amjuel_extrap(flags(k), def, &
                                    amjuel_poly2(d, tef, lim), fps(:, k))
    end if
  end if
end function amjuel_double


real(8) function amjuel_extrap(flag, parm, at_limit, fp)
  !f2py threadsafe
  ! ln of the continuation of kind flag at parm (ln of the parameter);
  ! at_limit: ln of the fit at the limit (see engine/amjuel.py _extrap)
  use, intrinsic :: ieee_arithmetic
  implicit none
  integer, intent(in) :: flag
  real(8), intent(in) :: parm, at_limit, fp(3)
  real(8) :: x
  select case (flag)
  case (1)
    amjuel_extrap = log(1.0d-30)
  case (2)
    x = exp(parm) / fp(1)
    amjuel_extrap = log(fp(2) * x**fp(3) * log(x))
  case (3)
    amjuel_extrap = ieee_fma(fp(2), parm, fp(1))
  case (4)
    amjuel_extrap = at_limit
  case (5)
    amjuel_extrap = ieee_fma(fp(3), parm * parm, ieee_fma(fp(2), parm, fp(1)))
  case default
    amjuel_extrap = ieee_value(1d0, ieee_negative_inf)
  end select
end function amjuel_extrap


real(8) function amjuel_linear(e1, e2, s01, s02, parm)
  !f2py threadsafe
  ! ln of the continuation linear in ln of the parameter through the fit
  ! at the limit s01 and at s02
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none
  real(8), intent(in) :: e1, e2, s01, s02, parm
  real(8) :: ds12, fp1, fp2
  ds12 = s02 - s01
  fp1 = ieee_fma((e2 - e1) / ds12, -s01, e1)
  fp2 = (e2 - e1) / ds12
  amjuel_linear = ieee_fma(fp2, parm, fp1)
end function amjuel_linear


real(8) function amjuel_poly(d, v)
  !f2py threadsafe
  ! sum d(i) v**i
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none
  real(8), intent(in) :: d(0:8), v
  real(8), external :: amjuel_powi
  integer :: i
  amjuel_poly = 0d0
  do i = 0, 8
    amjuel_poly = ieee_fma(d(i), amjuel_powi(v, i), amjuel_poly)
  end do
end function amjuel_poly


real(8) function amjuel_horner(d, v)
  !f2py threadsafe
  ! the same polynomial by Horner's rule
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none
  real(8), intent(in) :: d(0:8), v
  integer :: i
  amjuel_horner = d(8)
  do i = 7, 0, -1
    amjuel_horner = ieee_fma(amjuel_horner, v, d(i))
  end do
end function amjuel_horner


real(8) function amjuel_poly2(d, a, b)
  !f2py threadsafe
  ! sum d(i,j) a**i b**j in the order of the in-range fit
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none
  real(8), intent(in) :: d(0:8, 0:8), a, b
  real(8), external :: amjuel_powi
  real(8) :: tei
  integer :: i, j
  amjuel_poly2 = 0d0
  do i = 0, 8
    tei = amjuel_powi(a, i)
    do j = 0, 8
      amjuel_poly2 = ieee_fma(d(i, j) * tei, amjuel_powi(b, j), amjuel_poly2)
    end do
  end do
end function amjuel_poly2


real(8) function amjuel_poly2b(d, a, b)
  !f2py threadsafe
  ! the same in the order of the linear continuations
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none
  real(8), intent(in) :: d(0:8, 0:8), a, b
  real(8), external :: amjuel_powi
  integer :: i, j
  amjuel_poly2b = 0d0
  do i = 0, 8
    do j = 0, 8
      amjuel_poly2b = ieee_fma(amjuel_powi(a, i) * amjuel_powi(b, j), &
                               d(i, j), amjuel_poly2b)
    end do
  end do
end function amjuel_poly2b


real(8) function amjuel_powi(x, n)
  !f2py threadsafe
  ! x**n by squaring and multiplying (as compiled code raises a real to
  ! an integer variable)
  implicit none
  real(8), intent(in) :: x
  integer, intent(in) :: n
  real(8) :: y, p
  integer :: m
  m = abs(n)
  p = x
  if (mod(m, 2) == 1) then
    y = x
  else
    y = 1d0
  end if
  m = m / 2
  do while (m > 0)
    p = p * p
    if (mod(m, 2) == 1) y = y * p
    m = m / 2
  end do
  if (n < 0) then
    amjuel_powi = 1d0 / y
  else
    amjuel_powi = y
  end if
end function amjuel_powi
