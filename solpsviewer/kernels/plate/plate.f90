! The plate model of the wall heat: the temperatures through the depth
! of wall elements, steady and in time; the algorithms and the slots of
! an element's parameter vector pm are described in
! solpsviewer/engine/plate.py, the Python version with the same results.
! The elements are shared out among the OpenMP threads.

subroutine plate_steady_all(ne, nd, pm, x, q, t, ok, res, cap)
  !f2py threadsafe
  ! t(:, e): the steady temperatures of element e under q(e); ok,
  ! cap: converged, was above the vaporisation temperature (1/0)
  implicit none
  integer, intent(in) :: ne, nd
  real(8), intent(in) :: pm(25, ne), x(nd, ne), q(ne)
  real(8), intent(out) :: t(nd, ne), res(ne)
  integer, intent(out) :: ok(ne), cap(ne)
  integer :: e
  !$omp parallel do schedule(dynamic) private(e) if (ne > 1)
  do e = 1, ne
    t(:, e) = 0d0
    call pl_steady(nd, x(:, e), pm(:, e), q(e), t(:, e), ok(e), res(e), &
                   cap(e))
  end do
end subroutine plate_steady_all


subroutine plate_transient_all(ne, nd, pm, x, q, dt, t0, t, err)
  !f2py threadsafe
  ! t(:, e): the temperatures of element e after dt from t0(:, e);
  ! err 1: no convergence
  implicit none
  integer, intent(in) :: ne, nd
  real(8), intent(in) :: pm(25, ne), x(nd, ne), q(ne), dt, t0(nd, ne)
  real(8), intent(out) :: t(nd, ne)
  integer, intent(out) :: err
  integer :: e, ee
  err = 0
  !$omp parallel do schedule(dynamic) private(e, ee) reduction(max:err) &
  !$omp if (ne > 1)
  do e = 1, ne
    t(:, e) = t0(:, e)
    call pl_transient(nd, x(:, e), pm(:, e), q(e), dt, t(:, e), ee)
    err = max(err, ee)
  end do
end subroutine plate_transient_all


real(8) function pl_teff(pm, t)
  !f2py threadsafe
  implicit none
  real(8), intent(in) :: pm(25), t
  if (pm(16) /= 0d0) then
    pl_teff = t - 273.15d0
  else
    pl_teff = t
  end if
end function pl_teff


real(8) function pl_kappa(pm, t, k0)
  !f2py threadsafe
  ! conductivity (k0 0) or that across the depth (k0 5)
  implicit none
  real(8), intent(in) :: pm(25), t
  integer, intent(in) :: k0
  real(8) :: x, pl_teff
  x = pl_teff(pm, t)
  pl_kappa = pm(k0 + 1) + (pm(k0 + 2) + (pm(k0 + 3) + (pm(k0 + 4) + &
    pm(k0 + 5) * x) * x) * x) * x
end function pl_kappa


real(8) function pl_cp(pm, t)
  !f2py threadsafe
  implicit none
  real(8), intent(in) :: pm(25), t
  real(8) :: x, pl_teff
  x = pl_teff(pm, t)
  if (pm(15) == 1d0) then
    pl_cp = pm(11) + (pm(12) + (pm(13) + pm(14) * x) * x) * x
  else
    pl_cp = pm(11) + pm(12) * x - pm(13) / (x * x)
  end if
end function pl_cp


real(8) function pl_qrad(pm, t)
  !f2py threadsafe
  implicit none
  real(8), intent(in) :: pm(25), t
  real(8) :: tw
  tw = pm(19)
  pl_qrad = pm(25) * ((t * t) * (t * t) - (tw * tw) * (tw * tw))
end function pl_qrad


real(8) function pl_qevap(pm, t)
  !f2py threadsafe
  implicit none
  real(8), intent(in) :: pm(25), t
  real(8) :: tv
  pl_qevap = 0d0
  if (pm(24) /= 0d0) then
    tv = min(pm(21), t)
    pl_qevap = pm(24) * 10d0**(pm(22) / tv + pm(23)) / sqrt(tv)
  end if
end function pl_qevap


real(8) function pl_enth(pm, a, b)
  !f2py threadsafe
  ! enthalpy change from a to b: five-point Gauss
  implicit none
  real(8), intent(in) :: pm(25), a, b
  real(8), parameter :: gx(5) = (/ -0.906179845938664d0, &
    -0.538469310105683d0, 0d0, 0.538469310105683d0, 0.906179845938664d0 /)
  real(8), parameter :: gw(5) = (/ 0.236926885056189d0, &
    0.478628670499366d0, 0.568888888888889d0, 0.478628670499366d0, &
    0.236926885056189d0 /)
  real(8) :: mid, half, s, pl_cp
  integer :: k
  mid = 0.5d0 * (a + b)
  half = 0.5d0 * (b - a)
  s = 0d0
  do k = 1, 5
    s = s + gw(k) * pl_cp(pm, mid + half * gx(k))
  end do
  pl_enth = half * s
end function pl_enth


subroutine pl_widths(n, x, w)
  !f2py threadsafe
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: x(n)
  real(8), intent(out) :: w(n)
  integer :: i
  w(1) = 0.5d0 * (x(2) - x(1))
  w(n) = 0.5d0 * (x(n) - x(n - 1))
  do i = 2, n - 1
    w(i) = 0.5d0 * (x(i + 1) - x(i - 1))
  end do
end subroutine pl_widths


subroutine pl_fluxes(n, x, pm, q, u, f)
  !f2py threadsafe
  ! f(0:n): into the surface, between neighbours, out through the back
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: x(n), pm(25), q, u(n)
  real(8), intent(out) :: f(0:n)
  real(8) :: k(n), pl_kappa, pl_qrad, pl_qevap
  integer :: i
  f(0) = q - pl_qrad(pm, u(1)) - pl_qevap(pm, u(1))
  do i = 1, n
    k(i) = pl_kappa(pm, u(i), 0)
  end do
  do i = 1, n - 1
    f(i) = 2d0 * k(i) * k(i + 1) / ((k(i) + k(i + 1)) * (x(i + 1) - x(i))) &
      * (u(i) - u(i + 1))
  end do
  f(n) = pm(20) * (u(n) - pm(19))
end subroutine pl_fluxes


subroutine pl_thomas(n, sub, dia, sup, r, du)
  !f2py threadsafe
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: sub(n), dia(n), sup(n), r(n)
  real(8), intent(out) :: du(n)
  real(8) :: cc(n), denom
  integer :: i
  cc(1) = sup(1) / dia(1)
  du(1) = -r(1) / dia(1)
  do i = 2, n
    denom = dia(i) - sub(i) * cc(i - 1)
    if (i < n) cc(i) = sup(i) / denom
    du(i) = (-r(i) - sub(i) * du(i - 1)) / denom
  end do
  do i = n - 1, 1, -1
    du(i) = du(i) - cc(i) * du(i + 1)
  end do
end subroutine pl_thomas


subroutine pl_jacobian(n, x, pm, q, u, rf, sg, sub, dia, sup)
  !f2py threadsafe
  ! sub, dia, sup of d(sg (f(i-1) - f(i)))/du by differences, three
  ! colours of nodes, dia added to the given one
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: x(n), pm(25), q, u(n), rf(n), sg
  real(8), intent(out) :: sub(n), sup(n)
  real(8), intent(inout) :: dia(n)
  real(8) :: un(n), f(0:n), rp(n), d
  integer :: m, j, i
  sub = 0d0
  sup = 0d0
  do m = 0, 2
    un = u
    do j = 1 + m, n, 3
      un(j) = u(j) + 1d-6 * max(abs(u(j)), 1d0)
    end do
    call pl_fluxes(n, x, pm, q, un, f)
    do i = 1, n
      rp(i) = sg * (f(i - 1) - f(i))
    end do
    do j = 1 + m, n, 3
      d = un(j) - u(j)
      dia(j) = dia(j) + (rp(j) - rf(j)) / d
      if (j > 1) sup(j - 1) = (rp(j - 1) - rf(j - 1)) / d
      if (j < n) sub(j + 1) = (rp(j + 1) - rf(j + 1)) / d
    end do
  end do
end subroutine pl_jacobian


subroutine pl_steady(n, x, pm, q, u, ok, rnorm, cap)
  !f2py threadsafe
  ! the steady state under q, from u if u(1) > 0, capped at the
  ! vaporisation temperature
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: x(n), pm(25), q
  real(8), intent(inout) :: u(n)
  integer, intent(out) :: ok, cap
  real(8), intent(out) :: rnorm
  real(8) :: tv, xn, hb, tb, k0, lo, hi, mid, tol, rnew, lam, step
  real(8) :: f(0:n), r(n), rp(n), un(n), du(n), sub(n), dia(n), sup(n)
  real(8) :: pl_kappa, pl_qrad, pl_qevap
  integer :: i, it, ib
  logical :: conv
  tv = pm(21)
  xn = x(n)
  if (.not. u(1) > 0d0) then
    hb = pm(20)
    if (hb > 0d0) then
      tb = pm(19) + max(q, 0d0) / hb
      k0 = pl_kappa(pm, tb, 0)
      do i = 1, n
        u(i) = min(tb + max(q, 0d0) * (xn - x(i)) / k0, tv)
      end do
    else
      lo = pm(19)
      hi = tv
      do it = 1, 100
        mid = 0.5d0 * (lo + hi)
        if (pl_qrad(pm, mid) + pl_qevap(pm, mid) < q) then
          lo = mid
        else
          hi = mid
        end if
      end do
      u = 0.5d0 * (lo + hi)
    end if
  end if
  tol = 1d-10 * max(abs(q), 1d0)
  call pl_fluxes(n, x, pm, q, u, f)
  do i = 1, n
    r(i) = f(i - 1) - f(i)
  end do
  rnorm = maxval(abs(r))
  conv = rnorm <= tol
  it = 0
  do while (.not. conv .and. it < 200)
    it = it + 1
    dia = 0d0
    call pl_jacobian(n, x, pm, q, u, r, 1d0, sub, dia, sup)
    call pl_thomas(n, sub, dia, sup, r, du)
    step = maxval(abs(du))
    if (step <= 1d-11 * maxval(abs(u))) then
      u = u + du
      call pl_fluxes(n, x, pm, q, u, f)
      do i = 1, n
        r(i) = f(i - 1) - f(i)
      end do
      rnorm = maxval(abs(r))
      conv = .true.
      exit
    end if
    lam = min(1d0, 500d0 / max(step, 1d-300))
    do ib = 1, 40
      un = max(u + lam * du, 1d0)
      call pl_fluxes(n, x, pm, q, un, f)
      do i = 1, n
        rp(i) = f(i - 1) - f(i)
      end do
      rnew = maxval(abs(rp))
      if (rnew < rnorm .or. rnew <= tol) exit
      lam = 0.5d0 * lam
    end do
    u = un
    r = rp
    rnorm = rnew
    conv = rnorm <= tol .or. lam * step <= 1d-12 * maxval(u)
  end do
  ok = merge(1, 0, conv)
  cap = merge(1, 0, maxval(u) > tv)
  u = min(u, tv)
end subroutine pl_steady


subroutine pl_be(n, x, pm, q, u0, rv, u, ok)
  !f2py threadsafe
  ! one implicit step from u0 (rv: rho V / h of the nodes)
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: x(n), pm(25), q, u0(n), rv(n)
  real(8), intent(out) :: u(n)
  logical, intent(out) :: ok
  real(8) :: f(0:n), rf(n), r(n), du(n), sub(n), dia(n), sup(n), step
  real(8) :: pl_enth, pl_cp
  integer :: it, i
  u = u0
  ok = .false.
  do it = 1, 60
    call pl_fluxes(n, x, pm, q, u, f)
    do i = 1, n
      rf(i) = -(f(i - 1) - f(i))
      r(i) = rv(i) * pl_enth(pm, u0(i), u(i)) + rf(i)
      dia(i) = rv(i) * pl_cp(pm, u(i))
    end do
    call pl_jacobian(n, x, pm, q, u, rf, -1d0, sub, dia, sup)
    call pl_thomas(n, sub, dia, sup, r, du)
    step = maxval(abs(du))
    if (.not. step < 1d30) return
    if (step > 500d0) du = du * 500d0 / step
    u = u + du
    if (minval(u) <= 0d0) return
    if (step <= 1d-10 * max(maxval(abs(u)), 1d0)) then
      ok = .true.
      return
    end if
  end do
end subroutine pl_be


subroutine pl_extrap(n, pm, u, u2, uf)
  !f2py threadsafe
  ! u: the temperatures of the enthalpies 2 H(u2) - H(uf) from u, by
  ! Newton; u2 where that fails
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: pm(25), u2(n), uf(n)
  real(8), intent(inout) :: u(n)
  real(8) :: dh, e, d, pl_enth, pl_cp
  integer :: i, it
  do i = 1, n
    dh = 2d0 * pl_enth(pm, u(i), u2(i)) - pl_enth(pm, u(i), uf(i))
    e = 2d0 * u2(i) - uf(i)
    d = 0d0
    do it = 1, 30
      d = (dh - pl_enth(pm, u(i), e)) / pl_cp(pm, e)
      e = e + d
      if (abs(d) <= 1d-12 * abs(e)) exit
    end do
    if (e > 0d0 .and. abs(d) <= 1d-9 * abs(e)) then
      u(i) = e
    else
      u(i) = u2(i)
    end if
  end do
end subroutine pl_extrap


subroutine pl_transient(n, x, pm, q, dt, u, err)
  !f2py threadsafe
  ! u after dt under q, capped at the vaporisation temperature; err 1:
  ! no convergence
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: x(n), pm(25), q, dt
  real(8), intent(inout) :: u(n)
  integer, intent(out) :: err
  real(8), parameter :: tol = 1d-2
  real(8) :: w(n), rv(n), rh(n), uf(n), uh(n), u2(n), hexp, alpha, dx, h, &
    t, er
  real(8) :: pl_kappa, pl_cp
  logical :: ok1, ok2, ok3
  integer :: i, nrej
  err = 0
  if (dt <= 0d0) return
  hexp = dt
  do i = 1, n - 1
    alpha = pl_kappa(pm, u(i), 0) / (pm(17) * pl_cp(pm, u(i)))
    dx = x(i + 1) - x(i)
    hexp = min(hexp, 0.25d0 * (dx * dx) / max(alpha, 1d-30))
  end do
  call pl_widths(n, x, w)
  h = min(dt, 10d0 * hexp)
  t = 0d0
  nrej = 0
  do while (dt - t > 1d-12 * dt)
    h = min(h, dt - t)
    rv = pm(17) * w / h
    rh = pm(17) * w / (0.5d0 * h)
    ok3 = .false.
    call pl_be(n, x, pm, q, u, rv, uf, ok1)
    call pl_be(n, x, pm, q, u, rh, uh, ok2)
    if (ok2) call pl_be(n, x, pm, q, uh, rh, u2, ok3)
    if (.not. (ok1 .and. ok2 .and. ok3)) then
      h = 0.25d0 * h
      nrej = nrej + 1
      if (.not. (h > 1d-14 * dt .and. nrej < 100000)) then
        err = 1
        return
      end if
      cycle
    end if
    er = maxval(abs(u2 - uf))
    if (er <= tol .or. h <= 1d-14 * dt) then
      call pl_extrap(n, pm, u, u2, uf)
      t = t + h
      h = h * min(4d0, max(0.5d0, 0.9d0 * sqrt(tol / max(er, 1d-300))))
    else
      h = h * max(0.1d0, 0.9d0 * sqrt(tol / er))
      nrej = nrej + 1
    end if
  end do
  u = min(u, pm(21))
end subroutine pl_transient
