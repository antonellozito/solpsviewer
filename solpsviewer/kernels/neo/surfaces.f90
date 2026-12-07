! The flux surface quantities of the neoclassical labels: averages over
! the closed flux tubes, the trapped fraction, the poloidal angle and the
! Fourier weights of the field strength; the Python versions, with the
! same results, are in solpsviewer/engine/neoclassical.py.

subroutine surfaces(ncv, nft, nfc, nvx, nlc, nlf, nlv, nmx, ftcvp, ftcv, &
                    tclosed, closed, bb, hx, x, conn, cvfcp, cvfc, fcvx, &
                    vxfs, fcht, fcqgam, cvvxp, cvvx, vxx, geo, fm, theta, &
                    top, rhomax)
  !f2py threadsafe
  ! geo per tube: bav, b2av, bi2a, rbt, bgradp, dpsidr, rnq, fc, gclass,
  ! r2i, rho, width (zero on open tubes); top: the cell of largest R.
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none
  integer, intent(in) :: ncv, nft, nfc, nvx, nlc, nlf, nlv, nmx
  integer, intent(in) :: ftcvp(nft, 2), ftcv(nlc), tclosed(nft), closed(ncv)
  integer, intent(in) :: cvfcp(ncv, 2), cvfc(nlf), fcvx(nfc, 2), vxfs(nvx)
  integer, intent(in) :: cvvxp(ncv, 2), cvvx(nlv)
  real(8), intent(in) :: bb(ncv, 0:3), hx(ncv), x(ncv), conn(nft)
  real(8), intent(in) :: fcht(nfc), fcqgam(nfc), vxx(nvx)
  real(8), intent(out) :: geo(nft, 12), fm(nft, nmx), theta(ncv), rhomax
  integer, intent(out) :: top(nft)
  real(8), parameter :: pi = 3.141592653589793238462643383280d0
  integer, parameter :: nints = 10
  integer :: t, i, j, n, a, c, cn, cm
  real(8) :: th, ilp, lpb, origin, bmax, lam, fc, f, u, cbl, cb2, sbl, sb2
  real(8), allocatable :: q(:), s(:), lb(:)
  integer, allocatable :: cells(:)

  geo = 0d0
  fm = 0d0
  theta = 0d0
  top = 0
  rhomax = 0d0
  !$omp parallel do schedule(dynamic) private(t, i, j, n, a, c, cn, cm, th, &
  !$omp   ilp, lpb, origin, bmax, lam, fc, f, u, cbl, cb2, sbl, sb2, q, s, &
  !$omp   lb, cells) reduction(max: rhomax)
  do t = 1, nft
    if (tclosed(t) == 0) cycle
    a = ftcvp(t, 1)
    n = ftcvp(t, 2)
    allocate(q(n), s(n), lb(n), cells(n))
    cells = ftcv(a:a + n - 1)
    ! the angle from the cell of largest R, the parallel length integral
    c = cells(1)
    cm = c
    th = 0.5d0 * bb(c, 3) / bb(c, 0) * hx(c)
    ilp = hx(c) / bb(c, 0)
    do i = 2, n
      c = cells(i)
      cn = cells(i - 1)
      if (x(c) > x(cm)) cm = c
      th = ieee_fma(0.5d0 * bb(c, 3) / bb(c, 0), hx(c), &
                    ieee_fma(0.5d0 * bb(cn, 3) / bb(cn, 0), hx(cn), th))
      theta(c) = th
      ilp = ilp + hx(c) / bb(c, 0)
    end do
    c = cells(n)
    lpb = ieee_fma(0.5d0 * bb(c, 3) / bb(c, 0), hx(c), th)
    origin = theta(cm)
    do i = 1, n
      c = cells(i)
      th = 2d0 * pi * mod((theta(c) - origin) / lpb, 1d0)
      if (th < 0d0) th = th + 2d0 * pi
      theta(c) = th
    end do
    top(t) = cm
    geo(t, 12) = width(cm)
    ! the averages
    bmax = bb(cells(1), 3)
    do i = 2, n
      bmax = max(bmax, bb(cells(i), 3))
    end do
    geo(t, 1) = average(cells, bb(cells, 3))
    geo(t, 2) = average(cells, bb(cells, 3) * bb(cells, 3))
    geo(t, 3) = average(cells, 1d0 / (bb(cells, 3) * bb(cells, 3)))
    geo(t, 4) = average(cells, bb(cells, 2) * x(cells))
    geo(t, 5) = 2d0 * pi / (geo(t, 1) * ilp)
    geo(t, 6) = bb(cm, 0) * x(cm)
    geo(t, 7) = conn(t) / (2d0 * pi)
    lam = 1d0 / nints
    fc = 0d0
    do i = 0, nints
      f = 1d0
      if (i == 0 .or. i == nints) f = 0.5d0
      s = sqrt(1d0 - i * lam * bb(cells, 3) / bmax)
      fc = ieee_fma(i * lam / average(cells, s) * lam, f, fc)
    end do
    geo(t, 8) = 0.75d0 * geo(t, 2) / (bmax * bmax) * fc
    q = x(cells) * bb(cells, 0) / bb(cells, 3)
    geo(t, 9) = average(cells, q * q)
    lb = log(bb(cells, 3))
    do j = 1, nmx
      s = j * theta(cells)
      cbl = average(cells, cos(s) * bb(cells, 3) * lb)
      cb2 = average(cells, cos(s) * (bb(cells, 3) * bb(cells, 3)))
      sbl = average(cells, sin(s) * bb(cells, 3) * lb)
      sb2 = average(cells, sin(s) * (bb(cells, 3) * bb(cells, 3)))
      u = j * geo(t, 5)
      fm(t, j) = 2d0 * (u * u) / (geo(t, 2) * geo(t, 1)) * &
                 ieee_fma(cb2, cbl, sb2 * sbl)
    end do
    q = 1d0 / x(cells)
    geo(t, 10) = average(cells, q * q)
    geo(t, 11) = x(cm)
    do i = cvvxp(cm, 1), cvvxp(cm, 1) + cvvxp(cm, 2) - 1
      rhomax = max(rhomax, vxx(cvvx(i)))
    end do
    deallocate(q, s, lb, cells)
  end do

contains

  real(8) function average(cl, v)
    ! cl: the cells of the tube (passed, as private in the parallel loop)
    integer, intent(in) :: cl(:)
    real(8), intent(in) :: v(:)
    real(8), external :: tube_average
    average = tube_average(ncv, size(v), cl, closed(cl), bb(:, 0), hx, v)
  end function average

  real(8) function width(c)
    integer, intent(in) :: c
    real(8), external :: radial_width
    width = radial_width(ncv, nfc, nvx, nlf, c, cvfcp, cvfc, fcvx, vxfs, &
                         fcht, fcqgam)
  end function width

end subroutine surfaces


real(8) function tube_average(ncv, n, cells, use, b0, hx, v)
  !f2py threadsafe
  ! The flux surface average of the values v at the n cells of a tube
  ! over the cells flagged in use: each weighted by hx/bx, its face
  ! values by the weights of its neighbours along the tube.
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none
  integer, intent(in) :: ncv, n, cells(n), use(n)
  real(8), intent(in) :: b0(ncv), hx(ncv), v(n)
  integer :: i, im, ip, c, cm, cp
  real(8) :: am, ap, qs, ws
  qs = 0d0
  ws = 0d0
  do i = 1, n
    if (use(i) == 0) cycle
    im = i - 1
    if (im < 1) im = n
    ip = i + 1
    if (ip > n) ip = 1
    c = cells(i)
    cm = cells(im)
    cp = cells(ip)
    am = (v(im) * hx(c) / b0(c) + v(i) * hx(cm) / b0(cm)) / &
         (hx(cm) / b0(cm) + hx(c) / b0(c))
    ap = (v(ip) * hx(c) / b0(c) + v(i) * hx(cp) / b0(cp)) / &
         (hx(c) / b0(c) + hx(cp) / b0(cp))
    qs = ieee_fma(0.5d0 * hx(c) / b0(c), 0.5d0 * (am + v(i)) + &
                  0.5d0 * (v(i) + ap), qs)
    ws = ws + hx(c) / b0(c)
  end do
  if (abs(ws) < 1d-8) then
    tube_average = 0d0
  else
    tube_average = qs / ws
  end if
end function tube_average


subroutine averages(ncv, n, nq, cells, use, b0, hx, q, out)
  !f2py threadsafe
  ! tube_average of the columns of the cell values q (ncv, nq)
  implicit none
  integer, intent(in) :: ncv, n, nq, cells(n), use(n)
  real(8), intent(in) :: b0(ncv), hx(ncv), q(ncv, nq)
  real(8), intent(out) :: out(nq)
  real(8), external :: tube_average
  integer :: k
  do k = 1, nq
    out(k) = tube_average(ncv, n, cells, use, b0, hx, q(cells, k))
  end do
end subroutine averages


real(8) function radial_width(ncv, nfc, nvx, nlf, c, cvfcp, cvfc, fcvx, vxfs, &
                              fcht, fcqgam)
  !f2py threadsafe
  ! the mean length times fcQgam of the faces of cell c between two
  ! different flux surfaces
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none
  integer, intent(in) :: ncv, nfc, nvx, nlf, c, cvfcp(ncv, 2), cvfc(nlf)
  integer, intent(in) :: fcvx(nfc, 2), vxfs(nvx)
  real(8), intent(in) :: fcht(nfc), fcqgam(nfc)
  integer :: k, f, m
  m = 0
  radial_width = 0d0
  do k = cvfcp(c, 1), cvfcp(c, 1) + cvfcp(c, 2) - 1
    f = cvfc(k)
    if (vxfs(fcvx(f, 1)) /= 0 .and. vxfs(fcvx(f, 2)) /= 0 .and. &
        vxfs(fcvx(f, 1)) /= vxfs(fcvx(f, 2))) then
      m = m + 1
      radial_width = ieee_fma(fcht(f), fcqgam(f), radial_width)
    end if
  end do
  if (m > 0) radial_width = radial_width / m
end function radial_width


subroutine scale_cells(ncv, nft, nfc, nvx, nlf, nsl, nz, nso, ncl, spec, &
                       closed, cvft, cvfcp, cvfc, fcvx, vxfs, fcht, fcqgam, &
                       width, dd, vv, chi, vw, out)
  !f2py threadsafe
  ! The coefficients of the tubes given to their cells on closed
  ! surfaces, scaled by the radial width of the cell over that of the
  ! tube (squared for the diffusivities); spec: the column of each
  ! state. out: dn, chi, vn, vw.
  implicit none
  integer, intent(in) :: ncv, nft, nfc, nvx, nlf, nsl, nz, nso, ncl(nsl)
  integer, intent(in) :: spec(nsl, nz), closed(ncv), cvft(ncv)
  integer, intent(in) :: cvfcp(ncv, 2), cvfc(nlf), fcvx(nfc, 2), vxfs(nvx)
  real(8), intent(in) :: fcht(nfc), fcqgam(nfc), width(nft)
  real(8), intent(in) :: dd(nft, nsl, nz), vv(nft, nsl, nz)
  real(8), intent(in) :: chi(nft, nsl, nz), vw(nft, nsl, nz)
  real(8), intent(out) :: out(ncv, nso, 4)
  real(8), external :: radial_width
  real(8) :: h, h2
  integer :: c, t, i, j, s
  out = 0d0
  !$omp parallel do private(c, t, i, j, s, h, h2)
  do c = 1, ncv
    if (closed(c) == 0) cycle
    t = cvft(c)
    h = radial_width(ncv, nfc, nvx, nlf, c, cvfcp, cvfc, fcvx, vxfs, fcht, &
                     fcqgam) / width(t)
    h2 = h * h
    do i = 1, nsl
      do j = 1, ncl(i)
        s = spec(i, j)
        out(c, s, 1) = dd(t, i, j) * h2
        out(c, s, 3) = vv(t, i, j) * h
        out(c, s, 2) = chi(t, i, j) * h2
        out(c, s, 4) = vw(t, i, j) * h
      end do
    end do
  end do
end subroutine scale_cells
