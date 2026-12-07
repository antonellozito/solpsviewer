! The share of the power of ring sources reaching wall segments in
! toroidal geometry with shadowing; the algorithm and its constants are
! described in solpsviewer/engine/rad3d.py, the Python version with the
! same results. The targets are shared out among the OpenMP threads,
! each with work arrays of its own.

subroutine rad3d_shares(ns, ne, nt, xy, es, kt, mf, f, err)
  !f2py threadsafe
  ! xy(:, i): R Z of source i; es(:, k): R1 Z1 R2 Z2 of segment k;
  ! kt(j): the segment of target j (from 1); mf: times the base parts;
  ! f(i, j): the share of source i reaching target j; err: 0
  implicit none
  integer, intent(in) :: ns, ne, nt, kt(nt), mf
  real(8), intent(in) :: xy(2, ns), es(4, ne)
  real(8), intent(out) :: f(ns, nt)
  integer, intent(out) :: err
  real(8) :: erl(ne), ezl(ne), ezh(ne)
  integer :: j, k
  err = 0
  do k = 1, ne
    erl(k) = min(es(1, k), es(3, k))
    ezl(k) = min(es(2, k), es(4, k))
    ezh(k) = max(es(2, k), es(4, k))
  end do
  !$omp parallel do schedule(dynamic) private(j) if (nt > 1)
  do j = 1, nt
    call rad3d_target(ns, ne, nt, xy, es, erl, ezl, ezh, kt(j), mf, &
                      f(:, j))
  end do
end subroutine rad3d_shares


recursive subroutine rad3d_target(ns, ne, nt, xy, es, erl, ezl, ezh, k, &
                                  mf, fj)
  !f2py threadsafe
  ! the shares fj of the sources reaching segment k
  implicit none
  integer, intent(in) :: ns, ne, nt, k, mf
  real(8), intent(in) :: xy(2, ns), es(4, ne), erl(ne), ezl(ne), ezh(ne)
  real(8), intent(out) :: fj(ns)
  real(8), parameter :: pi = 3.141592653589793238462643383280d0
  real(8), parameter :: cnear = 0.5d0, cfar = 3d0, du = 1.5d0, da = 0.3d0
  real(8), parameter :: tol = 3d-4, teps = 1d-9, tend = 1d0 - 1d-7
  integer, parameter :: nprb = 48
  real(8), parameter :: xg(8) = (/ -0.960289856497536d0, &
    -0.796666477413627d0, -0.525532409916329d0, -0.183434642495650d0, &
    0.183434642495650d0, 0.525532409916329d0, 0.796666477413627d0, &
    0.960289856497536d0 /)
  real(8), parameter :: wg(8) = (/ 0.101228536290376d0, &
    0.222381034453374d0, 0.313706645877887d0, 0.362683783378362d0, &
    0.362683783378362d0, 0.313706645877887d0, 0.222381034453374d0, &
    0.101228536290376d0 /)
  real(8) :: ra, za, rb, zb, el, xn, zn, dmin, fl, a1, a2, a4, ff
  real(8) :: sd(ns), sf(ns), pv(ns), pq(nprb), ha(ne), hb(ne)
  integer :: tier(ns), lst(ns), lp(nprb), i, it, nl, nb, np, kp, step, m

  fj = 0d0
  ra = es(1, k)
  za = es(2, k)
  rb = es(3, k)
  zb = es(4, k)
  el = sqrt((rb - ra)**2 + (zb - za)**2)
  if (el <= 0d0) return
  xn = (zb - za) / el
  zn = -(rb - ra) / el
  dmin = huge(1d0)
  do i = 1, ns
    ff = ((xy(1, i) - ra) * (rb - ra) + (xy(2, i) - za) * (zb - za)) / &
         (el * el)
    ff = max(0d0, min(1d0, ff))
    sf(i) = ff
    sd(i) = sqrt((xy(1, i) - ra - ff * (rb - ra))**2 + &
                 (xy(2, i) - za - ff * (zb - za))**2)
    if (xy(1, i) <= 0d0) then
      tier(i) = 0
    else if (sd(i) < cnear * el) then
      tier(i) = 1
    else if (sd(i) < cfar * el) then
      tier(i) = 2
      dmin = min(dmin, sd(i))
    else
      tier(i) = 3
    end if
  end do
  ! the middle and far sources: points along the target shared
  do it = 2, 3
    nl = 0
    do i = 1, ns
      if (tier(i) /= it) cycle
      nl = nl + 1
      lst(nl) = i
    end do
    if (nl == 0) cycle
    nb = 1
    if (it == 2) nb = max(1, ceiling(3d0 * el / dmin))
    step = max(1, nl / nprb)
    np = 0
    do kp = 1, nl, step
      if (np >= nprb) exit
      np = np + 1
      lp(np) = lst(kp)
    end do
    m = mf
    fl = 0.1d0 * real(np, 8) / real(nl, 8) * real(ns, 8) / real(nt, 8)
    call tpts(nb * m, np, lp, pq)
    a1 = total(pq, np)
    call tpts(2 * nb * m, np, lp, pq)
    a2 = total(pq, np)
    call tpts(4 * nb * m, np, lp, pq)
    a4 = total(pq, np)
    do while ((abs(a2 - a1) > tol * max(abs(a4), fl) .or. &
               abs(a4 - a2) > tol * max(abs(a4), fl)) .and. m < 32 * mf)
      m = 2 * m
      a1 = a2
      a2 = a4
      call tpts(4 * nb * m, np, lp, pq)
      a4 = total(pq, np)
    end do
    call tpts(nb * m, nl, lst, pv)
    do kp = 1, nl
      fj(lst(kp)) = pv(kp)
    end do
  end do
  ! the near sources: points of their own
  do i = 1, ns
    if (tier(i) /= 1) cycle
    m = mf
    a1 = near(i, m)
    a2 = near(i, 2 * m)
    a4 = near(i, 4 * m)
    do while ((abs(a2 - a1) > tol * abs(a4) .or. &
               abs(a4 - a2) > tol * abs(a4)) .and. m < 32 * mf)
      m = 2 * m
      a1 = a2
      a2 = a4
      a4 = near(i, 4 * m)
    end do
    fj(i) = a4
  end do

contains

  real(8) function total(x, n)
    integer, intent(in) :: n
    real(8), intent(in) :: x(n)
    integer :: l
    total = 0d0
    do l = 1, n
      total = total + x(l)
    end do
  end function total

  subroutine tpts(nsub, n, lx, out)
    ! the shares of the sources lx at 2 Gauss-Legendre points in each of
    ! nsub parts of the target
    integer, intent(in) :: nsub, n, lx(n)
    real(8), intent(out) :: out(n)
    integer :: isub, l
    real(8) :: t, w, rw, zw
    out = 0d0
    w = el / (4d0 * pi * real(nsub, 8))
    do isub = 1, 2 * nsub
      t = (real((isub + 1) / 2, 8) - 0.5d0 + &
           real(2 * mod(isub, 2) - 1, 8) * 0.5d0 / sqrt(3d0)) / real(nsub, 8)
      rw = ra + t * (rb - ra)
      zw = za + t * (zb - za)
      if (rw <= 0d0) cycle
      do l = 1, n
        out(l) = out(l) + ring(xy(1, lx(l)), xy(2, lx(l)), rw, zw) * rw * w
      end do
    end do
  end subroutine tpts

  real(8) function near(i, mm)
    ! the share of source i with points of its own, s = s0 + d tan(a)
    ! on both sides of its foot s0, mm times the panels of at most da
    integer, intent(in) :: i, mm
    integer :: side, npan, ip, kg
    real(8) :: s0, dd, aa, ab, hp, a, t, rw, zw
    near = 0d0
    s0 = sf(i) * el
    dd = max(sd(i), 1d-9 * el)
    do side = 1, 2
      if (side == 1) then
        aa = atan(-s0 / dd)
        ab = 0d0
      else
        aa = 0d0
        ab = atan((el - s0) / dd)
      end if
      if (ab <= aa) cycle
      npan = mm * max(1, ceiling((ab - aa) / da))
      hp = (ab - aa) / real(npan, 8)
      do ip = 1, npan
        do kg = 1, 8
          a = aa + hp * (real(ip, 8) - 0.5d0 + 0.5d0 * xg(kg))
          t = (s0 + dd * tan(a)) / el
          rw = ra + t * (rb - ra)
          zw = za + t * (zb - za)
          if (rw <= 0d0) cycle
          near = near + ring(xy(1, i), xy(2, i), rw, zw) * rw * 0.5d0 * hp * &
                 wg(kg) * dd / cos(a)**2
        end do
      end do
    end do
    near = near / (2d0 * pi)
  end function near

  real(8) function ring(rs, zs, rw, zw)
    ! int_0^pi |cos|/d^2 dphi over the visible points of the ring
    ! (rs, zs) from the wall point (rw, zw): the stretches of cos(phi)
    ! hidden by the segments, from cos(phi) = 1 down, the rest integrated
    real(8), intent(in) :: rs, zs, rw, zw
    integer :: kk, l, nh
    real(8) :: dz, wd, zl, zh, rh, ca, cb, cur
    ring = 0d0
    dz = zw - zs
    wd = min(pi, max(1d-5, sqrt(((rs - rw)**2 + dz * dz) / (rs * rw))))
    zl = min(zs, zw)
    zh = max(zs, zw)
    rh = max(rs, rw)
    nh = 0
    do kk = 1, ne
      if (ezh(kk) < zl .or. ezl(kk) > zh .or. erl(kk) > rh) cycle
      call hidden(rs, zs, rw, dz, es(1, kk), es(2, kk), es(3, kk), &
                  es(4, kk), ca, cb)
      if (cb <= ca) cycle
      ! kept sorted by cb from the largest, the earlier first at ties
      nh = nh + 1
      l = nh
      do while (l > 1)
        if (hb(l - 1) >= cb) exit
        ha(l) = ha(l - 1)
        hb(l) = hb(l - 1)
        l = l - 1
      end do
      ha(l) = ca
      hb(l) = cb
    end do
    cur = 1d0
    do l = 1, nh
      if (hb(l) < cur) ring = ring + stretch(cur, hb(l), rs, zs, rw, zw, wd)
      cur = min(cur, ha(l))
      if (cur <= -1d0) return
    end do
    ring = ring + stretch(cur, -1d0, rs, zs, rw, zw, wd)
  end function ring

  real(8) function stretch(c1, c2, rs, zs, rw, zw, wd)
    ! int cs/d2 dphi over cos(phi) from c1 down to c2, in
    ! u = asinh(phi/wd): panels of at most du, 8 points each
    real(8), intent(in) :: c1, c2, rs, zs, rw, zw, wd
    integer :: jp, jg, npan
    real(8) :: u1, u2, hh, u, eu, phi, vx, vy, vz, d2, cs
    stretch = 0d0
    u1 = ash(acos(c1) / wd)
    u2 = ash(acos(c2) / wd)
    if (u2 <= u1) return
    npan = max(1, ceiling((u2 - u1) / du))
    hh = (u2 - u1) / real(npan, 8)
    vz = zs - zw
    do jp = 1, npan
      do jg = 1, 8
        u = u1 + hh * (real(jp, 8) - 0.5d0 + 0.5d0 * xg(jg))
        eu = exp(u)
        phi = 0.5d0 * wd * (eu - 1d0 / eu)
        vx = rs * cos(phi) - rw
        vy = rs * sin(phi)
        d2 = vx * vx + vy * vy + vz * vz
        cs = abs(vx * xn + vz * zn) / sqrt(d2)
        stretch = stretch + 0.5d0 * hh * wg(jg) * cs / d2 * 0.5d0 * wd * &
                  (eu + 1d0 / eu)
      end do
    end do
  end function stretch

  real(8) function ash(x)
    real(8), intent(in) :: x
    ash = log(x + sqrt(x * x + 1d0))
  end function ash

  real(8) function cfun(t, al, be, d1, rs, rw)
    real(8), intent(in) :: t, al, be, d1, rs, rw
    cfun = ((al + be * t)**2 - (1d0 - t)**2 * rs * rs - t * t * rw * rw) / &
           (d1 * t * (1d0 - t))
  end function cfun

  subroutine hidden(rs, zs, rw, dz, r1, z1, r2, z2, ca, cb)
    ! the stretch ca .. cb of cos(phi) hidden by the segment (r1, z1) to
    ! (r2, z2) on the line from the ring (rs, zs) to the wall point
    ! (rw, zs + dz); cb <= ca: none
    real(8), intent(in) :: rs, zs, rw, dz, r1, z1, r2, z2
    real(8), intent(out) :: ca, cb
    real(8) :: dze, d1, u1, u2, tl, tu, al, be, q, c, lo, hi, n0, n1, n2, &
               a0, a1, a2, disc, root(2), cr
    integer :: nr, l
    ca = 1d0
    cb = 0d0
    dze = z2 - z1
    d1 = 2d0 * rs * rw
    if (abs(dz) > 1d-12) then
      if (abs(dze) <= 1d-12) then
        ! a plane annulus, crossed at one t
        u1 = (z1 - zs) / dz
        if (.not. (u1 > teps .and. u1 < tend)) return
        q = (1d0 - u1)**2 * rs * rs + u1 * u1 * rw * rw
        c = d1 * u1 * (1d0 - u1)
        call clip((min(r1, r2)**2 - q) / c, (max(r1, r2)**2 - q) / c, ca, cb)
        return
      end if
      u1 = (z1 - zs) / dz
      u2 = (z2 - zs) / dz
      tl = max(teps, min(u1, u2))
      tu = min(tend, max(u1, u2))
      if (.not. (tu > tl)) return
      be = (r2 - r1) / dze * dz
      al = r1 + (r2 - r1) / dze * (zs - z1)
    else
      ! a horizontal line, crossing the segment at its height
      if (abs(dze) <= 1d-12) return
      if (.not. (zs >= min(z1, z2) .and. zs <= max(z1, z2))) return
      tl = teps
      tu = tend
      be = 0d0
      al = r1 + (r2 - r1) / dze * (zs - z1)
    end if
    n0 = al * al - rs * rs
    n1 = 2d0 * al * be + 2d0 * rs * rs
    n2 = be * be - rs * rs - rw * rw
    a2 = n2 * d1 + n1 * d1
    a1 = 2d0 * n0 * d1
    a0 = -n0 * d1
    lo = min(cfun(tl, al, be, d1, rs, rw), cfun(tu, al, be, d1, rs, rw))
    hi = max(cfun(tl, al, be, d1, rs, rw), cfun(tu, al, be, d1, rs, rw))
    ! the extremes inside: where the derivative of c, a quadratic, is 0
    nr = 0
    if (abs(a2) > 1d-30 * (abs(a1) + abs(a0) + 1d-300)) then
      disc = a1 * a1 - 4d0 * a2 * a0
      if (disc >= 0d0) then
        q = -0.5d0 * (a1 + sign(sqrt(disc), a1))
        root(1) = q / a2
        if (q == 0d0) then
          root(2) = root(1)
        else
          root(2) = a0 / q
        end if
        nr = 2
      end if
    else if (a1 /= 0d0) then
      root(1) = -a0 / a1
      nr = 1
    end if
    do l = 1, nr
      if (.not. (root(l) > tl .and. root(l) < tu)) cycle
      cr = cfun(root(l), al, be, d1, rs, rw)
      lo = min(lo, cr)
      hi = max(hi, cr)
    end do
    call clip(lo, hi, ca, cb)
  end subroutine hidden

  subroutine clip(lo, hi, ca, cb)
    real(8), intent(in) :: lo, hi
    real(8), intent(out) :: ca, cb
    ca = 1d0
    cb = 0d0
    if (hi < -1d0 .or. lo > 1d0) return
    ca = max(-1d0, lo)
    cb = min(1d0, hi)
  end subroutine clip

end subroutine rad3d_target
