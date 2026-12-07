! The toroidal tiles of the wall heat: the split of the loads of an
! element over its tile (field lines, ion orbits) and the conduction in
! the tiles, steady and in time; the algorithms are described in
! solpsviewer/engine/tiles.py, the Python version with the same results.
! The orbit samples, and the tiles of several elements, are shared out
! among the OpenMP threads; the hits are put in the order of the samples.

subroutine tile_loads(nx, nz, vz, vy, tp, tlen, depth, xg, zg, dz, dn, &
                      u1z, u1n, u2z, u2n, sina0, qe, qi, ti, amass, zion, &
                      bmag, nsamp, qtop, qlead, qtrail, pw, nfall, info, err)
  !f2py threadsafe
  ! the electron load qe on the field lines, the ion load qi on the
  ! orbits (nsamp > 0) or the field lines; err 1: a field line misses,
  ! 2: faulty orbit input, 3: an orbit's field line misses
  implicit none
  integer, intent(in) :: nx, nz, nsamp
  real(8), intent(in) :: vz(4), vy(4), tp, tlen, depth, xg(nx), zg(nz), &
    dz, dn, u1z, u1n, u2z, u2n, sina0, qe, qi, ti, amass, zion, bmag
  real(8), intent(out) :: qtop(nx), qlead(nz), qtrail(nz), pw(5)
  integer, intent(out) :: nfall, info, err
  real(8), parameter :: pi = 3.141592653589793238462643383280d0
  real(8), parameter :: ev = 1.602176634d-19, mp = 1.67262192595d-27
  real(8) :: dd, dhz, dhn, nhz, nhn, wz(5), wy(5), cv(5), lv(5), dc, dl, &
    ucut, vt, pwr, rho, cotb, cs, fr(max(nsamp, 1)), geo(17), tl_halton
  integer :: eh(max(nsamp, 1)), i, e, j
  qtop = 0d0
  qlead = 0d0
  qtrail = 0d0
  pw = 0d0
  nfall = 0
  info = 0
  err = 0
  call tl_fieldline(nx, nz, vz, vy, tp, dz, dn, sina0, qe, tlen, depth, &
                    xg, zg, qtop, qlead, qtrail, pw, info, err)
  if (err /= 0) return
  if (nsamp <= 0) then
    call tl_fieldline(nx, nz, vz, vy, tp, dz, dn, sina0, qi, tlen, depth, &
                      xg, zg, qtop, qlead, qtrail, pw, info, err)
    return
  end if
  if (qi == 0d0) return
  if (.not. (sina0 > 0d0 .and. ti > 0d0 .and. amass > 0d0 .and. &
             zion > 0d0 .and. bmag > 0d0)) then
    err = 2
    return
  end if
  call tl_cut(vz, vy, tp, dz, dn, dd, dhz, dhn, nhz, nhn, wz, wy, cv, lv, &
              dc, dl)
  if (dc <= 0d0) return
  ucut = sqrt(u1z * u1z + u1n * u1n + u2z * u2z + u2n * u2n)
  geo = (/ dz, dn, u1z, u1n, u2z, u2n, ucut, cv(3), dc, nhz, nhn, dhz, &
           dhn, maxval(wy), dhn, minval(wz), maxval(wz) /)
  vt = sqrt(2d0 * ti * ev / (amass * mp))
  pwr = qi * dd / sina0 * dc / real(nsamp, 8)
  !$omp parallel do schedule(dynamic, 16) private(i, rho, cotb)
  do i = 1, nsamp
    call tl_sample(i, vt, amass, zion, bmag, rho, cotb)
    call tl_orbit(i, geo, rho, cotb, tp, wz, wy, eh(i), fr(i))
  end do
  do i = 1, nsamp
    e = eh(i)
    if (e == 0) then
      nfall = nfall + 1
      cs = cv(3) - dc + dc * tl_halton(i, 2)
      call tl_first(cs, cv, lv, dc, dl, e, j, fr(i))
      if (e <= 0) then
        err = 3
        return
      end if
    end if
    call tl_hit(nx, nz, e, fr(i), fr(i), pwr, tlen, depth, xg, zg, qtop, &
                qlead, qtrail, pw)
  end do
end subroutine tile_loads


subroutine tl_cut(vz, vy, tp, dz, dn, dd, dhz, dhn, nhz, nhn, wz, wy, cv, &
                  lv, dc, dl)
  !f2py threadsafe
  implicit none
  real(8), intent(in) :: vz(4), vy(4), tp, dz, dn
  real(8), intent(out) :: dd, dhz, dhn, nhz, nhn, wz(5), wy(5), cv(5), &
    lv(5), dc, dl
  integer :: i
  dd = sqrt(dz * dz + dn * dn)
  dhz = dz / dd
  dhn = dn / dd
  nhz = -dhn
  nhn = dhz
  wz(1:4) = vz
  wy(1:4) = vy
  wz(5) = vz(1) + tp
  wy(5) = vy(1)
  do i = 1, 5
    cv(i) = nhz * wz(i) + nhn * wy(i)
    lv(i) = dhz * wz(i) + dhn * wy(i)
  end do
  dc = nhz * tp
  dl = dhz * tp
end subroutine tl_cut


subroutine tl_deposit(n, sa, sb, pw, g, q)
  !f2py threadsafe
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: sa, sb, pw, g(n)
  real(8), intent(inout) :: q(n)
  real(8) :: a, b, lo, hi, ov
  integer :: k
  a = max(g(1), min(g(n), min(sa, sb)))
  b = max(g(1), min(g(n), max(sa, sb)))
  do k = 1, n
    if (k == 1) then
      lo = g(1)
    else
      lo = 0.5d0 * (g(k - 1) + g(k))
    end if
    if (k == n) then
      hi = g(n)
    else
      hi = 0.5d0 * (g(k) + g(k + 1))
    end if
    if (b > a) then
      ov = max(0d0, min(b, hi) - max(a, lo))
      q(k) = q(k) + pw * ov / (b - a)
    else if (a >= lo .and. (a < hi .or. k == n)) then
      q(k) = q(k) + pw
      return
    end if
  end do
end subroutine tl_deposit


subroutine tl_hit(nx, nz, e, f, fb, pwr, tlen, depth, xg, zg, qtop, qlead, &
                  qtrail, pw)
  !f2py threadsafe
  implicit none
  integer, intent(in) :: nx, nz, e
  real(8), intent(in) :: f, fb, pwr, tlen, depth, xg(nx), zg(nz)
  real(8), intent(inout) :: qtop(nx), qlead(nz), qtrail(nz), pw(5)
  pw(e) = pw(e) + pwr
  if (e == 1) then
    call tl_deposit(nz, (1d0 - f) * depth, (1d0 - fb) * depth, pwr, zg, &
                    qlead)
  else if (e == 2) then
    call tl_deposit(nx, f * tlen, fb * tlen, pwr, xg, qtop)
  else if (e == 3) then
    call tl_deposit(nz, f * depth, fb * depth, pwr, zg, qtrail)
  end if
end subroutine tl_hit


subroutine tl_first(c, cv, lv, dc, dl, e, j, f)
  !f2py threadsafe
  implicit none
  real(8), intent(in) :: c, cv(5), lv(5), dc, dl
  integer, intent(out) :: e, j
  real(8), intent(out) :: f
  real(8) :: cmin, cmax, fr, lam, best
  integer :: ie, jj
  e = 0
  j = 0
  f = 0d0
  best = huge(1d0)
  do ie = 1, 4
    cmin = min(cv(ie), cv(ie + 1))
    cmax = max(cv(ie), cv(ie + 1))
    if (cmax - cmin <= 1d-14 * dc) cycle
    do jj = ceiling((c - cmax) / dc), floor((c - cmin) / dc)
      fr = (c - cv(ie) - real(jj, 8) * dc) / (cv(ie + 1) - cv(ie))
      if (fr < 0d0 .or. fr > 1d0) cycle
      lam = lv(ie) + real(jj, 8) * dl + fr * (lv(ie + 1) - lv(ie))
      if (lam < best) then
        best = lam
        e = ie
        j = jj
        f = fr
      end if
    end do
  end do
end subroutine tl_first


subroutine tl_fieldline(nx, nz, vz, vy, tp, dz, dn, sina0, q0, tlen, depth, &
                        xg, zg, qtop, qlead, qtrail, pw, info, err)
  !f2py threadsafe
  ! the load q0 along the field lines; info 1: the tiles shadow each
  ! other entirely; err 1: a field line misses
  implicit none
  integer, intent(in) :: nx, nz
  real(8), intent(in) :: vz(4), vy(4), tp, dz, dn, sina0, q0, tlen, depth, &
    xg(nx), zg(nz)
  real(8), intent(inout) :: qtop(nx), qlead(nz), qtrail(nz), pw(5)
  integer, intent(inout) :: info, err
  real(8) :: dd, dhz, dhn, nhz, nhn, wz(5), wy(5), cv(5), lv(5), dc, dl, &
    c0, cb(6), t, ca, cc, fa, fb, f, de, r
  integer :: i, k, e, j
  info = 0
  call tl_cut(vz, vy, tp, dz, dn, dd, dhz, dhn, nhz, nhn, wz, wy, cv, lv, &
              dc, dl)
  if (dc <= 0d0) then
    info = 1
    return
  end if
  if (q0 == 0d0) return
  c0 = cv(3) - dc
  cb(1) = c0
  cb(2) = c0 + dc
  do i = 1, 4
    r = mod(cv(i) - c0, dc)
    if (r /= 0d0 .and. ((r < 0d0) .neqv. (dc < 0d0))) r = r + dc
    cb(2 + i) = c0 + r
  end do
  do i = 2, 6
    t = cb(i)
    k = i - 1
    do while (k >= 1)
      if (cb(k) <= t) exit
      cb(k + 1) = cb(k)
      k = k - 1
    end do
    cb(k + 1) = t
  end do
  do i = 1, 5
    ca = cb(i)
    cc = cb(i + 1)
    if (cc - ca <= 1d-13 * dc) cycle
    call tl_first(0.5d0 * (ca + cc), cv, lv, dc, dl, e, j, f)
    if (e <= 0) then
      err = 1
      return
    end if
    de = cv(e + 1) - cv(e)
    fa = max(0d0, min(1d0, (ca - cv(e) - real(j, 8) * dc) / de))
    fb = max(0d0, min(1d0, (cc - cv(e) - real(j, 8) * dc) / de))
    call tl_hit(nx, nz, e, fa, fb, q0 * dd / sina0 * (cc - ca), tlen, depth, &
                xg, zg, qtop, qlead, qtrail, pw)
  end do
end subroutine tl_fieldline


real(8) function tl_halton(i, nb)
  !f2py threadsafe
  implicit none
  integer, intent(in) :: i, nb
  real(8) :: f
  integer :: k
  tl_halton = 0d0
  f = 1d0 / real(nb, 8)
  k = i
  do while (k > 0)
    tl_halton = tl_halton + f * real(mod(k, nb), 8)
    k = k / nb
    f = f / real(nb, 8)
  end do
end function tl_halton


subroutine tl_sample(i, vt, amass, zion, bmag, rho, cotb)
  !f2py threadsafe
  ! Larmor radius and cot(pitch) of orbit sample i
  implicit none
  integer, intent(in) :: i
  real(8), intent(in) :: vt, amass, zion, bmag
  real(8), intent(out) :: rho, cotb
  real(8), parameter :: mp = 1.67262192595d-27, qe = 1.602176634d-19
  real(8) :: u, lo, hi, x, v, beta, tl_halton
  integer :: it
  u = tl_halton(i, 5)
  lo = 0d0
  hi = 60d0
  do it = 1, 100
    x = 0.5d0 * (lo + hi)
    if (1d0 - exp(-x) * (1d0 + x + 0.5d0 * (x * x)) < u) then
      lo = x
    else
      hi = x
    end if
  end do
  x = 0.5d0 * (lo + hi)
  v = vt * sqrt(x)
  beta = asin(sqrt(tl_halton(i, 7)))
  rho = amass * mp * v * sin(beta) / (zion * qe * bmag)
  cotb = cos(beta) / max(sin(beta), 1d-300)
end subroutine tl_sample


subroutine tl_orbit(i, geo, rho, cotb, tp, wz, wy, ehit, frhit)
  !f2py threadsafe
  ! the first crossing (edge, fraction) of orbit sample i, edge 0 if
  ! none was found
  implicit none
  integer, intent(in) :: i
  real(8), intent(in) :: geo(17), rho, cotb, tp, wz(5), wy(5)
  integer, intent(out) :: ehit
  real(8), intent(out) :: frhit
  real(8), parameter :: pi = 3.141592653589793238462643383280d0
  integer, parameter :: nfine = 8
  real(8) :: dz, dn, u1z, u1n, u2z, u2n, ucut, cv3, dc, nhz, nhn, dhz, dhn, &
    etamax, etad, zmin, zmax, pi2, az, an, a1z, a1n, a2z, a2n, cs, psi, &
    lam, gz, gn, ln(4), etz(4), etn(4), reach, kmin, ez, en, hz, hn, sl, &
    kl, rate, pmz, pmn, tr, sx, kx, kd, psa, psb, tbest, pz, pn, d1, d2, &
    sa, ca, cb, cr, psn, ph, psm, pl, pr, pz1, pn1, fr, tl_halton
  integer :: ie, jj, jlo, jhi, nstep, k, i8, it
  dz = geo(1); dn = geo(2); u1z = geo(3); u1n = geo(4); u2z = geo(5)
  u2n = geo(6); ucut = geo(7); cv3 = geo(8); dc = geo(9); nhz = geo(10)
  nhn = geo(11); dhz = geo(12); dhn = geo(13); etamax = geo(14)
  etad = geo(15); zmin = geo(16); zmax = geo(17)
  pi2 = 2d0 * pi
  ehit = 0
  frhit = 0d0
  az = rho * cotb * dz
  an = rho * cotb * dn
  a1z = rho * u1z
  a1n = rho * u1n
  a2z = rho * u2z
  a2n = rho * u2n
  cs = cv3 - dc + dc * tl_halton(i, 2)
  psi = pi2 * tl_halton(i, 3)
  lam = (etamax + rho * ucut + 1d-6 * tp - cs * nhn) / etad
  gz = cs * nhz + lam * dhz
  gn = cs * nhn + lam * dhn
  do ie = 1, 4
    ln(ie) = sqrt((wz(ie + 1) - wz(ie)) * (wz(ie + 1) - wz(ie)) + &
                  (wy(ie + 1) - wy(ie)) * (wy(ie + 1) - wy(ie)))
    etz(ie) = (wz(ie + 1) - wz(ie)) / ln(ie)
    etn(ie) = (wy(ie + 1) - wy(ie)) / ln(ie)
  end do
  nstep = 0
  do while (nstep < 2000000)
    reach = rho * ucut + pi2 * sqrt(az * az + an * an) + tp
    jlo = ceiling((gz - reach - zmax) / tp)
    jhi = floor((gz + reach - zmin) / tp)
    kmin = huge(1d0)
    do jj = jlo, jhi
      do ie = 1, 4
        ez = -etn(ie)
        en = etz(ie)
        hz = wz(ie) + real(jj, 8) * tp
        hn = wy(ie)
        sl = ez * (gz - hz) + en * (gn - hn) - sqrt( &
          (ez * a1z + en * a1n) * (ez * a1z + en * a1n) + &
          (ez * a2z + en * a2n) * (ez * a2z + en * a2n))
        kl = 0d0
        if (sl > 0d0) then
          rate = pi2 * (ez * az + en * an)
          if (rate < 0d0) then
            kl = sl / (-rate)
          else
            kl = huge(1d0)
          end if
        end if
        pmz = hz + 0.5d0 * ln(ie) * etz(ie)
        pmn = hn + 0.5d0 * ln(ie) * etn(ie)
        tr = etz(ie) * (gz - pmz) + etn(ie) * (gn - pmn)
        sx = abs(tr) - 0.5d0 * ln(ie) - sqrt( &
          (etz(ie) * a1z + etn(ie) * a1n) * (etz(ie) * a1z + etn(ie) * a1n) &
          + (etz(ie) * a2z + etn(ie) * a2n) * (etz(ie) * a2z + etn(ie) * a2n))
        kx = 0d0
        if (sx > 0d0) then
          rate = pi2 * (etz(ie) * az + etn(ie) * an) * sign(1d0, tr)
          if (rate < 0d0) then
            kx = sx / (-rate)
          else
            kx = huge(1d0)
          end if
        end if
        tr = max(-0.5d0 * ln(ie), min(0.5d0 * ln(ie), tr))
        sx = sqrt((gz - pmz - tr * etz(ie)) * (gz - pmz - tr * etz(ie)) + &
                  (gn - pmn - tr * etn(ie)) * (gn - pmn - tr * etn(ie))) &
          - rho * ucut
        kd = 0d0
        if (sx > 0d0) kd = sx / (pi2 * sqrt(az * az + an * an) + 1d-300)
        kmin = min(kmin, max(kl, kx, kd))
      end do
    end do
    if (kmin >= 1d0) then
      if (az > 0d0) kmin = min(kmin, tp / (pi2 * az))
      kmin = min(kmin, 1d9)
      if (kmin >= 1d0) then
        k = int(kmin)
        gz = gz + pi2 * real(k, 8) * az
        gn = gn + pi2 * real(k, 8) * an
        nstep = nstep + 1
        cycle
      end if
    end if
    do i8 = 1, nfine
      psa = psi + pi2 * real(i8 - 1, 8) / real(nfine, 8)
      psb = psi + pi2 * real(i8, 8) / real(nfine, 8)
      tbest = huge(1d0)
      ehit = 0
      do jj = jlo, jhi
        do ie = 1, 4
          ez = -etn(ie)
          en = etz(ie)
          hz = wz(ie) + real(jj, 8) * tp
          hn = wy(ie)
          call at(psa, pz, pn)
          d1 = ez * (pz - hz) + en * (pn - hn)
          if (d1 < 0d0) cycle
          call at(psb, pz, pn)
          d2 = ez * (pz - hz) + en * (pn - hn)
          sa = ez * az + en * an
          ca = ez * a1z + en * a1n
          cb = ez * a2z + en * a2n
          cr = sqrt(ca * ca + cb * cb)
          psn = psb + 1d0
          if (cr > abs(sa)) then
            ph = atan2(cb, ca) + acos(-sa / cr)
            psm = -ph + pi2 * real(ceiling((psa + ph) / pi2), 8)
            if (psa < psm .and. psm < psb) then
              call at(psm, pz, pn)
              if (ez * (pz - hz) + en * (pn - hn) < 0d0) psn = psm
            end if
          end if
          if (psn > psb .and. d2 < 0d0) psn = psb
          if (psn > psb) cycle
          pl = psa
          pr = psn
          do it = 1, 60
            psm = 0.5d0 * (pl + pr)
            call at(psm, pz1, pn1)
            if (ez * (pz1 - hz) + en * (pn1 - hn) >= 0d0) then
              pl = psm
            else
              pr = psm
            end if
          end do
          fr = (etz(ie) * (pz1 - hz) + etn(ie) * (pn1 - hn)) / ln(ie)
          if (fr >= 0d0 .and. fr <= 1d0 .and. psm < tbest) then
            tbest = psm
            ehit = ie
            frhit = fr
          end if
        end do
      end do
      nstep = nstep + 1
      if (ehit > 0) return
    end do
    gz = gz + pi2 * az
    gn = gn + pi2 * an
  end do
  ehit = 0
contains
  subroutine at(p, qz, qn)
    real(8), intent(in) :: p
    real(8), intent(out) :: qz, qn
    qz = gz + az * (p - psi) + a1z * sin(p) + a2z * cos(p)
    qn = gn + an * (p - psi) + a1n * sin(p) + a2n * cos(p)
  end subroutine at
end subroutine tl_orbit


! ------------------------------------------------------------ conduction
subroutine tile_steady_all(nt, nx, nz, pm, xg, zg, qtop, qlead, qtrail, t, &
                           ok, res, cap, sok, sres, scap)
  !f2py threadsafe
  ! steady temperatures t(:, :, k) of the tiles from the depth profile
  ! of the mean load of the top (its ok, residual, capped: sok, sres,
  ! scap)
  implicit none
  integer, intent(in) :: nt, nx, nz
  real(8), intent(in) :: pm(25, nt), xg(nx, nt), zg(nz, nt), qtop(nx, nt), &
    qlead(nz, nt), qtrail(nz, nt)
  real(8), intent(out) :: t(nx, nz, nt), res(nt), sres(nt)
  integer, intent(out) :: ok(nt), cap(nt), sok(nt), scap(nt)
  integer :: k
  !$omp parallel do schedule(dynamic) private(k) if (nt > 1)
  do k = 1, nt
    call tl_steady(nx, nz, pm(:, k), xg(:, k), zg(:, k), qtop(:, k), &
                   qlead(:, k), qtrail(:, k), t(:, :, k), ok(k), res(k), &
                   cap(k), sok(k), sres(k), scap(k))
  end do
end subroutine tile_steady_all


subroutine tile_transient_all(nt, nx, nz, pm, xg, zg, qtop, qlead, qtrail, &
                              dt, t0, t, cap, err)
  !f2py threadsafe
  ! the temperatures of the tiles after dt from t0; err 1: no
  ! convergence
  implicit none
  integer, intent(in) :: nt, nx, nz
  real(8), intent(in) :: pm(25, nt), xg(nx, nt), zg(nz, nt), qtop(nx, nt), &
    qlead(nz, nt), qtrail(nz, nt), dt, t0(nx, nz, nt)
  real(8), intent(out) :: t(nx, nz, nt)
  integer, intent(out) :: cap(nt), err
  integer :: k, ee
  err = 0
  !$omp parallel do schedule(dynamic) private(k, ee) reduction(max:err) &
  !$omp if (nt > 1)
  do k = 1, nt
    t(:, :, k) = t0(:, :, k)
    call tl_transient(nx, nz, pm(:, k), xg(:, k), zg(:, k), qtop(:, k), &
                      qlead(:, k), qtrail(:, k), dt, t(:, :, k), cap(k), ee)
    err = max(err, ee)
  end do
end subroutine tile_transient_all


subroutine tl_fluxes(nx, nz, pm, xg, zg, t, qtop, qlead, qtrail, f)
  !f2py threadsafe
  implicit none
  integer, intent(in) :: nx, nz
  real(8), intent(in) :: pm(25), xg(nx), zg(nz), t(nx, nz), qtop(nx), &
    qlead(nz), qtrail(nz)
  real(8), intent(out) :: f(nx, nz)
  real(8) :: wx(nx), wz(nz), k(nx, nz), kp(nx, nz), fl, pl_kappa, pl_qrad, &
    pl_qevap
  integer :: i, j
  call pl_widths(nx, xg, wx)
  call pl_widths(nz, zg, wz)
  do j = 1, nz
    do i = 1, nx
      k(i, j) = pl_kappa(pm, t(i, j), 0)
      kp(i, j) = pl_kappa(pm, t(i, j), 5)
    end do
  end do
  f = 0d0
  do j = 1, nz
    do i = 1, nx - 1
      fl = 2d0 * kp(i, j) * kp(i + 1, j) / ((kp(i, j) + kp(i + 1, j)) * &
        (xg(i + 1) - xg(i))) * (t(i, j) - t(i + 1, j)) * wz(j)
      f(i, j) = f(i, j) - fl
      f(i + 1, j) = f(i + 1, j) + fl
    end do
  end do
  do j = 1, nz - 1
    do i = 1, nx
      fl = 2d0 * k(i, j) * k(i, j + 1) / ((k(i, j) + k(i, j + 1)) * &
        (zg(j + 1) - zg(j))) * (t(i, j) - t(i, j + 1)) * wx(i)
      f(i, j) = f(i, j) - fl
      f(i, j + 1) = f(i, j + 1) + fl
    end do
  end do
  do i = 1, nx
    f(i, 1) = f(i, 1) + qtop(i) - wx(i) * (pl_qrad(pm, t(i, 1)) + &
      pl_qevap(pm, t(i, 1)))
    f(i, nz) = f(i, nz) - wx(i) * pm(20) * (t(i, nz) - pm(19))
  end do
  do j = 1, nz
    f(1, j) = f(1, j) + qlead(j)
    f(nx, j) = f(nx, j) + qtrail(j)
  end do
end subroutine tl_fluxes


integer function tl_col(nx, nz, i, j)
  !f2py threadsafe
  ! the unknown of node (i, j): the shorter direction inner
  implicit none
  integer, intent(in) :: nx, nz, i, j
  if (nz <= nx) then
    tl_col = j + (i - 1) * nz
  else
    tl_col = i + (j - 1) * nx
  end if
end function tl_col


subroutine tl_factors(nx, nz, pm, xg, zg, t, rv, qtop, qlead, qtrail, kb, &
                      ab, ipiv, ok)
  !f2py threadsafe
  ! band LU of rv Cp - df/dt at t (differences, five colours of nodes)
  implicit none
  integer, intent(in) :: nx, nz, kb
  real(8), intent(in) :: pm(25), xg(nx), zg(nz), t(nx, nz), rv(nx, nz), &
    qtop(nx), qlead(nz), qtrail(nz)
  real(8), intent(out) :: ab(3 * kb + 1, nx * nz)
  integer, intent(out) :: ipiv(nx * nz)
  logical, intent(out) :: ok
  real(8) :: f0(nx, nz), f1(nx, nz), tp(nx, nz), dl(nx, nz), pl_cp
  integer :: m, i, j, di, dj, ii, jj, c, tl_col
  ab = 0d0
  call tl_fluxes(nx, nz, pm, xg, zg, t, qtop, qlead, qtrail, f0)
  do m = 0, 4
    tp = t
    do j = 1, nz
      do i = 1, nx
        if (mod(i + 2 * j, 5) == m) then
          dl(i, j) = 1d-6 * max(abs(t(i, j)), 1d0)
          tp(i, j) = t(i, j) + dl(i, j)
        end if
      end do
    end do
    call tl_fluxes(nx, nz, pm, xg, zg, tp, qtop, qlead, qtrail, f1)
    do j = 1, nz
      do i = 1, nx
        if (mod(i + 2 * j, 5) /= m) cycle
        c = tl_col(nx, nz, i, j)
        do dj = -1, 1
          do di = -1, 1
            if (abs(di) + abs(dj) > 1) cycle
            ii = i + di
            jj = j + dj
            if (ii < 1 .or. ii > nx .or. jj < 1 .or. jj > nz) cycle
            ab(2 * kb + 1 + tl_col(nx, nz, ii, jj) - c, c) = &
              -(f1(ii, jj) - f0(ii, jj)) / dl(i, j)
          end do
        end do
      end do
    end do
  end do
  do j = 1, nz
    do i = 1, nx
      c = tl_col(nx, nz, i, j)
      ab(2 * kb + 1, c) = ab(2 * kb + 1, c) + rv(i, j) * pl_cp(pm, t(i, j))
    end do
  end do
  call tl_band_factor(nx * nz, kb, ab, ipiv, ok)
end subroutine tl_factors


subroutine tl_band_factor(n, kb, ab, ipiv, ok)
  !f2py threadsafe
  ! LU with partial pivoting, kb sub- and super-diagonals, band storage
  implicit none
  integer, intent(in) :: n, kb
  real(8), intent(inout) :: ab(3 * kb + 1, n)
  integer, intent(out) :: ipiv(n)
  logical, intent(out) :: ok
  real(8) :: big, s, rcp, y
  integer :: kv, j, km, jp, ju, c, i
  kv = 2 * kb
  ju = 1
  ok = .true.
  do j = 1, n
    km = min(kb, n - j)
    jp = 1
    big = abs(ab(kv + 1, j))
    do i = 2, km + 1
      if (abs(ab(kv + i, j)) > big) then
        big = abs(ab(kv + i, j))
        jp = i
      end if
    end do
    ipiv(j) = j + jp - 1
    if (ab(kv + jp, j) == 0d0) then
      ok = .false.
      cycle
    end if
    ju = max(ju, min(j + kb + jp - 1, n))
    if (jp /= 1) then
      do c = j, ju
        s = ab(kv + 1 + j - c, c)
        ab(kv + 1 + j - c, c) = ab(kv + jp + j - c, c)
        ab(kv + jp + j - c, c) = s
      end do
    end if
    if (km > 0) then
      rcp = 1d0 / ab(kv + 1, j)
      do i = 1, km
        ab(kv + 1 + i, j) = ab(kv + 1 + i, j) * rcp
      end do
      do c = j + 1, ju
        y = ab(kv + 1 + j - c, c)
        do i = 1, km
          ab(kv + 1 + j + i - c, c) = ab(kv + 1 + j + i - c, c) + &
            ab(kv + 1 + i, j) * (-y)
        end do
      end do
    end if
  end do
end subroutine tl_band_factor


subroutine tl_correction(nx, nz, kb, ab, ipiv, r, dt)
  !f2py threadsafe
  ! dt = -A^-1 r with the band factors
  implicit none
  integer, intent(in) :: nx, nz, kb, ipiv(nx * nz)
  real(8), intent(in) :: ab(3 * kb + 1, nx * nz), r(nx, nz)
  real(8), intent(out) :: dt(nx, nz)
  real(8) :: x(nx * nz), s
  integer :: n, kv, i, j, lm, l, tl_col
  n = nx * nz
  kv = 2 * kb
  do j = 1, nz
    do i = 1, nx
      x(tl_col(nx, nz, i, j)) = -r(i, j)
    end do
  end do
  do j = 1, n - 1
    lm = min(kb, n - j)
    l = ipiv(j)
    if (l /= j) then
      s = x(l)
      x(l) = x(j)
      x(j) = s
    end if
    do i = 1, lm
      x(j + i) = x(j + i) + ab(kv + 1 + i, j) * (-x(j))
    end do
  end do
  do j = n, 1, -1
    if (x(j) /= 0d0) then
      x(j) = x(j) / ab(kv + 1, j)
      do i = max(1, j - kv), j - 1
        x(i) = x(i) - x(j) * ab(kv + 1 + i - j, j)
      end do
    end if
  end do
  do j = 1, nz
    do i = 1, nx
      dt(i, j) = x(tl_col(nx, nz, i, j))
    end do
  end do
end subroutine tl_correction


subroutine tl_rv(nx, nz, pm, xg, zg, h, rv)
  !f2py threadsafe
  implicit none
  integer, intent(in) :: nx, nz
  real(8), intent(in) :: pm(25), xg(nx), zg(nz), h
  real(8), intent(out) :: rv(nx, nz)
  real(8) :: wx(nx), wz(nz)
  integer :: i, j
  call pl_widths(nx, xg, wx)
  call pl_widths(nz, zg, wz)
  do j = 1, nz
    do i = 1, nx
      rv(i, j) = pm(17) * wx(i) * wz(j) / h
    end do
  end do
end subroutine tl_rv


subroutine tl_be(nx, nz, pm, xg, zg, qtop, qlead, qtrail, t0, h, t, ok)
  !f2py threadsafe
  ! one implicit step h from t0
  implicit none
  integer, intent(in) :: nx, nz
  real(8), intent(in) :: pm(25), xg(nx), zg(nz), qtop(nx), qlead(nz), &
    qtrail(nz), t0(nx, nz), h
  real(8), intent(out) :: t(nx, nz)
  logical, intent(out) :: ok
  real(8), allocatable :: ab(:, :)
  integer, allocatable :: ipiv(:)
  real(8) :: rv(nx, nz), r(nx, nz), f(nx, nz), dt(nx, nz), step, pl_enth
  integer :: kb, it, i, j
  logical :: okf
  kb = min(nx, nz)
  allocate(ab(3 * kb + 1, nx * nz), ipiv(nx * nz))
  call tl_rv(nx, nz, pm, xg, zg, h, rv)
  t = t0
  ok = .false.
  do it = 1, 60
    if (mod(it - 1, 10) == 0) then
      call tl_factors(nx, nz, pm, xg, zg, t, rv, qtop, qlead, qtrail, kb, &
                      ab, ipiv, okf)
      if (.not. okf) exit
    end if
    call tl_fluxes(nx, nz, pm, xg, zg, t, qtop, qlead, qtrail, f)
    do j = 1, nz
      do i = 1, nx
        r(i, j) = rv(i, j) * pl_enth(pm, t0(i, j), t(i, j)) - f(i, j)
      end do
    end do
    call tl_correction(nx, nz, kb, ab, ipiv, r, dt)
    step = maxval(abs(dt))
    if (.not. step < 1d30) exit
    if (step > 500d0) dt = dt * 500d0 / step
    t = t + dt
    if (minval(t) <= 0d0) exit
    if (step <= 1d-10 * max(maxval(abs(t)), 1d0)) then
      ok = .true.
      exit
    end if
  end do
  deallocate(ab, ipiv)
end subroutine tl_be


subroutine tl_transient(nx, nz, pm, xg, zg, qtop, qlead, qtrail, dt, t, cap, &
                        err)
  !f2py threadsafe
  implicit none
  integer, intent(in) :: nx, nz
  real(8), intent(in) :: pm(25), xg(nx), zg(nz), qtop(nx), qlead(nz), &
    qtrail(nz), dt
  real(8), intent(inout) :: t(nx, nz)
  integer, intent(out) :: cap, err
  real(8), parameter :: tol = 1d-2
  real(8) :: uf(nx, nz), uh(nx, nz), u2(nx, nz), hexp, alpha, dxm, h, tt, er
  real(8) :: pl_kappa, pl_cp
  logical :: ok1, ok2, ok3
  integer :: i, j, nrej
  cap = 0
  err = 0
  if (dt <= 0d0) return
  hexp = dt
  do j = 1, nz - 1
    do i = 1, nx - 1
      alpha = max(pl_kappa(pm, t(i, j), 0), pl_kappa(pm, t(i, j), 5)) / &
        (pm(17) * pl_cp(pm, t(i, j)))
      dxm = min(xg(i + 1) - xg(i), zg(j + 1) - zg(j))
      hexp = min(hexp, 0.25d0 * (dxm * dxm) / max(alpha, 1d-30))
    end do
  end do
  h = min(dt, 10d0 * hexp)
  tt = 0d0
  nrej = 0
  do while (dt - tt > 1d-12 * dt)
    h = min(h, dt - tt)
    ok3 = .false.
    call tl_be(nx, nz, pm, xg, zg, qtop, qlead, qtrail, t, h, uf, ok1)
    call tl_be(nx, nz, pm, xg, zg, qtop, qlead, qtrail, t, 0.5d0 * h, uh, ok2)
    if (ok2) call tl_be(nx, nz, pm, xg, zg, qtop, qlead, qtrail, uh, &
                        0.5d0 * h, u2, ok3)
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
      call pl_extrap(nx * nz, pm, t, u2, uf)
      tt = tt + h
      h = h * min(4d0, max(0.5d0, 0.9d0 * sqrt(tol / max(er, 1d-300))))
    else
      h = h * max(0.1d0, 0.9d0 * sqrt(tol / er))
      nrej = nrej + 1
    end if
  end do
  cap = merge(1, 0, maxval(t) > pm(21))
  t = min(t, pm(21))
end subroutine tl_transient


subroutine tl_steady(nx, nz, pm, xg, zg, qtop, qlead, qtrail, t, ok, rnorm, &
                     cap, sok, sres, scap)
  !f2py threadsafe
  implicit none
  integer, intent(in) :: nx, nz
  real(8), intent(in) :: pm(25), xg(nx), zg(nz), qtop(nx), qlead(nz), &
    qtrail(nz)
  real(8), intent(out) :: t(nx, nz), rnorm, sres
  integer, intent(out) :: ok, cap, sok, scap
  real(8), allocatable :: ab(:, :)
  integer, allocatable :: ipiv(:)
  real(8) :: t1(nz), rv(nx, nz), r(nx, nz), f(nx, nz), dt(nx, nz), &
    tn(nx, nz), q, tol, rnew, lam, step, sa, sl, st
  integer :: kb, i, it, ib
  logical :: conv
  kb = min(nx, nz)
  allocate(ab(3 * kb + 1, nx * nz), ipiv(nx * nz))
  sa = 0d0
  sl = 0d0
  st = 0d0
  do i = 1, nx
    sa = sa + qtop(i)
  end do
  do i = 1, nz
    sl = sl + qlead(i)
    st = st + qtrail(i)
  end do
  q = (sa + sl + st) / xg(nx)
  t1 = 0d0
  call pl_steady(nz, zg, pm, q, t1, sok, sres, scap)
  do i = 1, nx
    t(i, :) = t1
  end do
  rv = 0d0
  sa = 0d0
  sl = 0d0
  st = 0d0
  do i = 1, nx
    sa = sa + abs(qtop(i))
  end do
  do i = 1, nz
    sl = sl + abs(qlead(i))
    st = st + abs(qtrail(i))
  end do
  tol = 1d-10 * max(sa + sl + st, 1d-30)
  call tl_fluxes(nx, nz, pm, xg, zg, t, qtop, qlead, qtrail, f)
  r = -f
  rnorm = maxval(abs(r))
  conv = rnorm <= tol
  it = 0
  do while (.not. conv .and. it < 200)
    it = it + 1
    call tl_factors(nx, nz, pm, xg, zg, t, rv, qtop, qlead, qtrail, kb, ab, &
                    ipiv, conv)
    if (.not. conv) exit
    call tl_correction(nx, nz, kb, ab, ipiv, r, dt)
    conv = .false.
    step = maxval(abs(dt))
    if (step <= 1d-11 * maxval(abs(t))) then
      t = t + dt
      call tl_fluxes(nx, nz, pm, xg, zg, t, qtop, qlead, qtrail, f)
      r = -f
      rnorm = maxval(abs(r))
      conv = .true.
      exit
    end if
    lam = min(1d0, 500d0 / max(step, 1d-300))
    do ib = 1, 40
      tn = max(t + lam * dt, 1d0)
      call tl_fluxes(nx, nz, pm, xg, zg, tn, qtop, qlead, qtrail, f)
      rnew = maxval(abs(f))
      if (rnew < rnorm .or. rnew <= tol) exit
      lam = 0.5d0 * lam
    end do
    t = tn
    r = -f
    rnorm = rnew
    conv = rnorm <= tol .or. lam * step <= 1d-12 * maxval(t)
  end do
  ok = merge(1, 0, conv)
  cap = merge(1, 0, maxval(t) > pm(21))
  t = min(t, pm(21))
  deallocate(ab, ipiv)
end subroutine tl_steady
