! The quantities that say whether neoclassical theory holds, the ratios
! with B2.5's collision times and the Chang-Hinton ion heat diffusivity;
! the Python versions, with the same results, are _validity,
! _collision_ratio and _chang_hinton in solpsviewer/engine/neoclassical.py.

subroutine validity(ncv, ns, nft, ne, te, ti, na, rz2, rza, am, charged, &
                    vtha, lnn, ltt, b0, b3, cvft, closed, q, rmaj, fc, cst, &
                    nuab, rest)
  !f2py threadsafe
  ! cgs units; species ns+1 the electrons. cst: 16 sqrt(pi), mp, gramm,
  ! me, e_cgs**4, erg, ev_cgs, cm, c_cgs, e_cgs, gauss. rest: nua,
  ! nustar, rhol, deltal, wb, deltaw, deltawn, deltawt, omega, deltab,
  ! deltapar.
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none
  integer, intent(in) :: ncv, ns, nft, charged(ns), cvft(ncv), closed(ncv)
  real(8), intent(in) :: ne(ncv), te(ncv), ti(ncv), na(ncv, ns)
  real(8), intent(in) :: rz2(ncv, ns), rza(ncv, ns), am(ns)
  real(8), intent(in) :: vtha(ncv, ns + 1), lnn(ncv, ns + 1), ltt(ncv, ns + 1)
  real(8), intent(in) :: b0(ncv), b3(ncv), q(nft), rmaj(nft), fc(nft), cst(11)
  real(8), intent(out) :: nuab(ncv, ns + 1, ns + 1), rest(ncv, ns + 1, 11)
  real(8), parameter :: l20 = real(1e20, 8), c173 = real(17.3, 8)
  real(8), parameter :: c152 = real(15.2, 8), c149 = real(14.9, 8)
  real(8) :: c16, mp, gramm, me, e4, erg, evcgs, cm, ccgs, ecgs, gauss
  real(8) :: l1, lti, lte, lnab, lnae, lnee, ma, mb, meg, p, u, u2, za, mass
  real(8) :: lmin, vt, wb
  integer :: c, a, b, s, t, e
  logical :: tube

  c16 = cst(1)
  mp = cst(2)
  gramm = cst(3)
  me = cst(4)
  e4 = cst(5)
  erg = cst(6)
  evcgs = cst(7)
  cm = cst(8)
  ccgs = cst(9)
  ecgs = cst(10)
  gauss = cst(11)
  meg = me * gramm
  e = ns + 1
  nuab = 0d0
  rest = 0d0
  !$omp parallel do private(c, a, b, s, t, l1, lti, lte, lnab, lnae, lnee, &
  !$omp   ma, mb, p, u, u2, za, mass, lmin, vt, wb, tube)
  do c = 1, ncv
    ! the collision frequencies of each pair (Coulomb logarithm of the pair)
    l1 = log(ne(c) / l20)
    lti = log(ti(c) * erg / (evcgs * 1.0d3))
    lte = log(te(c) * erg / (evcgs * 1.0d3))
    do a = 1, ns
      if (charged(a) == 0) cycle
      ma = am(a) * mp * gramm
      lnab = ieee_fma(1.5d0, lti, ieee_fma(-0.5d0, l1, c173))
      do b = 1, ns
        if (charged(b) == 0) cycle
        mb = am(b) * mp * gramm
        p = ieee_fma(vtha(c, a), vtha(c, a), vtha(c, b) * vtha(c, b)) ** 1.5d0
        nuab(c, a, b) = c16 * na(c, b) / 1.0d6 * rz2(c, a) * rz2(c, b) * e4 / &
                        (3d0 * am(a) * mp * gramm) * lnab * &
                        (1d0 / ma + 1d0 / mb) / p
      end do
    end do
    lnae = ieee_fma(-0.5d0, l1, c152) + lte
    do a = 1, ns
      if (charged(a) == 0) cycle
      ma = am(a) * mp * gramm
      p = ieee_fma(vtha(c, a), vtha(c, a), vtha(c, e) * vtha(c, e)) ** 1.5d0
      nuab(c, a, e) = c16 * ne(c) / 1.0d6 * rz2(c, a) * e4 / &
                      (3d0 * am(a) * mp * gramm) * lnae * &
                      (1d0 / ma + 1d0 / meg) / p
      nuab(c, e, a) = c16 * na(c, a) / 1.0d6 * rz2(c, a) * e4 / &
                      (3d0 * me * gramm) * lnae * (1d0 / ma + 1d0 / meg) / p
    end do
    lnee = ieee_fma(-0.5d0, l1, c149) + lte
    p = (2d0 * (vtha(c, e) * vtha(c, e))) ** 1.5d0
    nuab(c, e, e) = c16 * ne(c) / 1.0d6 * e4 / (3d0 * me * gramm) * lnee * &
                    (2d0 / meg) / p
    do a = 1, e
      do b = 1, e
        rest(c, a, 1) = rest(c, a, 1) + nuab(c, a, b)
      end do
    end do
    ! the ratios
    t = cvft(c)
    tube = t > 0 .and. closed(c) /= 0
    u = 1d0
    if (t > 0) u = 1d0 - fc(t)
    do s = 1, e
      if (s < e) then
        if (charged(s) == 0) cycle
      end if
      vt = vtha(c, s)
      if (tube) rest(c, s, 2) = rest(c, s, 1) * q(t) * rmaj(t) * cm / &
                                (vt * (u * u * u))
      lmin = ltt(c, s)
      if (lnn(c, s) < ltt(c, s)) lmin = lnn(c, s)
      if (s < e) then
        za = rza(c, s)
        mass = am(s) * mp * gramm
      else
        za = 1d0
        mass = meg
      end if
      rest(c, s, 3) = mass * ccgs * vt / (za * ecgs * b3(c) * gauss * cm)
      if (t > 0) rest(c, s, 5) = mass * ccgs * u * vt / &
                                 (za * ecgs * b0(c) * gauss * cm)
      rest(c, s, 9) = za * ecgs * b3(c) * gauss / (mass * ccgs)
      rest(c, s, 4) = rest(c, s, 3) / lmin
      wb = rest(c, s, 5)
      rest(c, s, 6) = wb / lmin
      rest(c, s, 7) = wb / lnn(c, s)
      rest(c, s, 8) = wb / ltt(c, s)
      rest(c, s, 10) = rest(c, s, 1) / rest(c, s, 9)
      if (t > 0) then
        u2 = u * u
        rest(c, s, 11) = u2 * u2 * rest(c, s, 2) * wb * rmaj(t) * &
                         rest(c, s, 1) / (lmin * lmin * rest(c, s, 9))
      end if
    end do
  end do
end subroutine validity


subroutine ratios(ncv, ns, nft, mode, ti, te, am, tau, lnn, ltt, wb, om, &
                  cvft, closed, q, rmaj, fc, mp, me, out)
  !f2py threadsafe
  ! mode 1: the normalized collisionality, 2: the ratio of radial to
  ! parallel dynamics, from the collision times tau (electrons last)
  implicit none
  integer, intent(in) :: ncv, ns, nft, mode, cvft(ncv), closed(ncv)
  real(8), intent(in) :: ti(ncv), te(ncv), am(ns), tau(ncv, ns + 1)
  real(8), intent(in) :: lnn(ncv, ns + 1), ltt(ncv, ns + 1)
  real(8), intent(in) :: wb(ncv, ns + 1), om(ncv, ns + 1)
  real(8), intent(in) :: q(nft), rmaj(nft), fc(nft), mp, me
  real(8), intent(out) :: out(ncv, ns + 1)
  real(8) :: u, u2, vt, nu, lmin
  integer :: c, s, t

  out = 0d0
  !$omp parallel do private(c, s, t, u, u2, vt, nu, lmin)
  do c = 1, ncv
    t = cvft(c)
    if (t <= 0) cycle
    if (closed(c) == 0 .or. fc(t) >= 1d0) cycle
    u = 1d0 - fc(t)
    do s = 1, ns + 1
      if (tau(c, s) <= 0d0) cycle
      if (s <= ns) then
        vt = sqrt(ti(c) / (am(s) * mp))
      else
        vt = sqrt(te(c) / me)
      end if
      nu = q(t) * rmaj(t) / (u * u * u * vt * tau(c, s))
      if (mode == 1) then
        out(c, s) = nu
        cycle
      end if
      lmin = ltt(c, s)
      if (lnn(c, s) <= ltt(c, s)) lmin = lnn(c, s)
      if (lmin /= 0d0 .and. om(c, s) > 0d0) then
        u2 = u * u
        out(c, s) = u2 * u2 * nu * wb(c, s) * rmaj(t) / &
                    (tau(c, s) * (lmin * lmin) * om(c, s))
      end if
    end do
  end do
end subroutine ratios


subroutine chang_hinton(ncv, ns, nft, nlc, ftcvp, ftcv, closed, x, b3, na, &
                        rz2, rza, ti, am, charged, fuel, lam, q, cst, out)
  !f2py threadsafe
  ! per closed tube from the plasma at its cell of largest R; fuel: the
  ! main ion. cst: qe, mp, 12 pi**1.5 eps0**2, qe**4.
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none
  integer, intent(in) :: ncv, ns, nft, nlc, ftcvp(nft, 2), ftcv(nlc)
  integer, intent(in) :: closed(ncv), charged(ns), fuel
  real(8), intent(in) :: x(ncv), b3(ncv), na(ncv, ns), rz2(ncv, ns)
  real(8), intent(in) :: rza(ncv, ns), ti(ncv), am(ns), lam(ncv), q(nft)
  real(8), intent(in) :: cst(4)
  real(8), intent(out) :: out(ncv, ns)
  real(8), parameter :: c031 = real(0.31, 8)
  real(8) :: qe, mp, tau0, qe4, rmin, rmax, bave, eps, dp, f1, f2, se
  real(8) :: alpha, vth, om, rho, tau, nus, mus, b1, b2, chi
  integer :: t, a, n, i, c, s

  qe = cst(1)
  mp = cst(2)
  tau0 = cst(3)
  qe4 = cst(4)
  out = 0d0
  !$omp parallel do private(t, a, n, i, c, s, rmin, rmax, bave, eps, dp, &
  !$omp   f1, f2, se, alpha, vth, om, rho, tau, nus, mus, b1, b2, chi)
  do t = 1, nft
    a = ftcvp(t, 1)
    n = ftcvp(t, 2)
    if (closed(ftcv(a)) == 0) cycle
    c = ftcv(a)
    rmin = x(c)
    rmax = x(c)
    do i = a + 1, a + n - 1
      if (x(ftcv(i)) > x(c)) c = ftcv(i)
      rmin = min(rmin, x(ftcv(i)))
      rmax = max(rmax, x(ftcv(i)))
    end do
    bave = x(c) * 2d0 / (rmax + rmin) * b3(c)
    eps = (rmax - rmin) / (rmax + rmin)
    dp = -2d0
    f1 = ieee_fma(0.375d0 * (eps * eps * eps), dp, &
                  ieee_fma(1.5d0, ieee_fma(eps, dp, eps * eps), 1d0)) / &
         ieee_fma(0.5d0 * eps, dp, 1d0)
    se = sqrt(1d0 - eps * eps)
    f2 = se * ieee_fma(0.5d0 * eps, dp, 1d0) / ieee_fma(dp / eps, se - 1d0, 1d0)
    alpha = 0d0
    do s = 1, ns
      if (charged(s) /= 0 .and. s /= fuel) &
        alpha = ieee_fma(na(c, s), rz2(c, s), alpha)
    end do
    alpha = alpha / (na(c, fuel) * rz2(c, fuel))
    do s = 1, ns
      if (charged(s) == 0) cycle
      vth = sqrt(ti(c) / mp / am(s))
      om = rza(c, s) * qe * bave / mp / am(s)
      rho = sqrt(2d0) * vth / om
      tau = tau0 * (am(s) * mp) ** 0.5d0 * ti(c) ** 1.5d0 / &
            (na(c, s) * (rz2(c, s) * rz2(c, s)) * qe4 * lam(c))
      nus = 1d0 / tau * (rmax + rmin) / 2d0 * q(t) / eps ** 1.5d0 / vth
      mus = nus * ieee_fma(1.54d0, alpha, 1d0)
      b1 = ieee_fma(0.66d0, ieee_fma(1.54d0, alpha, 1d0), &
                    ieee_fma(1.88d0, eps ** 0.5d0, -(1.54d0 * eps)) * &
                    ieee_fma(3.75d0, alpha, 1d0)) / &
           ieee_fma(c031, mus, ieee_fma(1.03d0, mus ** 0.5d0, 1d0))
      b2 = 0.59d0 * mus * eps / ieee_fma(0.74d0 * mus, eps ** 1.5d0, 1d0) * &
           (1d0 + 1.33d0 * alpha * ieee_fma(0.60d0, alpha, 1d0) / &
            ieee_fma(1.79d0, alpha, 1d0))
      chi = eps ** (-1.5d0) * (q(t) * q(t)) * (rho * rho) / tau * &
            ieee_fma(b1, f1, b2 * (f1 - f2))
      do i = a, a + n - 1
        out(ftcv(i), s) = chi
      end do
    end do
  end do
end subroutine chang_hinton
