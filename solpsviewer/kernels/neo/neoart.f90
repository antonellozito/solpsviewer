! NEOART in the closed flux tubes: the neoclassical diffusivities and
! pinches of every species and charge state from the classical,
! Pfirsch-Schlueter and banana-plateau parts; the Python version, with
! the same results, is solpsviewer/engine/neoart.py (the tube) and
! _coefficients in solpsviewer/engine/neoclassical.py.

subroutine transport(ntu, nsl, nz, nmx, itmax, ncl, ic, z, m, t, den, ds, &
                     geo, fm, eparr, ev, dd, vv, chi, vw, hist, niter, ierr)
  !f2py threadsafe
  ! Per tube u: charges z, temperatures t (keV), densities den (1e19
  ! m^-3), forces ds, geometry geo (bav, b2av, bi2a, rbt, bgradp,
  ! dpsidr, rnq, fc, gclass, r2i) and field harmonics fm; masses m (kg)
  ! and states ncl of each species for all tubes. hist: the viscosity
  ! matrix of a state after each doubling of the points (niter of them);
  ! ierr 1: no convergence of a viscosity integral, 2: singular matrix.
  implicit none
  integer, intent(in) :: ntu, nsl, nz, nmx, itmax, ncl(nsl), ic
  real(8), intent(in) :: z(nsl, nz, ntu), m(nsl), t(nsl, ntu)
  real(8), intent(in) :: den(nsl, nz, ntu), ds(nsl, nz, 2, ntu)
  real(8), intent(in) :: geo(10, ntu), fm(nmx, ntu), eparr, ev
  real(8), intent(out) :: dd(nsl, nz, ntu), vv(nsl, nz, ntu)
  real(8), intent(out) :: chi(nsl, nz, ntu), vw(nsl, nz, ntu)
  real(8), intent(out) :: hist(3, 3, itmax, nsl, nz, ntu)
  integer, intent(out) :: niter(nsl, nz, ntu), ierr(ntu)
  integer :: u

  dd = 0d0
  vv = 0d0
  chi = 0d0
  vw = 0d0
  hist = 0d0
  niter = 0
  ierr = 0
  !$omp parallel do schedule(dynamic) private(u)
  do u = 1, ntu
    call neo_tube(nsl, nz, nmx, itmax, ncl, ic, z(:, :, u), m, t(:, u), &
                  den(:, :, u), ds(:, :, :, u), geo(:, u), fm(:, u), eparr, &
                  ev, dd(:, :, u), vv(:, :, u), chi(:, :, u), vw(:, :, u), &
                  hist(:, :, :, :, :, u), niter(:, :, u), ierr(u))
  end do
end subroutine transport


subroutine neo_tube(nsl, nz, nmx, itmax, ncl, ic, z, m, t, den, dsf, g, fm, &
                    eparr, ev, ddn, vvn, chin, vwt, hist, niter, ierr)
  !f2py threadsafe
  ! neodv and neochi of one tube: the diffusivities from unit forces,
  ! the pinches from the forces dsf of the plasma.
  use, intrinsic :: ieee_arithmetic, only: ieee_fma
  implicit none
  integer, intent(in) :: nsl, nz, nmx, itmax, ncl(nsl), ic
  real(8), intent(in) :: z(nsl, nz), m(nsl), t(nsl), den(nsl, nz)
  real(8), intent(in) :: dsf(nsl, nz, 2), g(10), fm(nmx), eparr, ev
  real(8), intent(out) :: ddn(nsl, nz), vvn(nsl, nz), chin(nsl, nz)
  real(8), intent(out) :: vwt(nsl, nz), hist(3, 3, itmax, nsl, nz)
  integer, intent(out) :: niter(nsl, nz), ierr
  ! single precision literals of NEOART
  real(8), parameter :: e19 = real(1e19, 8), epsn = real(1e-3, 8)
  real(8), parameter :: tiny = real(1e-20, 8), pi32 = real(3.1415927, 8)
  real(8), parameter :: c16 = real(1.6e-16, 8)
  real(8), parameter :: a6(6) = [real(2. / 5., 8), real(-22. / 105., 8), &
    real(6. / 35., 8), real(-34. / 231., 8), real(166. / 1287., 8), &
    real(-82. / 715., 8)]
  real(8), parameter :: a35 = 8d0 / 35d0
  real(8), parameter :: pa1 = 4d0 / 25d0, pa2 = 16d0 / 175d0, pa3 = a35 * a35
  real(8) :: ntau(nsl, nsl), xi(nsl, nz), la(nsl, 3, 3), lab(nsl, nsl, 3, 3)
  ! banana-plateau matrices
  real(8) :: visc(3, 3, nsl, nz), aaa(3, 3, nsl, nz), bpa(3 * nsl, 3 * nsl)
  integer :: bpi(3 * nsl)
  ! Pfirsch-Schlueter matrices
  real(8) :: ha(nsl, 2, 3), rm(nsl, nz, 2, 2), rmo(nsl, 2, 2)
  real(8) :: rmoo(nsl, 2, 2), rmoi(nsl, 2, 2), dv(nsl, nsl, 2, 3)
  real(8) :: ev3(nsl, nsl, 2, 3), fv(nsl, nsl, 2, 3), psa(2 * nsl, 2 * nsl)
  integer :: psi(2 * nsl)
  real(8) :: unit(nsl, nz, 2), coeff(nsl, nz, 2), kap(nsl, nz)
  real(8) :: evk, ev19
  integer :: i, j
  logical :: bp, ps

  evk = ev / 1000d0
  ev19 = ev * 1.0d19
  ddn = 0d0
  vvn = 0d0
  chin = 0d0
  vwt = 0d0
  kap = 0d0
  ierr = 0
  call collisions()
  bp = ic == 1 .or. ic == 3 .or. ic == 4
  ps = ic == 2 .or. ic == 3 .or. ic == 4
  if (bp) call bp_matrices()
  if (ierr /= 0) return
  if (ps) call ps_matrices()
  if (ierr /= 0) return
  do i = 1, nsl
    do j = 1, ncl(i)
      unit = 0d0
      unit(i, j, 1) = 1d0
      call fluxes(unit, 0d0, coeff)
      ddn(i, j) = -coeff(i, j, 1) / (den(i, j) * e19)
    end do
  end do
  call fluxes(dsf, eparr, coeff)
  do i = 1, nsl
    do j = 1, ncl(i)
      vvn(i, j) = ieee_fma(ddn(i, j), dsf(i, j, 1) - dsf(i, j, 2), &
                           coeff(i, j, 1) / (den(i, j) * e19))
    end do
  end do
  do i = 1, nsl
    do j = 1, ncl(i)
      unit = 0d0
      unit(i, j, :) = 1d0
      call fluxes(unit, 0d0, coeff)
      kap(i, j) = -coeff(i, j, 2)
      chin(i, j) = kap(i, j) / (den(i, j) * e19)
    end do
  end do
  call fluxes(dsf, eparr, coeff)
  do i = 1, nsl
    do j = 1, ncl(i)
      vwt(i, j) = ieee_fma(kap(i, j), dsf(i, j, 2), coeff(i, j, 2)) / &
                  (den(i, j) * e19)
    end do
  end do

contains

  subroutine collisions()
    ! colxi: ntau and the weights xi; menn: la, lab
    real(8) :: dene, ld, lnab, s, mm(3, 3), nn(3, 3)
    integer :: i, j, k, kk, l
    logical :: ei, ej
    dene = 0d0
    do i = 1, nsl
      if (z(i, 1) < 0d0) dene = den(i, 1)
    end do
    if (dene == 0d0) then
      do i = 1, nsl
        do j = 1, ncl(i)
          dene = ieee_fma(den(i, j), z(i, j), dene)
        end do
      end do
    end if
    ld = log(0.1d0 * dene)
    do i = 1, nsl
      do j = 1, nsl
        ei = z(i, 1) < 0d0
        ej = z(j, 1) < 0d0
        if (ei .and. ej) then
          lnab = ieee_fma(-0.5d0, ld, 14.9d0) + log(t(i))
        else if (ei) then
          lnab = ieee_fma(-0.5d0, ld, 15.2d0) + log(t(i))
        else if (ej) then
          lnab = ieee_fma(-0.5d0, ld, 15.2d0) + log(t(j))
        else
          lnab = ieee_fma(1.5d0, log(0.5d0 * (t(i) + t(j))), &
                          ieee_fma(-0.5d0, ld, 17.3d0))
        end if
        s = 0d0
        do k = 1, ncl(i)
          do kk = 1, ncl(j)
            s = ieee_fma(den(i, k) * den(j, kk) * (z(i, k) * z(i, k)), &
                         z(j, kk) * z(j, kk), s)
          end do
        end do
        ntau(i, j) = s * 8.74202d6 * lnab * sqrt(m(i) / (t(i) * t(i) * t(i)))
      end do
    end do
    xi = 0d0
    do i = 1, nsl
      s = 0d0
      do j = 1, ncl(i)
        s = ieee_fma(den(i, j), z(i, j) * z(i, j), s)
      end do
      do j = 1, ncl(i)
        xi(i, j) = den(i, j) * (z(i, j) * z(i, j)) / s
      end do
    end do
    la = 0d0
    do i = 1, nsl
      do j = 1, nsl
        call menn(t(i), t(j), m(i), m(j), mm, nn)
        do k = 1, 3
          do l = 1, 3
            lab(i, j, k, l) = ntau(i, j) * nn(k, l)
            la(i, k, l) = ieee_fma(ntau(i, j), mm(k, l), la(i, k, l))
          end do
        end do
      end do
    end do
  end subroutine collisions

  subroutine fluxes(ds, epar, out)
    ! particle and heat flux of each state for the forces ds
    real(8), intent(in) :: ds(nsl, nz, 2), epar
    real(8), intent(out) :: out(nsl, nz, 2)
    real(8) :: c(nsl, nz, 2), eparn, rd, f
    integer :: i, j, k
    out = 0d0
    eparn = 1.0d-3 * g(6) * g(10) * epar
    rd = g(4) / g(6)
    if (ic == 0 .or. ic == 4) then
      call classical(ds, c)
      do i = 1, nsl
        do j = 1, ncl(i)
          do k = 1, 2
            out(i, j, k) = out(i, j, k) + c(i, j, k) * g(9) / &
                           (evk * z(i, j) * (g(6) * g(6)))
          end do
        end do
      end do
    end if
    if (ps) then
      call pfirsch_schlueter(ds, c)
      f = ieee_fma(-g(2), g(3), 1d0)
      do i = 1, nsl
        do j = 1, ncl(i)
          do k = 1, 2
            out(i, j, k) = out(i, j, k) - c(i, j, k) * f * (rd * rd) / &
                           (evk * z(i, j) * g(2))
          end do
        end do
      end do
    end if
    if (bp) then
      call banana_plateau(ds, eparn, c)
      do i = 1, nsl
        do j = 1, ncl(i)
          do k = 1, 2
            out(i, j, k) = out(i, j, k) - c(i, j, k) * (rd * rd) / &
                           (evk * z(i, j) * g(2))
          end do
        end do
      end do
    end if
  end subroutine fluxes

  subroutine classical(ds, c)
    real(8), intent(in) :: ds(nsl, nz, 2)
    real(8), intent(out) :: c(nsl, nz, 2)
    real(8) :: c1, c2, v, w
    integer :: i, j, k, l
    c = 0d0
    do i = 1, nsl
      do j = 1, ncl(i)
        c1 = 0d0
        c2 = 0d0
        do k = 1, nsl
          do l = 1, ncl(k)
            v = t(k) / z(k, l)
            w = v * xi(i, j) * xi(k, l)
            c1 = ieee_fma(w, ieee_fma(lab(i, k, 1, 1), ds(k, l, 1), &
                          lab(i, k, 1, 2) * ds(k, l, 2)), c1)
            c2 = ieee_fma(w, ieee_fma(lab(i, k, 2, 1), ds(k, l, 1), &
                          lab(i, k, 2, 2) * ds(k, l, 2)), c2)
            if (k == i .and. l == j) then
              w = v * xi(i, j)
              c1 = ieee_fma(w, ieee_fma(la(i, 1, 1), ds(i, j, 1), &
                            la(i, 1, 2) * ds(i, j, 2)), c1)
              c2 = ieee_fma(w, ieee_fma(la(i, 2, 1), ds(i, j, 1), &
                            la(i, 2, 2) * ds(i, j, 2)), c2)
            end if
          end do
        end do
        c(i, j, 1) = c1
        c(i, j, 2) = c2
      end do
    end do
  end subroutine classical

  ! ---------------------------------------------------- banana-plateau
  subroutine bp_matrices()
    ! the viscosities, the inverse of each state's friction-viscosity
    ! matrix and the LU of the coupled system
    real(8) :: a(3, 3), col(3), akp(3, 3), s
    integer :: indx(3), i, j, k, l, mt, q, n
    logical :: ok
    do i = 1, nsl
      do j = 1, ncl(i)
        call viscosity(i, j, visc(:, :, i, j), hist(:, :, :, i, j), &
                       niter(i, j), ok)
        if (.not. ok) then
          ierr = 1
          return
        end if
      end do
    end do
    do i = 1, nsl
      do j = 1, ncl(i)
        do k = 1, 3
          do l = 1, 3
            a(k, l) = ieee_fma(-xi(i, j), la(i, k, l), visc(k, l, i, j))
          end do
        end do
        call ludcmp(3, a, indx, ok)
        if (.not. ok) then
          ierr = 2
          return
        end if
        do k = 1, 3
          col = 0d0
          col(k) = 1d0
          call lubksb(3, a, indx, col)
          do q = 1, 3
            aaa(q, k, i, j) = col(q)
          end do
        end do
      end do
    end do
    n = 3 * nsl
    bpa = 0d0
    do i = 1, n
      bpa(i, i) = 1d0
    end do
    do i = 1, nsl
      do k = 1, 3
        do l = 1, 3
          s = 0d0
          do j = 1, ncl(i)
            s = ieee_fma(xi(i, j) * xi(i, j), aaa(k, l, i, j), s)
          end do
          akp(k, l) = s
        end do
      end do
      do j = 1, nsl
        do k = 1, 3
          do l = 1, 3
            s = bpa((i - 1) * 3 + k, (j - 1) * 3 + l)
            do mt = 1, 3
              s = ieee_fma(-akp(k, mt), lab(i, j, mt, l), s)
            end do
            bpa((i - 1) * 3 + k, (j - 1) * 3 + l) = s
          end do
        end do
      end do
    end do
    call ludcmp(n, bpa, bpi, ok)
    if (.not. ok) ierr = 2
  end subroutine bp_matrices

  subroutine banana_plateau(dsi, epar, c)
    real(8), intent(in) :: dsi(nsl, nz, 2), epar
    real(8), intent(out) :: c(nsl, nz, 2)
    real(8) :: ds(nsl, nz, 2), bt(3 * nsl), a1(3), upar(3), s, a2, c1, c2
    integer :: i, j, k, l, mt
    ds = 0d0
    do i = 1, nsl
      do j = 1, ncl(i)
        do k = 1, 2
          ds(i, j, k) = t(i) * dsi(i, j, k) / z(i, j)
        end do
      end do
    end do
    do i = 1, nsl
      do k = 1, 3
        s = 0d0
        do j = 1, ncl(i)
          s = ieee_fma(ev19 * xi(i, j) * z(i, j) * den(i, j) * &
                       aaa(k, 1, i, j), epar, s)
        end do
        do l = 1, 3
          do mt = 1, 2
            do j = 1, ncl(i)
              s = ieee_fma(-(xi(i, j) * aaa(k, l, i, j) * visc(l, mt, i, j)), &
                           ds(i, j, mt), s)
            end do
          end do
        end do
        bt((i - 1) * 3 + k) = s
      end do
    end do
    call lubksb(3 * nsl, bpa, bpi, bt)
    c = 0d0
    do i = 1, nsl
      do k = 1, 3
        s = 0d0
        do l = 1, 3
          do j = 1, nsl
            s = ieee_fma(lab(i, j, k, l), bt((j - 1) * 3 + l), s)
          end do
        end do
        a1(k) = s
      end do
      do j = 1, ncl(i)
        do k = 1, 3
          s = 0d0
          do l = 1, 3
            a2 = ieee_fma(visc(l, 1, i, j), ds(i, j, 1), 0d0)
            a2 = ieee_fma(visc(l, 2, i, j), ds(i, j, 2), a2)
            s = ieee_fma(aaa(k, l, i, j), ieee_fma(xi(i, j), a1(l), -a2), s)
          end do
          upar(k) = ieee_fma(aaa(k, 1, i, j) * ev19 * z(i, j) * den(i, j), &
                             epar, s)
        end do
        do mt = 1, 2
          upar(mt) = upar(mt) + ds(i, j, mt)
        end do
        c1 = 0d0
        c2 = 0d0
        do mt = 1, 3
          c1 = ieee_fma(visc(1, mt, i, j), upar(mt), c1)
          c2 = ieee_fma(visc(2, mt, i, j), upar(mt), c2)
        end do
        c(i, j, 1) = c1
        c(i, j, 2) = c2
      end do
    end do
  end subroutine banana_plateau

  subroutine collision_rates(s, c, x, nud, nue)
    ! viscol: deflection and energy scattering rates of state c of
    ! species s at speed x (in thermal speeds)
    integer, intent(in) :: s, c
    real(8), intent(in) :: x
    real(8), intent(out) :: nud, nue
    real(8) :: xab, y, ph, gg, x3, d
    integer :: i
    nud = 0d0
    nue = 0d0
    do i = 1, nsl
      xab = sqrt(m(s) * t(i) / (m(i) * t(s)))
      y = x / xab
      ph = erf(y)
      gg = (ph - 2d0 * x * exp(-(y * y)) / (xab * sqrt(pi32))) / &
           (2d0 * (y * y))
      x3 = x * x * x
      nud = nud + ntau(s, i) * (ph - gg) / x3
      nue = ieee_fma(ntau(s, i), (-2d0) * ph / x3 + &
                     4d0 * (t(s) / t(i) + 1d0 / (xab * xab)) * gg / x, nue)
    end do
    d = e19 * den(s, c) * m(s)
    nud = nud * 0.75d0 * sqrt(pi32) * xi(s, c) / d
    nue = nue * 0.75d0 * sqrt(pi32) * xi(s, c) / d
  end subroutine collision_rates

  subroutine viscosity(s, c, mu, hi, nit, ok)
    ! viscos: the viscosity matrix mu of state c of species s by
    ! Simpson's rule in x, the points doubled from 100 until every
    ! element changes by less than epsn; hi: mu after each doubling
    integer, intent(in) :: s, c
    real(8), intent(out) :: mu(3, 3), hi(3, 3, itmax)
    integer, intent(out) :: nit
    logical, intent(out) :: ok
    real(8) :: vth, bgp, fcc, ft, muo(3, 3), vend, dx, x, x2, voorf, nud, nue
    real(8) :: ommn, nut, kb, kps, ntom, n2, dum, q, pw(5), v, ktot, weight
    real(8) :: wv, p, wvp, m11, m12, m22, m13, m23, m33, mean
    integer :: nv, i, j, k, l
    logical :: bad
    vth = sqrt(2d0 * c16 * t(s) / m(s))
    bgp = abs(g(5))
    fcc = g(8)
    ft = 1d0 - fcc
    muo = 0d0
    nv = 100
    nit = 0
    ok = .true.
    vend = e19 * den(s, c) * m(s) * 8d0 / (3d0 * sqrt(pi32))
    do
      dx = real(10.0 / real(nv), 8)
      m11 = 0d0
      m12 = 0d0
      m22 = 0d0
      m13 = 0d0
      m23 = 0d0
      m33 = 0d0
      do i = 0, nv
        x = i * dx
        x2 = x * x
        if (i == 0) then
          voorf = 0d0
        else
          call collision_rates(s, c, x, nud, nue)
          ommn = vth * x * bgp
          nut = ieee_fma(3d0, nud, nue)
          kb = ft * nud / fcc
          kps = 0d0
          do j = 1, nmx
            ntom = nut / (ommn * real(j, 8))
            if (ntom < 10d0) then
              n2 = ntom * ntom
              dum = ieee_fma(ieee_fma(ieee_fma(2.25d0, n2, 1.5d0), n2, &
                                      0.25d0) * 2d0 * ntom, &
                             atan(1d0 / ntom), &
                             ieee_fma(-1.5d0, n2, -(4.5d0 * (n2 * n2))))
            else
              q = 1d0 / ntom
              q = q * q
              dum = a6(1)
              pw(1) = q
              pw(2) = q * q
              pw(3) = pw(2) * q
              pw(4) = pw(2) * pw(2)
              pw(5) = pw(3) * pw(2)
              do k = 2, 6
                dum = ieee_fma(a6(k), pw(k - 1), dum)
              end do
            end if
            kps = ieee_fma(fm(j), dum, kps)
          end do
          v = vth * x
          kps = kps * 1.5d0 * (v * v) / nut
          ktot = kb * kps / (kb + kps)
          voorf = x2 * x2 * exp(-x2) * ktot * dx / 3d0
        end if
        if (i == 0 .or. i == nv) then
          weight = 1d0
        else
          weight = 2d0 * 2d0 ** mod(i, 2)
        end if
        wv = weight * voorf
        q = x2 - 2.5d0
        p = ieee_fma(0.5d0, x2 * x2, ieee_fma(-3.5d0, x2, 35d0 / 8d0))
        wvp = wv * p
        m11 = m11 + wv
        m12 = ieee_fma(wv, q, m12)
        m22 = ieee_fma(wv, q * q, m22)
        m13 = m13 + wvp
        m23 = ieee_fma(wvp, q, m23)
        m33 = ieee_fma(wv, p * p, m33)
      end do
      mu = reshape([m11, m12, m13, m12, m22, m23, m13, m23, m33], [3, 3])
      mean = 0d0
      do k = 1, 3
        do l = 1, 3
          mu(k, l) = mu(k, l) * vend
          mean = mean + abs(mu(k, l))
        end do
      end do
      mean = mean / 9d0
      nit = nit + 1
      hi(:, :, nit) = mu
      bad = .false.
      do k = 1, 3
        do l = 1, 3
          if (abs(mu(k, l) - muo(k, l)) > abs(epsn * mu(k, l)) .and. &
              abs(mu(k, l)) > epsn * mean) bad = .true.
        end do
      end do
      if (.not. bad) return
      muo = mu
      nv = nv * 2
      if (nv > 4e8 .or. nit == itmax) then
        ok = .false.
        return
      end if
    end do
  end subroutine viscosity

  ! ------------------------------------------------- Pfirsch-Schlueter
  subroutine ps_matrices()
    ! the parts of the Pfirsch-Schlueter solution that do not depend on
    ! the forces, with the LU of its coupled system
    real(8) :: pab(2, 2), qab(2, 2), kab(nsl, nsl, 2, 2), oa(nsl, 2, 2)
    real(8) :: gk(nsl), rmooo(nsl, 2, 2), lg, d1, d2, nt, p11, p21, s
    real(8) :: da, ta, lga, r, r2, dnom, sd, se, sf, a
    integer :: i, j, k, l, jj, mm, n, mt, nt2, kt, lt, ms
    logical :: ok
    lg = -1d0 / (g(7) * g(7))
    oa = 0d0
    do i = 1, nsl
      d1 = 1d0 / t(i)
      do j = 1, nsl
        d2 = 1d0 / t(j)
        call penq(t(i), t(j), m(i), m(j), pab, qab)
        nt = ntau(i, j)
        p11 = pa1 * d1 * 1d0 * nt * pab(1, 1)
        kab(i, j, 1, 1) = -p11
        kab(i, j, 1, 2) = -(pa2 * d2 * 1d0 * nt * qab(1, 2))
        p21 = pa2 * d1 * 1d0 * nt * (pab(2, 1) + pab(1, 1))
        kab(i, j, 2, 1) = p21
        kab(i, j, 2, 2) = pa3 * d2 * nt * 1d0 * &
                          ieee_fma(1d0, qab(1, 2), qab(2, 2))
        oa(i, 1, 1) = oa(i, 1, 1) + p11
        oa(i, 1, 2) = ieee_fma(-(pa2 * d1 * 1d0 * nt), pab(1, 2), oa(i, 1, 2))
        oa(i, 2, 1) = oa(i, 2, 1) - p21
        oa(i, 2, 2) = ieee_fma(pa3 * d1 * nt * 1d0, &
                               ieee_fma(1d0, pab(1, 2), pab(2, 2)), oa(i, 2, 2))
      end do
    end do
    do i = 1, nsl
      do k = 1, 2
        do l = 1, 3
          s = 0d0
          do jj = 1, 2
            s = ieee_fma(-oa(i, k, jj), la(i, jj + 1, l), s)
          end do
          ha(i, k, l) = s
        end do
      end do
    end do
    rm = 0d0
    do i = 1, nsl
      da = ieee_fma(ha(i, 1, 2), ha(i, 2, 3), -(ha(i, 1, 3) * ha(i, 2, 2)))
      ta = ha(i, 1, 2) + ha(i, 2, 3)
      lga = lg * m(i) * (ev * 1000d0 * 1.0d38)
      do j = 1, ncl(i)
        r = xi(i, j) / den(i, j)
        r2 = r * r
        dnom = r / ieee_fma(r2 * r2, da, ieee_fma(lga, lga, r2 * lga * ta))
        rm(i, j, 1, 1) = dnom * ieee_fma(r2, ha(i, 2, 3), lga)
        rm(i, j, 1, 2) = -(dnom * r2 * ha(i, 1, 3))
        rm(i, j, 2, 1) = -(dnom * r2 * ha(i, 2, 2))
        rm(i, j, 2, 2) = dnom * ieee_fma(r2, ha(i, 1, 2), lga)
      end do
    end do
    gk = 0d0
    rmo = 0d0
    rmoo = 0d0
    rmooo = 0d0
    do i = 1, nsl
      do j = 1, ncl(i)
        d1 = xi(i, j) * xi(i, j) / den(i, j)
        d2 = xi(i, j) * d1 / den(i, j)
        gk(i) = gk(i) + d1
        do k = 1, 2
          do l = 1, 2
            rmo(i, k, l) = ieee_fma(xi(i, j), rm(i, j, k, l), rmo(i, k, l))
            rmoo(i, k, l) = ieee_fma(d1, rm(i, j, k, l), rmoo(i, k, l))
            rmooo(i, k, l) = ieee_fma(d2, rm(i, j, k, l), rmooo(i, k, l))
          end do
        end do
      end do
    end do
    do i = 1, nsl
      dnom = 1d0 / ieee_fma(rmo(i, 1, 1), rmo(i, 2, 2), &
                            -(rmo(i, 1, 2) * rmo(i, 2, 1)))
      rmoi(i, 1, 1) = dnom * rmo(i, 2, 2)
      rmoi(i, 1, 2) = -dnom * rmo(i, 1, 2)
      rmoi(i, 2, 1) = -dnom * rmo(i, 2, 1)
      rmoi(i, 2, 2) = dnom * rmo(i, 1, 1)
    end do
    do i = 1, nsl
      do j = 1, nsl
        do k = 1, 2
          do l = 1, 3
            sd = 0d0
            se = 0d0
            sf = 0d0
            do mm = 1, 2
              sd = ieee_fma(kab(i, j, k, mm), la(j, mm + 1, l), sd)
              se = ieee_fma(oa(i, k, mm), lab(i, j, mm + 1, l), se)
              do n = 1, nsl
                sf = ieee_fma(gk(n) * kab(i, n, k, mm), lab(n, j, mm + 1, l), &
                              sf)
              end do
            end do
            dv(i, j, k, l) = sd
            ev3(i, j, k, l) = se
            fv(i, j, k, l) = sf
          end do
        end do
      end do
    end do
    do i = 1, nsl
      do j = 1, nsl
        do k = 1, 2
          do l = 1, 2
            d1 = 0d0
            d2 = 0d0
            do n = 1, 2
              d1 = ieee_fma(rmoo(i, k, n), ev3(i, j, n, l + 1), &
                            ieee_fma(rmo(i, k, n), fv(i, j, n, l + 1), d1))
              do mt = 1, 2
                do nt2 = 1, 2
                  d2 = ieee_fma(rmo(i, k, n) * dv(i, j, n, mt + 1) * &
                                rmoo(j, mt, nt2), rmoi(j, nt2, l), d2)
                end do
              end do
            end do
            a = -d1 - d2
            d1 = 0d0
            do n = 1, nsl
              do kt = 1, 2
                do lt = 1, 2
                  do mt = 1, 2
                    d2 = 0d0
                    do nt2 = 1, 2
                      do ms = 1, 2
                        d2 = ieee_fma(rmoo(n, lt, nt2) * rmoi(n, nt2, ms), &
                                      rmoo(n, ms, mt), d2)
                      end do
                    end do
                    d2 = rmooo(n, lt, mt) - d2
                    d1 = ieee_fma(rmo(i, k, kt) * dv(i, n, kt, lt + 1) * d2, &
                                  ev3(n, j, mt, l + 1), d1)
                  end do
                end do
              end do
            end do
            psa(2 * (i - 1) + k, 2 * (j - 1) + l) = a - d1
          end do
        end do
      end do
    end do
    do i = 1, 2 * nsl
      psa(i, i) = psa(i, i) + 1d0
    end do
    call ludcmp(2 * nsl, psa, psi, ok)
    if (.not. ok) ierr = 2
  end subroutine ps_matrices

  subroutine pfirsch_schlueter(ds, c)
    real(8), intent(in) :: ds(nsl, nz, 2)
    real(8), intent(out) :: c(nsl, nz, 2)
    real(8) :: uaio(nsl, nz, 3), uo(nsl, 3), uoo(nsl, 3), sor(nsl, nz, 2)
    real(8) :: soro(nsl, 2), soroo(nsl, 2), b(2 * nsl), uai(nsl, nz, 3)
    real(8) :: usolo(nsl, 3), s, s1, s2, r, p, d1, f1, f2, c1, c2
    integer :: i, j, k, l, mt, n, nt, kt, lt
    uaio = 0d0
    do i = 1, nsl
      do j = 1, ncl(i)
        do k = 1, 2
          uaio(i, j, k) = t(i) * ds(i, j, k) / z(i, j)
        end do
      end do
    end do
    do i = 1, nsl
      do k = 1, 3
        s1 = 0d0
        s2 = 0d0
        do n = 1, ncl(i)
          s1 = ieee_fma(xi(i, n), uaio(i, n, k), s1)
          s2 = s2 + xi(i, n) * xi(i, n) * uaio(i, n, k) / den(i, n)
        end do
        uo(i, k) = s1
        uoo(i, k) = s2
      end do
    end do
    sor = 0d0
    do i = 1, nsl
      do j = 1, ncl(i)
        r = xi(i, j) / den(i, j)
        do k = 1, 2
          s = 0d0
          do l = 1, 3
            do mt = 1, 2
              s = ieee_fma(-(r * rm(i, j, k, mt) * ha(i, mt, l)), &
                           uaio(i, j, l), s)
              do n = 1, nsl
                s = ieee_fma(rm(i, j, k, mt), &
                             ieee_fma(r * ev3(i, n, mt, l), uo(n, l), &
                                      ieee_fma(fv(i, n, mt, l), uo(n, l), &
                                               dv(i, n, mt, l) * uoo(n, l))), &
                             s)
              end do
            end do
          end do
          sor(i, j, k) = s
        end do
      end do
    end do
    do i = 1, nsl
      do k = 1, 2
        s1 = 0d0
        s2 = 0d0
        do j = 1, ncl(i)
          s1 = ieee_fma(xi(i, j), sor(i, j, k), s1)
          s2 = s2 + xi(i, j) * xi(i, j) * sor(i, j, k) / den(i, j)
        end do
        soro(i, k) = s1
        soroo(i, k) = s2
      end do
    end do
    do i = 1, nsl
      do k = 1, 2
        s = soro(i, k)
        do n = 1, nsl
          do mt = 1, 2
            do nt = 1, 2
              p = rmo(i, k, mt) * dv(i, n, mt, nt + 1)
              s = ieee_fma(p, soroo(n, nt), s)
              do kt = 1, 2
                do lt = 1, 2
                  s = ieee_fma(-(p * rmoo(n, nt, kt) * rmoi(n, kt, lt)), &
                               soro(n, lt), s)
                end do
              end do
            end do
          end do
        end do
        b(2 * (i - 1) + k) = s
      end do
    end do
    call lubksb(2 * nsl, psa, psi, b)
    uai = 0d0
    do i = 1, nsl
      do j = 1, ncl(i)
        r = xi(i, j) / den(i, j)
        do k = 1, 2
          s = sor(i, j, k)
          do mt = 1, 2
            do nt = 1, 2
              s = ieee_fma(rm(i, j, k, mt) * rmoi(i, mt, nt), &
                           b(2 * (i - 1) + nt) - soro(i, nt), s)
            end do
          end do
          do kt = 1, 2
            do lt = 1, 2
              d1 = 0d0
              if (kt == lt) d1 = r
              do mt = 1, 2
                d1 = ieee_fma(-rmoi(i, kt, mt), rmoo(i, mt, lt), d1)
              end do
              do mt = 1, 2
                do n = 1, nsl
                  s = ieee_fma(rm(i, j, k, kt) * d1 * ev3(i, n, lt, mt + 1), &
                               b(2 * (n - 1) + mt), s)
                end do
              end do
            end do
          end do
          uai(i, j, k + 1) = s
        end do
      end do
    end do
    do i = 1, nsl
      do j = 1, ncl(i)
        uai(i, j, 1) = uaio(i, j, 1)
        uai(i, j, 2) = uai(i, j, 2) + uaio(i, j, 2)
      end do
      usolo(i, 1) = uo(i, 1)
      usolo(i, 2) = uo(i, 2) + b(2 * i - 1)
      usolo(i, 3) = b(2 * i)
    end do
    c = 0d0
    do i = 1, nsl
      f1 = 0d0
      f2 = 0d0
      do j = 1, nsl
        do k = 1, 3
          f1 = ieee_fma(lab(i, j, 1, k), usolo(j, k), f1)
          f2 = ieee_fma(lab(i, j, 2, k), usolo(j, k), f2)
        end do
      end do
      do j = 1, ncl(i)
        c1 = 0d0
        c2 = 0d0
        do k = 1, 3
          c1 = ieee_fma(xi(i, j), la(i, 1, k) * uai(i, j, k), c1)
          c2 = ieee_fma(xi(i, j), la(i, 2, k) * uai(i, j, k), c2)
        end do
        c(i, j, 1) = ieee_fma(xi(i, j), f1, c1)
        c(i, j, 2) = ieee_fma(xi(i, j), f2, c2)
      end do
    end do
  end subroutine pfirsch_schlueter

  ! ----------------------------------------------------------- helpers
  subroutine menn(ta, tb, ma, mb, mm, nn)
    ! the friction matrices mm, nn of two species (Hirshman-Sigmar)
    real(8), intent(in) :: ta, tb, ma, mb
    real(8), intent(out) :: mm(3, 3), nn(3, 3)
    real(8) :: tab, mab, x, x2, p15, p25, p35, p45, n23
    tab = ta / tb
    mab = ma / mb
    x = mab / tab
    x2 = x * x
    p15 = (1d0 + x) ** 1.5d0
    p25 = (1d0 + x) ** 2.5d0
    p35 = (1d0 + x) ** 3.5d0
    p45 = (1d0 + x) ** 4.5d0
    mm(1, 1) = -(1d0 + mab) / p15
    mm(1, 2) = 1.5d0 * (1d0 + mab) / p25
    mm(2, 2) = -ieee_fma(7.5d0, x2, ieee_fma(4d0, x, 3.25d0)) / p25
    mm(1, 3) = -(15d0 * (1d0 + mab) / (8d0 * p35))
    mm(2, 3) = ieee_fma(15.75d0, x2, ieee_fma(6d0, x, 69d0 / 16d0)) / p35
    mm(3, 3) = -(ieee_fma(28d0, x2 * x, ieee_fma(17d0, x, 433d0 / 64d0) + &
                 459d0 * x2 / 8d0) + 175d0 * (x2 * x2) / 8d0) / p45
    mm(2, 1) = mm(1, 2)
    mm(3, 1) = mm(1, 3)
    mm(3, 2) = mm(2, 3)
    n23 = -(225d0 * tab * x2 / (16d0 * p35))
    nn(1, 1) = -mm(1, 1)
    nn(1, 2) = -(x * mm(1, 2))
    nn(1, 3) = -(x2 * mm(1, 3))
    nn(2, 1) = -mm(1, 2)
    nn(2, 2) = 6.75d0 * sqrt(mab * x) / p25
    nn(2, 3) = n23
    nn(3, 1) = -mm(1, 3)
    nn(3, 2) = n23 / (x * tab)
    nn(3, 3) = 2625d0 * sqrt(tab) * x2 / (64d0 * p45)
  end subroutine menn

  subroutine penq(ta, tb, ma, mb, p, q)
    real(8), intent(in) :: ta, tb, ma, mb
    real(8), intent(out) :: p(2, 2), q(2, 2)
    real(8) :: tab, mab, x
    tab = ta / tb
    mab = ma / mb
    x = mab / tab
    p(1, 1) = -(3d0 * mab / (1d0 + x) ** 1.5d0)
    p(1, 2) = -(4.5d0 * x / (1d0 + x) ** 2.5d0)
    p(2, 1) = p(1, 2)
    p(2, 2) = -(3d0 * x * ieee_fma(2.5d0, x * x, ieee_fma(2d0, x, 3.25d0)) / &
                (1d0 + x) ** 3.5d0)
    q(1, 1) = -p(1, 1) / tab
    q(1, 2) = -(x * p(1, 2))
    q(2, 1) = -p(1, 2)
    q(2, 2) = 45d0 * (x * x) / (4d0 * (1d0 + x) ** 3.5d0)
  end subroutine penq

  subroutine ludcmp(n, a, indx, ok)
    ! Crout LU with partial pivoting, rows scaled by their largest
    ! element
    integer, intent(in) :: n
    real(8), intent(inout) :: a(n, n)
    integer, intent(out) :: indx(n)
    logical, intent(out) :: ok
    real(8) :: vv(n), big, s, d, row(n)
    integer :: i, j, k, imax
    ok = .true.
    do i = 1, n
      big = maxval(abs(a(i, :)))
      if (big == 0d0) then
        ok = .false.
        return
      end if
      vv(i) = 1d0 / big
    end do
    do j = 1, n
      do i = 1, j - 1
        s = a(i, j)
        do k = 1, i - 1
          s = ieee_fma(-a(i, k), a(k, j), s)
        end do
        a(i, j) = s
      end do
      big = 0d0
      imax = j
      do i = j, n
        s = a(i, j)
        do k = 1, j - 1
          s = ieee_fma(-a(i, k), a(k, j), s)
        end do
        a(i, j) = s
        d = vv(i) * abs(s)
        if (d >= big) then
          imax = i
          big = d
        end if
      end do
      if (j /= imax) then
        row = a(imax, :)
        a(imax, :) = a(j, :)
        a(j, :) = row
        vv(imax) = vv(j)
      end if
      indx(j) = imax
      if (a(j, j) == 0d0) a(j, j) = tiny
      if (j /= n) then
        d = 1d0 / a(j, j)
        do i = j + 1, n
          a(i, j) = a(i, j) * d
        end do
      end if
    end do
  end subroutine ludcmp

  subroutine lubksb(n, a, indx, b)
    integer, intent(in) :: n, indx(n)
    real(8), intent(in) :: a(n, n)
    real(8), intent(inout) :: b(n)
    real(8) :: s
    integer :: i, j, ii, ll
    ii = 0
    do i = 1, n
      ll = indx(i)
      s = b(ll)
      b(ll) = b(i)
      if (ii /= 0) then
        do j = ii, i - 1
          s = ieee_fma(-a(i, j), b(j), s)
        end do
      else if (s /= 0d0) then
        ii = i
      end if
      b(i) = s
    end do
    do i = n, 1, -1
      s = b(i)
      do j = i + 1, n
        s = ieee_fma(-a(i, j), b(j), s)
      end do
      b(i) = s / a(i, i)
    end do
  end subroutine lubksb

end subroutine neo_tube
