! The sputtering yields and reflection coefficients of the wall elements
! (TRIM tables, the Bohdansky and Ito formulas outside them, the Roth
! chemical and the radiation enhanced sublimation yields of carbon) and
! the mean implantation depths; the algorithms and constants are those of
! solpsviewer/engine/sputter.py and estimates.py, the Python version with
! the same results. The elements are shared out among the OpenMP threads.

real(8) function wy_a1t(i)
  !f2py threadsafe
  ! projectile masses: H D T, He-3 He-4, then Z 3 to 92
  implicit none
  integer, intent(in) :: i
  real(8), parameter :: a1t(95) = (/ &
    1.0072766d0, 2.0135536d0, 3.1055011d0, 3.0149325d0, 4.0015059d0, &
    6.941d0, 9.01218d0, 10.811d0, 12.011d0, 14.0067d0, 15.9994d0, &
    18.998403d0, 20.179d0, 22.98977d0, 24.305d0, 26.98154d0, 28.0855d0, &
    30.97376d0, 32.066d0, 35.453d0, 39.948d0, 39.0893d0, 40.078d0, &
    44.95591d0, 47.88d0, 50.9415d0, 51.9961d0, 54.9380d0, 55.847d0, &
    58.9332d0, 58.69d0, 63.546d0, 65.39d0, 69.723d0, 72.59d0, 74.9216d0, &
    78.96d0, 79.904d0, 83.80d0, 85.4678d0, 87.62d0, 88.9059d0, 91.224d0, &
    92.9064d0, 95.94d0, 99.0d0, 101.07d0, 102.9055d0, 106.42d0, &
    107.8682d0, 112.41d0, 114.82d0, 118.710d0, 121.75d0, 127.60d0, &
    126.9045d0, 131.29d0, 132.9054d0, 137.33d0, 138.9055d0, 140.12d0, &
    140.9077d0, 144.24d0, 145.0d0, 150.36d0, 151.96d0, 157.25d0, &
    158.9254d0, 162.50d0, 164.9304d0, 167.26d0, 168.9342d0, 173.04d0, &
    174.967d0, 178.49d0, 180.9479d0, 183.85d0, 186.207d0, 190.2d0, &
    192.22d0, 195.08d0, 196.9655d0, 200.59d0, 204.383d0, 207.2d0, &
    208.9804d0, 210.0d0, 210.0d0, 222.0d0, 223.0d0, 226.0d0, 227.0d0, &
    232.0d0, 231.0d0, 238.0289d0 /)
  wy_a1t = a1t(i)
end function wy_a1t

real(8) function wy_a2t(z)
  !f2py threadsafe
  implicit none
  real(8), external :: wy_a1t
  integer, intent(in) :: z
  if (z == 1) then
    wy_a2t = 1.00794d0
  else if (z == 2) then
    wy_a2t = 4.002602d0
  else
    wy_a2t = wy_a1t(z + 3)
  end if
end function wy_a2t

real(8) function wy_pmax0(y)
  !f2py threadsafe
  ! max(y, 0) as Python takes it (y unless 0 is larger)
  implicit none
  real(8), intent(in) :: y
  wy_pmax0 = y
  if (0d0 > y) wy_pmax0 = 0d0
end function wy_pmax0

real(8) function wy_stopping(x)
  !f2py threadsafe
  implicit none
  real(8), intent(in) :: x
  real(8) :: s1, s2
  s1 = 0.5d0 * log(1d0 + 1.2288d0 * x)
  s2 = (x + 0.1728d0 * x**0.5d0 + 0.008d0 * x**0.1504d0)
  wy_stopping = s1 / s2
end function wy_stopping

real(8) function wy_physput(eo, zb, z1, z2, am1, am2, es, tgdns, theta, cst)
  !f2py threadsafe
  ! the Bohdansky physical sputtering yield at eo (eV)
  implicit none
  real(8), external :: wy_pmax0, wy_stopping
  real(8), intent(in) :: eo, zb, z1, z2, am1, am2, es, tgdns, theta
  real(8), intent(in) :: cst(4)
  real(8) :: p16, p56, p13, p23, zx, zs, ma, y1, y2, y3, ypar, eth
  real(8) :: ethbyeo, etf, eobyetf, stop, ro, a, f, gam, q, eps, anu
  real(8) :: ang, fs, eta, psi, sigma, t, angc, d, y, zbm, pi
  pi = cst(4)
  wy_physput = 0d0
  if (eo <= 0d0) return
  p16 = 1d0 / 6d0
  p56 = 5d0 / 6d0
  p13 = 1d0 / 3d0
  p23 = 2d0 / 3d0
  zx = z1**p23 * z2**p23
  zs = z1**p23 + z2**p23
  ma = am2 / am1
  y1 = 1.633d0 * zx * zs**p13 / es**p23
  y2 = am1**p56 * am2**p16 / (am1 + am2)
  y3 = (0.15d0 + 0.05d0 * ma) / (1d0 + 0.05d0 * ma**1.6d0)
  ypar = y1 * y2 * y3
  eth = (7d0 / ma**0.54d0 + 0.15d0 * ma**1.12d0) * es
  ethbyeo = eth / eo
  zbm = 1d0
  if (zb > 1d0) zbm = zb
  etf = 30.74d0 * (am1 + am2) / am2 * z1 * z2 * zs**0.5d0 * zbm
  eobyetf = eo / etf
  stop = wy_stopping(eobyetf)
  ro = (am2 / tgdns / cst(3))**(1d0 / 3d0) * 1d8
  a = 0.4685d0 * sqrt(1d0 / zs)
  if (am1 <= 4d0) then
    f = (0.94d0 - 1.33d-3 * ma) * sqrt(es)
    gam = 4d0 * am1 * am2 / ((am1 + am2) * (am1 + am2))
    q = sqrt(es / gam / eo)
    eps = eo / etf
    anu = a / ro * sqrt(1d0 / 2d0 / eps / q)
    ang = 90d0 - 180d0 * anu / pi
  else
    fs = 0d0
    if (ma <= 2d0) fs = 1.75d0
    if (2d0 <= ma .and. ma < 4d0) fs = 1.5d0
    if (4d0 <= ma .and. ma < 6d0) fs = 1.25d0
    if (6d0 <= ma .and. ma < 8d0) fs = 1d0
    if (ma >= 8d0) fs = 0.8d0
    eta = 1d0 - sqrt(eth / eo)
    if (eta > 0d0) then
      f = fs * (1d0 + 2.5d0 * (1d0 - eta) / eta)
      if (.not. f < 10d0) f = 10d0
    else
      f = fs
    end if
    psi = (a / ro)**(3d0 / 2d0) * sqrt(z1 * z2 / sqrt(zs) / eo)
    ang = 90d0 - 286d0 * psi**0.45d0
  end if
  sigma = cos(ang * pi / 180d0)
  t = 1d0 / cos(theta * pi / 180d0)
  angc = exp(f * (sigma * (1d0 - t) + log(t)))
  d = 1d0 - ethbyeo
  y = ypar * stop * (1d0 - ethbyeo**p23) * (d * d) * angc
  wy_physput = wy_pmax0(y)
end function wy_physput

real(8) function wy_chmsput(eo, zb, z1, z2, am1, am2, tp, gamma, erel, cst)
  !f2py threadsafe
  ! the Roth chemical sputtering yield of carbon at eo (eV)
  implicit none
  real(8), external :: wy_pmax0, wy_stopping
  real(8), intent(in) :: eo, zb, z1, z2, am1, am2, tp, gamma, erel
  real(8), intent(in) :: cst(4)
  real(8) :: p23, zs, etf, tpev, stop, flx, cmy, etherm, edam, edes, ex
  real(8) :: num, den, csp3, ytherm, ypar, ddm, ydam, ydes, ysurf, y, zbm
  integer :: m
  wy_chmsput = 0d0
  if (eo <= 0d0 .or. gamma <= 0d0) return
  p23 = 2d0 / 3d0
  zs = z1**p23 + z2**p23
  zbm = 1d0
  if (zb > 1d0) zbm = zb
  etf = 30.74d0 * (am1 + am2) / am2 * z1 * z2 * zs**0.5d0 * zbm
  tpev = tp / (cst(1) / cst(2))
  stop = wy_stopping(eo / etf)
  flx = gamma
  cmy = 1d0 / ((1d0 + (flx / 6d21)**0.54d0) * &
               (1d0 + 3d7 * exp(-1.6d0 / tpev)))
  etherm = 1.7d0
  edam = 15d0
  edes = 2d0
  ex = exp(-etherm / tpev)
  num = cmy * (2d-32 * flx + ex)
  den = 2d-32 * flx + (1d0 + 2d29 / flx * exp(-erel / tpev)) * ex
  csp3 = num / den
  ytherm = csp3 * 0.033d0 * ex / (2d-32 * flx + ex)
  m = nint(am1)
  ypar = 0d0
  if (m == 1) ypar = 0.035d0
  if (m == 2) ypar = 0.1d0
  if (m == 3) ypar = 0.12d0
  ddm = 250d0 / am1
  ydam = ypar * stop * (1d0 - (edam / eo)**p23) * (1d0 - edam / eo)**2d0
  ydes = ypar * stop * (1d0 - (edes / eo)**p23) * (1d0 - edes / eo)**2d0
  ysurf = csp3 * ydes / (1d0 + exp((eo - 65d0) / 40d0))
  y = ytherm * (1d0 + ddm * ydam) + ysurf
  wy_chmsput = wy_pmax0(y)
end function wy_chmsput

real(8) function wy_ressput(eo, zb, z1, z2, am1, am2, tp, gamma, es, cst)
  !f2py threadsafe
  ! the radiation enhanced sublimation yield of carbon at eo (eV)
  implicit none
  real(8), external :: wy_pmax0, wy_stopping
  real(8), intent(in) :: eo, zb, z1, z2, am1, am2, tp, gamma, es
  real(8), intent(in) :: cst(4)
  real(8) :: p23, g, zs, ma, eth, etf, tpev, ypar, ethbyeo, stop, d, y
  real(8) :: zbm
  wy_ressput = 0d0
  if (eo <= 0d0 .or. gamma <= 0d0 .or. nint(z2) /= 6) return
  p23 = 2d0 / 3d0
  g = gamma / 1d4
  zs = z1**p23 + z2**p23
  ma = am2 / am1
  eth = (7d0 / ma**0.54d0 + 0.15d0 * ma**1.12d0) * es
  zbm = 1d0
  if (zb > 1d0) zbm = zb
  etf = 30.74d0 * (am1 + am2) / am2 * z1 * z2 * zs**0.5d0 * zbm
  tpev = tp / (cst(1) / cst(2))
  ypar = 54d0 * am1**1.18d0 * exp(-0.78d0 / tpev) * (g / 1d16)**(-0.1d0)
  ethbyeo = eth / eo
  stop = wy_stopping(eo / etf)
  d = 1d0 - ethbyeo
  y = ypar * stop * (1d0 - ethbyeo**p23) * (d * d)
  wy_ressput = wy_pmax0(y)
end function wy_ressput

real(8) function wy_expint(x)
  !f2py threadsafe
  implicit none
  real(8), intent(in) :: x
  real(8), parameter :: a(4) = (/ 0.2677737343d0, 8.6347608925d0, &
    18.059016973d0, 8.5733287401d0 /)
  real(8), parameter :: b(4) = (/ 3.9584969228d0, 21.0996530827d0, &
    25.6329561486d0, 9.5733223454d0 /)
  real(8) :: z, p, f, t, q
  z = x
  if (x < 1d0) then
    p = 0.57721566490153d0
    if (x < -83.5d0) then
      wy_expint = -1d38
      return
    end if
    if (x == 0d0) then
      wy_expint = -p
      return
    end if
    p = p + log(abs(z))
    f = 1d0
    t = -z
    do
      q = t + p
      if (abs(p - q) - 1d-7 <= 0d0) then
        wy_expint = -p
        return
      end if
      p = q
      t = -z * f * t
      f = f + 1d0
      t = t / (f * f)
    end do
  end if
  if (x > 84d0) then
    wy_expint = 1d-38
    return
  end if
  p = ((((z + a(4)) * z + a(3)) * z + a(2)) * z + a(1)) / &
      ((((z + b(4)) * z + b(3)) * z + b(2)) * z + b(1))
  wy_expint = exp(-z) * p / z
end function wy_expint

real(8) function wy_rangen(eps)
  !f2py threadsafe
  implicit none
  real(8), external :: wy_expint
  real(8), intent(in) :: eps
  real(8), parameter :: aa = 0.56258d0, bb = 1.1776d0, cc = 0.62680d0
  real(8) :: x
  x = log(bb * eps)
  wy_rangen = (wy_expint((cc - 1d0) * x) - wy_expint(-2d0 * x)) / aa / bb
end function wy_rangen

real(8) function wy_fneps(e, z1, a1, z2, a2)
  !f2py threadsafe
  implicit none
  real(8), intent(in) :: e, z1, a1, z2, a2
  real(8) :: f
  f = sqrt(z1**(2d0 / 3d0) + z2**(2d0 / 3d0))
  wy_fneps = 0.032534d0 * e / (z1 * z2 * (1d0 + a1 / a2) * f)
end function wy_fneps

real(8) function wy_rne(r0, th, as1, as2)
  !f2py threadsafe
  implicit none
  real(8), intent(in) :: r0, th, as1, as2
  wy_rne = r0 + (1d0 - r0) / (1d0 + as1 / tan(th)**(2d0 * as2))
end function wy_rne

subroutine wy_ito(energy, nz1, m1, iz, ok, a1, delta, z1, a2, sae, sbe, eps)
  !f2py threadsafe
  ! the Ito parameters of the projectile (nz1, mass number m1) on a
  ! layer of the one element iz; ok false: no data for the projectile
  implicit none
  real(8), external :: wy_a1t, wy_a2t, wy_fneps, wy_rangen
  real(8), intent(in) :: energy
  integer, intent(in) :: nz1, m1, iz
  logical, intent(out) :: ok
  real(8), intent(out) :: a1, delta, z1, a2, sae, sbe, eps
  real(8) :: a2e, s, z1p, z2e, z2, wi, fmu, aa, z2p, zz, sa, w, sl, fi0
  real(8) :: tau, beta2, epsb, ch, sb
  real(8), parameter :: dd(92) = (/ &
    0.9341d0, 0.6693d0, 0.6654d0, 0.9712d0, 1.007d0, 1.024d0, 1.111d0, &
    0.9699d0, 0.7357d0, 0.6842d0, 0.8769d0, 1.290d0, 1.395d0, 1.378d0, &
    1.063d0, 1.123d0, 1.632d0, 1.839d0, 1.642d0, 1.749d0, 1.638d0, &
    1.523d0, 1.396d0, 1.236d0, 1.072d0, 1.083d0, 0.9624d0, 1.085d0, &
    1.125d0, 1.277d0, 1.525d0, 1.675d0, 1.601d0, 1.762d0, 1.679d0, &
    1.914d0, 1.696d0, 1.884d0, 1.9d0, 1.993d0, 2.039d0, 1.894d0, &
    2.001d0, 1.795d0, 1.738d0, 1.534d0, 1.644d0, 1.698d0, 1.816d0, &
    1.866d0, 2.181d0, 2.027d0, 2.240d0, 2.384d0, 2.108d0, 2.283d0, &
    2.321d0, 2.159d0, 2.1d0, 2.042d0, 1.986d0, 1.932d0, 1.879d0, &
    1.931d0, 1.779d0, 1.578d0, 1.492d0, 1.448d0, 1.406d0, 1.365d0, &
    1.394d0, 1.431d0, 1.348d0, 1.3d0, 1.477d0, 1.439d0, 1.403d0, &
    1.269d0, 1.376d0, 1.22d0, 1.336d0, 1.504d0, 1.683d0, 1.739d0, &
    1.751d0, 1.744d0, 1.959d0, 2.115d0, 2.167d0, 2.170d0, 2.084d0, &
    2.050d0 /)
  ! literal B2.5 writes without kind: single precision
  real(8), parameter :: f0793 = real(0.0793, 4)
  ok = .false.
  a1 = 0d0
  delta = 0d0
  z1 = 0d0
  a2 = 0d0
  sae = 0d0
  sbe = 0d0
  eps = 0d0
  if (nz1 == 1) then
    if (m1 < 1 .or. m1 > 3) return
    a1 = wy_a1t(m1)
    delta = 0d0
  else if (nz1 == 2) then
    if (m1 < 3 .or. m1 > 4) return
    a1 = wy_a1t(m1 + 1)
    delta = 0d0
  else if (nz1 > 2) then
    a1 = wy_a1t(nz1 + 3)
    a2e = 0d0
    s = 0d0
    a2e = a2e + 1d0 * wy_a2t(iz)
    s = s + 1d0
    delta = a1 / (a2e / s)
  else
    return
  end if
  ok = .true.
  z1 = real(nz1, 8)
  z1p = z1**(2d0 / 3d0)
  z2e = 0d0
  a2e = 0d0
  sae = 0d0
  sbe = 0d0
  s = 0d0
  z2 = real(iz, 8)
  a2 = wy_a2t(iz)
  wi = 1d0
  z2e = z2e + wi * z2
  a2e = a2e + wi * a2
  s = s + wi
  fmu = a1 / a2
  aa = 1d0 + fmu
  z2p = z2**(2d0 / 3d0)
  zz = sqrt(1d0 + z1p / z2p)
  eps = wy_fneps(energy, z1, a1, z2, a2)
  sa = f0793 * sqrt(eps) / fmu
  w = z1 * zz * aa / z2p
  wi = wi * z1 / w / a2
  sae = sae + wi * sa
  sl = dd(iz) * z1p * (aa / zz)**1.5d0 * sa / sqrt(a1)
  if (z2 <= 12.9d0) then
    fi0 = 12d0 + 7d0 / z2
  else
    fi0 = 9.76d0 + 58.5d0 / z2**1.19d0
  end if
  tau = eps * z2**2d0 * w / a1 / 3.03055d7
  beta2 = tau * (tau + 2d0) / ((tau + 1d0) * (tau + 1d0))
  epsb = 1.022d6 * beta2 / z2 / fi0
  if (z1 <= 2.9d0) then
    ch = 100d0 * z1 / z2
  else
    ch = 5d0
  end if
  sb = 61.474d0 / fmu * w * (log(epsb / (1d0 - beta2) + 1d0 + &
       ch / epsb) - beta2) / fi0 / epsb
  sb = 2d0 * eps / wy_rangen(eps) + sl * sb / (0.25d0 * sl + sb)
  sbe = sbe + wi * sb
  z2 = z2e / s
  a2 = a2e / s
  eps = wy_fneps(energy, z1, a1, z2, a2)
end subroutine wy_ito

real(8) function wy_heavy(z1, a1, a2, sa, sb, eps)
  !f2py threadsafe
  implicit none
  real(8), intent(in) :: z1, a1, a2, sa, sb, eps
  real(8) :: red, fmu, num, d1, f3, d2, psi, skl
  red = 1d0 / (1d0 + (eps / 0.104d0)**0.577d0 + (eps / 0.73d0)**1.5d0)
  fmu = a1 / a2
  num = 1d0 + 24.1d0 * fmu**(-3.995d0)
  d1 = fmu / ((1d0 + fmu) * (eps / 1.84d0 + 1d0))
  f3 = fmu * fmu * fmu
  d2 = (1d0 + fmu) * (1d0 + fmu) * (1d0 + fmu) * eps / (f3 * ( &
       1d0 - 3d0 / (2d0 * fmu) + 0.9d0 / (fmu * fmu) + 1d0 / (2d0 * f3)) &
       * (eps + 13.3d0))
  psi = num / (d1 + d2)
  skl = z1**(2d0 / 3d0) * sqrt(a1) * sb / sa * (fmu * fmu) / &
        ((1d0 + fmu) * (1d0 + fmu)) / psi
  wy_heavy = red / skl
end function wy_heavy

real(8) function wy_light(a1, a2, sa, sb, eps)
  !f2py threadsafe
  implicit none
  real(8), intent(in) :: a1, a2, sa, sb, eps
  real(8) :: feps, r0
  feps = (2d0 * eps - 3d0) / (eps + 1d0)
  r0 = 0.705d0 * sa / sb / (1d0 + a1 / a2)**feps
  wy_light = r0 / (1d0 + (eps / 0.047d0)**0.597d0 + (eps / 0.619d0)**1.5d0)
end function wy_light

real(8) function wy_rnion(energy, nz1, m1, iz, theta, pi)
  !f2py threadsafe
  ! the Ito particle reflection coefficient at energy (eV); the literals
  ! f0285 and f0530 single precision as B2.5 writes them
  implicit none
  real(8), external :: wy_heavy, wy_light, wy_rne
  real(8), intent(in) :: energy, theta, pi
  integer, intent(in) :: nz1, m1, iz
  real(8) :: a1, delta, z1, a2, sa, sb, eps, th, r0, r
  real(8), parameter :: f0285 = real(0.285, 4), f0530 = real(0.530, 4)
  logical :: ok
  call wy_ito(energy, nz1, m1, iz, ok, a1, delta, z1, a2, sa, sb, eps)
  wy_rnion = 0d0
  if (.not. ok) return
  th = theta * pi / 180d0
  if (delta > 0.5d0) then
    r0 = wy_heavy(z1, a1, a2, sa, sb, eps)
    if (th /= 0d0) then
      wy_rnion = wy_rne(r0, th, 7.38d0 * eps**0.359d0, 0.836d0 / eps**0.087d0)
    else
      wy_rnion = r0
    end if
    return
  end if
  r = 1d0 / (1d0 + (eps / 0.133d0)**f0285) + f0530 / &
      (1d0 + (85d0 / eps)**1.46d0)
  r0 = wy_light(a1, a2, sa, sb, eps) / r
  if (th == 0d0) then
    wy_rnion = r0
  else
    wy_rnion = wy_rne(r0, th, 7.38d0 * eps**0.359d0, 0.836d0 / eps**0.087d0)
  end if
end function wy_rnion

real(8) function wy_reion(energy, nz1, m1, iz, theta, pi)
  !f2py threadsafe
  ! the Ito energy reflection coefficient at energy (eV)
  implicit none
  real(8), external :: wy_heavy, wy_light, wy_rne
  real(8), intent(in) :: energy, theta, pi
  integer, intent(in) :: nz1, m1, iz
  real(8) :: a1, delta, z1, a2, sa, sb, eps, th, r0, r
  logical :: ok
  call wy_ito(energy, nz1, m1, iz, ok, a1, delta, z1, a2, sa, sb, eps)
  wy_reion = 0d0
  if (.not. ok) return
  th = theta * pi / 180d0
  if (delta > 0.5d0) then
    r = 1d0 / (1d0 + (eps / 0.133d0)**0.285d0) + 0.530d0 / &
        (1d0 + (85d0 / eps)**1.46d0)
    r0 = wy_heavy(z1, a1, a2, sa, sb, eps) * r
  else
    r0 = wy_light(a1, a2, sa, sb, eps)
  end if
  if (th == 0d0) then
    wy_reion = r0
  else
    wy_reion = wy_rne(r0, th, 17.9d0 * eps**0.453d0, 0.771d0 / eps**0.014d0)
  end if
end function wy_reion

subroutine wy_search(n, e, te, ib, it)
  !f2py threadsafe
  ! the nodes ib, it around te in e(1:n) (equal when te is a node)
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: e(n), te
  integer, intent(out) :: ib, it
  integer :: ih
  ib = 1
  it = n
  do while (it - ib > 1)
    ih = (ib + it) / 2
    if (te < e(ih)) then
      it = ih
    else if (te > e(ih)) then
      ib = ih
    else
      ib = ih
      it = ih
      return
    end if
  end do
end subroutine wy_search

real(8) function wy_inside(n, e, v, te)
  !f2py threadsafe
  ! the table value at te strictly wy_inside the table
  implicit none
  integer, intent(in) :: n
  real(8), intent(in) :: e(n), v(n), te
  integer :: ib, it
  real(8) :: f
  call wy_search(n, e, te, ib, it)
  if (ib == it) then
    wy_inside = v(ib)
  else
    f = (te - e(ib)) / (e(it) - e(ib))
    wy_inside = f * (v(it) - v(ib)) + v(ib)
  end if
end function wy_inside

real(8) function wy_tsput(ln, oo, ntab, etab, vtab, te, ev, zb, z1, z2, &
                          am1, am2, es, rho, th, cst)
  !f2py threadsafe
  ! the physical sputtering yield at te (J): table ln (-1 no data, 0 the
  ! formula) at offset oo, scaled with the formula outside it
  implicit none
  real(8), external :: wy_physput, wy_inside
  integer, intent(in) :: ln, oo, ntab
  real(8), intent(in) :: etab(ntab), vtab(ntab), te, ev, zb, z1, z2, am1
  real(8), intent(in) :: am2, es, rho, th, cst(4)
  real(8) :: lo, y
  if (ln == 0) then
    wy_tsput = wy_physput(te / ev, zb, z1, z2, am1, am2, es, rho, th, cst)
  else if (ln == -1 .or. te <= 0d0) then
    wy_tsput = 0d0
  else if (te <= etab(oo + 1)) then
    lo = wy_physput(etab(oo + 1) / ev, zb, z1, z2, am1, am2, es, rho, th, &
                    cst)
    y = wy_physput(te / ev, zb, z1, z2, am1, am2, es, rho, th, cst)
    if (lo > 0d0 .and. y > 0d0) then
      wy_tsput = vtab(oo + 1) / lo * y
    else
      wy_tsput = 0d0
    end if
  else if (te >= etab(oo + ln)) then
    wy_tsput = vtab(oo + ln) / wy_physput(etab(oo + ln) / ev, zb, z1, z2, &
               am1, am2, es, rho, th, cst) * &
               wy_physput(te / ev, zb, z1, z2, am1, am2, es, rho, th, cst)
  else
    wy_tsput = wy_inside(ln, etab(oo + 1:oo + ln), vtab(oo + 1:oo + ln), te)
  end if
end function wy_tsput

real(8) function wy_form(x, particle, nz1, m1, iz, theta, pi)
  !f2py threadsafe
  ! the Ito particle (or energy) reflection coefficient at x (eV)
  implicit none
  real(8), external :: wy_reion, wy_rnion
  real(8), intent(in) :: x, theta, pi
  logical, intent(in) :: particle
  integer, intent(in) :: nz1, m1, iz
  if (particle) then
    wy_form = wy_rnion(x, nz1, m1, iz, theta, pi)
  else
    wy_form = wy_reion(x, nz1, m1, iz, theta, pi)
  end if
end function wy_form

real(8) function wy_refl(ln, oo, ntab, etab, vtab, te, ev, particle, nz1, &
                      m1, iz, theta, pi)
  !f2py threadsafe
  ! a reflection coefficient at te (J): table ln (-1 no data, 0 the
  ! formula) at offset oo, scaled with the formula outside it
  implicit none
  real(8), external :: wy_form, wy_inside
  integer, intent(in) :: ln, oo, ntab, nz1, m1, iz
  real(8), intent(in) :: etab(ntab), vtab(ntab), te, ev, theta, pi
  logical, intent(in) :: particle
  if (ln == -1 .or. te <= 0d0) then
    wy_refl = 0d0
  else if (ln == 0) then
    wy_refl = wy_form(te / ev, particle, nz1, m1, iz, theta, pi)
  else if (te <= etab(oo + 1)) then
    wy_refl = vtab(oo + 1) / wy_form(etab(oo + 1) / ev, particle, nz1, &
              m1, iz, theta, pi) * &
              wy_form(te / ev, particle, nz1, m1, iz, theta, pi)
  else if (te >= etab(oo + ln)) then
    wy_refl = vtab(oo + ln) / wy_form(etab(oo + ln) / ev, particle, nz1, &
              m1, iz, theta, pi) * &
              wy_form(te / ev, particle, nz1, m1, iz, theta, pi)
  else
    wy_refl = wy_inside(ln, etab(oo + 1:oo + ln), vtab(oo + 1:oo + ln), te)
  end if
end function wy_refl



subroutine wall_yields(n, ns, nu, nt, ntab, ez, itgv, ea, et, ei, zf, &
                       flux, zn, am, zamin, idx, es, rho, th, lt, ot, &
                       etab, vtab, erel, cst, sput, sput2, bsc, bse, &
                       chem, res)
  !f2py threadsafe
  ! element ib: ez (Z of the material, 0 none), itgv (its target, from
  ! 1, 0 none), ea (mass), et (temperature, K); ei (eV), zf (charge),
  ! flux (m^-2 s^-1) of each species at it; zn am zamin idx (table
  ! column of the species, from 1) per species; es rho th per target;
  ! lt(k, iu, itg): length of table k (y, ye, rn, re) of column iu on
  ! target itg (-1 no data, 0 formula), ot its offset into etab (J),
  ! vtab; erel; cst: EV KBOLT AVOGR PI
  implicit none
  real(8), external :: wy_tsput, wy_inside, wy_refl, wy_chmsput, wy_ressput
  integer, intent(in) :: n, ns, nu, nt, ntab, ez(n), itgv(n), idx(ns)
  integer, intent(in) :: lt(4, nu, nt), ot(4, nu, nt)
  real(8), intent(in) :: ea(n), et(n), ei(n, ns), zf(n, ns), flux(n, ns)
  real(8), intent(in) :: zn(ns), am(ns), zamin(ns), es(nt), rho(nt), th(nt)
  real(8), intent(in) :: etab(ntab), vtab(ntab), erel, cst(4)
  real(8), intent(out), dimension(n, ns) :: sput, sput2, bsc, bse, chem, res
  integer :: ib, s, iz, itg, iu, lng, o, nz1, m1
  real(8) :: e, te, z2, fl, ev, f

  ev = cst(1)
  sput = 0d0
  sput2 = 0d0
  bsc = 0d0
  bse = 0d0
  chem = 0d0
  res = 0d0
  !$omp parallel do schedule(dynamic) &
  !$omp private(ib, s, iz, itg, iu, lng, o, nz1, m1, e, te, z2, fl, f) &
  !$omp if (n > 64)
  do ib = 1, n
    iz = ez(ib)
    if (iz <= 0) cycle
    itg = itgv(ib)
    if (itg <= 0) cycle
    z2 = real(iz, 8)
    do s = 1, ns
      e = ei(ib, s)
      if (e <= 0d0) cycle
      te = e * ev
      iu = idx(s)
      ! physical sputtering yield
      sput(ib, s) = wy_tsput(lt(1, iu, itg), ot(1, iu, itg), ntab, etab, &
                             vtab, te, ev, zf(ib, s), zn(s), z2, am(s), &
                             ea(ib), es(itg), rho(itg), th(itg), cst)
      ! energy yield
      lng = lt(2, iu, itg)
      o = ot(2, iu, itg)
      if (lng /= 0) then
        if (te <= etab(o + 1)) then
          sput2(ib, s) = 0d0
        else if (te >= etab(o + lng)) then
          sput2(ib, s) = vtab(o + lng)
        else
          sput2(ib, s) = wy_inside(lng, etab(o + 1:o + lng), &
                                   vtab(o + 1:o + lng), te)
        end if
      end if
      ! reflection coefficients
      if (zamin(s) /= 0d0) then
        nz1 = nint(zn(s))
        m1 = nint(am(s))
        f = wy_refl(lt(3, iu, itg), ot(3, iu, itg), ntab, etab, vtab, te, &
                    ev, .true., nz1, m1, iz, th(itg), cst(4))
        bsc(ib, s) = 0d0 + f * 1d0
        f = wy_refl(lt(4, iu, itg), ot(4, iu, itg), ntab, etab, vtab, te, &
                    ev, .false., nz1, m1, iz, th(itg), cst(4))
        bse(ib, s) = 0d0 + f * 1d0
      end if
      ! carbon
      if (iz == 6) then
        fl = 0d0
        if (flux(ib, s) > 0d0) fl = flux(ib, s)
        if (nint(zn(s)) == 1) then
          chem(ib, s) = wy_chmsput(e, zf(ib, s), zn(s), 6d0, am(s), &
                                   ea(ib), et(ib), fl, erel, cst)
        end if
        res(ib, s) = wy_ressput(e, zf(ib, s), zn(s), 6d0, am(s), ea(ib), &
                                et(ib), fl, es(itg), cst)
      end if
    end do
  end do

end subroutine wall_yields


subroutine wall_depths(n, ns, nk, ntab, kz, ei, lt, ot, etab, vtab, d)
  !f2py threadsafe
  ! the mean implantation depth (m) of each species in the material of
  ! each element: kz (material column, from 1, 0 none), ei (eV), lt(s, k)
  ! length of the range table (eV, Angstrom) of species s in material k,
  ! ot its offset into etab, vtab
  implicit none
  integer, intent(in) :: n, ns, nk, ntab, kz(n), lt(ns, nk), ot(ns, nk)
  real(8), intent(in) :: ei(n, ns), etab(ntab), vtab(ntab)
  real(8), intent(out) :: d(n, ns)
  integer :: ib, s, k, lng, o, i
  real(8) :: e, x, f
  d = 0d0
  !$omp parallel do private(ib, s, k, lng, o, i, e, x, f) if (n > 256)
  do ib = 1, n
    k = kz(ib)
    if (k <= 0) cycle
    do s = 1, ns
      e = ei(ib, s)
      if (e <= 0d0) cycle
      lng = lt(s, k)
      if (lng <= 0) cycle
      o = ot(s, k)
      if (e < etab(o + 1)) then
        x = 0d0
      else if (e >= etab(o + lng)) then
        x = vtab(o + lng)
      else
        i = 1
        do while (etab(o + i + 1) <= e)
          i = i + 1
        end do
        f = (e - etab(o + i)) / (etab(o + i + 1) - etab(o + i))
        x = vtab(o + i) + f * (vtab(o + i + 1) - vtab(o + i))
      end if
      d(ib, s) = d(ib, s) + 1d0 * x * 1d-10
    end do
  end do
end subroutine wall_depths
