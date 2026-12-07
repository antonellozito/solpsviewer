"""The sputtering and reflection models of B2.5 (b2mod_sputter): the
physical sputtering yield (TRIM tables, scaled with the Bohdansky
formula outside them), the chemical (Roth) and radiation enhanced
sublimation yields of carbon, the particle and energy reflection
coefficients (TRIM tables, scaled with the Ito formulas outside them).
Energies in J where B2.5 takes them in J (the table functions), in eV
in the formulas. Tables(r, walls) reads the tables of the species of
run r on the target species of the run and the wall materials."""

import math

import numpy as np

from ..files import trim, walldata
from .atomic import element_codes
from .run import AVOGR, EV, KBOLT, PI
from .texts import ELEMENTS

# literals B2.5 writes without kind, single precision
_F0793 = float(np.float32(0.0793))
_F0285 = float(np.float32(0.285))
_F0530 = float(np.float32(0.530))

# projectile masses (H D T, He-3 He-4, then Z 3 to 92), target atomic
# weights and the electronic stopping factor of each target Z
_A1T = (
    1.0072766, 2.0135536, 3.1055011, 3.0149325, 4.0015059, 6.941, 9.01218,
    10.811, 12.011, 14.0067, 15.9994, 18.998403, 20.179, 22.98977, 24.305,
    26.98154, 28.0855, 30.97376, 32.066, 35.453, 39.948, 39.0893, 40.078,
    44.95591, 47.88, 50.9415, 51.9961, 54.9380, 55.847, 58.9332, 58.69,
    63.546, 65.39, 69.723, 72.59, 74.9216, 78.96, 79.904, 83.80, 85.4678,
    87.62, 88.9059, 91.224, 92.9064, 95.94, 99.0, 101.07, 102.9055, 106.42,
    107.8682, 112.41, 114.82, 118.710, 121.75, 127.60, 126.9045, 131.29,
    132.9054, 137.33, 138.9055, 140.12, 140.9077, 144.24, 145.0, 150.36,
    151.96, 157.25, 158.9254, 162.50, 164.9304, 167.26, 168.9342, 173.04,
    174.967, 178.49, 180.9479, 183.85, 186.207, 190.2, 192.22, 195.08,
    196.9655, 200.59, 204.383, 207.2, 208.9804, 210.0, 210.0, 222.0, 223.0,
    226.0, 227.0, 232.0, 231.0, 238.0289)
_A2T = (1.00794, 4.002602) + _A1T[5:]
_DD = (
    0.9341, 0.6693, 0.6654, 0.9712, 1.007, 1.024, 1.111, 0.9699, 0.7357,
    0.6842, 0.8769, 1.290, 1.395, 1.378, 1.063, 1.123, 1.632, 1.839, 1.642,
    1.749, 1.638, 1.523, 1.396, 1.236, 1.072, 1.083, 0.9624, 1.085, 1.125,
    1.277, 1.525, 1.675, 1.601, 1.762, 1.679, 1.914, 1.696, 1.884, 1.9,
    1.993, 2.039, 1.894, 2.001, 1.795, 1.738, 1.534, 1.644, 1.698, 1.816,
    1.866, 2.181, 2.027, 2.240, 2.384, 2.108, 2.283, 2.321, 2.159, 2.1,
    2.042, 1.986, 1.932, 1.879, 1.931, 1.779, 1.578, 1.492, 1.448, 1.406,
    1.365, 1.394, 1.431, 1.348, 1.3, 1.477, 1.439, 1.403, 1.269, 1.376,
    1.22, 1.336, 1.504, 1.683, 1.739, 1.751, 1.744, 1.959, 2.115, 2.167,
    2.170, 2.084, 2.050)


def _div(a, b):
    """a / b as IEEE arithmetic gives it (inf or nan for b 0)."""
    if b == 0.0:
        with np.errstate(all="ignore"):
            return float(np.float64(a) / np.float64(b))
    return a / b


# ------------------------------------------------------------- formulas
def _stopping(eobyetf):
    s1 = 0.5 * math.log(1.0 + 1.2288 * eobyetf)
    s2 = (eobyetf + 0.1728 * eobyetf ** 0.5 + 0.008 * eobyetf ** 0.1504)
    return s1 / s2


def physput(eo, zb, z1, z2, am1, am2, es, tgdns, theta):
    """The Bohdansky physical sputtering yield at eo (eV) on a target of
    binding energy es (eV), density tgdns (g/cm^3), incidence angle
    theta (degrees)."""
    if eo <= 0.0:
        return 0.0
    p16, p56, p13, p23 = 1.0 / 6.0, 5.0 / 6.0, 1.0 / 3.0, 2.0 / 3.0
    zx = z1 ** p23 * z2 ** p23
    zs = z1 ** p23 + z2 ** p23
    ma = am2 / am1
    y1 = 1.633 * zx * zs ** p13 / es ** p23
    y2 = am1 ** p56 * am2 ** p16 / (am1 + am2)
    y3 = (0.15 + 0.05 * ma) / (1.0 + 0.05 * ma ** 1.6)
    ypar = y1 * y2 * y3
    eth = (7.0 / ma ** 0.54 + 0.15 * ma ** 1.12) * es
    ethbyeo = eth / eo
    etf = 30.74 * (am1 + am2) / am2 * z1 * z2 * zs ** 0.5 * max(1.0, zb)
    eobyetf = eo / etf
    stop = _stopping(eobyetf)
    ro = (am2 / tgdns / AVOGR) ** (1.0 / 3.0) * 1.0e8
    a = 0.4685 * math.sqrt(1.0 / zs)
    if am1 <= 4.0:
        f = (0.94 - 1.33e-3 * ma) * math.sqrt(es)
        gam = 4.0 * am1 * am2 / ((am1 + am2) * (am1 + am2))
        q = math.sqrt(es / gam / eo)
        eps = eo / etf
        anu = a / ro * math.sqrt(1.0 / 2.0 / eps / q)
        ang = 90.0 - 180.0 * anu / PI
    else:
        fs = None
        if ma <= 2.0:
            fs = 1.75
        if 2.0 <= ma < 4.0:
            fs = 1.5
        if 4.0 <= ma < 6.0:
            fs = 1.25
        if 6.0 <= ma < 8.0:
            fs = 1.0
        if ma >= 8.0:
            fs = 0.8
        eta = 1.0 - math.sqrt(eth / eo)
        if eta > 0.0:
            f = min(10.0, fs * (1.0 + 2.5 * (1.0 - eta) / eta))
        else:
            f = fs
        psi = (a / ro) ** (3.0 / 2.0) * math.sqrt(z1 * z2 / math.sqrt(zs)
                                                   / eo)
        ang = 90.0 - 286.0 * psi ** 0.45
    sigma = math.cos(ang * PI / 180.0)
    t = 1.0 / math.cos(theta * PI / 180.0)
    angc = math.exp(f * (sigma * (1.0 - t) + math.log(t)))
    d = 1.0 - ethbyeo
    y = ypar * stop * (1.0 - ethbyeo ** p23) * (d * d) * angc
    return max(y, 0.0)


def chmsput(eo, zb, z1, z2, am1, am2, tp, gamma, erel):
    """The Roth chemical sputtering yield of carbon at eo (eV), surface
    temperature tp (K), flux gamma (m^-2 s^-1); erel of the surface."""
    if eo <= 0.0 or gamma <= 0.0:
        return 0.0
    p23 = 2.0 / 3.0
    zs = z1 ** p23 + z2 ** p23
    etf = 30.74 * (am1 + am2) / am2 * z1 * z2 * zs ** 0.5 * max(1.0, zb)
    tpev = tp / (EV / KBOLT)
    stop = _stopping(eo / etf)
    flx = gamma
    cmy = 1.0 / ((1.0 + (flx / 6.0e21) ** 0.54) *
                 (1.0 + 3.0e7 * math.exp(-1.6 / tpev)))
    etherm, edam, edes = 1.7, 15.0, 2.0
    ex = math.exp(-etherm / tpev)
    num = cmy * (2.0e-32 * flx + ex)
    den = 2.0e-32 * flx + (1.0 + 2.0e29 / flx * math.exp(-erel / tpev)) * ex
    csp3 = num / den
    ytherm = csp3 * 0.033 * ex / (2.0e-32 * flx + ex)
    ypar = {1: 0.035, 2: 0.1, 3: 0.12}.get(int(round(am1)), 0.0)
    dd = 250.0 / am1
    ydam = ypar * stop * (1.0 - (edam / eo) ** p23) * (1.0 - edam / eo
                                                       ) ** 2.0
    ydes = ypar * stop * (1.0 - (edes / eo) ** p23) * (1.0 - edes / eo
                                                       ) ** 2.0
    ysurf = csp3 * ydes / (1.0 + math.exp((eo - 65.0) / 40.0))
    y = ytherm * (1.0 + dd * ydam) + ysurf
    return max(y, 0.0)


def ressput(eo, zb, z1, z2, am1, am2, tp, gamma, es):
    """The radiation enhanced sublimation yield of carbon (z2 6) at eo
    (eV), tp (K), flux gamma (m^-2 s^-1)."""
    if eo <= 0.0 or gamma <= 0.0 or int(round(z2)) != 6:
        return 0.0
    p23 = 2.0 / 3.0
    g = gamma / 1.0e4
    zs = z1 ** p23 + z2 ** p23
    ma = am2 / am1
    eth = (7.0 / ma ** 0.54 + 0.15 * ma ** 1.12) * es
    etf = 30.74 * (am1 + am2) / am2 * z1 * z2 * zs ** 0.5 * max(1.0, zb)
    tpev = tp / (EV / KBOLT)
    ypar = 54.0 * am1 ** 1.18 * math.exp(-0.78 / tpev) * (g / 1.0e16) ** (
        -0.1)
    ethbyeo = eth / eo
    stop = _stopping(eo / etf)
    d = 1.0 - ethbyeo
    y = ypar * stop * (1.0 - ethbyeo ** p23) * (d * d)
    return max(y, 0.0)


def _expint(x):
    a = (0.2677737343, 8.6347608925, 18.059016973, 8.5733287401)
    b = (3.9584969228, 21.0996530827, 25.6329561486, 9.5733223454)
    z = x
    if x < 1.0:
        p = 0.57721566490153
        if x < -83.5:
            return -1.0e38
        if x == 0.0:
            return -p
        p = p + math.log(abs(z))
        f, t = 1.0, -z
        while True:
            q = t + p
            if abs(p - q) - 1.0e-7 <= 0.0:
                return -p
            p = q
            t = -z * f * t
            f = f + 1.0
            t = t / (f * f)
    if x > 84.0:
        return 1.0e-38
    p = ((((z + a[3]) * z + a[2]) * z + a[1]) * z + a[0]) / (
        (((z + b[3]) * z + b[2]) * z + b[1]) * z + b[0])
    return math.exp(-z) * p / z


def _rangen(eps):
    aa, bb, cc = 0.56258, 1.1776, 0.62680
    x = math.log(bb * eps)
    return (_expint((cc - 1.0) * x) - _expint(-2.0 * x)) / aa / bb


def _fneps(e, z1, a1, z2, a2):
    f = math.sqrt(z1 ** (2.0 / 3.0) + z2 ** (2.0 / 3.0))
    return 0.032534 * e / (z1 * z2 * (1.0 + a1 / a2) * f)


def _rne(r0, th, as1, as2):
    return r0 + (1.0 - r0) / (1.0 + as1 / math.tan(th) ** (2.0 * as2))


def _ito(energy, nz1, m1, layer):
    """(a1, delta, z1, a2, sa, sb, eps) of the Ito formulas for the
    projectile (nz1, mass number m1) on layer [(Z, fraction)], None for
    a projectile without data."""
    if nz1 == 1:
        if not 1 <= m1 <= 3:
            return None
        a1 = _A1T[m1 - 1]
        delta = 0.0
    elif nz1 == 2:
        if not 3 <= m1 <= 4:
            return None
        a1 = _A1T[m1]
        delta = 0.0
    elif nz1 > 2:
        a1 = _A1T[nz1 + 2]
        a2e = s = 0.0
        for z, w in layer:
            a2e = a2e + w * _A2T[z - 1]
            s = s + w
        delta = a1 / (a2e / s)
    else:
        return None
    dd = _DD
    z1 = float(nz1)
    z1p = z1 ** (2.0 / 3.0)
    z2e = a2e = sae = sbe = s = 0.0
    for z, w0 in layer:
        z2 = float(z)
        a2 = _A2T[z - 1]
        wi = w0
        z2e = z2e + wi * z2
        a2e = a2e + wi * a2
        s = s + wi
        fmu = a1 / a2
        aa = 1.0 + fmu
        z2p = z2 ** (2.0 / 3.0)
        zz = math.sqrt(1.0 + z1p / z2p)
        eps = _fneps(energy, z1, a1, z2, a2)
        sa = _F0793 * math.sqrt(eps) / fmu
        w = z1 * zz * aa / z2p
        wi = wi * z1 / w / a2
        sae = sae + wi * sa
        sl = dd[z - 1] * z1p * (aa / zz) ** 1.5 * sa / math.sqrt(a1)
        if z2 <= 12.9:
            fi0 = 12.0 + 7.0 / z2
        else:
            fi0 = 9.76 + 58.5 / z2 ** 1.19
        tau = eps * z2 ** 2.0 * w / a1 / 3.03055e7
        beta2 = tau * (tau + 2.0) / ((tau + 1.0) * (tau + 1.0))
        epsb = 1.022e6 * beta2 / z2 / fi0
        ch = 100.0 * z1 / z2 if z1 <= 2.9 else 5.0
        sb = 61.474 / fmu * w * (math.log(epsb / (1.0 - beta2) + 1.0 +
                                          ch / epsb) - beta2) / fi0 / epsb
        sb = 2.0 * eps / _rangen(eps) + sl * sb / (0.25 * sl + sb)
        sbe = sbe + wi * sb
    z2 = z2e / s
    a2 = a2e / s
    eps = _fneps(energy, z1, a1, z2, a2)
    return a1, delta, z1, a2, sae, sbe, eps


def _heavy(z1, a1, a2, sa, sb, eps):
    red = 1.0 / (1 + (eps / 0.104) ** 0.577 + (eps / 0.73) ** 1.5)
    fmu = a1 / a2
    num = 1.0 + 24.1 * fmu ** (-3.995)
    d1 = fmu / ((1 + fmu) * (eps / 1.84 + 1.0))
    f3 = fmu * fmu * fmu
    d2 = (1.0 + fmu) * (1.0 + fmu) * (1.0 + fmu) * eps / (f3 * (
        1.0 - 3.0 / (2.0 * fmu) + 0.9 / (fmu * fmu) + 1.0 / (2.0 * f3)) *
        (eps + 13.3))
    psi = num / (d1 + d2)
    skl = z1 ** (2.0 / 3.0) * math.sqrt(a1) * sb / sa * (fmu * fmu) / (
        (1.0 + fmu) * (1.0 + fmu)) / psi
    return red / skl


def _light(a1, a2, sa, sb, eps):
    feps = (2.0 * eps - 3.0) / (eps + 1.0)
    r0 = 0.705 * sa / sb / (1.0 + a1 / a2) ** feps
    return r0 / (1.0 + (eps / 0.047) ** 0.597 + (eps / 0.619) ** 1.5)


def rnion(energy, nz1, m1, layer, theta):
    """The Ito particle reflection coefficient at energy (eV)."""
    it = _ito(energy, nz1, m1, layer)
    if it is None:
        return 0.0
    a1, delta, z1, a2, sa, sb, eps = it
    th = theta * PI / 180.0
    if delta > 0.5:
        r0 = _heavy(z1, a1, a2, sa, sb, eps)
        if th != 0.0:
            return _rne(r0, th, 7.38 * eps ** 0.359, 0.836 / eps ** 0.087)
        return r0
    r = 1.0 / (1.0 + (eps / 0.133) ** _F0285) + _F0530 / (
        1.0 + (85.0 / eps) ** 1.46)
    r0 = _light(a1, a2, sa, sb, eps) / r
    if th == 0.0:
        return r0
    return _rne(r0, th, 7.38 * eps ** 0.359, 0.836 / eps ** 0.087)


def reion(energy, nz1, m1, layer, theta):
    """The Ito energy reflection coefficient at energy (eV)."""
    it = _ito(energy, nz1, m1, layer)
    if it is None:
        return 0.0
    a1, delta, z1, a2, sa, sb, eps = it
    th = theta * PI / 180.0
    if delta > 0.5:
        r = 1.0 / (1.0 + (eps / 0.133) ** 0.285) + 0.530 / (
            1.0 + (85.0 / eps) ** 1.46)
        r0 = _heavy(z1, a1, a2, sa, sb, eps) * r
    else:
        r0 = _light(a1, a2, sa, sb, eps)
    if th == 0.0:
        return r0
    return _rne(r0, th, 17.9 * eps ** 0.453, 0.771 / eps ** 0.014)


# --------------------------------------------------------------- tables
def _search(t, te):
    """(ib, it) 0-based nodes around te inside table t (equal when te
    is a node)."""
    ib, it = 0, len(t) - 1
    while it - ib > 1:
        ih = (ib + it + 2) // 2 - 1
        if te < t.energy[ih]:
            it = ih
        elif te > t.energy[ih]:
            ib = ih
        else:
            return ih, ih
    return ib, it


def _between(t, ib, it, te):
    f = (te - t.energy[ib]) / (t.energy[it] - t.energy[ib])
    return f * (t.value[it] - t.value[ib]) + t.value[ib]


class Tables:
    """The TRIM tables (energies in J) of the species of run r on the
    target species of the run (b2stbr_sput_dst, 2, 3) and on the wall
    materials of walls (Z of each, in order), as read_sputter_data:
    an analytic formula where a table is missing, no data (yield 0)
    when the formula has no binding energy and density (incatm)."""

    def __init__(self, r, walls, column, smodel, rmodel):
        ns = len(r.zn)
        self.zn, self.am = r.zn, r.am
        codes = element_codes(r)
        self.index, uniq = [], []
        for c in codes:
            if c not in uniq:
                uniq.append(c)
            self.index.append(uniq.index(c))
        self.target = {}
        tz, tcode, tint = [], [], []
        for key in ("b2stbr_sput_dst", "b2stbr_sput_dst2",
                    "b2stbr_sput_dst3"):
            k = r.b2mn.get_int(key, -1)
            if 0 <= k < ns:
                tz.append(int(round(r.zn[k])))
                tcode.append(codes[k])
                tint.append(k)
                self.target[tz[-1]] = len(tz)
        ntg = len(tz)
        nmax = 0
        neutral = [r.zamin[i] == 0.0 for i in range(ns)]
        for z in walls:
            found, iss = False, 0
            while not found and iss < ns:
                if neutral[iss]:
                    found = (int(round(r.zn[iss])) == z and
                             self.target.get(z, 0) > 0)
                    iss += 1
                else:
                    iss += int(round(r.zn[iss]))
            if not found and z not in tz[ntg:]:
                nmax += 1
                tz.append(z)
                tcode.append(ELEMENTS[z - 1])
                self.target[z] = ntg + nmax
        nt = len(tz)
        self.es, self.tgdns, self.theta = [0.0] * nt, [0.0] * nt, [0.0] * nt
        self.y, self.ye, self.rn, self.re = {}, {}, {}, {}
        self.ny, self.nye, self.nrn, self.nre = {}, {}, {}, {}
        folder = r.folder
        atm = None
        angles = list(trim.ANGLES)
        for itg in range(nt):
            for iss, code in enumerate(uniq):
                name = (code + tcode[itg]).lower()
                got = trim.sputter(folder, name, column, angles) \
                    if smodel == 1 else None
                key = (iss, itg)
                if got is not None:
                    es, rho, theta, y, ye = got
                    self.es[itg], self.tgdns[itg] = es, rho
                    self.theta[itg] = theta
                    self.y[key] = _joules(y)
                    self.ny[key] = len(y)
                    self.ye[key] = _joules(ye) if ye is not None else None
                    self.nye[key] = len(ye) if ye is not None else 0
                    continue
                if atm is None:
                    atm = walldata.incatm(folder)
                self.nye[key] = 0
                if atm:
                    zt = tz[itg]
                    self.tgdns[itg] = atm[zt][2]
                    self.es[itg] = atm[zt][1]
                    self.theta[itg] = angles[column - 1]
                    self.ny[key] = 0
                else:
                    self.ny[key] = -1
        for itg in range(nt):
            for iss, code in enumerate(uniq):
                name = (code + tcode[itg]).lower()
                got = trim.reflection(folder, name, column, angles,
                                      itg >= ntg) if rmodel == 1 else None
                key = (iss, itg)
                if got is not None:
                    es, rho, theta, rn, re = got
                    if itg >= ntg:
                        self.es[itg], self.tgdns[itg] = es, rho
                        self.theta[itg] = theta
                    self.rn[key] = _joules(rn)
                    self.nrn[key] = len(rn)
                    self.re[key] = _joules(re) if re is not None else None
                    self.nre[key] = len(re) if re is not None else 0
                else:
                    self.theta[itg] = angles[column - 1]
                    self.nrn[key] = 0
                    self.nre[key] = 0
        self.tz = tz

    # ------------------------------------------------ the yields (te in J)
    def sputter(self, s, zb, itg, z2, am2, te):
        """Physical sputtering yield of species s on target itg (from 1)
        of Z z2 and mass am2 at te (J)."""
        k = (self.index[s], itg - 1)
        lng = self.ny[k]
        es, rho, th = (self.es[itg - 1], self.tgdns[itg - 1],
                       self.theta[itg - 1])
        z1, am1 = self.zn[s], self.am[s]

        def ph(e):
            return physput(e / EV, zb, z1, z2, am1, am2, es, rho, th)
        if lng == 0:
            return ph(te)
        if lng == -1 or te <= 0.0:
            return 0.0
        t = self.y[k]
        if te <= t.energy[0]:
            lo, y = ph(t.energy[0]), ph(te)
            if lo > 0.0 and y > 0.0:
                return t.value[0] / lo * y
            return 0.0
        if te >= t.energy[-1]:
            return _div(t.value[-1], ph(t.energy[-1])) * ph(te)
        ib, it = _search(t, te)
        if ib == it:
            return t.value[ib]
        return _between(t, ib, it, te)

    def sputter2(self, s, itg, te):
        """Physical sputtering energy yield (sputter2_t) at te (J)."""
        k = (self.index[s], itg - 1)
        if self.nye.get(k, 0) == 0:
            return 0.0
        t = self.ye[k]
        if te <= t.energy[0]:
            return 0.0
        if te >= t.energy[-1]:
            return t.value[-1]
        ib, it = _search(t, te)
        if ib == it:
            return t.value[ib]
        return _between(t, ib, it, te)

    def _reflect(self, s, te, layer, tables, lengths, formula):
        out = 0.0
        nz1 = int(round(self.zn[s]))
        m1 = int(round(self.am[s]))
        for z, rel in layer:
            itg = self.target[z] - 1
            k = (self.index[s], itg)
            lng = lengths[k]
            th = self.theta[itg]
            if lng == -1 or te <= 0.0:
                f = 0.0
            elif lng == 0:
                f = formula(te / EV, nz1, m1, layer, th)
            else:
                t = tables[k]
                if te <= t.energy[0]:
                    f = _div(t.value[0], formula(t.energy[0] / EV, nz1, m1,
                                                 layer, th)) * \
                        formula(te / EV, nz1, m1, layer, th)
                elif te >= t.energy[-1]:
                    f = _div(t.value[-1], formula(t.energy[-1] / EV, nz1,
                                                  m1, layer, th)) * \
                        formula(te / EV, nz1, m1, layer, th)
                else:
                    ib, it = _search(t, te)
                    f = t.value[ib] if ib == it else _between(t, ib, it, te)
            out = out + f * rel
        return out

    def reflect(self, s, te, layer):
        """Particle reflection coefficient at te (J) on layer [(Z,
        fraction)]."""
        return self._reflect(s, te, layer, self.rn, self.nrn, rnion)

    def reflect2(self, s, te, layer):
        """Energy reflection coefficient at te (J)."""
        return self._reflect(s, te, layer, self.re, self.nre, reion)


def _joules(t):
    return trim.Table([e * EV for e in t.energy], list(t.value))
