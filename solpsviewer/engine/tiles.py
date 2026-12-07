"""The toroidal tiles of a wall element in the wall heat: SECTORS tiles
around the torus, each tilted toroidally by TILT degrees, toroidal gaps
of GAP m between them, uniform along the element. In the cut (the
toroidal direction zeta, along the motion of the particles reaching the
element, and the normal y into the plasma) a tile is a rectangle as deep
as the plate, its top period - gap long along zeta, tilted; corners E
(bottom, leading), A (top, leading), B (top, trailing), C (bottom,
trailing); the surface is the polyline E A B C E' (edges: leading side,
top, trailing side, floor of the gap, which belongs to the next tile).

Loads per tile and unit length of the element: the electron part of the
heat flux along the field where the field lines first cross the surface,
the ion part where the ion orbits do (gyration about the field lines, no
electric field; Halton samples of guiding centre, gyrophase, energy and
pitch angle; the total exact) or on the field lines, the rest spread on
the top. Conduction in the tile (toroidal position along the top x
depth) by finite volumes as the plate model (engine.plate), steady or in
time; Newton iterations with a banded Jacobian by differences (five
colours of nodes) and a banded LU with partial pivoting. The Fortran
kernel group plate has the same algorithms."""

import math

import numpy as np

from .. import kernels
from . import plate
from .plate import CONTACT, RHO, TBACK, TVAP, PlateError, cp, enthalpy, \
    kappa, kappa_perp, qevap, qrad, widths
from .run import EV, MP, PI, QE

RG = 1.15                       # growth of the intervals along the top
NFINE = 8                       # steps of a gyration
HUGE = float(np.finfo(float).max)


def _sq(x):
    return x * x


def _seq(x):
    """The sum of x from the first on (as a loop adds)."""
    x = np.ravel(x)
    return float(np.cumsum(x)[-1]) if len(x) else 0.0


# ---------------------------------------------------------- geometry
def shape(sectors, tilt, gap, depth, torl):
    """Corners vz, vy (E, A, B, C) of tile 0, its period tp and the
    length of its top tlen."""
    if sectors <= 0:
        raise PlateError("tile_shape: TILE_SECTORS must be positive")
    tp = torl / float(sectors)
    dl = tp - gap
    if not (dl > 0.0 and gap >= 0.0):
        raise PlateError("tile_shape: TILE_GAP outside 0 .. toroidal "
                         "length/sectors")
    if not depth > 0.0:
        raise PlateError("tile_shape: PLATE_THICKNESS must be positive")
    if not abs(tilt) < 45.0:
        raise PlateError("tile_shape: TILE_TILT must be below 45 degrees")
    cd = math.cos(tilt * PI / 180.0)
    sd = math.sin(tilt * PI / 180.0)
    tlen = dl / cd
    h = dl * sd / cd
    if not gap * cd - h * sd >= 0.0:
        raise PlateError("tile_shape: the tiles overlap (TILE_GAP too "
                         "small)")
    vz = [depth * sd, 0.0, dl, dl + depth * sd]
    vy = [0.0 - depth * cd, 0.0, dl * sd / cd, dl * sd / cd - depth * cd]
    return vz, vy, tp, tlen


def direction(rn, zn, br, bz, bphi):
    """sina0 = |b.n| and the cut components of the direction d into the
    element (dz, dn) and of the unit vectors u1, u2 normal to b."""
    bm = math.sqrt(br * br + bz * bz + bphi * bphi)
    if not bm > 0.0:
        raise PlateError("tile_direction: no magnetic field")
    b = np.array([br / bm, bphi / bm, bz / bm])
    rr = math.sqrt(rn * rn + zn * zn)
    en = np.array([rn / rr, 0.0, zn / rr])
    bn = b[0] * en[0] + b[2] * en[2]
    sina0 = abs(bn)
    d = -math.copysign(1.0, bn) * b
    ez = np.array([0.0, math.copysign(1.0, d[1]), 0.0])
    dz = d[1] * ez[1]
    dn = d[0] * en[0] + d[2] * en[2]
    w = ez - (ez[1] * b[1]) * b
    ww = math.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2])
    if ww < 1.0e-6:
        w = en - bn * b
        ww = math.sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2])
    u1 = w / ww
    u2 = np.array([b[1] * u1[2] - b[2] * u1[1], b[2] * u1[0] - b[0] * u1[2],
                   b[0] * u1[1] - b[1] * u1[0]])
    return (sina0, dz, dn, u1[1] * ez[1], u1[0] * en[0] + u1[2] * en[2],
            u2[1] * ez[1], u2[0] * en[0] + u2[2] * en[2])


def nodes(nd):
    """The number of nodes along the top of a tile."""
    return 2 * min(50, max(10, nd - 1)) + 1


def grid(zg, tlen, nx):
    """The nodes along the top (0 .. tlen), symmetric: from each end the
    first depth interval growing by RG up to a uniform spacing."""
    nh = (nx - 1) // 2
    half = 0.5 * tlen
    e0 = zg[1] - zg[0]
    r = RG
    if e0 * float(nh) >= half or e0 <= 0.0:
        e0 = half / float(nh)
        ng, dm = 0, e0
    elif e0 * (RG ** float(nh) - 1.0) / (RG - 1.0) <= half:
        lo, hi = RG, 2.0 * RG
        while e0 * (hi ** float(nh) - 1.0) / (hi - 1.0) < half:
            hi = 2.0 * hi
        for _ in range(200):
            r = 0.5 * (lo + hi)
            if e0 * (r ** float(nh) - 1.0) / (r - 1.0) < half:
                lo = r
            else:
                hi = r
        r = 0.5 * (lo + hi)
        ng, dm = nh, 0.0
    else:
        lo, hi = e0, half

        def count(dm):
            return min(nh, math.ceil(math.log(dm / e0) / math.log(RG)))
        for _ in range(200):
            dm = 0.5 * (lo + hi)
            ng = count(dm)
            s = e0 * (RG ** float(ng) - 1.0) / (RG - 1.0) + \
                float(nh - ng) * dm
            if s < half:
                lo = dm
            else:
                hi = dm
        dm = 0.5 * (lo + hi)
        ng = count(dm)
    xg = np.zeros(nx)
    for i in range(1, nh):
        sp = e0 * r ** float(i - 1) if i <= ng else dm
        xg[i] = xg[i - 1] + sp
    xg[nh] = half
    for i in range(1, nh + 1):
        xg[nx - i] = tlen - xg[i - 1]
    return xg


# ------------------------------------------------------------- loads
def _bounds(g):
    n = len(g)
    lo = np.empty(n)
    hi = np.empty(n)
    lo[0], hi[n - 1] = g[0], g[n - 1]
    lo[1:] = 0.5 * (g[:n - 1] + g[1:])
    hi[:n - 1] = lo[1:]
    return lo, hi


def deposit(sa, sb, pw, g, q):
    """pw spread evenly over sa .. sb (a point if equal) onto the nodes
    of g (node k: between the midpoints to its neighbours)."""
    n = len(g)
    a = max(g[0], min(g[n - 1], min(sa, sb)))
    b = max(g[0], min(g[n - 1], max(sa, sb)))
    lo, hi = _bounds(g)
    if b > a:
        ov = np.maximum(0.0, np.minimum(b, hi) - np.maximum(a, lo))
        q += pw * ov / (b - a)
        return
    k = np.nonzero((a >= lo) & ((a < hi) | (np.arange(n) == n - 1)))[0]
    if len(k):
        q[k[0]] += pw


class Acc:
    """The loads of a tile being gathered: nodes along the top, at the
    depth points of the sides, power of each edge."""

    def __init__(self, xg, zg, tlen, depth):
        self.xg, self.zg, self.tlen, self.depth = xg, zg, tlen, depth
        self.qtop = np.zeros(len(xg))
        self.qlead = np.zeros(len(zg))
        self.qtrail = np.zeros(len(zg))
        self.pw = np.zeros(5)

    def hit(self, e, f, fb, pwr):
        """pwr on edge e (1-4) at the fractions f .. fb from its first
        corner."""
        self.pw[e - 1] += pwr
        if e == 1:
            deposit((1.0 - f) * self.depth, (1.0 - fb) * self.depth, pwr,
                    self.zg, self.qlead)
        elif e == 2:
            deposit(f * self.tlen, fb * self.tlen, pwr, self.xg, self.qtop)
        elif e == 3:
            deposit(f * self.depth, fb * self.depth, pwr, self.zg,
                    self.qtrail)


def first(c, cv, lv, dc, dl):
    """(edge, tile, fraction) of the first crossing of the surface by
    the field line c; edge 0 if none."""
    e = j = 0
    f = 0.0
    best = HUGE
    for ie in range(4):
        cmin = min(cv[ie], cv[ie + 1])
        cmax = max(cv[ie], cv[ie + 1])
        if cmax - cmin <= 1.0e-14 * dc:
            continue
        for jj in range(math.ceil((c - cmax) / dc),
                        math.floor((c - cmin) / dc) + 1):
            fr = (c - cv[ie] - float(jj) * dc) / (cv[ie + 1] - cv[ie])
            if fr < 0.0 or fr > 1.0:
                continue
            lam = lv[ie] + float(jj) * dl + fr * (lv[ie + 1] - lv[ie])
            if lam < best:
                best, e, j, f = lam, ie + 1, jj, fr
    return e, j, f


def _cut(vz, vy, tp, dz, dn):
    dd = math.sqrt(dz * dz + dn * dn)
    dhz, dhn = dz / dd, dn / dd
    nhz, nhn = -dhn, dhz
    wz = list(vz) + [vz[0] + tp]
    wy = list(vy) + [vy[0]]
    cv = [nhz * wz[i] + nhn * wy[i] for i in range(5)]
    lv = [dhz * wz[i] + dhn * wy[i] for i in range(5)]
    return dd, dhz, dhn, nhz, nhn, wz, wy, cv, lv, nhz * tp, dhz * tp


def fieldline(vz, vy, tp, dz, dn, sina0, q0, acc):
    """The load q0 along the field lines, exactly; 1 if the tiles
    shadow each other entirely (nothing put)."""
    if not sina0 > 0.0:
        raise PlateError("tile_fieldline: no incidence along the field")
    dd, dhz, dhn, nhz, nhn, wz, wy, cv, lv, dc, dl = _cut(vz, vy, tp, dz,
                                                         dn)
    if dc <= 0.0:
        return 1
    if q0 == 0.0:
        return 0
    c0 = cv[2] - dc
    cb = sorted([c0, c0 + dc] + [c0 + (cv[i] - c0) % dc for i in range(4)])
    for ca, cc in zip(cb[:-1], cb[1:]):
        if cc - ca <= 1.0e-13 * dc:
            continue
        e, j, f = first(0.5 * (ca + cc), cv, lv, dc, dl)
        if e <= 0:
            raise PlateError("tile_fieldline: a field line misses")
        de = cv[e] - cv[e - 1]
        fa = max(0.0, min(1.0, (ca - cv[e - 1] - float(j) * dc) / de))
        fb = max(0.0, min(1.0, (cc - cv[e - 1] - float(j) * dc) / de))
        acc.hit(e, fa, fb, q0 * dd / sina0 * (cc - ca))
    return 0


def halton(i, nb):
    """The radical inverse of i in base nb."""
    h = 0.0
    f = 1.0 / float(nb)
    k = i
    while k > 0:
        h = h + f * float(k % nb)
        k = k // nb
        f = f / float(nb)
    return h


def _sample(i, vt, amass, zion, bmag):
    """Larmor radius and cot(pitch) of orbit sample i."""
    u = halton(i, 5)
    lo, hi = 0.0, 60.0
    for _ in range(100):
        x = 0.5 * (lo + hi)
        if 1.0 - math.exp(-x) * (1.0 + x + 0.5 * (x * x)) < u:
            lo = x
        else:
            hi = x
    x = 0.5 * (lo + hi)
    v = vt * math.sqrt(x)
    beta = math.asin(math.sqrt(halton(i, 7)))
    rho = amass * MP * v * math.sin(beta) / (zion * QE * bmag)
    return rho, math.cos(beta) / max(math.sin(beta), 1.0e-300)


def _orbit(i, geo, rho, cotb, u, tp, wz, wy):
    """The first crossing (edge, fraction) of orbit sample i, edge 0
    if none was found."""
    dz, dn, u1z, u1n, u2z, u2n, ucut, cv, dc, nhz, nhn, dhz, dhn, \
        etamax, etad, zmin, zmax = geo
    pi2 = 2.0 * PI
    az, an = rho * cotb * dz, rho * cotb * dn
    a1z, a1n, a2z, a2n = rho * u1z, rho * u1n, rho * u2z, rho * u2n
    cs = cv[2] - dc + dc * halton(i, 2)
    psi = pi2 * halton(i, 3)
    lam = (etamax + rho * ucut + 1.0e-6 * tp - cs * nhn) / etad
    gz = cs * nhz + lam * dhz
    gn = cs * nhn + lam * dhn
    edges = []
    for ie in range(4):
        ln = math.sqrt(_sq(wz[ie + 1] - wz[ie]) + _sq(wy[ie + 1] - wy[ie]))
        edges.append((ie, ln, (wz[ie + 1] - wz[ie]) / ln,
                      (wy[ie + 1] - wy[ie]) / ln))
    nstep = 0
    while nstep < 2000000:
        reach = rho * ucut + pi2 * math.sqrt(az * az + an * an) + tp
        jlo = math.ceil((gz - reach - zmax) / tp)
        jhi = math.floor((gz + reach - zmin) / tp)
        kmin = HUGE
        for jj in range(jlo, jhi + 1):
            for ie, ln, tz, tn in edges:
                ez, en = -tn, tz
                hz, hn = wz[ie] + float(jj) * tp, wy[ie]
                sl = ez * (gz - hz) + en * (gn - hn) - math.sqrt(
                    _sq(ez * a1z + en * a1n) + _sq(ez * a2z + en * a2n))
                kl = 0.0
                if sl > 0.0:
                    rate = pi2 * (ez * az + en * an)
                    kl = sl / (-rate) if rate < 0.0 else HUGE
                pmz = hz + 0.5 * ln * tz
                pmn = hn + 0.5 * ln * tn
                tr = tz * (gz - pmz) + tn * (gn - pmn)
                sx = abs(tr) - 0.5 * ln - math.sqrt(
                    _sq(tz * a1z + tn * a1n) + _sq(tz * a2z + tn * a2n))
                kx = 0.0
                if sx > 0.0:
                    rate = pi2 * (tz * az + tn * an) * math.copysign(1.0, tr)
                    kx = sx / (-rate) if rate < 0.0 else HUGE
                tr = max(-0.5 * ln, min(0.5 * ln, tr))
                sx = math.sqrt(_sq(gz - pmz - tr * tz) +
                               _sq(gn - pmn - tr * tn)) - rho * ucut
                kd = 0.0
                if sx > 0.0:
                    kd = sx / (pi2 * math.sqrt(az * az + an * an) + 1.0e-300)
                kmin = min(kmin, max(kl, kx, kd))
        if kmin >= 1.0:
            if az > 0.0:
                kmin = min(kmin, tp / (pi2 * az))
            kmin = min(kmin, 1.0e9)
            if kmin >= 1.0:
                k = int(kmin)
                gz = gz + pi2 * float(k) * az
                gn = gn + pi2 * float(k) * an
                nstep += 1
                continue
        for i8 in range(1, NFINE + 1):
            psa = psi + pi2 * float(i8 - 1) / float(NFINE)
            psb = psi + pi2 * float(i8) / float(NFINE)
            tbest = HUGE
            ehit = 0
            frhit = 0.0

            def at(p):
                return (gz + az * (p - psi) + a1z * math.sin(p) +
                        a2z * math.cos(p),
                        gn + an * (p - psi) + a1n * math.sin(p) +
                        a2n * math.cos(p))
            for jj in range(jlo, jhi + 1):
                for ie, ln, tz, tn in edges:
                    ez, en = -tn, tz
                    hz, hn = wz[ie] + float(jj) * tp, wy[ie]
                    pz, pn = at(psa)
                    d1 = ez * (pz - hz) + en * (pn - hn)
                    if d1 < 0.0:
                        continue
                    pz, pn = at(psb)
                    d2 = ez * (pz - hz) + en * (pn - hn)
                    sa = ez * az + en * an
                    ca = ez * a1z + en * a1n
                    cb = ez * a2z + en * a2n
                    cr = math.sqrt(ca * ca + cb * cb)
                    psn = psb + 1.0
                    if cr > abs(sa):
                        ph = math.atan2(cb, ca) + math.acos(-sa / cr)
                        psm = -ph + pi2 * float(math.ceil((psa + ph) / pi2))
                        if psa < psm < psb:
                            pz, pn = at(psm)
                            if ez * (pz - hz) + en * (pn - hn) < 0.0:
                                psn = psm
                    if psn > psb and d2 < 0.0:
                        psn = psb
                    if psn > psb:
                        continue
                    pl, pr = psa, psn
                    for _ in range(60):
                        psm = 0.5 * (pl + pr)
                        pz1, pn1 = at(psm)
                        if ez * (pz1 - hz) + en * (pn1 - hn) >= 0.0:
                            pl = psm
                        else:
                            pr = psm
                    fr = (tz * (pz1 - hz) + tn * (pn1 - hn)) / ln
                    if 0.0 <= fr <= 1.0 and psm < tbest:
                        tbest, ehit, frhit = psm, ie + 1, fr
            nstep += 1
            if ehit > 0:
                return ehit, frhit
        gz = gz + pi2 * az
        gn = gn + pi2 * an
    return 0, 0.0


def gyro(vz, vy, tp, dz, dn, u, sina0, q0, ti, amass, zion, bmag, nsamp,
         acc):
    """The ion load q0 on the ion orbits (nsamp samples of equal power);
    gives the orbits put on their field line (no crossing found)."""
    if q0 == 0.0:
        return 0
    if not (sina0 > 0.0 and ti > 0.0 and amass > 0.0 and zion > 0.0 and
            bmag > 0.0):
        raise PlateError("tile_gyro: faulty input")
    u1z, u1n, u2z, u2n = u
    dd, dhz, dhn, nhz, nhn, wz, wy, cv, lv, dc, dl = _cut(vz, vy, tp, dz,
                                                         dn)
    if dc <= 0.0:
        return 0
    ucut = math.sqrt(u1z * u1z + u1n * u1n + u2z * u2z + u2n * u2n)
    geo = (dz, dn, u1z, u1n, u2z, u2n, ucut, cv, dc, nhz, nhn, dhz, dhn,
           max(wy), dhn, min(wz), max(wz))
    vt = math.sqrt(2.0 * ti * EV / (amass * MP))
    pwr = q0 * dd / sina0 * dc / float(nsamp)
    nfall = 0
    for i in range(1, nsamp + 1):
        rho, cotb = _sample(i, vt, amass, zion, bmag)
        e, f = _orbit(i, geo, rho, cotb, u, tp, wz, wy)
        if e == 0:
            nfall += 1
            cs = cv[2] - dc + dc * halton(i, 2)
            e, _, f = first(cs, cv, lv, dc, dl)
            if e <= 0:
                raise PlateError("tile_gyro: a field line misses")
        acc.hit(e, f, f, pwr)
    return nfall


def loads(sectors, tilt, gap, zg, torl, rn, zn, br, bz, bphi, qe, qi, qo,
          ti, amass, zion, nsamp, nx):
    """(xg, qtop, qlead, qtrail, pw (5), nfall, info, period) of the
    tile: qe, qi the electron and ion parts of the heat flux along the
    field, qo the rest (W/m^2 of the element); pw: leading side, top,
    trailing side, floor of the gap, all; info 1: the tile is entirely
    in the shadow of its neighbour."""
    depth = zg[-1]
    vz, vy, tp, tlen = shape(sectors, tilt, gap, depth, torl)
    xg = grid(zg, tlen, nx)
    sina0, dz, dn, u1z, u1n, u2z, u2n = direction(rn, zn, br, bz, bphi)
    nfall = info = 0
    k = kernels.load("plate")
    if k is not None and sina0 > 1.0e-10:
        qtop, qlead, qtrail, pw, nfall, info, err = k.tile_loads(
            vz, vy, tp, tlen, depth, xg, zg, dz, dn, u1z, u1n, u2z, u2n,
            sina0, qe, qi, ti, amass, zion, math.sqrt(br * br + bz * bz +
                                                     bphi * bphi), nsamp)
        if err:
            raise PlateError(("tile_fieldline: a field line misses",
                              "tile_gyro: faulty input",
                              "tile_gyro: a field line misses")[err - 1])
        qs = qo
    else:
        acc = Acc(xg, zg, tlen, depth)
        if sina0 > 1.0e-10:
            qs = qo
            info = fieldline(vz, vy, tp, dz, dn, sina0, qe, acc)
            if nsamp > 0:
                nfall = gyro(vz, vy, tp, dz, dn, (u1z, u1n, u2z, u2n),
                             sina0, qi, ti, amass, zion,
                             math.sqrt(br * br + bz * bz + bphi * bphi),
                             nsamp, acc)
            else:
                info = fieldline(vz, vy, tp, dz, dn, sina0, qi, acc)
        else:
            qs = qo + qe + qi
        qtop, qlead, qtrail, pw = acc.qtop, acc.qlead, acc.qtrail, acc.pw
    qtop = qtop + qs * tp * widths(xg) / tlen
    pw[1] = pw[1] + qs * tp
    pw[4] = (qe + qi + qo) * tp
    return xg, qtop, qlead, qtrail, pw, nfall, info, tp


# ------------------------------------------------------- conduction
def fluxes(pm, xg, zg, t, qtop, qlead, qtrail):
    """The net heat inflow (W/m) into the nodes (nx, nz) at t."""
    wx, wz = widths(xg), widths(zg)
    k, kp = kappa(pm, t), kappa_perp(pm, t)
    f = np.zeros(t.shape)
    fl = 2.0 * kp[:-1] * kp[1:] / ((kp[:-1] + kp[1:]) *
                                   (xg[1:] - xg[:-1])[:, None]) * \
        (t[:-1] - t[1:]) * wz[None, :]
    f[1:] += fl
    f[:-1] -= fl
    fl = 2.0 * k[:, :-1] * k[:, 1:] / ((k[:, :-1] + k[:, 1:]) *
                                       (zg[1:] - zg[:-1])[None, :]) * \
        (t[:, :-1] - t[:, 1:]) * wx[:, None]
    f[:, 1:] += fl
    f[:, :-1] -= fl
    f[:, 0] = f[:, 0] + qtop - wx * (qrad(pm, t[:, 0]) + qevap(pm, t[:, 0]))
    f[:, -1] = f[:, -1] - wx * pm[CONTACT] * (t[:, -1] - pm[TBACK])
    f[0, :] += qlead
    f[-1, :] += qtrail
    return f


def _order(nx, nz):
    """The unknown of each node (nx, nz): the shorter direction inner."""
    i, j = np.meshgrid(np.arange(nx), np.arange(nz), indexing="ij")
    return np.where(nz <= nx, j + i * nz, i + j * nx)


def jacobian(pm, xg, zg, t, qtop, qlead, qtrail):
    """-df/dt by differences (five colours of nodes) in band storage
    ab (3 kb + 1, nx nz), kb = min(nx, nz)."""
    nx, nz = t.shape
    kb = min(nx, nz)
    col = _order(nx, nz)
    ab = np.zeros((3 * kb + 1, nx * nz))
    f0 = fluxes(pm, xg, zg, t, qtop, qlead, qtrail)
    i, j = np.meshgrid(np.arange(nx), np.arange(nz), indexing="ij")
    colour = (i + 1 + 2 * (j + 1)) % 5
    for m in range(5):
        on = colour == m
        dl = 1.0e-6 * np.maximum(np.abs(t), 1.0)
        tp = np.where(on, t + dl, t)
        df = fluxes(pm, xg, zg, tp, qtop, qlead, qtrail) - f0
        for di, dj in ((0, -1), (-1, 0), (0, 0), (1, 0), (0, 1)):
            ii, jj = i + di, j + dj
            ok = on & (ii >= 0) & (ii < nx) & (jj >= 0) & (jj < nz)
            a, b = i[ok], j[ok]
            c, rr = col[a, b], col[a + di, b + dj]
            ab[2 * kb + rr - c, c] = -df[a + di, b + dj] / dl[a, b]
    return ab, kb


def band_factor(ab, kb):
    """LU with partial pivoting of the band matrix ab (kb sub- and
    super-diagonals, band storage), in place: (pivots, ok)."""
    n = ab.shape[1]
    kv = 2 * kb
    ipiv = np.zeros(n, int)
    ju = 0
    ok = True
    for j in range(n):
        km = min(kb, n - 1 - j)
        jp = int(np.argmax(np.abs(ab[kv:kv + km + 1, j])))
        ipiv[j] = j + jp
        if ab[kv + jp, j] == 0.0:
            ok = False
            continue
        ju = max(ju, min(j + kb + jp, n - 1))
        c = np.arange(j, ju + 1)
        if jp != 0:
            a, b = kv + j - c, kv + j + jp - c
            ab[a, c], ab[b, c] = ab[b, c].copy(), ab[a, c].copy()
        if km > 0:
            ab[kv + 1:kv + km + 1, j] *= 1.0 / ab[kv, j]
            if ju > j:
                cc = c[1:]
                rows = np.arange(1, km + 1)
                y = ab[kv + j - cc, cc]
                ab[kv + j + rows[:, None] - cc[None, :], cc[None, :]] += \
                    ab[kv + rows, j][:, None] * (-y)[None, :]
    return ipiv, ok


def band_solve(ab, kb, ipiv, b):
    """The solution of A x = b with the factors of band_factor."""
    n = ab.shape[1]
    kv = 2 * kb
    x = b.copy()
    for j in range(n - 1):
        lm = min(kb, n - 1 - j)
        p = ipiv[j]
        if p != j:
            x[p], x[j] = x[j], x[p]
        x[j + 1:j + lm + 1] += ab[kv + 1:kv + lm + 1, j] * (-x[j])
    for j in range(n - 1, -1, -1):
        if x[j] != 0.0:
            x[j] = x[j] / ab[kv, j]
            i0 = max(0, j - kv)
            x[i0:j] -= x[j] * ab[kv + i0 - j:kv, j]
    return x


def _newton(pm, xg, zg, t, rv, qtop, qlead, qtrail):
    """The band factors of rv Cp - df/dt at t."""
    ab, kb = jacobian(pm, xg, zg, t, qtop, qlead, qtrail)
    col = _order(*t.shape)
    ab[2 * kb, col.ravel()] += (rv * cp(pm, t)).ravel()
    ipiv, ok = band_factor(ab, kb)
    return ab, kb, ipiv, ok


def _correction(ab, kb, ipiv, r):
    col = _order(*r.shape)
    rhs = np.empty(r.size)
    rhs[col.ravel()] = -r.ravel()
    return band_solve(ab, kb, ipiv, rhs)[col]


def _be(pm, xg, zg, qtop, qlead, qtrail, t0, h):
    """One implicit step h from t0: (t, ok)."""
    rv = pm[RHO] * widths(xg)[:, None] * widths(zg)[None, :] / h
    t = t0.copy()
    for it in range(60):
        if it % 10 == 0:
            ab, kb, ipiv, ok = _newton(pm, xg, zg, t, rv, qtop, qlead,
                                       qtrail)
            if not ok:
                return t, False
        f = fluxes(pm, xg, zg, t, qtop, qlead, qtrail)
        r = rv * enthalpy(pm, t0, t) - f
        dt = _correction(ab, kb, ipiv, r)
        step = np.max(np.abs(dt))
        if not step < 1.0e30:
            return t, False
        if step > 500.0:
            dt = dt * 500.0 / step
        t = t + dt
        if np.min(t) <= 0.0:
            return t, False
        if step <= 1.0e-10 * max(np.max(np.abs(t)), 1.0):
            return t, True
    return t, False


def transient(pm, xg, zg, qtop, qlead, qtrail, dt, t):
    """(temperatures after dt from t, capped): capped at the
    vaporisation temperature."""
    t = np.array(t, float)
    if dt <= 0.0:
        return t, False
    a = t[:-1, :-1]
    alpha = np.maximum(kappa(pm, a), kappa_perp(pm, a)) / (pm[RHO] *
                                                          cp(pm, a))
    dxm = np.minimum((xg[1:] - xg[:-1])[:, None],
                     (zg[1:] - zg[:-1])[None, :])
    hexp = min(dt, float(np.min(0.25 * (dxm * dxm) /
                                np.maximum(alpha, 1.0e-30))))
    state = [t]

    def take(h):
        a = state[0]
        uf, ok1 = _be(pm, xg, zg, qtop, qlead, qtrail, a, h)
        uh, ok2 = _be(pm, xg, zg, qtop, qlead, qtrail, a, 0.5 * h)
        u2, ok3 = (_be(pm, xg, zg, qtop, qlead, qtrail, uh, 0.5 * h)
                   if ok2 else (uh, False))
        return uf, u2, ok1 and ok2 and ok3

    def merge(uf, u2):
        state[0] = plate.extrapolate(pm, state[0], u2, uf)

    plate.step_control(dt, min(dt, 10.0 * hexp), take, merge,
                       "tile2d_transient")
    t = state[0]
    return np.minimum(t, pm[TVAP]), bool(np.max(t) > pm[TVAP])


def steady(pm, xg, zg, qtop, qlead, qtrail):
    """(temperatures, converged, residual, capped, start): the steady
    state from the steady depth profile of the mean load of the top
    (start: (converged, residual, capped) of that profile)."""
    nx, nz = len(xg), len(zg)
    q = (_seq(qtop) + _seq(qlead) + _seq(qtrail)) / xg[nx - 1]
    t1, ok1, res1, cap1 = plate.steady(pm, zg, q)
    t = np.tile(t1, (nx, 1))
    start = (ok1, res1, cap1)
    rv = np.zeros((nx, nz))
    tol = 1.0e-10 * max(_seq(np.abs(qtop)) + _seq(np.abs(qlead)) +
                        _seq(np.abs(qtrail)), 1.0e-30)
    f = fluxes(pm, xg, zg, t, qtop, qlead, qtrail)
    r = -f
    rnorm = np.max(np.abs(r))
    ok = rnorm <= tol
    it = 0
    while not ok and it < 200:
        it += 1
        ab, kb, ipiv, ok = _newton(pm, xg, zg, t, rv, qtop, qlead, qtrail)
        if not ok:
            break
        dt = _correction(ab, kb, ipiv, r)
        ok = False
        step = np.max(np.abs(dt))
        if step <= 1.0e-11 * np.max(np.abs(t)):
            t = t + dt
            f = fluxes(pm, xg, zg, t, qtop, qlead, qtrail)
            r = -f
            rnorm = np.max(np.abs(r))
            ok = True
            break
        lam = min(1.0, 500.0 / max(step, 1.0e-300))
        for _ in range(40):
            tn = np.maximum(t + lam * dt, 1.0)
            f = fluxes(pm, xg, zg, tn, qtop, qlead, qtrail)
            rnew = np.max(np.abs(f))
            if rnew < rnorm or rnew <= tol:
                break
            lam = 0.5 * lam
        t, r, rnorm = tn, -f, rnew
        ok = rnorm <= tol or lam * step <= 1.0e-12 * np.max(t)
    return (np.minimum(t, pm[TVAP]), bool(ok), float(rnorm),
            bool(np.max(t) > pm[TVAP]), start)


# ------------------------------------------------- several tiles at once
def steady_all(pm, xg, zg, qtop, qlead, qtrail):
    """steady() of the tiles k (arrays with k first): temperatures (nt,
    nx, nz) and per tile (converged, residual, capped, start)."""
    k = kernels.load("plate")
    if k is not None:
        t, ok, res, cap, sok, sres, scap = k.tile_steady_all(
            pm.T, xg.T, zg.T, qtop.T, qlead.T, qtrail.T)
        return np.moveaxis(t, 2, 0), [
            (bool(ok[i]), res[i], bool(cap[i]),
             (bool(sok[i]), sres[i], bool(scap[i]))) for i in range(len(ok))]
    out = [steady(pm[i], xg[i], zg[i], qtop[i], qlead[i], qtrail[i])
           for i in range(len(pm))]
    return np.array([o[0] for o in out]), [o[1:] for o in out]


def transient_all(pm, xg, zg, qtop, qlead, qtrail, dt, t):
    """transient() of the tiles k: (temperatures (nt, nx, nz), capped)."""
    k = kernels.load("plate")
    if k is not None:
        out, cap, err = k.tile_transient_all(
            pm.T, xg.T, zg.T, qtop.T, qlead.T, qtrail.T, dt,
            np.asfortranarray(np.moveaxis(t, 0, 2)))
        if err:
            raise PlateError("tile2d_transient: no convergence")
        return np.moveaxis(out, 2, 0), cap.astype(bool)
    out = [transient(pm[i], xg[i], zg[i], qtop[i], qlead[i], qtrail[i], dt,
                     t[i]) for i in range(len(pm))]
    return np.array([o[0] for o in out]), np.array([o[1] for o in out])
