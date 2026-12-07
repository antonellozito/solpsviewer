"""The share of the power of ring sources reaching wall segments, in
toroidal geometry with shadowing.

Source i, at (R, Z), is a ring around the symmetry axis radiating
isotropically; segment k of the wall, from (R1, Z1) to (R2, Z2), is a
surface of revolution. The share of source i reaching target j is

    f(i, j) = 1/(4 pi^2) int dA int_0^pi |cos|/d^2 dphi

over the points of the ring seen from the target point (phi the toroidal
angle between them, d their distance, cos the angle of the line to the
segment normal). A point is seen when the straight line to it crosses no
segment: along the line its height does not depend on phi, so a segment
hides the cos(phi) between the extremes of a rational function of the
line parameter over the heights of the segment; the visible phi are
integrated in u = asinh(phi/wd) (8 Gauss-Legendre points in panels of at
most DU). Along the target (length L): a source nearer than CNEAR L has
points of its own, dense at its foot (8 points in panels of at most DA
in the angle seen from it); those from CNEAR L to CFAR L share 2
Gauss-Legendre points in each of 3 L/dmin parts; the further ones share
2 points; the parts (panels) are doubled from mf until two more
doublings change the result by less than TOL (a shadow edge on the
target). The Fortran version of the group wall gives the same shares;
this one is used without it."""

import math

import numpy as np

from .. import kernels

CNEAR, CFAR, DU, DA, TOL, NPRB = 0.5, 3.0, 1.5, 0.3, 3.0e-4, 48
TEPS, TEND = 1.0e-9, 1.0 - 1.0e-7
XG = (-0.960289856497536, -0.796666477413627, -0.525532409916329,
      -0.183434642495650, 0.183434642495650, 0.525532409916329,
      0.796666477413627, 0.960289856497536)
WG = (0.101228536290376, 0.222381034453374, 0.313706645877887,
      0.362683783378362, 0.362683783378362, 0.313706645877887,
      0.222381034453374, 0.101228536290376)
CHUNK = 1 << 19                 # line-segment pairs at a time


def shares(xy, es, kt, mf):
    """f (ns, nt): the shares of the sources xy (ns, 2) reaching the
    targets, segments kt (nt, from 0) of the segments es (ne, 4); mf
    times the base parts along the target."""
    xy = np.ascontiguousarray(xy, float).reshape(-1, 2)
    es = np.ascontiguousarray(es, float).reshape(-1, 4)
    kt = np.asarray(kt, int)
    ns, nt = len(xy), len(kt)
    if ns == 0 or nt == 0:
        return np.zeros((ns, nt))
    k = kernels.load("wall")
    if k is not None:
        f, err = k.rad3d_shares(xy.T, es.T, kt + 1, mf)
        if err:
            raise RuntimeError("wall radiation: kernel error %d" % err)
        return f
    g = _Segments(es)
    return np.column_stack([_Target(g, xy, es[kt[j]], nt).shares(mf)
                            for j in range(nt)])


def _seq(x):
    """The sum of x from the first on (as a Fortran loop adds)."""
    return float(np.cumsum(x)[-1]) if len(x) else 0.0


class _Segments:
    def __init__(self, es):
        self.es = es
        self.erl = np.minimum(es[:, 0], es[:, 2])
        self.erh = np.maximum(es[:, 0], es[:, 2])
        self.ezl = np.minimum(es[:, 1], es[:, 3])
        self.ezh = np.maximum(es[:, 1], es[:, 3])


class _Target:
    def __init__(self, g, xy, seg, nt):
        self.g, self.xs, self.ys = g, xy[:, 0], xy[:, 1]
        self.ra, self.za, self.rb, self.zb = seg
        self.el = math.sqrt((self.rb - self.ra) ** 2 +
                            (self.zb - self.za) ** 2)
        self.nt = nt

    def shares(self, mf):
        ns = len(self.xs)
        f = np.zeros(ns)
        el = self.el
        if el <= 0.0:
            return f
        self.xn = (self.zb - self.za) / el
        self.zn = -(self.rb - self.ra) / el
        ff = ((self.xs - self.ra) * (self.rb - self.ra) +
              (self.ys - self.za) * (self.zb - self.za)) / (el * el)
        self.sf = ff = np.maximum(0.0, np.minimum(1.0, ff))
        self.sd = sd = np.sqrt((self.xs - self.ra - ff * (self.rb - self.ra))
                               ** 2 + (self.ys - self.za -
                                       ff * (self.zb - self.za)) ** 2)
        tier = np.where(self.xs <= 0.0, 0, np.where(
            sd < CNEAR * el, 1, np.where(sd < CFAR * el, 2, 3)))
        mid = tier == 2
        dmin = float(sd[mid].min()) if mid.any() else np.finfo(float).max
        for it in (2, 3):
            lst = np.nonzero(tier == it)[0]
            nl = len(lst)
            if nl == 0:
                continue
            nb = max(1, math.ceil(3.0 * el / dmin)) if it == 2 else 1
            lp = lst[::max(1, nl // NPRB)][:NPRB]
            m = mf
            fl = 0.1 * len(lp) / nl * ns / self.nt
            a1 = _seq(self.tpts(nb * m, lp))
            a2 = _seq(self.tpts(2 * nb * m, lp))
            a4 = _seq(self.tpts(4 * nb * m, lp))
            while (abs(a2 - a1) > TOL * max(abs(a4), fl) or
                   abs(a4 - a2) > TOL * max(abs(a4), fl)) and m < 32 * mf:
                m = 2 * m
                a1, a2 = a2, a4
                a4 = _seq(self.tpts(4 * nb * m, lp))
            f[lst] = self.tpts(nb * m, lst)
        for i in np.nonzero(tier == 1)[0]:
            m = mf
            a1, a2, a4 = self.near(i, m), self.near(i, 2 * m), \
                self.near(i, 4 * m)
            while (abs(a2 - a1) > TOL * abs(a4) or
                   abs(a4 - a2) > TOL * abs(a4)) and m < 32 * mf:
                m = 2 * m
                a1, a2 = a2, a4
                a4 = self.near(i, 4 * m)
            f[i] = a4
        return f

    def _point(self, t):
        return (self.ra + t * (self.rb - self.ra),
                self.za + t * (self.zb - self.za))

    def tpts(self, nsub, lx):
        """The shares of the sources lx at 2 Gauss-Legendre points in
        each of nsub parts of the target."""
        w = self.el / (4.0 * math.pi * nsub)
        isub = np.arange(1, 2 * nsub + 1)
        t = (((isub + 1) // 2).astype(float) - 0.5 +
             (2 * (isub % 2) - 1).astype(float) * 0.5 / math.sqrt(3.0)) / nsub
        rw, zw = self._point(t)
        keep = rw > 0.0
        rw, zw = rw[keep], zw[keep]
        n = len(lx)
        if len(rw) == 0:
            return np.zeros(n)
        v = self.ring(np.tile(self.xs[lx], len(rw)),
                      np.tile(self.ys[lx], len(rw)),
                      np.repeat(rw, n), np.repeat(zw, n)).reshape(-1, n)
        v = v * rw[:, None] * w
        return np.cumsum(np.vstack([np.zeros(n), v]), axis=0)[-1]

    def near(self, i, mm):
        """The share of source i with points of its own, s = s0 + d
        tan(a) on both sides of its foot s0, mm times the panels of at
        most DA."""
        el = self.el
        s0 = self.sf[i] * el
        dd = max(self.sd[i], 1.0e-9 * el)
        a, h = [], []
        for aa, ab in ((math.atan(-s0 / dd), 0.0),
                       (0.0, math.atan((el - s0) / dd))):
            if ab <= aa:
                continue
            npan = mm * max(1, math.ceil((ab - aa) / DA))
            hp = (ab - aa) / npan
            ip = np.repeat(np.arange(1, npan + 1, dtype=float), 8)
            xg = np.tile(XG, npan)
            a.append(aa + hp * (ip - 0.5 + 0.5 * xg))
            h.append(np.full(8 * npan, hp))
        if not a:
            return 0.0
        a, hp = np.concatenate(a), np.concatenate(h)
        wg = np.tile(WG, len(a) // 8)
        t = (s0 + dd * np.tan(a)) / el
        rw, zw = self._point(t)
        keep = rw > 0.0
        a, hp, wg, rw, zw = a[keep], hp[keep], wg[keep], rw[keep], zw[keep]
        if len(a) == 0:
            return 0.0
        n = len(a)
        v = self.ring(np.full(n, self.xs[i]), np.full(n, self.ys[i]), rw, zw)
        return _seq(v * rw * 0.5 * hp * wg * dd / np.cos(a) ** 2) / \
            (2.0 * math.pi)

    def ring(self, rs, zs, rw, zw):
        """int_0^pi |cos|/d^2 dphi over the visible points of the rings
        (rs, zs) from the wall points (rw, zw), pairwise."""
        out = np.empty(len(rs))
        size = max(1, CHUNK // max(1, len(self.g.es)))
        for s in range(0, len(rs), size):
            e = slice(s, s + size)
            out[e] = self._ring(rs[e], zs[e], rw[e], zw[e])
        return out

    def _ring(self, rs, zs, rw, zw):
        g = self.g
        n = len(rs)
        dz = zw - zs
        wd = np.minimum(math.pi, np.maximum(1.0e-5, np.sqrt(
            ((rs - rw) ** 2 + dz * dz) / (rs * rw))))
        zl, zh, rh = np.minimum(zs, zw), np.maximum(zs, zw), \
            np.maximum(rs, rw)
        cand = ~((g.ezh[None, :] < zl[:, None]) | (g.ezl[None, :] >
                                                    zh[:, None]) |
                 (g.erl[None, :] > rh[:, None]))
        ip, kk = np.nonzero(cand)
        e = g.es[kk]
        ca, cb = _hidden(rs[ip], zs[ip], rw[ip], dz[ip], e[:, 0], e[:, 1],
                         e[:, 2], e[:, 3])
        ok = cb > ca
        ip, kk, ca, cb = ip[ok], kk[ok], ca[ok], cb[ok]
        order = np.lexsort((kk, -cb, ip))
        ip, ca, cb = ip[order], ca[order], cb[order]
        count = np.bincount(ip, minlength=n)
        first = np.concatenate(([0], np.cumsum(count)[:-1]))
        col = np.arange(len(ip)) - first[ip]
        width = int(count.max()) if n else 0
        ha, hb = np.ones((n, width)), np.zeros((n, width))
        have = np.zeros((n, width), bool)
        ha[ip, col], hb[ip, col], have[ip, col] = ca, cb, True
        acc = np.zeros(n)
        cur = np.ones(n)
        alive = np.ones(n, bool)
        for c in range(width):
            h = have[:, c] & alive
            q = np.nonzero(h & (hb[:, c] < cur))[0]
            if len(q):
                acc[q] = acc[q] + self.stretch(cur[q], hb[q, c], rs[q], zs[q],
                                               rw[q], zw[q], wd[q])
            cur = np.where(h, np.minimum(cur, ha[:, c]), cur)
            alive &= ~(h & (cur <= -1.0))
        q = np.nonzero(alive)[0]
        if len(q):
            acc[q] = acc[q] + self.stretch(cur[q], np.full(len(q), -1.0),
                                           rs[q], zs[q], rw[q], zw[q], wd[q])
        return acc

    def stretch(self, c1, c2, rs, zs, rw, zw, wd):
        """int cs/d2 dphi over cos(phi) from c1 down to c2, in u =
        asinh(phi/wd): panels of at most DU, 8 points each."""
        out = np.zeros(len(c1))
        u1 = _ash(np.arccos(c1) / wd)
        u2 = _ash(np.arccos(c2) / wd)
        ok = u2 > u1
        npan = np.where(ok, np.maximum(1, np.ceil((u2 - u1) / DU)), 0
                        ).astype(int)
        for np_ in np.unique(npan[ok]):
            s = np.nonzero(npan == np_)[0]
            a, hh = u1[s], (u2[s] - u1[s]) / np_
            r, w, zv, rws = wd[s], np.zeros(len(s)), zs[s] - zw[s], rw[s]
            for jp in range(1, np_ + 1):
                for jg in range(8):
                    u = a + hh * (jp - 0.5 + 0.5 * XG[jg])
                    eu = np.exp(u)
                    phi = 0.5 * r * (eu - 1.0 / eu)
                    vx = rs[s] * np.cos(phi) - rws
                    vy = rs[s] * np.sin(phi)
                    d2 = vx * vx + vy * vy + zv * zv
                    cs = np.abs(vx * self.xn + zv * self.zn) / np.sqrt(d2)
                    w = w + 0.5 * hh * WG[jg] * cs / d2 * 0.5 * r * (
                        eu + 1.0 / eu)
            out[s] = w
        return out


def _ash(x):
    return np.log(x + np.sqrt(x * x + 1.0))


def _cfun(t, al, be, d1, rs, rw):
    return ((al + be * t) ** 2 - (1.0 - t) ** 2 * rs * rs - t * t * rw * rw
            ) / (d1 * t * (1.0 - t))


def _hidden(rs, zs, rw, dz, r1, z1, r2, z2):
    """(ca, cb): the stretch of cos(phi) hidden by the segments (r1, z1)
    to (r2, z2) on the lines from the rings (rs, zs) to the wall points
    (rw, zs + dz); cb <= ca where none."""
    n = len(rs)
    ca, cb = np.ones(n), np.zeros(n)
    dze = z2 - z1
    d1 = 2.0 * rs * rw
    tilt = np.abs(dz) > 1.0e-12
    slope = np.abs(dze) > 1.0e-12
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        # plane annuli crossed at one t
        a = np.nonzero(tilt & ~slope)[0]
        u1 = (z1[a] - zs[a]) / dz[a]
        a, u1 = a[(u1 > TEPS) & (u1 < TEND)], u1[(u1 > TEPS) & (u1 < TEND)]
        q = (1.0 - u1) ** 2 * rs[a] * rs[a] + u1 * u1 * rw[a] * rw[a]
        c = d1[a] * u1 * (1.0 - u1)
        lo = (np.minimum(r1[a], r2[a]) ** 2 - q) / c
        hi = (np.maximum(r1[a], r2[a]) ** 2 - q) / c
        ca[a], cb[a] = _clip(lo, hi)
        # sloped segments: tl .. tu of the line within their heights
        b = np.nonzero(tilt & slope)[0]
        u1 = (z1[b] - zs[b]) / dz[b]
        u2 = (z2[b] - zs[b]) / dz[b]
        tl = np.maximum(TEPS, np.minimum(u1, u2))
        tu = np.minimum(TEND, np.maximum(u1, u2))
        k = tu > tl
        b, tl, tu = b[k], tl[k], tu[k]
        be = (r2[b] - r1[b]) / dze[b] * dz[b]
        al = r1[b] + (r2[b] - r1[b]) / dze[b] * (zs[b] - z1[b])
        # horizontal lines: the segment crossed at their height
        h = np.nonzero(~tilt & slope & (zs >= np.minimum(z1, z2)) &
                       (zs <= np.maximum(z1, z2)))[0]
        b = np.concatenate((b, h))
        tl = np.concatenate((tl, np.full(len(h), TEPS)))
        tu = np.concatenate((tu, np.full(len(h), TEND)))
        be = np.concatenate((be, np.zeros(len(h))))
        al = np.concatenate((al, r1[h] + (r2[h] - r1[h]) / dze[h] *
                             (zs[h] - z1[h])))
        s, w, d = rs[b], rw[b], d1[b]
        n0 = al * al - s * s
        n1 = 2.0 * al * be + 2.0 * s * s
        n2 = be * be - s * s - w * w
        a2 = n2 * d + n1 * d
        a1 = 2.0 * n0 * d
        a0 = -n0 * d
        c1 = _cfun(tl, al, be, d, s, w)
        c2 = _cfun(tu, al, be, d, s, w)
        lo, hi = np.minimum(c1, c2), np.maximum(c1, c2)
        quad = np.abs(a2) > 1.0e-30 * (np.abs(a1) + np.abs(a0) + 1.0e-300)
        disc = a1 * a1 - 4.0 * a2 * a0
        two = quad & (disc >= 0.0)
        q = -0.5 * (a1 + np.copysign(np.sqrt(np.where(two, disc, 0.0)), a1))
        r1_ = q / a2
        r2_ = np.where(q == 0.0, r1_, a0 / q)
        lin = ~quad & (a1 != 0.0)
        r3 = -a0 / a1
        for root, use in ((r1_, two), (r2_, two), (r3, lin)):
            inside = use & (root > tl) & (root < tu)
            cr = _cfun(np.where(inside, root, tl), al, be, d, s, w)
            lo = np.where(inside, np.minimum(lo, cr), lo)
            hi = np.where(inside, np.maximum(hi, cr), hi)
        ca[b], cb[b] = _clip(lo, hi)
    return ca, cb


def _clip(lo, hi):
    none = (hi < -1.0) | (lo > 1.0)
    return (np.where(none, 1.0, np.maximum(-1.0, lo)),
            np.where(none, 0.0, np.minimum(1.0, hi)))
