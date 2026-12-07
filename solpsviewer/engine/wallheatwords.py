"""The wall heat of the run (b2plot wall_heat): the loads of the B2.5
wall elements (the plasma energy flux of their faces, the radiation of
the cells and of param.dg, the net neutral load of EIRENE), their plate
temperatures for the options (engine.plate, the tiles of engine.tiles),
the IR radiance of a grey body in a band, the text file of the options
and the element data (wthget writes it, wthset reads it back) and the
wall labels wth*."""

import math

import numpy as np

from . import plate, tiles
from .plate import EMIS, NPM, TBACK, PlateError
from .run import C, KBOLT, PI
from .stack import StackError
from .wall import face_flux, model_values, push, wall, wword
from .wallheat import elements
from .wallrad import load as radload, sources, wallrad

NTOR, NHIST = 64, 21            # positions along a tile, times
TITLE = "b2plot wall heat 1"
GX = (-0.960289856497536, -0.796666477413627, -0.525532409916329,
      -0.183434642495650, 0.183434642495650, 0.525532409916329,
      0.796666477413627, 0.960289856497536)
GW = (0.101228536290376, 0.222381034453374, 0.313706645877887,
      0.362683783378362, 0.362683783378362, 0.313706645877887,
      0.222381034453374, 0.101228536290376)


def _seq(x):
    x = np.ravel(x)
    return float(np.cumsum(x)[-1]) if len(x) else 0.0


def planck(t, l1, l2):
    """The radiance (W m^-2 sr^-1) of a black body at t (K) between the
    wavelengths l1 and l2 (micrometres): 16 panels of 8-point Gauss."""
    t = np.asarray(t, float)
    s = np.zeros(t.shape)
    if l2 <= l1 or l1 <= 0.0:
        return s
    a, b = l1 * 1.0e-6, l2 * 1.0e-6
    h = (b - a) / 16.0
    with np.errstate(all="ignore"):
        for ip in range(1, 17):
            for x, w in zip(GX, GW):
                lam = a + h * (float(ip) - 0.5 + 0.5 * x)
                arg = plate.H_PLANCK * C / (lam * KBOLT * t)
                l2_ = lam * lam
                v = 0.5 * h * w * 2.0 * plate.H_PLANCK * (C * C) / \
                    (l2_ * l2_ * lam) / (np.exp(arg) - 1.0)
                s = np.where(arg < 700.0, s + v, s)
    return np.where(t > 0.0, s, 0.0)


# -------------------------------------------------------------- loads
def loads(m):
    """The loads of the elements (W/m^2: plasma, radiation, neutrals,
    total), the electron part of the plasma one and the summary powers
    (W), once."""
    r = m.run
    h = elements(r)
    if h.load is not None:
        return h
    n = h.n
    ld = np.zeros((n, 4))
    ld[:, 1] = wallrad(m)[:n]
    s = np.zeros(7)
    s[0] = _seq(sources(r).total(0))
    extra = radload(r).extra
    if extra is not None:
        s[5] = 1.0e6 * extra[0]
    s[0] = s[0] + s[5]
    ld[:, 0] = model_values(r)["wall_heatflux"][:n]
    h.qe = face_flux(r, r.fhe)[:n, 0]
    from .ewall import ewall
    ew = ewall(r)
    if ew is not None:
        for key, sign in (("ewldt", 1.0), ("ewldrp", -1.0)):
            v, console = ew.field(key, 0)
            m.console.extend(console)
            if v.shape[1] > 0:
                ld[:, 2] = v[:n, 0] if sign > 0 else ld[:, 2] - v[:n, 0]
    ld[:, 3] = ld[:, 0] + ld[:, 1] + ld[:, 2]
    a = _area(r)
    s[1] = _seq(ld[:, 1] * a)
    s[2] = _seq(ld[:, 0] * a)
    s[3] = _seq(ld[:, 2] * a)
    s[4] = _core_power(r)
    h.load, h.sum = ld, s
    return h


def _area(r):
    w = wall(r)
    n = w.nbnd
    r1, z1, r2, z2 = w.r1[:n], w.z1[:n], w.r2[:n], w.z2[:n]
    return PI * (r1 + r2) * np.sqrt((r2 - r1) ** 2 + (z2 - z1) ** 2)


def _core_power(r):
    """The energy flux into the grid through the faces between a core
    cell and a guard cell."""
    me = r.mesh
    c1, c2 = me.fcCv[:, 0], me.fcCv[:, 1]
    reg = np.zeros(me.nCv + 1, int)
    reg[1:] = me.cvReg[:me.nCv]
    both = (c1 >= 1) & (c2 >= 1)
    into = both & (c1 > me.nCi) & (c2 <= me.nCi) & (reg[c2] == 1)
    out = both & (c2 > me.nCi) & (c1 <= me.nCi) & (reg[c1] == 1)
    p = 0.0
    for k in np.nonzero(into | out)[0]:
        p = p + r.fht[k, 0] + r.fht[k, 1] if into[k] else \
            p - r.fht[k, 0] - r.fht[k, 1]
    return p


# ----------------------------------------------------------- solve
def _field_at(r, h, e):
    """The normal of element e into the plasma and the field at its face
    (R, phi anticlockwise seen from above, Z)."""
    w = wall(r)
    el = math.sqrt((w.r2[e] - w.r1[e]) ** 2 + (w.z2[e] - w.z1[e]) ** 2)
    rn = (w.z2[e] - w.z1[e]) / max(el, 1.0e-300)
    zn = -(w.r2[e] - w.r1[e]) / max(el, 1.0e-300)
    f = h.face[e] - 1
    if f < 0:
        return rn, zn, 0.0, 0.0, 1.0
    me = r.mesh
    c = min(me.fcCv[f, 0], me.fcCv[f, 1]) - 1
    rr = me.cvX[c] - 0.5 * (w.r1[e] + w.r2[e])
    zz = me.cvY[c] - 0.5 * (w.z1[e] + w.z2[e])
    if rr * rn + zz * zn < 0.0:
        rn, zn = -rn, -zn
    eb = r.geo.fcEb[f]
    return rn, zn, eb[0], eb[1], -eb[2]


def _torl(r, e):
    w = wall(r)
    isymm = r.mesh._file.scalar("isymm") or 0
    if isymm == 0:
        return r.b2mn.get_real("b2agmt_1d_width", 1.0)
    if isymm in (1, 2):
        return PI * (w.r1[e] + w.r2[e])
    return PI * (w.z1[e] + w.z2[e])


class Results:
    def __init__(self, n):
        z = np.zeros
        self.tsurf, self.tmean, self.ir, self.irmean = z(n), z(n), z(n), \
            z(n)
        self.ttor, self.irtor = z((n, NTOR)), z((n, NTOR))
        self.hist, self.parts = z((n, NHIST)), z((n, 4))
        self.dir, self.upeak, self.emis = np.ones(n), z(n), z(n)
        self.msgs = [[] for _ in range(n)]


def _steady_msgs(name, e, ok, res, cap, unit):
    out = []
    if not ok:
        out.append(" %s: element %5d not converged (%sresidual %12.4E "
                   "%s)\n" % (name, e + 1, "flux " if unit == "W/m^2" else
                              "", res, unit))
    if cap:
        out.append(" %s: element %5d above the vaporisation temperature "
                   "(capped)\n" % (name, e + 1))
    return out


def _times(o):
    """The history intervals: (ta, dt) of each, dt the same."""
    dt = (o["hold"] + o["cool"]) / float(NHIST - 1)
    return [(float(kh - 2) * dt, dt) for kh in range(2, NHIST + 1)]


def _held(o, ta, dt, step, capture):
    """One history interval from ta: the load until hold, none after;
    capture the state at the end of the load if shown."""
    tb = ta + dt
    t1 = min(tb, max(ta, o["hold"]))
    if t1 > ta:
        step(True, t1 - ta)
        if t1 == o["hold"] and o["show"] == 0:
            capture()
    if tb > t1:
        step(False, tb - t1)


def solve(m):
    """The temperatures of the elements for the options (once until the
    settings change)."""
    r = m.run
    h = loads(m)
    if h.result is not None:
        return h
    o = h.opts
    n = h.n
    res = Results(n)
    nan = np.nan
    pm = h.params(r) if np.any(h.cls == 1) else np.zeros((n, NPM))
    q = h.load[:, 3]
    for e in np.nonzero(h.cls != 1)[0]:
        for a in (res.tsurf, res.tmean, res.ir, res.irmean, res.upeak,
                  res.emis):
            a[e] = nan
        res.ttor[e] = res.irtor[e] = res.hist[e] = nan
        res.parts[e, 1] = q[e]
    comp = h.cls == 1
    res.emis[comp] = pm[comp, EMIS]
    t0 = np.where(o["tstart"] > 0.0, o["tstart"], pm[:, TBACK])
    try:
        _solve1d(o, h, pm, q, t0, res, np.nonzero(comp & (h.sectors <= 0))[0])
        _solve_tiles(r, o, h, pm, t0, res,
                     np.nonzero(comp & (h.sectors > 0))[0])
    except PlateError as err:
        raise StackError(str(err))
    em = res.emis
    with np.errstate(invalid="ignore"):
        ir = em * planck(res.tsurf, o["lam1"], o["lam2"])
        irtor = em[:, None] * planck(res.ttor, o["lam1"], o["lam2"])
    res.ir[comp] = ir[comp]
    res.irtor[comp] = irtor[comp]
    one = comp & (h.sectors <= 0)
    res.irmean[one] = res.ir[one]
    for lines in res.msgs:
        m.console.extend(lines)
    h.result = res
    return h


def _solve1d(o, h, pm, q, t0, res, idx):
    """The depth profiles of the elements idx, all at once."""
    if len(idx) == 0:
        return
    p, x, qq = pm[idx], h.x[idx], q[idx]
    tp = np.zeros(x.shape)

    def capture():
        t = tp[:, 0]
        res.tsurf[idx] = res.tmean[idx] = t
        res.ttor[idx] = t[:, None]
    if o["mode"] == 0:
        tp, ok, rn, cap = plate.steady_all(p, x, qq)
        for k, e in enumerate(idx):
            res.msgs[e] += _steady_msgs("heatdiff1D_steady", e, ok[k], rn[k],
                                        cap[k], "W/m^2")
        res.hist[idx] = tp[:, :1]
    else:
        tp = np.tile(t0[idx][:, None], (1, x.shape[1]))
        res.hist[idx, 0] = t0[idx]
        if o["hold"] <= 0.0:
            capture()
        for kh, (ta, dt) in enumerate(_times(o), 1):
            def step(on, d):
                tp[:] = plate.transient_all(p, x, qq if on else
                                            np.zeros(len(qq)), d, tp)
            _held(o, ta, dt, step, capture)
            res.hist[idx, kh] = tp[:, 0]
    if o["mode"] == 0 or o["show"] != 0 or o["cool"] <= 0.0:
        capture()
    res.parts[idx, 1] = qq
    res.upeak[idx] = 0.5


def _solve_tiles(r, o, h, pm, t0, res, idx):
    """The tiles of the elements idx: the loads of each split over its
    tile, conduction in two dimensions, all at once."""
    if len(idx) == 0:
        return
    nz = h.x.shape[1]
    nx = tiles.nodes(nz)
    nt = len(idx)
    xg, qt = np.zeros((nt, nx)), np.zeros((nt, nx))
    ql, qr = np.zeros((nt, nz)), np.zeros((nt, nz))
    tp, cosd = np.zeros(nt), np.zeros(nt)
    for k, e in enumerate(idx):
        rn, zn, br, bz, bphi = _field_at(r, h, e)
        nsamp = o["nsamp"] if (o["gyro"] != 0 and h.zi[e] > 0.0 and
                               h.ti[e] > 0.0) else 0
        ld = h.load[e]
        xg[k], qt[k], ql[k], qr[k], pw, nfall, info, tp[k] = tiles.loads(
            h.sectors[e], h.tilt[e], h.gap[e], h.x[e], _torl(r, e), rn, zn,
            br, bz, bphi, h.qe[e], ld[0] - h.qe[e], ld[1] + ld[2], h.ti[e],
            h.am[e], h.zi[e], nsamp, nx)
        res.parts[e, :4] = pw[:4] / tp[k]
        bn = br * rn + bz * zn
        res.dir[e] = math.copysign(1.0, -math.copysign(1.0, bn) * bphi)
        cosd[k] = math.cos(h.tilt[e] * PI / 180.0)
    p, zg = pm[idx], h.x[idx]
    state = [np.zeros((nt, nx, nz))]

    def capture():
        for k, e in enumerate(idx):
            _tile_results(res, e, state[0][k], xg[k], tp[k], cosd[k],
                          res.emis[e], o)
    if o["mode"] == 0:
        state[0], info = tiles.steady_all(p, xg, zg, qt, ql, qr)
        for k, e in enumerate(idx):
            ok, rnorm, cap, start = info[k]
            res.msgs[e] += _steady_msgs("heatdiff1D_steady", e, *start,
                                        "W/m^2")
            res.msgs[e] += _steady_msgs("tile2d_steady", e, ok, rnorm, cap,
                                        "W/m")
        res.hist[idx] = np.max(state[0][:, :, 0], axis=1)[:, None]
    else:
        state[0] = np.tile(t0[idx][:, None, None], (1, nx, nz))
        res.hist[idx, 0] = t0[idx]
        if o["hold"] <= 0.0:
            capture()
        zx, zz = np.zeros((nt, nx)), np.zeros((nt, nz))
        for kh, (ta, dt) in enumerate(_times(o), 1):
            def step(on, d):
                state[0], cap = tiles.transient_all(
                    p, xg, zg, *((qt, ql, qr) if on else (zx, zz, zz)), d,
                    state[0])
                for k in np.nonzero(cap)[0]:
                    res.msgs[idx[k]].append(
                        " tile2d_transient: element %5d above the "
                        "vaporisation temperature (capped)\n" % (idx[k] + 1))
            _held(o, ta, dt, step, capture)
            res.hist[idx, kh] = np.max(state[0][:, :, 0], axis=1)
    if o["mode"] == 0 or o["show"] != 0 or o["cool"] <= 0.0:
        capture()


def _tile_results(res, e, t2, xg, tp, cosd, em, o):
    """The hottest point of the top, the means of the temperature and of
    the IR radiance over the top, the period sampled at NTOR positions
    (the top along it, the gap: the leading corner of the next tile)."""
    top = t2[:, 0]
    nx = len(xg)
    ip = int(np.argmax(top))
    res.tsurf[e] = top[ip]
    w = plate.widths(xg)
    sw = _seq(w)
    res.tmean[e] = _seq(w * top) / sw
    res.irmean[e] = _seq(w * em * planck(top, o["lam1"], o["lam2"])) / sw
    res.upeak[e] = xg[ip] * cosd / tp
    for k in range(1, NTOR + 1):
        u = (float(k) - 0.5) / float(NTOR)
        xx = u * tp / cosd
        if xx > xg[nx - 1]:
            res.ttor[e, k - 1] = top[0]
            continue
        hit = np.nonzero(xg[1:] >= xx)[0]
        i = int(hit[0]) if len(hit) else nx - 2
        ff = (xx - xg[i]) / max(xg[i + 1] - xg[i], 1.0e-300)
        res.ttor[e, k - 1] = top[i] + ff * (top[i + 1] - top[i])


# ------------------------------------------------------ the text file
def _e(x, w, d):
    return "%*.*E" % (w, d, x)


def write(m, path):
    """The options and the element data in the file path, after a
    computation the summary powers, with temperatures the peak."""
    r = m.run
    h = elements(r)
    o = h.opts
    if h.load is not None:
        a = _area(r)
        h.sum[6] = _seq(np.where(h.cls == 1, h.load[:, 3] * a, 0.0))
    rows = [TITLE, "mode show hold tstart cool lambda1 lambda2 gyro nsamp",
            "%3d%3d%s%3d%9d" % (o["mode"], o["show"], "".join(
                _e(o[k], 16, 8) for k in ("hold", "tstart", "cool", "lam1",
                                          "lam2")), o["gyro"], o["nsamp"]),
            "elements%8d" % h.n,
            "i surface type class material thickness tback conductance "
            "inertial sectors tilt gap"]
    for e in range(h.n):
        rows.append("%6d%6d%4d%3d %-6s%s%s%s%3d%7d%s%s" % (
            e + 1, h.srf[e], h.kind[e], h.cls[e],
            (h.bulk[e] or "none")[:6], _e(h.thickness[e], 16, 8),
            _e(h.tback[e], 16, 8), _e(h.conductance[e], 16, 8),
            1 if h.inertial[e] else 0, h.sectors[e], _e(h.tilt[e], 16, 8),
            _e(h.gap[e], 16, 8)))
    if h.load is not None:
        rows.append("summary radiation_emitted radiation_wall plasma_wall "
                    "neutrals_wall core_input param_dg computed_walls")
        rows.append("".join(_e(v, 18, 10) for v in h.sum))
    if h.result is not None:
        comp = np.nonzero(h.cls == 1)[0]
        ip, tpk, up = 0, 0.0, 0.0
        if len(comp):
            k = comp[int(np.argmax(h.result.tsurf[comp]))]
            ip, tpk, up = k + 1, h.result.tsurf[k], h.result.upeak[k]
        rows.append("peak temperature element position")
        rows.append("%s%8d%s" % (_e(tpk, 18, 10), ip, _e(up, 18, 10)))
    with open(path, "w") as f:
        f.write("\n".join(rows) + "\n")


def read(m, path):
    """The options and the element data from the file path (as write
    writes it); the temperatures are made again."""
    r = m.run
    h = elements(r)
    try:
        with open(path) as f:
            lines = f.read().splitlines()
    except OSError:
        m.console.append(" wall heat: cannot read %s\n" % path)
        return
    w = lines[2].split() if len(lines) > 2 else []
    try:
        vals = [t(v.replace("d", "e").replace("D", "E")) for t, v in zip(
            (int, int, float, float, float, float, float, int, int), w)]
    except ValueError:
        vals = []
    if len(vals) < 9:
        raise StackError("wall heat: faulty options line")
    h.opts = dict(zip(("mode", "show", "hold", "tstart", "cool", "lam1",
                       "lam2", "gyro", "nsamp"), vals))
    try:
        nfile = int(lines[3][8:].split()[0])
    except (ValueError, IndexError):
        nfile = -1
    if nfile != h.n:
        raise StackError("wall heat: wrong number of elements")
    changed = False
    for line in lines[5:5 + h.n]:
        w = line.split()
        try:
            e = int(w[0]) - 1
            mat = w[4][:6]
            th, tb, hc = (float(v) for v in w[5:8])
            inr, sec = int(w[8]), int(w[9])
            ti, gp = float(w[10]), float(w[11])
        except (ValueError, IndexError):
            e = -1
        if not 0 <= e < h.n:
            raise StackError("wall heat: faulty element line")
        mat = "" if mat == "none" else mat
        changed = changed or mat != h.bulk[e]
        h.bulk[e] = h.surface[e] = mat
        h.thickness[e], h.tback[e], h.conductance[e] = th, tb, hc
        h.inertial[e] = inr != 0
        h.sectors[e], h.tilt[e], h.gap[e] = sec, ti, gp
        h.cls[e] = 1 if mat else 0
    h.materials(r)
    if changed:
        m.console.append(" wall heat: material data read again\n")
    h.result = None


@wword("wthget")
def _wthget(m):
    m.need(strings=1)
    write(m, m.strings.pop().rstrip())


@wword("wthset")
def _wthset(m):
    m.need(strings=1)
    read(m, m.strings.pop().rstrip())


# ------------------------------------------------------------ labels
_LABELS = {
    "wthload": ("Heat load of the wall elements (W.m^{-2})",
                lambda h: h.load[:, 3]),
    "wthlpl": ("Plasma heat load (W.m^{-2})", lambda h: h.load[:, 0]),
    "wthlrad": ("Radiation heat load (W.m^{-2})", lambda h: h.load[:, 1]),
    "wthlneu": ("Neutrals heat load (W.m^{-2})", lambda h: h.load[:, 2]),
    "wthclass": ("Wall heat class of the element",
                 lambda h: h.cls.astype(float)),
    "wthsurf": ("Surface temperature, hottest point (K)",
                lambda h: h.result.tsurf),
    "wthmean": ("Surface temperature, mean over the tile (K)",
                lambda h: h.result.tmean),
    "wthir": ("IR radiance, hottest point (W.m^{-2}.sr^{-1})",
              lambda h: h.result.ir),
    "wthirmn": ("IR radiance, mean over the tile (W.m^{-2}.sr^{-1})",
                lambda h: h.result.irmean),
    "wthdir": ("Toroidal direction of the tiles", lambda h: h.result.dir),
    "wthupk": ("Position of the hottest point along the tile",
               lambda h: h.result.upeak),
    "wthsect": ("Tile sectors", lambda h: h.sectors.astype(float)),
    "wthtor": ("Surface temperature along the tile (K)",
               lambda h: h.result.ttor),
    "wthirtor": ("IR radiance along the tile (W.m^{-2}.sr^{-1})",
                 lambda h: h.result.irtor),
    "wthhist": ("Hottest surface temperature in time (K)",
                lambda h: h.result.hist),
    "wthparts": ("Heat loads of the tile parts (W.m^{-2})",
                 lambda h: h.result.parts),
    "wthemis": ("Emissivity of the surface", lambda h: h.result.emis)}
_LOADS_ONLY = ("wthload", "wthlpl", "wthlrad", "wthlneu", "wthclass")


def _texts(key, h):
    o = h.opts
    if key in ("wthtor", "wthirtor"):
        return ["%6.4f" % ((float(k) - 0.5) / float(NTOR))
                for k in range(1, NTOR + 1)]
    if key == "wthhist":
        span = o["hold"] + o["cool"] if o["mode"] != 0 else 0.0
        return ["%10.3E" % (float(k - 1) * span / float(NHIST - 1))
                for k in range(1, NHIST + 1)]
    if key == "wthparts":
        return [" leading side", " top", " trailing side",
                " floor of the gap"]
    return [" "]


def _label(key):
    desc, get = _LABELS[key]

    def f(m):
        h = loads(m) if key in _LOADS_ONLY else solve(m)
        push(m, get(h), _texts(key, h), desc)
    return f


for _k in _LABELS:
    wword(_k)(_label(_k))
