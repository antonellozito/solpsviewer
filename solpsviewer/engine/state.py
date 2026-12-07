"""The quantities b2pl.exe derives from the plasma state at its start,
before the first request: total densities, energy fluxes, divergences of
the face fluxes, balances, pressures, Z_eff, the Coulomb logarithm, the
parallel electron velocity and the cell-centred fluxes and velocities.
Each is a function of the run, registered by name and computed on first
use, in double precision and in B2.5's order of operations."""

import math

import numpy as np

from .. import kernels
from ..mesh.metric import div, intcell, intface
from .arith import fma

QUANTITIES = {}


def quantity(*names):
    def deco(f):
        for n in names:
            QUANTITIES[n] = f
        return f
    return deco


def _consts():
    from . import run
    return run


def _faces(m):
    return m.fcCv[:, 0] - 1, m.fcCv[:, 1] - 1


# --------------------------------------------------------------- rates
@quantity("rates")
def _rates(r):
    from .run import Rates, rates_file
    path = rates_file(r.folder)
    if path is None:
        raise ValueError("no b2frates")
    return Rates(path)


@quantity("rt")
def _rt(r):
    """b2spel then b2sqel: charge, squared charge, potential and
    ionisation energies at the plasma state; the radiation rates."""
    return electron_rates(r, r.ne, ("za", "z2", "pt", "pi", "qa", "qr", "rd",
                                    "br"))


def electron_rates(r, ne, names):
    """b2spel then b2sqel at the plasma Te and the electron densities ne
    for the tables names: rsa, rra (ionisation, recombination, m3/s),
    rqa, rqr, rrd, rbr (W m3), rza, rz2, rpt, rpi."""
    c = _consts()
    fit = r.rates.fit(r.te, ne, names)
    w = np.log(r.te / c.EV)[:, None]
    out = {}
    def line(k):
        return fma(fit[k][1], w, fit[k][0])
    if "za" in names:
        out["rza"] = np.maximum(r.zamin, np.minimum(r.zamax, line("za")))
    if "z2" in names:
        out["rz2"] = np.maximum(r.zamin ** 2, np.minimum(r.zamax ** 2,
                                                         line("z2")))
    for k in ("pt", "pi"):
        if k in names:
            out["r" + k] = line(k)
    for k, phm in (("sa", "b2sqel_phm0"), ("ra", "b2sqel_phm1")):
        if k in names:
            out["r" + k] = r.b2mn.get_real(phm, 1.0) * _expu(line(k))
    phm2 = r.b2mn.get_real("b2sqel_phm2", 1.0)
    for k in ("qa", "qr", "rd", "br"):
        if k in names:
            out["r" + k] = phm2 * c.EV * _expu(line(k))
    art = r.b2mn.get_real("b2sqel_artificial_radiation", 0.0)
    if art != 0.0:
        art = abs(art)
        t = np.maximum(0.000001, r.te / (15.0 * c.EV))
        extra = art * 2.0e-31 / (t ** 1.5 + 1.0 / t ** 3)
        im = r.ismain()
        for k in ("rqa", "rrd"):
            if k in out:
                out[k][:, im] = out[k][:, im] + extra
    return out


def _expu(t):
    c = _consts()
    return np.maximum(np.exp(np.maximum(t, c.CUTLL)) - c.CUTLO, 0.0)


for _k in ("rza", "rz2", "rpt", "rpi"):
    QUANTITIES[_k] = (lambda k: lambda r: r.rt[k])(_k)
QUANTITIES["rtw_rqa"] = lambda r: r.rt["rqa"]
QUANTITIES["rtw_rqr"] = lambda r: r.rt["rqr"]
QUANTITIES["rtw_rrd"] = lambda r: r.rt["rrd"]
QUANTITIES["rtw_rbr"] = lambda r: r.rt["rbr"]


# ------------------------------------------------- residuals (b2ftrack)
def _tracked(name):
    def f(r):
        from .run import track
        t = r.__dict__.get("_track")
        if t is None:
            t = r.__dict__["_track"] = track(r.folder)
        a = t.get(name)
        if a is None:
            if name.startswith("cor"):
                return np.zeros((r.mesh.nCv, r.ns) if name in
                                ("corpa", "corua") else r.mesh.nCv)
            return r.plasma.get(name)
        n = r.mesh.nCv
        return a.reshape(-1, n).T if a.size > n else a
    return f


for _k in ("resco", "corpa", "resmo", "corua", "resmt", "corut", "reshe",
           "corte", "reshi", "corti", "respo", "corpo"):
    QUANTITIES[_k] = _tracked(_k)


@quantity("cortn", "corkt", "corzt")
def _never_read(r):
    return np.zeros(r.mesh.nCv)


@quantity("b2stbm_sch", "b2stbm_shn", "facdrift", "fac_ExB", "fac_vis",
          "hcn0")
def _not_read(r):
    """Cell arrays of the state b2pl.exe never reads (zero)."""
    return np.zeros(r.mesh.nCv)


@quantity("sne")
def _not_read_2(r):
    return np.zeros((r.mesh.nCv, 2))


@quantity("sch")
def _not_read_4(r):
    return np.zeros((r.mesh.nCv, 4))


@quantity("wedia", "fnn", "fnn_32", "fnn_52")
def _not_read_face(r):
    return np.zeros((r.mesh.nFc, 2))


@quantity("fhet", "fhit")
def _no_face_flux(r):
    return np.zeros((r.mesh.nFc, 2))


# --------------------------------------------------------- densities
@quantity("ni")
def _ni(r):
    """b2xpni: all heavy particles, and the charged ones."""
    ni = np.zeros((r.mesh.nCv, 2))
    for s in range(r.ns):
        ni[:, 0] = ni[:, 0] + r.na[:, s]
        if not r.neutral[s]:
            ni[:, 1] = ni[:, 1] + r.na[:, s]
    return ni


@quantity("ne2")
def _ne2(r):
    """b2xpne with the squared charges."""
    out = np.zeros(r.mesh.nCv)
    for s in range(r.ns):
        out = out + r.rz2[:, s] * r.na[:, s]
    return out + 0.0


@quantity("nh", "nn")
def _nh(r):
    """b2xpnn: the hydrogenic neutral density of the fluid species (the
    EIRENE atoms are added to nh by the EIRENE part)."""
    out = np.zeros(r.mesh.nCv)
    for s in range(r.ns):
        if r.neutral[s] and np.rint(r.zn[s]) == 1:
            out = out + r.na[:, s]
    return out


# ---------------------------------------------------- energy fluxes
@quantity("fhj")
def _fhj(r):
    """b2xpen: the current energy flux on the faces."""
    a, b = _faces(r.mesh)
    return -0.5 * r.fch * (r.po[a] + r.po[b])[:, None]


@quantity("fhp")
def _fhp(r):
    """b2xpen: the potential energy flux on the faces (b2pl.exe keeps
    neither b2fplasma's fhp nor b2xpen's total energy flux)."""
    c = _consts()
    a, b = _faces(r.mesh)
    return 0.5 * r.fna * (r.rpt[a] + r.rpt[b])[:, None, :] * c.EV


def _divs(name):
    def f(r):
        flux = getattr(r, name)
        if flux.ndim == 2:
            return div(r.mesh, flux)
        return np.stack([div(r.mesh, flux[:, :, s])
                         for s in range(flux.shape[2])], axis=1)
    return f


for _k in ("fna", "fmo", "fhm", "fhp", "fhet", "fhit", "fhe", "fhi", "fch",
           "fhj", "fhn", "fkt", "fzt"):
    QUANTITIES["div_" + _k] = _divs(_k)


# ---------------------------------------------------------- balances
@quantity("energy_balance")
def _energy_balance(r):
    out = -r.div_fhet - r.div_fhit - r.div_fhj - r.div_fhn - r.div_fkt
    for s in range(r.ns):
        out = out - r.div_fhm[:, s] * (1.0 - r.BoRiS) - r.div_fhp[:, s]
    return out


@quantity("energy_balance2")
def _energy_balance2(r):
    """The energy sources of the interior cells (zero in the guard
    cells), from the source records as read."""
    from .recompute import as_read
    r = as_read(r)
    c = _consts()
    ni = r.mesh.nCi
    k = slice(0, ni)
    po = r.po[k]
    z = np.zeros(ni)
    out = (+r.b2stbc_she[k] + r.b2stbc_shi[k] + r.b2stbc_shn[k]
           + r.b2stbc_skt[k] + r.b2stbc_sch[k] * po
           + r.b2stbr_she[k] + r.b2stbr_shi[k] + r.b2stbr_shn[k]
           + r.b2stbr_skt[k] + r.b2stbr_sch[k] * po
           + r.b2stbm_she[k] + r.b2stbm_shi[k] + r.b2stbm_sch[k] * po
           + z + z + z * po)
    f = 1.0 - r.BoRiS
    ua, kin = r.ua[k], r.kinrgy[k]
    rcxna, rcxmo = r.rcxna[k], r.rcxmo[k]
    rsana, rsamo = r.rsana[k], r.rsamo[k]
    rrana, rramo = r.rrana[k], r.rramo[k]
    rpi = r.rpi[k]
    ns = r.ns
    for s in range(ns):
        out = (out - r.rqahe[k, s]
               + r.b2stbc_smo[k, s] * ua[:, s] * f
               - r.b2stbc_sna[k, s] * kin[:, s] * f
               + r.b2stbr_smo[k, s] * ua[:, s] * f
               - r.b2stbr_sna[k, s] * kin[:, s] * f
               + r.b2stbm_smo[k, s] * ua[:, s] * f
               - r.b2stbm_sna[k, s] * kin[:, s] * f
               + z * ua[:, s] * f
               - z * kin[:, s] * f)
        if r.neutral[s]:
            out = (out + rcxmo[:, s] * ua[:, s] * f
                   - rcxna[:, s] * kin[:, s] * f)
        else:
            out = (out - rcxmo[:, s] * ua[:, s] * f
                   + rcxna[:, s] * kin[:, s] * f)
    for s in range(ns - 1):
        out = (out + rsana[:, s] * rpi[:, s + 1] * c.EV
               + rsana[:, s] * kin[:, s] * f
               - rsamo[:, s] * ua[:, s] * f
               - rrana[:, s + 1] * kin[:, s] * f
               + rramo[:, s + 1] * ua[:, s] * f)
        if not r.neutral[s + 1]:
            out = (out - rcxna[:, s + 1] * kin[:, s] * f
                   + rcxmo[:, s + 1] * ua[:, s] * f)
    for s in range(1, ns):
        out = (out - rrana[:, s] * rpi[:, s] * c.EV
               + rrana[:, s] * kin[:, s] * f
               - rramo[:, s] * ua[:, s] * f
               - rsana[:, s - 1] * kin[:, s] * f
               + rsamo[:, s - 1] * ua[:, s] * f)
        if r.neutral[s - 1]:
            out = (out + rcxna[:, s - 1] * kin[:, s] * f
                   - rcxmo[:, s - 1] * ua[:, s] * f)
    full = np.zeros(r.mesh.nCv)
    full[k] = out
    return full


@quantity("particle_balance")
def _particle_balance(r):
    from .recompute import as_read
    r = as_read(r)
    ns = r.ns
    out = np.zeros((r.mesh.nCv, ns))
    for s in range(ns):
        pb = (-r.div_fna[:, s] - r.rsana[:, s] - r.rrana[:, s]
              + r.b2stbc_sna[:, s] + r.b2stbr_sna[:, s]
              + r.b2stbm_sna[:, s] + 0.0)
        if r.neutral[s]:
            pb = pb + r.rcxna[:, s]
        else:
            pb = pb - r.rcxna[:, s]
        if s > 0:
            pb = pb + r.rsana[:, s - 1]
            if r.neutral[s - 1]:
                pb = pb + r.rcxna[:, s - 1]
        if s < ns - 1:
            pb = pb + r.rrana[:, s + 1]
            if not r.neutral[s + 1]:
                pb = pb + r.rcxna[:, s + 1]
        out[:, s] = pb
    return out


# ------------------------------------------------- pressures, charge
@quantity("pr")
def _pr(r):
    """b2xppr: static pressure (neutrals at tn)."""
    out = r.ne * r.te
    for s in range(r.ns):
        out = out + r.na[:, s] * (r.tn if r.neutral[s] else r.ti)
    return out


@quantity("pz")
def _pz(r):
    """b2xppz: plasma pressure."""
    out = r.ne * r.te
    for s in range(r.ns):
        if not r.neutral[s]:
            out = out + r.na[:, s] * r.ti
    return out


@quantity("zeff")
def _zeff(r):
    out = np.zeros(r.mesh.nCv)
    for s in range(r.ns):
        out = out + r.rz2[:, s] * r.na[:, s]
    return out / r.ne


@quantity("lnlam")
def _lnlam(r):
    """b2tlnl with the case b2tlnl_ii."""
    return lnlam(r, r.b2mn.get_int("b2tlnl_ii", 0))


def lnlam(r, case):
    """The Coulomb logarithm of b2tlnl: case 0 Braginskii, 1 ion-ion,
    2 electron-electron, 3 electron-ion (Wesson); b2trcl_lambda >= 0
    gives it, < 0 is minus its floor."""
    c = _consts()
    lam = r.b2mn.get_real("b2trcl_lambda", -5.0)
    if lam >= 0.0:
        return np.full(r.mesh.nCv, lam)
    te, ti, ne = r.te, r.ti, r.ne
    x = np.log(ne / 1.0e20) / 2.0
    if case == 0:
        t = np.log10(te / c.EV)
        a = np.log10(ne / 1.0e6)
        lo = fma(3.45, t, fma(-1.15, a, 23.4))
        hi = fma(2.30, t, fma(-1.15, a, 25.3))
        return np.maximum(-lam, np.where(te / c.EV <= 50.0, lo, hi))
    if case == 1:
        return np.maximum(-lam, fma(1.5, np.log(ti / c.EV / 1000.0),
                                    17.3 - x))
    if case == 2:
        return np.maximum(-lam, 14.9 - x + np.log(te / c.EV / 1000.0))
    if case == 3:              # the constant in single precision
        return np.maximum(-lam, float(np.float32(15.2)) - x +
                          np.log(te / c.EV / 1000.0))
    raise ValueError("b2tlnl_ii %d" % case)


@quantity("ue")
def _ue(r):
    """The parallel electron velocity: the parallel current over the
    face areas to the cells, plus the ion parallel flows, over ne."""
    c = _consts()
    m = r.mesh
    wrkf = -(r.fch_p[:, 0] / (m.fcPbs + c.CUTLO)) / c.QE
    out = intcell(m, m.intcellP, wrkf)
    for s in range(r.ns):
        out = out + r.rza[:, s] * r.ua[:, s] * r.na[:, s]
    out = out + 0.0
    return out / r.ne


# ------------------------------------------- cell-centred fluxes
@quantity("naf")
def _naf(r):
    return np.stack([intface(r.mesh, r.na[:, s]) for s in range(r.ns)],
                    axis=1)


def _intflux(r, flux, density):
    """intflux: a face flux (nFc, 2) to the cells, through the face
    density and the face areas."""
    m, g = r.mesh, r.geo
    qf = intface(m, density)
    w = np.zeros((m.nFc, 2))
    for d in (0, 1):
        ok = (m.fcQalf[:, d] != 0.0) & (qf != 0.0)
        w[ok, d] = flux[ok, d] / qf[ok] / (m.fcS[ok] * m.fcQalf[ok, d])
    x = intcell(m, m.intcellP, w[:, 0])
    y = intcell(m, m.intcellR, w[:, 1])
    return (x * density * g.cvHy * g.cvHz, y * density * m.cvHx * g.cvHz)


def _fluxes(name, density):
    def f(r):
        dens = density(r)
        xs, ys = [], []
        for s in range(r.ns):
            x, y = _intflux(r, getattr(r, name)[:, :, s], dens[:, s])
            xs.append(x)
            ys.append(y)
        return np.stack(xs, axis=1), np.stack(ys, axis=1)
    return f


def _p_density(r):
    w = fma(r.ne, r.te, r.ni[:, 0] * r.ti)
    return np.repeat(w[:, None], r.ns, axis=1)


for _n, _d in (("fmo", lambda r: r.na * r.ua), ("fhm", _p_density),
               ("fhp", _p_density)):
    QUANTITIES[_n + "_xy"] = _fluxes(_n, _d)
    QUANTITIES[_n + "x"] = (lambda n: lambda r: getattr(r, n + "_xy")[0])(
        _n)
    QUANTITIES[_n + "y"] = (lambda n: lambda r: getattr(r, n + "_xy")[1])(
        _n)


@quantity("ro")
def _ro(r):
    c = _consts()
    return np.stack([r.am[s] * c.MP * r.na[:, s] for s in range(r.ns)],
                    axis=1)


@quantity("ro_ch")
def _ro_ch(r):
    out = np.zeros(r.mesh.nCv)
    for s in range(r.ns):
        out = out + r.na[:, s] * r.rza[:, s]
    return out


def _velocity(direction):
    def f(r):
        c = _consts()
        m = r.mesh
        w = m.intcellP if direction == 0 else m.intcellR
        out = np.empty((m.nCv, r.ns))
        for s in range(r.ns):
            v = r.fna[:, direction, s] / (m.fcS * m.fcQalf[:, direction] +
                                          c.CUTLO) / r.naf[:, s]
            out[:, s] = intcell(m, w, v)
        return out
    return f


QUANTITIES["up"] = _velocity(0)
QUANTITIES["vv"] = _velocity(1)


@quantity("fnax")
def _fnax(r):
    return _cellflux(r, r.up, r.geo.cvHy)


@quantity("fnay")
def _fnay(r):
    return _cellflux(r, r.vv, r.mesh.cvHx)


def _cellflux(r, v, h):
    out = np.empty_like(v)
    for s in range(r.ns):
        out[:, s] = v[:, s] * r.na[:, s] * h * r.geo.cvHz
    return out


def _to_cells(name, direction):
    def f(r):
        m = r.mesh
        w = m.intcellP if direction == 0 else m.intcellR
        a = getattr(r, name)
        return np.stack([intcell(m, w, a[:, direction, s])
                         for s in range(r.ns)], axis=1)
    return f


for _n, _a in (("cvsa_cl", "cvsa_cl"), ("fllim0fna", "fllim0fna"),
               ("fllim0fhi", "fllim0fhi")):
    QUANTITIES[_n + "_x"] = _to_cells(_a, 0)
    QUANTITIES[_n + "_y"] = _to_cells(_a, 1)


# ------------------------------------------- safety factor and shear
def _safety(me):
    """(r0, z0, q, rave): the centre (the hx-weighted mean position of
    the first closed tube), the safety factor of each closed tube and
    its hx-weighted mean distance from the centre."""
    k = kernels.load("tubes")
    closed = me.cvOnClosedSurface
    x, y, hx, bb = me.cvX, me.cvY, me.cvHx, me.cvBb
    if k is not None:
        return k.safety(nci=me.nCi, ftcvp=me.ftCvP, ftcv=me.ftCv,
                        closed=np.asarray(closed).astype(np.int32), x=x, y=y,
                        hx=hx, b0=bb[:, 0], b3=bb[:, 3])
    nft = me.nFt

    def tube(t):
        a, n = me.ftCvP[t]
        return me.ftCv[a - 1:a - 1 + n] - 1

    first = me.ftCv[me.ftCvP[:, 0] - 1] - 1
    r0 = z0 = t0 = 0.0
    if closed[:me.nCi].any():
        for t in range(nft):
            if t0 != 0.0:
                break
            if closed[first[t]]:
                for c in tube(t):
                    r0 = math.fma(x[c], hx[c], r0)
                    z0 = math.fma(y[c], hx[c], z0)
                    t0 += hx[c]
    if t0 > 0.0:
        r0, z0 = r0 / t0, z0 / t0
    else:
        r0, z0 = x[0], y[0]
    q = np.zeros(nft)
    rave = np.zeros(nft)
    for t in range(nft):
        if not closed[first[t]]:
            continue
        s = t2 = ra = 0.0
        for c in tube(t):
            s = math.fma(bb[c, 3] / bb[c, 0] / x[c], hx[c], s)
            t2 += hx[c]
            dy = y[c] - z0
            ra = math.fma(math.sqrt(math.fma(x[c] - r0, x[c] - r0, dy * dy)),
                          hx[c], ra)
        q[t] = s / 2.0 / math.pi
        rave[t] = ra / t2
    return r0, z0, q, rave


@quantity("tubes")
def _tubes(r):
    """Per flux tube on closed surfaces: the safety factor, the mean
    distance rave from the centre (r0, z0) of the first closed tube, and
    the shear dq/drave from the neighbouring tubes (b2plot's start)."""
    me = r.mesh
    nft = me.nFt
    closed = me.cvOnClosedSurface
    first = me.ftCv[me.ftCvP[:, 0] - 1] - 1
    r0, z0, q, rave = _safety(me)
    shear = np.zeros(nft)
    ft = me.cvFt
    for t in range(nft):
        c = first[t]
        if q[t] == 0.0 or not closed[c]:
            continue
        if c >= me.nCi:
            f = me.cvFc[me.cvFcP[c, 0] - 1] - 1
            p = me.fcCv[f, 1] - 1 if me.fcCv[f, 0] - 1 == c else \
                me.fcCv[f, 0] - 1
            tp = ft[p] - 1
            if tp >= 0:
                shear[t] = (q[tp] - q[t]) / (rave[tp] - rave[t])
            continue
        tm, tp = _neighbour_tubes(me, c, t + 1, both=True)
        cl = lambda k: closed[first[k - 1]]
        if tm and tp:
            if cl(tp) and cl(tm):
                shear[t] = (q[tp-1] - q[tm-1]) / (rave[tp-1] - rave[tm-1])
            elif cl(tm):
                shear[t] = (q[t] - q[tm-1]) / (rave[t] - rave[tm-1])
            elif cl(tp):
                shear[t] = (q[tp-1] - q[t]) / (rave[tp-1] - rave[t])
        elif tp:
            if cl(tp):
                shear[t] = (q[tp-1] - q[t]) / (rave[tp-1] - rave[t])
        elif tm:
            if cl(tm):
                shear[t] = (q[t] - q[tm-1]) / (rave[t] - rave[tm-1])
    return dict(r0=r0, z0=z0, q=q, rave=rave, shear=shear)


def _neighbour_tubes(me, c, own, both):
    """The flux tubes (from 1, 0 for none) of the cells around the
    vertices of cell c other than its own tube own: the first two
    different ones (both=True), or b2plot's other count (both=False:
    the second takes every new one, the cells kept as well)."""
    tm = tp = 0
    cm = cp = -1
    a, n = me.cvVxP[c]
    for v in me.cvVx[a - 1:a - 1 + n] - 1:
        b, k = me.vxCvP[v]
        for cn in me.vxCv[b - 1:b - 1 + k] - 1:
            f = me.cvFt[cn]
            if f == own or f == tm or f == tp:
                continue
            if both:
                if tm == 0 and tp == 0:
                    tm = f
                elif tm != 0 and tp == 0:
                    tp = f
            else:
                if tm == 0:
                    tm, cm = f, cn
                if tm != 0:
                    tp, cp = f, cn
    return (tm, tp) if both else (tm, tp, cm, cp)
