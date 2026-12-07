"""The heat sources of the energy equations b2pl.exe computes again for
a b2fplasma without them (b2sihs_): the compression work of the electron
and ion flows, the ExB terms, the parallel viscous heating, the Joule
heating and the heating by the friction and thermal forces on the ions
(Zhdanov closure, explicit electric field), per cell in W."""

import math

import numpy as np

from ..mesh.metric import gradient, intcell, intface
from .arith import fma


def _div0(m, flux):
    """The divergence of a scalar face flux, face by face."""
    a, b = m.fcCv[:, 0] - 1, m.fcCv[:, 1] - 1
    out = np.zeros(m.nCv)
    np.add.at(out, np.stack([a, b], axis=1).ravel(),
              np.stack([flux, -flux], axis=1).ravel())
    return out


def _compression(r, u):
    """The divergence of the velocity u (cells) times the face areas."""
    m = r.mesh
    w = m.fcHc if r.b2mn.get_int("b2sihs_style_int_vel", 0) == 0 \
        else r.geo.fcVol
    return _div0(m, intface(m, u, w) * m.fcPbs)


def heat_sources(r):
    """{record: values} of b2sihs_divue, divua, exbe, exba, visa, joule,
    fraa, str."""
    p, m = r.b2mn, r.mesh
    k = slice(0, m.nCi)
    f = 1.0 - r.BoRiS
    ne, te, ti, ni0 = r.ne, r.te, r.ti, r.ni[:, 0]
    out = {n: np.zeros(m.nCv) for n in ("divue", "divua", "exbe", "exba",
                                         "visa", "joule", "fraa", "str")}
    t0 = -p.get_real("b2sihs_phm0", 1.0) * f * _compression(r, r.ue)
    out["divue"][k] = (t0 * ne * te)[k]
    phm1 = p.get_real("b2sihs_phm1", 1.0)
    s1 = np.zeros(m.nCv)
    for s in range(r.ns):
        t0 = -phm1 * (r.na[:, s] / ni0) * f * _compression(r, r.ua[:, s])
        s1 = s1 + t0 * ni0 * ti
    out["divua"][k] = s1[k]
    # exbe, exba: b2pl.exe never reads the ExB factor fac_ExB (zero)
    out["visa"][k] = _viscous(r)[k]
    joule, fraa = _friction_heat(r)
    live = (np.arange(m.nCv) < m.nCi) & (m.cvReg != 0)
    out["joule"][live] = joule[live]
    out["fraa"][live] = fraa[live]
    return {"b2sihs_" + n: v for n, v in out.items()}


def _viscous(r):
    p, m = r.b2mn, r.mesh
    f = 1.0 - r.BoRiS
    phm2 = p.get_real("b2sihs_phm2", 1.0)
    phm8 = p.get_real("b2sihs_phm8", 1.0)
    fluid = p.get_int("b2mndr_eirene", 0) == 0 or \
        p.get_int("b2mn_spatial_hybrid", 0) == 1
    out = np.zeros(m.nCv)
    for s in range(r.ns):
        if r.neutral[s] and not fluid:
            continue
        c = []
        for d, w in ((0, m.intcellP), (1, m.intcellR)):
            g = gradient(m, r.ua[:, s], d)
            c.append(intcell(m, w, r.cvsa[:, d, s] * g ** 2 /
                             (m.fcQalf[:, d] + 1.0e-60)))
        out = (out + phm2 * f * c[0]) + phm8 * f * c[1]
    return out


def conductivity(r):
    """sigx_c, alfx_c: the parallel electric conductivity and the
    thermo-electric coefficient of the electrons as b2pl.exe holds them
    (b2tqce, reduced on closed surfaces by b2trcl_lluciani)."""
    from .collisions import _electrons
    from .run import EPS0, EV, ME, PI, QE
    from .state import lnlam
    _, sig, alf = _electrons(r)
    me, g = r.mesh, r.geo
    style = r.b2mn.get_int("b2trcl_lluciani", 3)
    ft = me.cvFt
    on = np.asarray(me.cvOnClosedSurface) & (ft > 0) & (ft <= me.nFt)
    t = ft[on] - 1
    te, ne2 = r.te[on], r.ne2[on]
    if style == 1:
        f = 1.0 / (1.0 + 7.5e16 * (te / EV) ** 2 / (g.ftConn[t] * ne2))
    elif style == 2:
        f = 1.0 / (1.0 + 0.3e16 * (te / EV) ** 2 / ne2)
    elif style == 3:
        t1 = (4.0 * PI * EPS0 / QE) / QE
        t2 = 3.0 / (4.0 * math.sqrt(2.0 * PI)) * t1 * t1 * EV * \
            math.sqrt(EV) * math.sqrt(ME)
        lam = lnlam(r, r.b2mn.get_int("b2tlnl_ee", 0))[on]
        tau = t2 / lam * te / EV * np.sqrt(te / EV) / ne2
        eps = g.ftEps[t]
        nu1 = g.ftConn[t] / (tau * np.sqrt(te / ME) * 2.0 * PI * eps ** 1.5)
        e3 = eps ** 3
        k1 = 1.0 / (1.0 + 2.01 * np.sqrt(nu1) + 1.53 * nu1) + \
            0.52 * e3 * nu1 / (1.0 + 0.89 * np.sqrt(e3) * nu1)
        f = 1.0 / k1 * 0.58 * np.sqrt(e3)
    else:
        return sig, alf
    sig, alf = sig.copy(), alf.copy()
    sig[on] = sig[on] * f
    alf[on] = alf[on] * f
    return sig, alf


def _zeta(r, t, mass, lam):
    from .run import EPS0, EV, PI, QE
    t1 = (4.0 * PI * EPS0 / QE) / QE
    t0 = (3.0 / (4.0 * math.sqrt(2.0 * PI))) * t1 * (t1 * EV * math.sqrt(EV))
    return t0 * math.sqrt(mass) * (t / EV) * np.sqrt(t / EV) / lam


def _friction_heat(r):
    """The Joule heating of the electrons and the heating of the ions by
    the friction and thermal forces (b2sigp_style 2, Zhdanov closure)."""
    from .collisions import _fce1
    from .functions import cell_gradient
    from .recompute import cflim
    from .run import ME, MP, QE
    from .state import lnlam
    from .zhdanov import Forces, avm_u, luc_weights
    p, m = r.b2mn, r.mesh
    zf = Forces(r, _zeta(r, r.ti, MP, lnlam(r, p.get_int("b2tlnl_ee", 0))),
                cflim(r)[4])
    lam = lnlam(r, p.get_int("b2tlnl_ii", 0))
    zetap, zetae = _zeta(r, r.ti, MP, lam), _zeta(r, r.te, ME, lam)
    sig, alf = conductivity(r)
    zeff = r.zeff
    ce1 = _fce1(zeff)
    gte = cell_gradient(m, r.te, 0)
    pitx = m.cvBb[:, 0] / m.cvBb[:, 3]
    luc = luc_weights(r)
    zhcscorr = p.get_int("b2tral_zhcscorr", 1)
    phm1 = p.get_real("b2sifr_phm1", 1.0)
    phm2 = p.get_real("b2sifr_phm2", 1.0)
    inside = np.arange(m.nCv) < m.nCi
    ne, ue = r.ne, r.ue
    she = np.zeros(m.nCv)
    shi = np.zeros(m.nCv)
    for s in range(r.ns):
        if r.neutral[s]:
            continue
        na, ua, rz2 = r.na[:, s], r.ua[:, s], r.rz2[:, s]
        coef = rz2 * na * MP / zetap
        fi0, fi1 = zf.friction(s, coef)
        coef = phm1 * pitx ** 2 * rz2 * QE ** 2 / (sig * zeff)
        t0 = na * ne
        fe0, fe1 = coef * t0 * ue, -coef * t0
        coef = -phm2 * alf * ce1 * rz2 * (ME / QE) / zetae / pitx / luc
        te0 = coef * (na * gte)
        ti0 = zf.thermal(r, s, zhcscorr)
        fe0, fe1, te0 = (np.where(inside, v, 0.0) for v in (fe0, fe1, te0))
        fi0, fi1, ti0 = (np.where(inside, v, 0.0) for v in (fi0, fi1, ti0))
        w = fma(fe1, ua, fe0) + te0
        she = she + w
        shi = fma(ua, (w + fma(fi1, ua, fi0)) + ti0, shi)
    corr = p.get_int("b2tral_zhd_corr", 1)
    u = avm_u(r)
    shi = fma(-(corr * u), she, shi)
    she = fma(-(corr * (u / ue)), she, she)
    she = ue * she
    vol = m.cvVol
    joule = p.get_real("b2sihs_phm3", 1.0) * vol * she
    fraa = -p.get_real("b2sihs_phm4", 1.0) * (1.0 - r.BoRiS) * vol * shi
    return joule, fraa

