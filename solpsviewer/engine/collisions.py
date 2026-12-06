"""The data labels of the classical collisional transport: collision
times, the electron and main ion collision numbers along the flux tubes
(b2txnce, b2txnci), the temperature equilibration time and the parallel
transport coefficients without flux limiters (b2tqce, b2tqca)."""

import math

import numpy as np

from ..mesh.metric import intface
from .arith import fma
from .matrix import formula
from .run import EPS0, EV, ME, MP, PI, QE


def tau_e(r, lnlam):
    """The electron-ion collision time of b2tqce_model 1 or 3 (2: the
    rounded constant)."""
    t1 = (4.0 * PI * EPS0 / QE) / QE
    t0 = (3.0 / (4.0 * math.sqrt(2.0 * PI))) * t1 * (t1 * EV * math.sqrt(EV))
    ctaue = t0 * math.sqrt(ME)
    if r.b2mn.get_int("b2tqce_model", 1) == 2:
        ctaue = 3.5e11
    t = r.te / EV
    return (ctaue / lnlam) * t * np.sqrt(t) / r.ne2


def tau_i(r, lnlam):
    """b2ttia: the collision time of each ion species on the ions (zero
    for the neutral species)."""
    t1 = (4 * PI * EPS0 / QE) / QE
    t0 = (3 / (4 * math.sqrt(PI))) * t1 * (t1 * EV * math.sqrt(EV))
    ctaup = t0 * math.sqrt(MP)
    t = r.ti / EV
    out = np.zeros((r.mesh.nCv, r.ns))
    for s in range(r.ns):
        if not r.neutral[s]:
            out[:, s] = ctaup / lnlam * math.sqrt(r.am[s]) * t * np.sqrt(t) / \
                (r.rz2[:, s] * r.ne2)
    return out


def _per_tube(r, tau, speed):
    """1/(tau v) times the parallel length, summed over the poloidal
    faces of each flux tube (tau and v averaged to the faces), given to
    the cells of the tube."""
    me = r.mesh
    ones = np.ones((me.nFc, 2))
    tf, vf = intface(me, tau, ones), intface(me, speed, ones)
    num = np.zeros(me.nFt)
    for t in range(me.nFt):
        a, n = me.ftFcP[t]
        s = 0.0
        for f in me.ftFc[a - 1:a - 1 + n] - 1:
            s = s + 1 / (tf[f] * vf[f]) * (me.fcHc[f, 0] + me.fcHc[f, 1]) * \
                me.fcBb[f, 3] / me.fcBb[f, 0]
        num[t] = s
    ft = me.cvFt
    return np.where(ft != 0, num[np.maximum(ft, 1) - 1], 0.0)


formula("colle", 1, "blank", "Electron collision number")(
    lambda r: _per_tube(r, tau_e(r, r.lnlam), np.sqrt(r.te / ME)))


@formula("colli", 1, "blank", "Main ion collision number")
def _colli(r):
    from .matrix import Out
    im = r.ismain()
    rz = np.zeros(r.mesh.nCv)
    for s in range(r.ns):
        if not r.neutral[s]:
            rz = fma(MP * r.am[s], r.na[:, s], rz)
    out = _per_tube(r, tau_i(r, r.lnlam)[:, im], np.sqrt(r.pz / rz))
    return Out(out, texts=[r.texts.species[im]])


def _lnlam(r, case):
    from .state import lnlam
    return lnlam(r, r.b2mn.get_int(case, 0))


formula("taue", 1, "blank", "Electron collision time (electron-ion) (s)")(
    lambda r: tau_e(r, _lnlam(r, "b2tlnl_ee")))
formula("taui", -1, "species", "Ion collision time (ion-ion) (s)")(
    lambda r: tau_i(r, _lnlam(r, "b2tlnl_ii")))


@formula("taueq", 1, "blank",
         "Electron-ion temperature equilibration time (s)")
def _taueq(r):
    """1.5 te^1.5 vol over the energy exchange coefficient of b2treq
    times the ion density (zero where that is not positive)."""
    ne2m = np.zeros(r.mesh.nCv)
    for s in range(r.ns):
        ne2m = fma(r.rz2[:, s] / r.am[s], r.na[:, s], ne2m)
    vol, ni0, te = r.mesh.cvVol, r.ni[:, 0], r.te
    ceq = r.b2mn.get_real("b2treq_phm0", 1.0) * \
        (4.8e-15 * _lnlam(r, "b2tlnl_ei") * EV * math.sqrt(EV)) * vol * \
        (ne2m / (ni0 + 0.0))
    d = ceq * ni0
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(d > 0.0, 1.5 * te * np.sqrt(te) * vol / d, 0.0)


# ----------------------------------- classical parallel coefficients
# the fits of the electron coefficients in Z = ne2/ne (Balescu)
def _one_plus(c, z):
    return fma(c, z, 1.0)


def _fke(z):
    return 2.16 * z / _one_plus(0.27, z)


def _fke_zh(z):
    return (3.9 + 2.3 / z) / (0.31 + 1.2 / z + 0.41 / z ** 2)


def _fse(z):
    return 4.95 * z / _one_plus(1.54, z)


def _fal(z):
    return -1.25 * z / _one_plus(0.41, z)


def _fce1(z):
    return (_one_plus(0.24, z) * _one_plus(0.93, z)) / \
        (_one_plus(2.56, z) * _one_plus(0.29, z))


def _fal_cen(z):
    fce2 = (_one_plus(1.40, z) * _one_plus(0.52, z)) / \
        (_one_plus(2.56, z) * _one_plus(0.29, z)) * 1.56
    return -(fce2 / (z + math.sqrt(2.0) / 2.0)) / _fce1(z)


def _exact(z):
    """The 21-moment expressions of b2tqce_model 3: d15e/f135e,
    d35e/f135e and -h153e/f135e."""
    c11, c13, c15 = 1.0, 0.9487, -0.8964
    c33, c35, c55 = 1.3 + 0.5657 / z, -1.3040 - 0.3207 / z, 1.5464 + 0.9091 / z
    d13 = c11 * c33 - c13 * c13
    d15 = c11 * c55 - c15 * c15
    d35 = c33 * c55 - c35 * c35
    h135 = c15 * c33 - c13 * c35
    h153 = c13 * c55 - c15 * c35
    h315 = c35 * c11 - c13 * c15
    f135 = c55 * d13 - c35 * h315 - c15 * h135
    return d15 / f135, d35 / f135, -h153 / f135


def _electrons(r):
    """b2tqce: the parallel electron heat conductivity, electric
    conductivity and thermo-electric coefficient (projections pitx**2)."""
    me, p = r.mesh, r.b2mn
    model = p.get_int("b2tqce_model", 1)
    lnl = _lnlam(r, "b2tlnl_ee")
    pitx = np.abs(me.cvBb[:, 0]) / me.cvBb[:, 3]
    ne, te = r.ne, r.te
    tnp = tau_e(r, lnl) * ne * pitx ** 2
    z = r.ne2 / ne
    with np.errstate(divide="ignore", invalid="ignore"):
        if model == 1:
            if p.get_real("b2tfhe_fch_pTe", 1.0) == 1.0 and \
                    p.get_int("b2tqce_fke_Zhdanov", 1) == 1:
                hce = (te / ME) * _fke_zh(z) * tnp
            else:
                hce = 2.5 * (te / ME) * _fke(z) * tnp
            if p.get_int("b2sigp_style", 2) == 2:
                sig = (QE ** 2 / ME) * tnp / _fce1(z)
                alf = (QE / ME) * z * _fal_cen(z) * tnp
            else:
                sig = (QE ** 2 / ME) * _fse(z) * tnp
                alf = math.sqrt(2.5) * (QE / ME) * _fal(z) * tnp
        elif model == 2:
            hce = 3.16 * (te / ME) * tnp
            sig = (QE ** 2 / ME) * _fse(z) * tnp
            alf = math.sqrt(2.5) * (QE / ME) * _fal(z) * tnp
        else:
            a, b, c = _exact(z)
            hce = 2.5 * (te / ME) * a * tnp
            sig = (QE ** 2 / ME) * b * tnp
            alf = math.sqrt(2.5) * (QE / ME) * c * tnp
    if p.get_int("b2tqce_style_guard_cells", 0) != 0:
        keep = np.ones(me.nCv, bool)
        g = np.arange(me.nCi, me.nCv)
        f = me.cvFc[me.cvFcP[g, 0] - 1] - 1
        inner = np.minimum(me.fcCv[f, 0], me.fcCv[f, 1]) - 1
        keep[g] = me.cvOnClosedSurface[inner]
        sig, alf = np.where(keep, sig, 0.0), np.where(keep, alf, 0.0)
    return hce, sig, alf


def _ions(r):
    """b2tqca: the parallel ion heat conductivity (all ions) and the
    viscosity of each ion species (projections pitx**2)."""
    me, p = r.mesh, r.b2mn
    n, ns = me.nCv, r.ns
    lnl = _lnlam(r, "b2tlnl_ii")
    pitx2 = (np.abs(me.cvBb[:, 0]) / me.cvBb[:, 3]) ** 2
    ti, na, am = r.ti, r.na, r.am
    phm0 = p.get_real("b2tqca_phm0", 1.0)
    hci = np.zeros(n)
    vsa = np.zeros((n, ns))
    t1 = (4.0 * PI * EPS0 / QE) / QE
    t0 = (3.0 / (4.0 * math.sqrt(2.0 * PI))) * t1 * (t1 * EV * math.sqrt(EV))
    ctaup = t0 * math.sqrt(MP)
    t5 = ti ** 2 * np.sqrt(ti)
    model = p.get_int("b2tqca_model", 1)
    for s in range(ns):
        if r.neutral[s]:
            continue
        if model == 1:
            t = ti / EV
            tnp = (ctaup / lnl) * math.sqrt(am[s]) * t * np.sqrt(t) / \
                (r.rz2[:, s] * r.ne2) * na[:, s] * pitx2
            hci = fma(2.5 * (ti / (MP * am[s])) * 2.253, tnp, hci)
            vsa[:, s] = phm0 * 0.96 * math.sqrt(2.0) * ti * tnp
        else:
            w = np.zeros(n)
            tt = np.zeros(n)
            for j in range(ns):
                zn = r.rz2[:, j] * na[:, j]
                w = fma(zn, math.sqrt(2.0 * MP * am[s] * am[j] /
                                      (am[s] + am[j])), w)
                tt = tt + zn / math.sqrt((am[s] + am[j]) / 2.0)
            ctaui = 2.1e13 / (lnl * r.rz2[:, s])
            fxi = 3.9 * ctaui / (EV * math.sqrt(EV * MP))
            hci = fma(fxi * (na[:, s] / w) * pitx2, t5, hci)
            vsa[:, s] = phm0 * 0.96 * ctaui / (EV * math.sqrt(EV)) * \
                (na[:, s] / tt) * pitx2 * t5
    return hci, vsa


def _parallel(r, what):
    """The coefficients over the squared pitch (zero where it is not
    positive): the heat diffusivities over ne or the ion density, the
    viscosities over the mass densities, alfpar per eV."""
    me = r.mesh
    p2 = (me.cvBb[:, 0] / me.cvBb[:, 3]) ** 2
    ok = p2 > 0.0
    q = np.where(ok, p2, 1.0)
    if what == "vispar":
        _, vsa = _ions(r)
        out = np.zeros((me.nCv, r.ns))
        for s in range(r.ns):
            rho = MP * r.am[s] * r.na[:, s]
            good = ok & (not r.neutral[s]) & (r.na[:, s] > 0.0)
            out[:, s] = np.where(good, vsa[:, s] / q / np.where(good, rho,
                                                                1.0), 0.0)
        return out
    if what == "kpi":
        hci, _ = _ions(r)
        ni = np.zeros(me.nCv)
        for s in range(r.ns):
            if not r.neutral[s]:
                ni = ni + r.na[:, s]
        good = ok & (ni > 0.0)
        return np.where(good, hci / q / np.where(good, ni, 1.0), 0.0)
    hce, sig, alf = _electrons(r)
    if what == "kpe":
        good = ok & (r.ne > 0.0)
        return np.where(good, hce / q / np.where(good, r.ne, 1.0), 0.0)
    if what == "sigpar":
        return np.where(ok, sig / q, 0.0)
    return np.where(ok, alf / q * EV, 0.0)


for _w, _nz, _t, _d in (
        ("kpe", 1, "blank", "Parallel electron heat diffusivity "
         "(m^{2}.s^{-1})"),
        ("kpi", 1, "blank", "Parallel ion heat diffusivity (m^{2}.s^{-1})"),
        ("sigpar", 1, "blank", "Parallel electrical conductivity "
         "(mho.m^{-1})"),
        ("alfpar", 1, "blank", "Parallel thermo-electric coefficient "
         "(A.m^{-1}.eV^{-1})"),
        ("vispar", -1, "species", "Parallel viscosity (m^{2}.s^{-1})")):
    formula(_w, _nz, _t, _d)(lambda r, w=_w: _parallel(r, w))
