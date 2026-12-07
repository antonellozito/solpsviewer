"""The sources b2pl.exe computes again at its start when b2fplasma is
older than 03.002.001 (an older 3.2 file holds none of them, a
structured one those of its own code version): the ionisation,
recombination and radiation sources of the electron impact rates
(b2stel) and the heat sources of b2sihs_. The other source records stay
as read (zero when the file has none), and so do the balances b2pl.exe
computes before (as_read). Ported for the momentum equation with the
explicit electric field (b2sigp_style 2), the Zhdanov closure with the
analytic coefficients and the energy equations of b2mn_tn_style 0;
unsupported(r) names what a run uses beyond that."""

import os
import shlex

import numpy as np

from . import state
from .arith import fma

VERSION = "03.002.001"
STEL = ("rsana", "rsahi", "rsamo", "rrana", "rrahi", "rramo", "rqahe",
        "rqrad", "rqbrm")
SIHS = tuple("b2sihs_" + n for n in ("divue", "divua", "exbe", "exba",
                                     "visa", "joule", "fraa", "str"))
RECOMPUTED = STEL + SIHS

# (switch, default, value the port needs)
SWITCHES = (("b2sigp_style", 2, 2), ("b2mn_tn_style", 0, 0),
            ("b2sihs_style_visc", 0, 0),
            ("b2tral_Zhdanov_closure", 0, 1),
            ("b2sifr_Zhdanov_test", 0, 0), ("b2sifr_Zhdanov_tf_fr", 1, 1),
            ("b2tral_zh_imp_analyt", 0, 1), ("b2tral_Zhdanov_nc", 0, 0),
            ("b2tral_amfact_on", 0, 0))


def old(r):
    """b2pl.exe computes the sources of this run again."""
    return r.plasma.version < VERSION


def unsupported(r):
    """Why the sources of an old b2fplasma cannot be computed here (""
    when they can)."""
    p = r.b2mn
    for name, default, need in SWITCHES:
        v = p.get_int(name, default)
        if v != need:
            return "%s %d" % (name, v)
    if p.get_int("b2tral_Zhdanov_visu", 1) != 0 and \
            p.get_int("b2tral_zh_vis_type", 0) != 0:
        return "b2tral_zh_vis_type %d" % p.get_int("b2tral_zh_vis_type", 0)
    if p.get_real("b2tfhe_stochastic", 0.0) != 0.0:
        return "b2tfhe_stochastic"
    from .zhdanov import Nuclei
    gap = Nuclei(r).missing()
    if gap is not None:
        return "no species of charge %d in nucleus %d" % (gap[1], gap[0])
    return ""


def _record(name):
    def f(r):
        if not old(r):
            return r.plasma.get(name)
        why = unsupported(r)
        if why:
            raise ValueError("%s of b2fplasma %s: %s" % (
                name, r.plasma.version if r.plasma.plasma is not None
                else "(none)", why))
        key = "_stel" if name in STEL else "_sihs"
        d = r.__dict__.get(key)
        if d is None:
            if name in STEL:
                d = ionisation(r)
            else:
                from .heatsources import heat_sources
                d = heat_sources(r)
            r.__dict__[key] = d
        return d[name]
    return f


for _n in RECOMPUTED:
    state.QUANTITIES[_n] = _record(_n)


class _AsRead:
    """The run with the recomputed records as b2fplasma holds them."""

    def __init__(self, r):
        self.__dict__["run"] = r

    def __getattr__(self, name):
        if name in RECOMPUTED:
            return self.run.plasma.get(name)
        return getattr(self.run, name)


def as_read(r):
    return _AsRead(r) if old(r) else r


def ionisation(r):
    """b2stel: per cell (inside, in a region) and species the
    ionisation and recombination particle, ion heat and momentum
    sources, the electron energy loss rqahe, line and bremsstrahlung
    radiation."""
    from .atomic import lnext
    from .run import EV, MP
    p, m = r.b2mn, r.mesh
    ns = r.ns
    rt = state.electron_rates(r, r.ne, ("sa", "ra", "qa", "qr", "rd",
                                        "br", "pi"))
    phm0 = p.get_real("b2stel_phm0", 1.0)
    vol, ne, na, ua, hz = m.cvVol, r.ne, r.na, r.ua, r.geo.cvHz
    f = 1.0 - r.BoRiS
    out = {n: np.zeros((m.nCv, ns)) for n in STEL}
    for s in range(ns - 1):
        if not lnext(r, s, s + 1):
            continue
        t0 = phm0 * rt["rsa"][:, s] * vol * ne
        am = (r.am[s] + r.am[s + 1]) / 2.0
        out["rsana"][:, s] = t0 * na[:, s]
        out["rsahi"][:, s] = t0 * na[:, s] * f * am * (MP / 2.0) * \
            (ua[:, s] - ua[:, s + 1]) ** 2
        t1 = am * MP * (phm0 * rt["rsa"][:, s] * vol * ne * na[:, s] * hz)
        out["rsamo"][:, s] = fma(t1, ua[:, s], out["rsamo"][:, s])
        out["rsamo"][:, s + 1] = fma(-t1, ua[:, s], out["rsamo"][:, s + 1])
    rates = r.rates
    for s in range(1, ns):
        if not lnext(r, s - 1, s):
            continue
        t0 = phm0 * rt["rra"][:, s] * vol * ne
        am = (r.am[s] + r.am[s - 1]) / 2.0
        out["rrana"][:, s] = t0 * na[:, s]
        out["rrahi"][:, s] = t0 * na[:, s] * f * am * (MP / 2.0) * \
            (ua[:, s] - ua[:, s - 1]) ** 2
        if rates.fix_recomb != 0 and \
                round(r.zn[s]) <= rates.zmax_recomb:
            out["rqahe"][:, s] = out["rqahe"][:, s] - \
                t0 * rt["rpi"][:, s] * EV * na[:, s]
        t1 = am * MP * (phm0 * rt["rra"][:, s] * vol * ne * na[:, s] * hz)
        out["rramo"][:, s] = fma(t1, ua[:, s], out["rramo"][:, s])
        out["rramo"][:, s - 1] = fma(t1, ua[:, s], out["rramo"][:, s - 1])
    for s in range(ns):
        t0 = phm0 * (rt["rqa"][:, s] + rt["rqr"][:, s]) * vol * ne * \
            na[:, s]
        out["rqahe"][:, s] = out["rqahe"][:, s] + t0
        out["rqrad"][:, s] = phm0 * rt["rrd"][:, s] * vol * ne * na[:, s]
        out["rqbrm"][:, s] = phm0 * rt["rbr"][:, s] * vol * ne * na[:, s]
    live = (np.arange(m.nCv) < m.nCi) & (m.cvReg != 0)
    for v in out.values():
        v[~live] = 0.0
    return out


def cflim(r):
    """The flux limits cflim(0:7) of b2fparam, replaced by the line
    under *cflim in the physics part of b2mn.dat."""
    from ..files.cf import CfFile
    from ..files.find import path
    pf = path(r.folder, "b2fparam")
    if pf is None:
        raise ValueError("no b2fparam")
    out = np.asarray(CfFile(pf).get("cflim"), float)
    with open(os.path.join(r.folder, "b2mn.dat"), errors="replace") as f:
        lines = f.read().splitlines()
    for k, line in enumerate(lines[:-1]):
        if line[:7] == "*endphy":
            break
        words = line.split()
        if words and words[0].lower() == "*cflim":
            w = shlex.split(lines[k + 1])[1:9]
            out = np.array([float(v.lower().replace("d", "e")) for v in w])
    return out
