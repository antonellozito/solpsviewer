"""EIRENE database fits on the cells (words amju, samju, eamju): a rate
coefficient (m3/s), a cross-section (m2) or another quantity of one
reaction of AMJUEL, HYDHEL, METHANE or AMMONX at the plasma's (or the
stack's) temperature and density or energy, the fit continued beyond
its validity ranges as the database says."""

import decimal
import math
import os

import numpy as np

from .. import kernels
from ..files import amjuel as files
from .arith import fma
from .eirene import EField
from .run import QE
from .stack import Field, StackError, op

SINGLE = ("H.1 ", "H.2 ", "H.5 ", "H.8 ", "H.11")
DOUBLE = ("H.3 ", "H.4 ", "H.6 ", "H.7 ", "H.9 ", "H.10", "H.12")
ENERGY = ("H.3 ", "H.6 ", "H.9 ")


def _ln(x):
    """ln of the double x correctly rounded (the compiler's constants)."""
    with decimal.localcontext() as c:
        c.prec = 40
        return float(decimal.Decimal(x).ln())


LN_125, LN_075, LN_1EM8 = _ln(1.25), _ln(0.75), _ln(1.0e-8)
LN_1EM4, LN_1EM6 = _ln(1.0e-4), _ln(1.0e-6)
LN_1E30, LN_1EM30 = _ln(1.0e30), _ln(1.0e-30)
HUGE = np.finfo(float).max

_log = np.frompyfunc(math.log, 1, 1)
_exp = np.frompyfunc(math.exp, 1, 1)
_pow = np.frompyfunc(math.pow, 2, 1)


def _flog(x):
    """ln as the C library gives it (-inf at 0, nan below)."""
    x = np.asarray(x, float)
    out = np.full(x.shape, np.nan)
    pos = x > 0.0
    out[pos] = np.asarray(_log(x[pos]), float)
    out[x == 0.0] = -np.inf
    return out


def _fexp(x):
    return np.asarray(_exp(np.asarray(x, float)), float)


def powi(x, n):
    """x**n for an integer n by squaring and multiplying, the way the
    compiled code raises a real to an integer variable."""
    x = np.asarray(x, float)
    m = abs(n)
    y = x.copy() if m % 2 else np.ones(x.shape)
    m >>= 1
    while m:
        x = x * x
        if m % 2:
            y = y * x
        m >>= 1
    return 1.0 / y if n < 0 else y


# ---------------------------------------------------------- the fits
def _poly(d, v):
    """sum d[i] v**i."""
    s = np.zeros(np.shape(v))
    for i in range(9):
        s = fma(d[i], powi(v, i), s)
    return s


def _horner(d, v):
    """The same polynomial by Horner's rule (for the continuations)."""
    e = np.full(np.shape(v), d[8])
    for i in range(7, -1, -1):
        e = fma(e, v, d[i])
    return e


def _poly2(d, a, b):
    """sum d[i, j] a**i b**j in the order of the in-range fit."""
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    s = np.zeros(a.shape)
    for i in range(9):
        tei = powi(a, i)
        for j in range(9):
            s = fma(d[i, j] * tei, powi(b, j), s)
    return s


def _poly2b(d, a, b):
    """The same in the order of the linear continuations."""
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    e = np.zeros(a.shape)
    for i in range(9):
        for j in range(9):
            e = fma(powi(a, i) * powi(b, j), d[i, j], e)
    return e


def _linear(e1, e2, s01, s02, parm):
    """ln of the continuation linear in ln of the parameter through the
    fit at the limit s01 and at s02."""
    ds12 = s02 - s01
    fp1 = fma((e2 - e1) / ds12, -s01, e1)
    fp2 = (e2 - e1) / ds12
    return fma(fp2, parm, fp1)


def _extrap(flag, parm, at_limit, fp):
    """ln of the continuation of kind flag at parm (ln of the parameter);
    at_limit: ln of the fit at the limit. 1: zero (1e-30), 2: a cross
    section above its threshold fp[0] (fp[1] x**fp[2] ln x), 3: linear
    in ln, 4: the value at the limit, 5: quadratic in ln."""
    parm = np.asarray(parm, float)
    with np.errstate(all="ignore"):
        if flag == 1:
            return np.full(parm.shape, LN_1EM30)
        if flag == 2:
            x = _fexp(parm) / fp[0]
            return _flog(fp[1] * np.asarray(_pow(x, fp[2]), float) *
                         _flog(x))
        if flag == 3:
            return fma(fp[1], parm, fp[0])
        if flag == 4:
            return np.broadcast_to(at_limit, parm.shape).copy()
        if flag == 5:
            return fma(fp[2], parm * parm, fma(fp[1], parm, fp[0]))
    return np.full(parm.shape, -np.inf)


def _single(rx, d, tef):
    """ln of a fit in one parameter (ln T) with its continuations."""
    out = np.empty(tef.shape)
    lo = tef < rx.rc1mn
    hi = ~lo & (tef > rx.rc1mx)
    mid = ~lo & ~hi
    out[mid] = _poly(d, tef[mid])
    for sel, lim, flag, step, fp in ((lo, rx.rc1mn, rx.if1mn, LN_125,
                                      rx.fp1l),
                                     (hi, rx.rc1mx, rx.if1mx, LN_075,
                                      rx.fp1r)):
        if not sel.any():
            continue
        if flag < 0:
            s02 = step + lim
            out[sel] = _linear(_horner(d, lim), _horner(d, s02), lim, s02,
                               tef[sel])
        elif flag > 0:
            out[sel] = _extrap(flag, tef[sel], _horner(d, lim), fp)
        else:
            out[sel] = _poly(d, np.full(1, lim))[0]
    return out


def _double(rx, d, tef, dnf):
    """ln of a fit in two parameters (ln T, ln n or ln E)."""
    out = np.empty(tef.shape)
    demin = rx.rc2mn + LN_1EM8 if rx.rc2mn != -HUGE else -HUGE
    demax = rx.rc2mx + LN_1EM8 if rx.rc2mx != HUGE else HUGE
    lo1 = tef < rx.rc1mn
    hi1 = ~lo1 & (tef > rx.rc1mx)
    rest = ~lo1 & ~hi1
    lo2 = rest & (dnf < demin)
    hi2 = rest & ~lo2 & (dnf > demax)
    mid = rest & ~lo2 & ~hi2
    out[mid] = _poly2(d, tef[mid], dnf[mid])
    # the temperature limits: the fit at the limit and the density
    for sel, lim, flag, step, fp in ((lo1, rx.rc1mn, rx.if1mn, LN_125,
                                      rx.fp1l),
                                     (hi1, rx.rc1mx, rx.if1mx, LN_075,
                                      rx.fp1r)):
        if not sel.any():
            continue
        t, n = tef[sel], dnf[sel]
        if flag == 0:
            out[sel] = _poly2(d, lim, n)
        elif flag < 0:
            s02 = step + lim
            out[sel] = _linear(_poly2b(d, lim, n), _poly2b(d, s02, n), lim,
                               s02, t)
        else:
            out[sel] = _extrap(flag, t, _poly2(d, lim, n), fp)
    # the density (energy) limits
    for sel, lim, flag, step, fp in ((lo2, demin, rx.if2mn, LN_125,
                                      rx.fp2l),
                                     (hi2, demax, rx.if2mx, LN_075,
                                      rx.fp2r)):
        if not sel.any():
            continue
        t, n = tef[sel], dnf[sel]
        if flag == 0:
            out[sel] = _poly2(d, t, lim)
        elif flag < 0:
            s02 = step + lim
            out[sel] = _linear(_poly2b(d, t, lim), _poly2b(d, t, s02), lim,
                               s02, n)
        else:
            out[sel] = _extrap(flag, n, _poly2(d, t, lim), fp)
    return out


def rates(rx, h123, ne, te):
    """get_amjuel_data: the fit of reaction rx (files.Reaction) of type
    h123 at the densities ne (m-3; for the energy fits E*1e14 with E in
    eV) and temperatures te (J): m3/s for rate coefficients, m2 for
    cross-sections (H.1), H.11 and H.12 as the database gives them,
    between 1e-30 and 1e30. Beyond the validity ranges the continuation
    of the database is applied to the logarithm of the fit."""
    ne, te = np.asarray(ne, float), np.asarray(te, float)
    kind = 1 if h123 in SINGLE else 2 if h123 in DOUBLE else 0
    k = kernels.load("atomic")
    if k is not None:
        flags = np.array([rx.if1mn, rx.if1mx, rx.if2mn, rx.if2mx])
        fps = np.asfortranarray(np.array([rx.fp1l, rx.fp1r, rx.fp2l,
                                          rx.fp2r]).T)
        return k.amjuel_rates(te=te, ne=ne, qe=QE, kind=kind,
                              cross=int(h123 == "H.1 "),
                              unit=int(h123 not in ("H.11", "H.12")),
                              creac=np.asfortranarray(rx.creac),
                              earrh=rx.earrh,
                              ranges=np.array([rx.rc1mn, rx.rc1mx,
                                               rx.rc2mn, rx.rc2mx]),
                              flags=flags, fps=fps)
    with np.errstate(all="ignore"):
        tef = _flog(te / QE)
        dnf = _flog(ne * 1.0e-8 * 1.0e-6)
        if kind == 1:
            d = rx.creac[:, 0 if h123 == "H.1 " else 1]
            dnnn = _single(rx, d, tef)
            if rx.earrh > 0.0:
                dnnn = dnnn - rx.earrh / (te / QE)
        elif kind == 2:
            dnnn = _double(rx, rx.creac[:, 1:10], tef, dnf)
        else:
            dnnn = np.zeros(te.shape)
        if h123 == "H.1 ":
            dnnn = dnnn + LN_1EM4
        elif h123 not in ("H.11", "H.12"):
            dnnn = dnnn + LN_1EM6
        out = np.where(dnnn > LN_1E30, 1.0e30,
                       np.where(dnnn < LN_1EM30, 1.0e-30, 0.0))
        inside = ~(dnnn > LN_1E30) & ~(dnnn < LN_1EM30)
        out[inside] = _fexp(dnnn[inside])
    return out


# ---------------------------------------------------------- the words
def _strings(m):
    """(filnam, h123, reac, crc) from the string stack (crc on top), as
    b2plot keeps them (blanks removed, cut to 8, 4, 9 and 3 characters)."""
    crc, reac, h123, filnam = (m.strings.pop().replace(" ", "")
                               for _ in range(4))
    return filnam[:8], (h123[:4] + "    ")[:4], reac[:9], \
        (crc[:3] + "   ")[:3]


def reaction_rates(m, filnam, h123, reac, ne, te):
    """rates of the reaction of the database file filnam (a number
    instead of a database: that constant), console lines to m."""
    handle = next((h for h in files.HANDLES if h[0] in filnam), None)
    path = None
    if handle is not None:
        path, console = files.open_eirene_data(m.run.folder, *handle)
        m.console += console
        if path is None:
            raise StackError("No %s found" % handle[1])
    try:
        rx = files.reaction(path, h123, reac, filnam,
                            path and os.path.getmtime(path))
    except ValueError as err:
        raise StackError(str(err) or "Bad reaction %s" % h123)
    m.console += rx.console
    return rates(rx, h123, ne, te)


def _label(filnam, h123, reac, crc):
    return "%s %s %s %s" % (filnam.rstrip(), h123.rstrip(), reac.rstrip(),
                            crc)


@op("amju", "amjuel")
def _amju(m):
    m.need(strings=4)
    filnam, h123, reac, crc = _strings(m)
    r = m.run
    v = reaction_rates(m, filnam, h123, reac, r.ne, r.te)
    m.push(v, [" "])
    m.work[-1].label = _label(filnam, h123, reac, crc)


def _on_stack(m, stack, cls):
    """amju_on_stack: the temperature (eV) on top for fits in one
    parameter; for fits in two the density (m-3) or the energy (eV) on
    top and the temperature below; 0 where the temperature is not
    positive."""
    filnam, h123, reac, crc = _strings(m)
    two = h123 in DOUBLE
    nf = 2 if two else 1
    if len(stack) < nf:
        m.console.append(" amju_on_stack: %12d  fields needed on the "
                         "stack\n" % nf)
        return
    t = stack[-nf].values[:, 0] * QE
    x = stack[-1].values[:, 0].copy() if two else np.full(t.shape, 1.0e19)
    if h123 in ENERGY:
        x = x * 1.0e14
    hot = t > 0.0
    t = np.where(hot, t, QE)
    v = reaction_rates(m, filnam, h123, reac, x, t)
    v = np.where(hot, v, 0.0)
    del stack[-nf:]
    stack.append(cls(v, [" "], _label(filnam, h123, reac, crc)))


@op("samju")
def _samju(m):
    m.need(strings=4, fields=1)
    _on_stack(m, m.work, Field)


@op("eamju")
def _eamju(m):
    m.need(strings=4, efields=1)
    _on_stack(m, m.ework, EField)
