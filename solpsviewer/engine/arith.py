"""Floating-point operations as b2pl.exe's compiled code does them: a
product added to a value in one rounding (fused multiply-add, which the
compiler uses for every a + b*c) and real powers by the C library; in
the arith kernels when they are built (solpsviewer.kernels)."""

import math

import numpy as np

from .. import kernels

_fma = np.frompyfunc(math.fma, 3, 1)
_pow = np.frompyfunc(math.pow, 2, 1)


def fma(a, b, c):
    """a*b + c rounded once."""
    k = kernels.load("arith")
    if k is None:
        return np.asarray(_fma(a, b, c), float)
    a, b, c = np.broadcast_arrays(*(np.asarray(v, float) for v in (a, b, c)))
    if a.size == 0:
        return np.zeros(a.shape)
    return k.fma(a.ravel(), b.ravel(), c.ravel()).reshape(a.shape)


def fpow(a, e):
    """a**e with a real exponent e."""
    a = np.asarray(a, float)
    k = kernels.load("arith")
    if k is None:
        return np.asarray(_pow(a, e), float)
    if a.size == 0:
        return np.zeros(a.shape)
    return k.power(a.ravel(), float(e)).reshape(a.shape)
