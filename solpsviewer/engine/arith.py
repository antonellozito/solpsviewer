"""Floating-point operations as b2pl.exe's compiled code does them: a
product added to a value in one rounding (fused multiply-add, which the
compiler uses for every a + b*c) and real powers by the C library."""

import math

import numpy as np

_fma = np.frompyfunc(math.fma, 3, 1)
_pow = np.frompyfunc(math.pow, 2, 1)


def fma(a, b, c):
    """a*b + c rounded once."""
    return np.asarray(_fma(a, b, c), float)


def fpow(a, e):
    """a**e with a real exponent."""
    return np.asarray(_pow(np.asarray(a, float), e), float)
