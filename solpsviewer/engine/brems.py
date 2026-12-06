"""The bremsstrahlung per ion EIRENE computes (data label ebrm): the
hydrogenic free-free Gaunt factor of the ADAS fit, at the electron
temperature EIRENE gets."""

import math

import numpy as np

from .. import kernels
from .arith import fma, fpow
from .matrix import NS, formula
from .run import QE

_log10 = np.frompyfunc(math.log10, 1, 1)

# the free-free Gaunt factor of a hydrogenic ion (Maxwell and frequency
# averaged) at log10 of z**2 13.6 eV / Te (Karzas and Latter)
GAMMA_LOG = np.arange(17) * 0.25 - 3.0
GAUNT = np.array([1.139, 1.151, 1.167, 1.189, 1.215, 1.248, 1.283, 1.326,
                  1.370, 1.411, 1.431, 1.436, 1.433, 1.415, 1.379, 1.338,
                  1.296])


def gaunt(gam2):
    """The Gaunt factor at gam2: quadratic in the table, 1 - 0.417/lg
    below it and 1 + 0.296/lg above it (lg = log10 gam2)."""
    g = np.asarray(_log10(np.asarray(gam2, float)), float)
    out = np.empty(g.shape)
    low, high = g <= -3.0, g >= 1.0
    out[low] = 1.0 - 0.417 / g[low]
    out[high] = 1.0 + 0.296 / g[high]
    mid = ~low & ~high
    x = g[mid]
    k = np.minimum(np.searchsorted(GAMMA_LOG, x, side="left") - 1, 14)
    a0, a1, a2 = GAMMA_LOG[k], GAMMA_LOG[k + 1], GAMMA_LOG[k + 2]
    t1 = (x - a1) * (x - a2) / ((a0 - a1) * (a0 - a2))
    t2 = (x - a0) * (x - a2) / ((a1 - a0) * (a1 - a2))
    t3 = (x - a0) * (x - a1) / ((a2 - a0) * (a2 - a1))
    out[mid] = fma(t3, GAUNT[k + 2], fma(t1, GAUNT[k], t2 * GAUNT[k + 1]))
    return out


def brems(te, ne, z):
    """Bremsstrahlung (W) per ion of charge z at te (eV) and ne (cm-3),
    as EIRENE computes it."""
    if z == 0.0:
        return np.zeros(np.shape(te))
    z2 = z * z
    return 1.54e-32 * fpow(te, 0.5) * z2 * gaunt(z2 * 13.6 / te) * ne


@formula("ebrm", NS, "species",
         "Bremsstrahlung per ion as Eirene computes it (W)")
def _ebrm(r):
    """Per charged species at the Te EIRENE gets (between eirene_te_min
    and eirene_te_max) and ne in cm-3."""
    tmin = r.b2mn.get_real("eirene_te_min", 0.0)
    tmax = r.b2mn.get_real("eirene_te_max", 1.0e30)
    te = np.maximum(np.minimum(np.asarray(r.te, float) / QE, tmax), tmin)
    ne = np.asarray(r.ne, float) * 1.0e-6
    out = np.zeros((r.mesh.nCv, r.ns))
    k = kernels.load("atomic")
    for s in range(r.ns):
        if r.zamin[s] <= 0.0:
            continue
        out[:, s] = k.brems(te=te, ne=ne, z=float(r.zamin[s])) \
            if k is not None else brems(te, ne, r.zamin[s])
    return out
