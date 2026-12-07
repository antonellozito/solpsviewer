"""The plate model of the wall heat (engine.wallheat): the temperatures
through the depth of a wall element, a plate of the bulk material of the
element under a heat flux on its surface. Conductivity and heat capacity
are the polynomials of the material's Bulk_properties file in the
temperature (K or C as the file says), the density a constant; the
surface loses grey-body radiation to the backplate temperature and the
heat of the atoms it evaporates; the back is in contact with a coolant
or support at the backplate temperature through a fixed conductance.

Finite volumes on the depth points (node i holds the depth between the
midpoints to its neighbours; between nodes the harmonic mean of their
conductivities), so that the energy is conserved exactly. Steady: Newton
iterations (tridiagonal Jacobian by differences, steps of at most 500 K,
backtracking). In time: implicit steps in enthalpy form, each taken
whole and as two halves, their difference (1e-2 K) setting the next step
and the enthalpies extrapolated from both.

An element's data are one vector (params, its slots below); the Fortran
kernel group plate has the same algorithms and gives the same numbers."""

import math

import numpy as np

from .. import kernels
from .run import C, KBOLT, PI

# the slots of an element's parameter vector
KAPPA, KPERP, CP, FORMAT, CELSIUS, RHO, EMIS, TBACK, CONTACT, TVAP, \
    VAPA, VAPB, EVAP, RADC = 0, 5, 10, 14, 15, 16, 17, 18, 19, 20, 21, 22, \
    23, 24
NPM = 25
H_PLANCK = 6.62607015e-34
SB = PI ** 5 * (2.0 / 15.0) * (KBOLT / H_PLANCK) ** 3 * KBOLT / C ** 2
# contact conductance of the back (W m^-2 K^-1) without one given:
# inertial cooling (a residual contact), active cooling
INERTIAL, ACTIVE = 100.0, 8.0e4
TOL = 1.0e-2                    # K, the time steps
GX = (-0.906179845938664, -0.538469310105683, 0.0, 0.538469310105683,
      0.906179845938664)
GW = (0.236926885056189, 0.478628670499366, 0.568888888888889,
      0.478628670499366, 0.236926885056189)


class PlateError(RuntimeError):
    """A computation that cannot go on (the message says why)."""


def depth_grid(thick, nd, linlog, ratio):
    """The nd depth points of a plate thick deep: uniform (linlog 1), or
    growing geometrically by ratio over the plate."""
    x = np.zeros(nd)
    for i in range(2, nd):
        if linlog == 1:
            x[i - 1] = thick * float(i - 1) / float(nd - 1)
        else:
            # the exponent in single precision
            f = float(np.float32(i - 1) / np.float32(nd - 1))
            x[i - 1] = thick * (ratio ** f - 1.0) / (ratio - 1.0)
    x[nd - 1] = thick
    return x


def _t(pm, t):
    return t - 273.15 if pm[CELSIUS] else t


def kappa(pm, t, k0=KAPPA):
    a = pm[k0:k0 + 5]
    x = _t(pm, t)
    return a[0] + (a[1] + (a[2] + (a[3] + a[4] * x) * x) * x) * x


def kappa_perp(pm, t):
    return kappa(pm, t, KPERP)


def cp(pm, t):
    b = pm[CP:CP + 4]
    x = _t(pm, t)
    if pm[FORMAT] == 1:
        return b[0] + (b[1] + (b[2] + b[3] * x) * x) * x
    return b[0] + b[1] * x - b[2] / (x * x)


def qrad(pm, t):
    tw = pm[TBACK]
    return pm[RADC] * ((t * t) * (t * t) - (tw * tw) * (tw * tw))


def qevap(pm, t):
    if pm[EVAP] == 0.0:
        return 0.0 * t
    tv = np.minimum(pm[TVAP], t)
    return pm[EVAP] * 10.0 ** (pm[VAPA] / tv + pm[VAPB]) / np.sqrt(tv)


def enthalpy(pm, a, b):
    """The enthalpy change (J/kg) from temperature a to b (five-point
    Gauss, exact for cubic heat capacities)."""
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    s = 0.0
    for x, w in zip(GX, GW):
        s = s + w * cp(pm, mid + half * x)
    return half * s


def widths(x):
    """The control lengths of the points x."""
    n = len(x)
    w = np.empty(n)
    w[0] = 0.5 * (x[1] - x[0])
    w[n - 1] = 0.5 * (x[n - 1] - x[n - 2])
    w[1:n - 1] = 0.5 * (x[2:] - x[:n - 2])
    return w


def fluxes(pm, x, q, u):
    """f (n+1): into the surface (q less radiation and evaporation),
    between neighbours, out through the back."""
    n = len(u)
    f = np.empty(n + 1)
    f[0] = q - qrad(pm, u[0]) - qevap(pm, u[0])
    k = kappa(pm, u)
    k1, k2 = k[:n - 1], k[1:]
    f[1:n] = 2.0 * k1 * k2 / ((k1 + k2) * (x[1:] - x[:n - 1])) * \
        (u[:n - 1] - u[1:])
    f[n] = pm[CONTACT] * (u[n - 1] - pm[TBACK])
    return f


def _thomas(sub, dia, sup, r):
    n = len(r)
    cc = np.empty(n)
    du = np.empty(n)
    cc[0] = sup[0] / dia[0]
    du[0] = -r[0] / dia[0]
    for i in range(1, n):
        denom = dia[i] - sub[i] * cc[i - 1]
        if i < n - 1:
            cc[i] = sup[i] / denom
        du[i] = (-r[i] - sub[i] * du[i - 1]) / denom
    for i in range(n - 2, -1, -1):
        du[i] = du[i] - cc[i] * du[i + 1]
    return du


def _jacobian(pm, x, q, u, rf, sign, dia):
    """sub, dia, sup of d(sign (f(i-1) - f(i)))/du by differences (three
    colours of nodes), dia added to the given one."""
    n = len(u)
    sub = np.zeros(n)
    sup = np.zeros(n)
    for m in range(3):
        un = u.copy()
        j = np.arange(m, n, 3)
        un[j] = u[j] + 1.0e-6 * np.maximum(np.abs(u[j]), 1.0)
        f = fluxes(pm, x, q, un)
        rp = sign * (f[:n] - f[1:])
        for jj in j:
            d = un[jj] - u[jj]
            dia[jj] = dia[jj] + (rp[jj] - rf[jj]) / d
            if jj > 0:
                sup[jj - 1] = (rp[jj - 1] - rf[jj - 1]) / d
            if jj < n - 1:
                sub[jj + 1] = (rp[jj + 1] - rf[jj + 1]) / d
    return sub, dia, sup


def steady(pm, x, q, tp=None):
    """(temperatures, converged, residual, capped): the steady state
    under q (W/m^2) from tp if given, capped at the vaporisation
    temperature (capped: it was above)."""
    n = len(x)
    tv = pm[TVAP]
    xn = x[n - 1]
    if tp is not None and tp[0] > 0.0:
        u = np.array(tp, float)
    else:
        hb = pm[CONTACT]
        if hb > 0.0:
            tb = pm[TBACK] + max(q, 0.0) / hb
            k0 = kappa(pm, tb)
            u = np.minimum(tb + max(q, 0.0) * (xn - x) / k0, tv)
        else:
            # insulated: where radiation and evaporation take q away
            lo, hi = pm[TBACK], tv
            for _ in range(100):
                mid = 0.5 * (lo + hi)
                if qrad(pm, mid) + qevap(pm, mid) < q:
                    lo = mid
                else:
                    hi = mid
            u = np.full(n, 0.5 * (lo + hi))
    tol = 1.0e-10 * max(abs(q), 1.0)
    f = fluxes(pm, x, q, u)
    r = f[:n] - f[1:]
    rnorm = np.max(np.abs(r))
    ok = rnorm <= tol
    it = 0
    while not ok and it < 200:
        it += 1
        sub, dia, sup = _jacobian(pm, x, q, u, r, 1.0, np.zeros(n))
        du = _thomas(sub, dia, sup, r)
        step = np.max(np.abs(du))
        if step <= 1.0e-11 * np.max(np.abs(u)):
            u = u + du
            f = fluxes(pm, x, q, u)
            r = f[:n] - f[1:]
            rnorm = np.max(np.abs(r))
            ok = True
            break
        lam = min(1.0, 500.0 / max(step, 1.0e-300))
        for _ in range(40):
            un = np.maximum(u + lam * du, 1.0)
            f = fluxes(pm, x, q, un)
            rp = f[:n] - f[1:]
            rnew = np.max(np.abs(rp))
            if rnew < rnorm or rnew <= tol:
                break
            lam = 0.5 * lam
        u, r, rnorm = un, rp, rnew
        ok = rnorm <= tol or lam * step <= 1.0e-12 * np.max(u)
    return np.minimum(u, tv), bool(ok), float(rnorm), bool(np.max(u) > tv)


def _be(pm, x, q, u0, h, rv):
    """One implicit step h from u0: (u, ok)."""
    n = len(u0)
    u = u0.copy()
    for _ in range(60):
        f = fluxes(pm, x, q, u)
        rf = -(f[:n] - f[1:])
        r = rv * enthalpy(pm, u0, u) + rf
        sub, dia, sup = _jacobian(pm, x, q, u, rf, -1.0, rv * cp(pm, u))
        du = _thomas(sub, dia, sup, r)
        step = np.max(np.abs(du))
        if not step < 1.0e30:
            return u, False
        if step > 500.0:
            du = du * 500.0 / step
        u = u + du
        if np.min(u) <= 0.0:
            return u, False
        if step <= 1.0e-10 * max(np.max(np.abs(u)), 1.0):
            return u, True
    return u, False


def extrapolate(pm, u, u2, uf):
    """The temperatures of the enthalpies 2 H(u2) - H(uf) (from u),
    by Newton; u2 where that fails."""
    dh = 2.0 * enthalpy(pm, u, u2) - enthalpy(pm, u, uf)
    ue = 2.0 * u2 - uf
    out = u2.copy()
    for i in np.ndindex(u.shape):
        e = ue[i]
        d = 0.0
        for _ in range(30):
            d = (dh[i] - enthalpy(pm, u[i], e)) / cp(pm, e)
            e = e + d
            if abs(d) <= 1.0e-12 * abs(e):
                break
        if e > 0.0 and abs(d) <= 1.0e-9 * abs(e):
            out[i] = e
    return out


def step_control(dt, h0, take, merge, what):
    """Implicit steps over dt from h0: take(h) gives (whole, two
    halves, ok) from the present state, merge(whole, halves) moves it
    on; the step follows the difference to TOL. Gives the steps taken
    and rejected."""
    h = h0
    t = 0.0
    nstep = nrej = 0
    while dt - t > 1.0e-12 * dt:
        h = min(h, dt - t)
        uf, u2, ok = take(h)
        if not ok:
            h = 0.25 * h
            nrej += 1
            if not (h > 1.0e-14 * dt and nrej < 100000):
                raise PlateError("%s: no convergence" % what)
            continue
        err = np.max(np.abs(u2 - uf))
        if err <= TOL or h <= 1.0e-14 * dt:
            merge(uf, u2)
            t = t + h
            nstep += 1
            h = h * min(4.0, max(0.5, 0.9 * math.sqrt(TOL / max(err,
                                                               1.0e-300))))
        else:
            h = h * max(0.1, 0.9 * math.sqrt(TOL / err))
            nrej += 1
    return nstep, nrej


def transient(pm, x, q, dt, u):
    """The temperatures after dt (s) under q from u, capped at the
    vaporisation temperature."""
    u = np.array(u, float)
    if dt <= 0.0:
        return u
    n = len(u)
    dx = x[1:] - x[:n - 1]
    alpha = kappa(pm, u[:n - 1]) / (pm[RHO] * cp(pm, u[:n - 1]))
    hexp = dt
    for i in range(n - 1):
        hexp = min(hexp, 0.25 * (dx[i] * dx[i]) / max(alpha[i], 1.0e-30))
    w = widths(x)
    state = [u]

    def take(h):
        a = state[0]
        uf, ok1 = _be(pm, x, q, a, h, pm[RHO] * w / h)
        uh, ok2 = _be(pm, x, q, a, 0.5 * h, pm[RHO] * w / (0.5 * h))
        u2, ok3 = (_be(pm, x, q, uh, 0.5 * h, pm[RHO] * w / (0.5 * h))
                   if ok2 else (uh, False))
        return uf, u2, ok1 and ok2 and ok3

    def merge(uf, u2):
        state[0] = extrapolate(pm, state[0], u2, uf)

    step_control(dt, min(dt, 10.0 * hexp), take, merge, "heatdiff1D")
    return np.minimum(state[0], pm[TVAP])


def steady_all(pm, x, q):
    """Steady temperatures (ne, nd) of the elements (pm (ne, NPM), x
    (ne, nd), q (ne)) and their (converged, residual, capped)."""
    ne, nd = x.shape
    k = kernels.load("plate")
    if k is not None:
        t, ok, res, cap = k.plate_steady_all(pm.T, x.T, q)
        return t.T, ok.astype(bool), res, cap.astype(bool)
    t = np.zeros((ne, nd))
    ok, res, cap = np.zeros(ne, bool), np.zeros(ne), np.zeros(ne, bool)
    for e in range(ne):
        t[e], ok[e], res[e], cap[e] = steady(pm[e], x[e], q[e])
    return t, ok, res, cap


def transient_all(pm, x, q, dt, t):
    """The temperatures (ne, nd) of the elements after dt from t."""
    k = kernels.load("plate")
    if k is not None:
        out, err = k.plate_transient_all(pm.T, x.T, q, dt,
                                         np.asfortranarray(t.T))
        if err:
            raise PlateError("heatdiff1D: no convergence")
        return out.T
    return np.array([transient(pm[e], x[e], q[e], dt, t[e])
                     for e in range(len(q))])
