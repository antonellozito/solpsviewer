"""Cubic splines through table values as the ADAS atomic data are
interpolated: the derivatives at the knots from the tridiagonal system
with an end condition at the first knot (opt 0: second derivative zero,
opt 4: first derivative zero), the last end from the data, and the
spline continued linearly beyond the first and the last knot. Every
operation in the order (and with the rounding) of the compiled ADAS
routines; the values may be numbers or arrays over the cells."""

import numpy as np

# Q(1), D2(1)*H(2), D3(1) of the end condition at the first knot
FIRST = {0: (-0.5, 1.5, 0.0), 4: (0.0, 0.0, 0.0)}


def setup(x, opt=0):
    """The knot quantities (x, h, q, d1, d2, d3), 1-based lists."""
    n = len(x)
    h, q = [0.0] * (n + 1), [0.0] * (n + 1)
    d1, d2, d3 = [0.0] * (n + 1), [0.0] * (n + 1), [0.0] * (n + 1)
    x = [0.0] + [float(v) for v in x]
    q1, d21, d31 = FIRST[opt]
    h[2] = x[2] - x[1]
    q[1] = q1
    d2[1] = d21 / h[2]
    d3[1] = d31
    for i in range(2, n):
        h[i + 1] = x[i + 1] - x[i]
        t1 = 1.0 / (h[i + 1] + h[i])
        t2 = h[i + 1] * t1
        t3 = 1.0 - t2
        t4 = 1.0 / ((t2 * q[i - 1]) + 2.0)
        q[i] = -(t3 * t4)
        d1[i] = ((3.0 * t4) * t2) / h[i]
        d2[i] = ((3.0 * t4) * t3) / h[i + 1]
        d3[i] = t2 * t4
    t4 = 1.0 / (q[n - 1] + 2.0)
    d1[n] = (3.0 * t4) / h[n]
    d3[n] = t4
    return x, h, q, d1, d2, d3


def slopes(knots, y):
    """The derivatives at the knots of the spline through y (y[1..n],
    y[0] unused)."""
    x, h, q, d1, d2, d3 = knots
    n = len(x) - 1
    dely, u = [0.0] * (n + 1), [0.0] * (n + 1)
    dely[2] = y[2] - y[1]
    u[1] = (d2[1] * dely[2]) + d3[1]
    for i in range(2, n):
        dely[i + 1] = y[i + 1] - y[i]
        u[i] = ((d1[i] * dely[i]) + (d2[i] * dely[i + 1])) - \
            (d3[i] * u[i - 1])
    u[n] = (d1[n] * dely[n]) - (d3[n] * u[n - 1])
    dy = [0.0] * (n + 1)
    dy[n] = u[n]
    for i in range(n - 1, 0, -1):
        dy[i] = (q[i] * dy[i + 1]) + u[i]
    return dy


def evaluate(knots, y, dy, xk):
    """The spline at the points xk (an array over the cells)."""
    x, h = np.array(knots[0]), np.array(knots[1])
    n = len(x) - 1
    with np.errstate(all="ignore"):
        hi, lo = xk >= x[n], xk <= x[1]
        inner = ~hi & ~lo
        inter = np.searchsorted(x[1:], xk, side="right") + 1
        inter = np.where(hi, n, np.where(lo, 2, np.clip(inter, 2, n)))
        dl1 = (x[inter] - xk) / h[inter]
        dl2 = 1.0 - dl1
        dl3 = (h[inter] * dl1) * dl2
        c3 = (dl1 * dl1) * ((1.0 + dl2) + dl2)
        a1 = np.where(inner, dl1 * dl3, np.where(lo, xk - x[1], 0.0))
        a2 = np.where(inner, -(dl2 * dl3), np.where(hi, xk - x[n], 0.0))
        a3 = np.where(inner, c3, np.where(lo, 1.0, 0.0))
        a4 = np.where(inner, 1.0 - c3, np.where(hi, 1.0, 0.0))
        a1 = np.where(lo & (xk == x[1]), 0.0, a1)
        a2 = np.where(hi & (xk == x[n]), 0.0, a2)
        ya, yb = _pick(y, inter - 1), _pick(y, inter)
        da, db = _pick(dy, inter - 1), _pick(dy, inter)
        return (((a1 * da) + (a2 * db)) + (a3 * ya)) + (a4 * yb)


def _pick(vals, idx):
    """vals[idx] per cell: vals a 1-based list of numbers or of cell
    arrays."""
    if np.ndim(vals[1]) == 0:
        return np.array([0.0] + [float(v) for v in vals[1:]])[idx]
    stack = np.array([np.zeros_like(vals[1])] + list(vals[1:]))
    return stack[idx, np.arange(len(idx))]


def table2d(xt, xd, tab, at, ad, opt=0):
    """The table tab[temperature, density] at (at, ad) of the cells: a
    spline in the first variable at each density, then in the second."""
    st = setup(xt, opt)
    ypass = []
    for d in range(len(xd)):
        y = [0.0] + [float(v) for v in tab[:, d]]
        ypass.append(evaluate(st, y, slopes(st, y), at))
    sd = setup(xd, opt)
    y = [None] + ypass
    return evaluate(sd, y, slopes(sd, y), ad)
