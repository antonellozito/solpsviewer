"""rho_p and flux surfaces on both sides: psi_N of the entry from the (R, Z)
map of its equilibrium IDS, of the run from the map of rzpsi.dat (PsiMap),
both at the same points (cell centres, face midpoints); a flux surface as the
contour psi_N = rho_p^2 of each map, kept where it is inside the grid, its
points ordered from the inner target to the outer one (open surfaces) or
from the X-point by the high-field side (closed ones), with the
normalised poloidal length and, where the field is known on both sides,
the normalised parallel length."""

from dataclasses import dataclass

import numpy as np


class EntryMap:
    """psi_N on the (R, Z) map of the equilibrium IDS (reader.equilibrium):
    (psi - psi_axis) / (psi_boundary - psi_axis) in any COCOS; Bp from the
    gradient of psi (COCOS 11 and 17 of the Data Dictionary: psi in Wb,
    Bp = |grad psi| / (2 pi R)), Bt = |b0 r0| / R."""

    def __init__(self, eq):
        self.r = np.asarray(eq["r"], float)
        self.z = np.asarray(eq["z"], float)
        psi = np.asarray(eq["psi"], float)          # (nr, nz)
        self.psi = psi
        self.axis, self.boundary = eq["psi_axis"], eq["psi_boundary"]
        self.psin = ((psi - self.axis) / (self.boundary - self.axis)).T
        self.b0r0 = abs(eq["b0"] * eq["r0"]) if eq.get("b0") is not None \
            and eq.get("r0") is not None else None
        gz, gr = np.gradient(psi.T, self.z, self.r)
        self.grad = np.hypot(gr, gz)                 # (nz, nr)

    def _bilinear(self, field, r, z):
        r, z = np.asarray(r, float), np.asarray(z, float)
        i = np.clip(np.searchsorted(self.r, r) - 1, 0, len(self.r) - 2)
        j = np.clip(np.searchsorted(self.z, z) - 1, 0, len(self.z) - 2)
        u = (r - self.r[i]) / (self.r[i + 1] - self.r[i])
        v = (z - self.z[j]) / (self.z[j + 1] - self.z[j])
        out = ((1 - u) * (1 - v) * field[j, i] + u * (1 - v) *
               field[j, i + 1] + (1 - u) * v * field[j + 1, i] +
               u * v * field[j + 1, i + 1])
        inside = (r >= self.r[0]) & (r <= self.r[-1]) & \
            (z >= self.z[0]) & (z <= self.z[-1])
        return np.where(inside, out, np.nan)

    def values(self, r, z):
        return self._bilinear(self.psin, r, z)

    def pitch(self, r, z):
        """Bp / B at the points, None without the vacuum field."""
        if self.b0r0 is None:
            return None
        r = np.asarray(r, float)
        bp = self._bilinear(self.grad, r, z) / (2 * np.pi * r)
        bt = self.b0r0 / r
        return bp / np.hypot(bp, bt)


def rhop(psin):
    p = np.asarray(psin, float)
    return np.where(p >= 0, np.sqrt(np.abs(p)), np.nan)


@dataclass
class Surface:
    """Points along a flux surface inside the grid, the cell of each
    (rows), the normalised poloidal length, the normalised parallel length
    (None without the field), whether it is closed."""
    points: np.ndarray
    cells: np.ndarray
    poloidal: np.ndarray
    parallel: np.ndarray = None
    closed: bool = False


def contour(r, z, psin, level):
    """The polylines of psi_N = level on a map ((nz, nr) values)."""
    import contourpy
    gen = contourpy.contour_generator(np.asarray(r, float),
                                      np.asarray(z, float),
                                      np.asarray(psin, float))
    return [np.asarray(p, float) for p in gen.lines(level) if len(p) > 2]


def surface(lines, finder, start, xpoint=None, pitch=None, step=None):
    """The longest piece of the contour lines inside the grid (finder:
    points -> cell rows, -1 outside), resampled every step metres, ordered
    from the point nearest start (open) or from the X-point by smaller R
    (closed); pitch(points, cells): Bp / B (None: no parallel length)."""
    best = None
    for line in lines:
        if step:
            seg = np.hypot(*np.diff(line, axis=0).T)
            s = np.concatenate(([0.0], np.cumsum(seg)))
            n = max(int(s[-1] / step), 2)
            t = np.linspace(0.0, s[-1], n + 1)
            line = np.column_stack((np.interp(t, s, line[:, 0]),
                                    np.interp(t, s, line[:, 1])))
        cells = np.asarray(finder(line[:, 0], line[:, 1]))
        inside = cells >= 0
        closed = bool(np.hypot(*(line[0] - line[-1])) < 1e-9 and
                      inside.all())
        # pieces inside
        k = np.flatnonzero(np.diff(np.concatenate(([0], inside.astype(int),
                                                   [0]))))
        for a, b in zip(k[::2], k[1::2]):
            if best is None or b - a > len(best[0]):
                best = (line[a:b], cells[a:b], closed and a == 0 and
                        b == len(line))
    if best is None or len(best[0]) < 3:
        return None
    pts, cells, closed = best
    if closed:
        pts, cells = pts[:-1], cells[:-1]
        x0 = np.asarray(xpoint, float) if xpoint is not None else \
            pts[np.argmin(pts[:, 1])]
        k = int(np.argmin(np.hypot(*(pts - x0).T)))
        pts, cells = np.roll(pts, -k, 0), np.roll(cells, -k)
        half = len(pts) // 2
        if pts[1:half, 0].mean() > pts[half:, 0].mean():
            pts = np.vstack([pts[:1], pts[1:][::-1]])
            cells = np.concatenate([cells[:1], cells[1:][::-1]])
        pts = np.vstack([pts, pts[:1]])
        cells = np.concatenate([cells, cells[:1]])
    elif start is not None:
        s0 = np.asarray(start, float)
        if np.hypot(*(pts[-1] - s0)) < np.hypot(*(pts[0] - s0)):
            pts, cells = pts[::-1], cells[::-1]
    dl = np.hypot(*np.diff(pts, axis=0).T)
    s = np.concatenate(([0.0], np.cumsum(dl)))
    out = Surface(pts, cells, s / s[-1], None, closed)
    if pitch is not None:
        mid = 0.5 * (pts[1:] + pts[:-1])
        p = pitch(mid, cells[:-1])
        if p is not None and np.all(np.isfinite(p)) and np.all(p > 0):
            sp = np.concatenate(([0.0], np.cumsum(dl / p)))
            out.parallel = sp / sp[-1]
    return out
