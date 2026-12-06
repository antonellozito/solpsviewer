"""The chord words of b2plot: chmf (the part of a chord of the *.chords
files in each cell) and echmf (in each EIRENE triangle). A chord of set
iset (the files in their order, from 1) and number ich (its line in the
file) is cut into npoints equal parts (npoints of the file); the middle
of each part, at R = sqrt(x^2 + y^2) and Z = z, adds 1/npoints to the
cell or triangle that holds it. A cell or triangle is looked for as
b2plot does: the R-Z box of the mesh cut into 200 x 200 squares, the
cells or triangles that reach each square in their order, the last one
tried first, the winding angle of the cell's faces or the sides of the
triangle telling whether it holds the point."""

import math

import numpy as np

from .. import kernels
from ..files import extras
from ..files import eirene as efiles
from .eirene import BLANK, EField, eword
from .stack import StackError, op

LNGCOV, LNGIND = 200, 500000
SCALE = float(LNGCOV) * 0.999999
TWO_PI = 2.0 * 3.141592653589793238462643383280
NEXT = (1, 2, 0)


class Grid:
    """The squares of the R-Z box (bounds) with the polygons (from 1)
    that reach each, in the order b2plot links them; edges(k): the sides
    (r1, z1, r2, z2) of polygon k in their order."""

    def __init__(self, rs, zs, npoly, edges):
        self.rmin, self.rmax = float(np.min(rs)), float(np.max(rs))
        self.zmin, self.zmax = float(np.min(zs)), float(np.max(zs))
        self.last = 1
        k = kernels.load("chords")
        if k is not None:
            ptr, sides = [1], []
            for p in range(1, npoly + 1):
                sides += edges(p)
                ptr.append(len(sides) + 1)
            sides = np.array(sides, float).reshape(-1, 4)
            got = k.chord_cover(np.array(ptr, np.int32),
                                np.asfortranarray(sides.T), self.bounds)
            head, nxt, poly, npos = got
            if npos < 0:
                raise StackError("increase lngind")
            self.lists = None
            self.links = (head, nxt[:npos], poly[:npos])
            return
        self.links = None
        self.lists = {}
        npos = 0
        for p in range(1, npoly + 1):
            for sq in self._squares(edges(p)):
                npos += 1
                if npos > LNGIND:
                    raise StackError("increase lngind")
                self.lists.setdefault(sq, []).append(p)

    @property
    def bounds(self):
        return np.array([self.rmin, self.rmax, self.zmin, self.zmax])

    def ir(self, r):
        return int(math.fma((r - self.rmin) / (self.rmax - self.rmin) *
                            float(LNGCOV), 0.999999, 1.0))

    def iz(self, z):
        return int(math.fma((z - self.zmin) / (self.zmax - self.zmin) *
                            float(LNGCOV), 0.999999, 1.0))

    def rpos(self, i):
        return self.rmin + (float(i - 1) * (self.rmax - self.rmin)) / SCALE

    def zpos(self, i):
        return self.zmin + (float(i - 1) * (self.zmax - self.zmin)) / SCALE

    def _squares(self, sides):
        """The squares a polygon reaches: per row the columns between the
        first and the last its sides reach."""
        xmin, xmax = {}, {}
        rows = [LNGCOV + 1, 0]

        def mark(iz, a, b):
            rows[0], rows[1] = min(rows[0], iz), max(rows[1], iz)
            xmin[iz] = min(xmin.get(iz, LNGCOV + 1), a)
            xmax[iz] = max(xmax.get(iz, 0), b)

        for r1, z1, r2, z2 in sides:
            ir, iz = self.ir(r1), self.iz(z1)
            mark(iz, ir, ir)
            for ir in range(self.ir(min(r1, r2)) + 1,
                            self.ir(max(r1, r2)) + 1):
                z = math.fma((z2 - z1) / (r2 - r1), self.rpos(ir) - r1, z1)
                mark(self.iz(z), ir - 1, ir)
            for iz in range(self.iz(min(z1, z2)) + 1,
                            self.iz(max(z1, z2)) + 1):
                r = math.fma((r2 - r1) / (z2 - z1), self.zpos(iz) - z1, r1)
                ir = self.ir(r)
                rows[0], rows[1] = min(rows[0], iz - 1), max(rows[1], iz)
                for j in (iz - 1, iz):
                    xmin[j] = min(xmin.get(j, LNGCOV + 1), ir)
                    xmax[j] = max(xmax.get(j, 0), ir)
        out = []
        for iz in range(rows[0], rows[1] + 1):
            for ir in range(xmin.get(iz, LNGCOV + 1), xmax.get(iz, 0) + 1):
                out.append((ir, iz))
        return out

    def find(self, x, y, z, inside):
        """The polygon (from 1) holding the point, 0 for none."""
        r = math.sqrt(math.fma(x, x, y * y))
        if r < self.rmin or r > self.rmax or z < self.zmin or \
                z > self.zmax:
            return 0
        chain = self.lists.get((self.ir(r), self.iz(z)), [])
        if chain and inside(r, z, self.last):
            return self.last
        for p in chain:
            self.last = p
            if inside(r, z, p):
                return p
        return 0


def _term(r1, z1, r2, z2, r, z):
    return math.atan2(math.fma(r1 - r, z2 - z, -((z1 - z) * (r2 - r))),
                      math.fma(r1 - r, r2 - r, (z1 - z) * (z2 - z)))


def inside_cell(me, r, z, ic):
    """The winding angle of the faces of cell ic (from 1) around (r, z),
    the faces joined at their vertices in the order they come."""
    if ic <= 0 or ic > me.nCi:
        return False
    p0, n = me.cvFcP[ic - 1]
    faces = me.cvFc[p0 - 1:p0 - 1 + n]
    vx, vy, fv = me.vxX, me.vxY, me.fcVx
    done = [False] * n
    v1, v2 = fv[faces[0] - 1]
    angle = _term(vx[v1 - 1], vy[v1 - 1], vx[v2 - 1], vy[v2 - 1], r, z)
    done[0] = True
    while v1 != v2:
        progress = False
        for i in range(1, n):
            if done[i]:
                continue
            a, b = fv[faces[i] - 1]
            if a == v1:
                p, q, v1 = b, a, b
            elif a == v2:
                p, q, v2 = a, b, b
            elif b == v1:
                p, q, v1 = a, b, a
            elif b == v2:
                p, q, v2 = b, a, a
            else:
                continue
            done[i] = progress = True
            angle = angle + _term(vx[p - 1], vy[p - 1], vx[q - 1],
                                  vy[q - 1], r, z)
        if not progress:            # faces that do not close
            break
    return _nint(angle / TWO_PI) != 0


def inside_triangle(r, z, x1, y1, x2, y2, x3, y3):
    s1 = math.fma(x2 - x1, z - y1, -((y2 - y1) * (r - x1)))
    s2 = math.fma(x3 - x2, z - y2, -((y3 - y2) * (r - x2)))
    s3 = math.fma(x1 - x3, z - y3, -((y1 - y3) * (r - x3)))
    return (s1 <= 0 and s2 <= 0 and s3 <= 0) or \
        (s1 >= 0 and s2 >= 0 and s3 >= 0)


def _nint(x):
    return int(math.copysign(math.floor(abs(x) + 0.5), x))


# ------------------------------------------------------------- the grids
def cell_grid(r):
    if "_chordcells" not in r.__dict__:
        me = r.mesh

        def edges(ic):
            p0, n = me.cvFcP[ic - 1]
            out = []
            for f in me.cvFc[p0 - 1:p0 - 1 + n]:
                a, b = me.fcVx[f - 1]
                out.append((me.vxX[a - 1], me.vxY[a - 1], me.vxX[b - 1],
                            me.vxY[b - 1]))
            return out
        r.__dict__["_chordcells"] = Grid(me.vxX, me.vxY, me.nCi, edges)
    return r.__dict__["_chordcells"]


def triangle_grid(r):
    """(grid, triangles) of the EIRENE triangles."""
    if "_chordtria" not in r.__dict__:
        tri = efiles.triangles(r.folder)

        def edges(t):
            c = tri.corners[t - 1]
            return [(tri.r[c[i] - 1], tri.z[c[i] - 1], tri.r[c[NEXT[i]] - 1],
                     tri.z[c[NEXT[i]] - 1]) for i in range(3)]
        r.__dict__["_chordtria"] = (Grid(tri.r, tri.z, len(tri.corners),
                                         edges), tri)
    return r.__dict__["_chordtria"]


# ---------------------------------------------------------------- weights
def chord_points(folder, iset, ich):
    """(points (3, n), 1/npoints) of the middles of the parts of the
    chords ich of set iset, in their order."""
    try:
        sets, _ = extras.chord_sets(folder)
    except ValueError as err:
        raise StackError(str(err))
    pts = []
    step = 1.0
    if 1 <= iset <= len(sets):
        label, npnt, rows = sets[iset - 1]
        if 1 <= ich <= len(rows):
            npnt = max(abs(npnt), 1)
            step = 1.0 / float(npnt)
            a, b = rows[ich - 1, 0:3], rows[ich - 1, 3:6]
            p = a.copy()
            for i in range(1, npnt + 1):
                t = float(i) / float(npnt)
                q = np.array([math.fma(t, b[j] - a[j], a[j])
                              for j in range(3)])
                pts.append(0.5 * (p + q))
                p = q
    return np.array(pts).reshape(-1, 3).T, step


def weights(grid, n, pts, step, inside, kernel_find):
    w = np.zeros(n)
    k = kernels.load("chords")
    if k is not None and pts.shape[1]:
        found, grid.last = kernel_find(k, pts, grid)
    else:
        found = [grid.find(x, y, z, inside) for x, y, z in pts.T]
    for ic in found:
        if 1 <= ic <= n:
            w[ic - 1] = w[ic - 1] + step
    return w


@op("chmf")
def _chmf(m):
    m.need(ints=2)
    r = m.run
    iset, ich = m.ints[-2], m.ints[-1]
    pts, step = chord_points(r.folder, iset, ich)
    me = r.mesh
    grid = cell_grid(r)

    def find(k, p, g):
        head, nxt, poly = g.links
        return k.chord_find_cells(p[0], p[1], p[2], g.bounds, head, nxt,
                                  poly, me.nCi, np.asfortranarray(me.cvFcP),
                                  me.cvFc, np.asfortranarray(me.fcVx),
                                  me.vxX, me.vxY, g.last)
    w = weights(grid, me.nCv, pts, step,
                lambda rr, zz, ic: inside_cell(me, rr, zz, ic), find)
    m.push(w, r.texts.blank)
    m.work[-1].label = "Contribution of chord %d of set %d" % (ich, iset)
    m.pop_ints(2)


@eword("echmf")
def _echmf(m):
    m.need(ints=2)
    r = m.run
    iset, ich = m.ints[-2], m.ints[-1]
    pts, step = chord_points(r.folder, iset, ich)
    grid, tri = triangle_grid(r)

    def inside(rr, zz, t):
        c = tri.corners[t - 1]
        return inside_triangle(rr, zz, tri.r[c[0] - 1], tri.z[c[0] - 1],
                               tri.r[c[1] - 1], tri.z[c[1] - 1],
                               tri.r[c[2] - 1], tri.z[c[2] - 1])

    def find(k, p, g):
        head, nxt, poly = g.links
        return k.chord_find_triangles(p[0], p[1], p[2], g.bounds, head, nxt,
                                      poly, np.asfortranarray(
                                          np.asarray(tri.corners).T),
                                      tri.r, tri.z, g.last)
    w = weights(grid, len(tri.corners), pts, step, inside, find)
    m.ework.append(EField(w, BLANK, "Contribution of chord %d of set %d"
                          % (ich, iset)))
    m.pop_ints(2)
