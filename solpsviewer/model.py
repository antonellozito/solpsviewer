"""What the GUI keeps of the b2plot data messages: grid, EIRENE mesh,
psi map, movie files, fields and vectors, built from the decoded
messages (b2plot.protocol)."""

import re
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np


@dataclass
class Geometry:
    """B2.5 grid as plotted by b2plot (cells with a region number)."""
    vx: np.ndarray              # (nVx, 2) vertex coordinates
    psi: np.ndarray             # the vertex flux as b2plot sends it or None
    cells: np.ndarray           # (ncell,) cell numbers iCv, 1-based
    polygons: list              # ncell arrays (nv, 2)
    centres: np.ndarray         # (ncell, 2)
    region: np.ndarray
    ix: np.ndarray              # classical grid indices or -1
    iy: np.ndarray
    xpoints: np.ndarray         # (nxpt, 2)
    classical: bool
    triangles: np.ndarray       # (ntri, 3) fan triangles of the cells
    tri_cell: np.ndarray        # (ntri,) row of the cell of each triangle
    visible: np.ndarray = None  # cells with an area (not degenerate guards)
    corners: list = None        # ncell arrays of vertex rows (0-based)
    psin: np.ndarray = None     # psi_N at the vertices (set_psin) or None

    @property
    def bbox(self):
        lo, hi = self.vx[self.used].min(axis=0), self.vx[self.used].max(axis=0)
        return float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1])

    @property
    def used(self):
        return np.unique(self.triangles)

    @cached_property
    def finder(self):
        """Point -> row of triangles (-1 outside), with vertices at the
        same point merged (a grid can have two, e.g. at the tip of a
        limiter, which matplotlib rejects as an invalid triangulation)."""
        import matplotlib.tri as mtri
        xy, same = np.unique(self.vx, axis=0, return_inverse=True)
        t = same.reshape(-1)[self.triangles]
        flat = (t[:, 0] == t[:, 1]) | (t[:, 1] == t[:, 2]) | \
            (t[:, 2] == t[:, 0])
        return mtri.Triangulation(xy[:, 0], xy[:, 1], t,
                                  mask=flat).get_trifinder()

    def trifinder(self, tri):
        """finder as the TriFinder of tri, a triangulation of the cells
        (rows of triangles, maybe masked) for the matplotlib interpolators:
        -1 also in the triangles tri masks."""
        from matplotlib.tri import TriFinder
        find, mask = self.finder, tri.mask

        class CellFinder(TriFinder):
            def __call__(self, x, y):
                it = np.asarray(find(x, y))
                return it if mask is None else \
                    np.where(mask[np.maximum(it, 0)], -1, it)
        return CellFinder(tri)


@dataclass
class PsiMap:
    """Normalised poloidal flux on the box of rzpsi.dat (from b2plot)."""
    r: np.ndarray
    z: np.ndarray
    psin: np.ndarray            # (nz, nr)
    opoint: tuple
    spoint: tuple               # point that defines psiN = 1

    def values(self, r, z):
        """psiN at (r, z) by bilinear interpolation of the map; NaN
        outside the box."""
        r, z = np.asarray(r, float), np.asarray(z, float)
        out = np.full(np.broadcast(r, z).shape, np.nan)
        i = np.searchsorted(self.r, r) - 1
        j = np.searchsorted(self.z, z) - 1
        ok = (i >= 0) & (i < len(self.r) - 1) & (j >= 0) & \
            (j < len(self.z) - 1)
        if not np.any(ok):
            return out
        i, j = np.where(ok, i, 0), np.where(ok, j, 0)
        u = (r - self.r[i]) / (self.r[i + 1] - self.r[i])
        v = (z - self.z[j]) / (self.z[j + 1] - self.z[j])
        p = self.psin
        f = ((1 - u) * (1 - v) * p[j, i] + u * (1 - v) * p[j, i + 1] +
             (1 - u) * v * p[j + 1, i] + u * v * p[j + 1, i + 1])
        return np.where(ok, f, np.nan)

    def rhop(self, r, z):
        """rho poloidal, sqrt(psiN), at (r, z) by bilinear interpolation
        of the map; NaN outside the box or where psiN < 0."""
        f = self.values(r, z)
        out = np.where(f >= 0, np.sqrt(np.abs(f)), np.nan)
        return out if out.shape else float(out)


@dataclass
class Faces:
    """The faces of the B2.5 grid (guifgeom): vertices (rows of
    Geometry.vx), cells (B2.5 numbers iCv, 0: none), area, the projected
    area factors of the poloidal and radial components (fcQalf), label."""
    vx: np.ndarray              # (nFc, 2)
    cells: np.ndarray           # (nFc, 2)
    area: np.ndarray
    qalf: np.ndarray            # (nFc, 2)
    label: np.ndarray

    def density(self, flux):
        """Flux (nFc, 2) through the faces per projected area, as B2.5
        writes its fluxes (divide_by_area): 0 where the factor is 0."""
        a = self.area[:, None] * self.qalf
        return np.where(a != 0, np.asarray(flux, float) /
                        np.where(a != 0, a, 1.0), 0.0)


@dataclass
class FaceField:
    """A face array of the plasma state (guiface): values (ncol, nFc, 2),
    the flux through each face (both components), not per area."""
    name: str
    columns: list
    values: np.ndarray


@dataclass
class TargetFaces:
    """The faces of the grid targets (guitface), one dict per target:
    target (number), name (l, tl, tr, r or empty, as b2time names them),
    face (B2.5 face numbers, 1-based), orient (into the target: +-1), cv
    (the guard cell, by b2mwti_target_offset), cn (the plasma cell), ds
    (m along the target from its strike point, in the order of the faces),
    dst (the face area), dsp (its poloidal projection)."""
    targets: list


def make_target_faces(m):
    out, k = [], 0
    for t, name, n in zip(np.ravel(m.target), m.names, np.ravel(m.nf)):
        part = slice(k, k + int(n))
        k += int(n)
        out.append({"target": int(t), "name": str(name).strip(),
                    **{key: np.asarray(getattr(m, key))[part].astype(
                        int if key in ("face", "orient", "cv", "cn")
                        else float) for key in ("face", "orient", "cv",
                                                "cn", "ds", "dst", "dsp")}})
    return TargetFaces(out)


def make_faces(m):
    return Faces(np.column_stack((m.vx1, m.vx2)).astype(int) - 1,
                 np.column_stack((m.cv1, m.cv2)).astype(int),
                 np.asarray(m.area, float),
                 np.column_stack((m.qalf0, m.qalf1)).astype(float),
                 np.asarray(m.label, int))


def make_face_field(m):
    v = np.asarray(m.values, float).reshape(m.ncol, 2, m.nFc)
    return FaceField(m.fields["name"], [c.strip() for c in m.columns],
                     np.transpose(v, (0, 2, 1)))


@dataclass
class TriMesh:
    """EIRENE triangles (0-based node numbers)."""
    x: np.ndarray
    y: np.ndarray
    triangles: np.ndarray


@dataclass
class MovieVar:
    """One variable of a movie file (MOVIEVAR); location 1 cells, 2 faces
    (sent at the cells), 3 EIRENE tally cells (sent at the triangles)."""
    file: int
    name: str
    long: str
    units: str
    location: int
    ncol: int
    dim: str


@dataclass
class MovieFile:
    """b2movies.nc (file 1) or eirenemovies.nc (file 2) as b2plot found
    it: frame times and usable variables."""
    file: int
    path: str
    times: np.ndarray
    variables: list = field(default_factory=list)

    @property
    def nt(self):
        return len(self.times)


@dataclass
class Field:
    """One b2plot quantity, all species columns."""
    name: str
    label: str
    location: str               # "cells", "triangles" or "wall"
    columns: list
    values: np.ndarray          # (ncol, n)
    vertex: np.ndarray = None   # (ncol, nVx) for cell fields
    ops: tuple = ()             # b2plot operations after the label
    levels: np.ndarray = None   # contour levels b2plot set (clvp, eclvp)
    source: tuple = None        # movie (file, first, last frame)
    segments: np.ndarray = None  # (n, 4) of a wall field not on the wall
    #                              elements of b2plot (R, Z of both ends)

    @property
    def title(self):
        return split_unit(self.label)[0]

    @property
    def unit(self):
        return split_unit(self.label)[1]


@dataclass
class Vector:
    """(R, Z) vector from two b2plot quantities (poloidal and radial, or
    EIRENE Cartesian R and Z)."""
    name: str
    label: str
    columns: list
    vr: np.ndarray              # (ncol, n) at cell centres or triangles
    vz: np.ndarray
    vxr: np.ndarray = None      # (ncol, nVx) at the vertices (cells only)
    vxz: np.ndarray = None
    location: str = "cells"     # "cells" or "triangles"
    ops: tuple = ()
    source: tuple = None        # movie (file, first, last frame)

    @property
    def unit(self):
        return split_unit(self.label)[1]


def split_unit(label):
    """'Electron density (m^{-3})' -> ('Electron density', 'm^{-3}')."""
    m = re.match(r"^(.*?)\s*\(([^()]*)\)\s*$", label.strip())
    return (m.group(1), m.group(2)) if m else (label.strip(), "")


def fan_triangles(nv):
    """Fan triangulation of polygons with nv vertices each."""
    nv = np.asarray(nv)
    starts = np.concatenate(([0], np.cumsum(nv)[:-1]))
    ntri = np.maximum(nv - 2, 0)
    cell = np.repeat(np.arange(len(nv)), ntri)
    first = np.repeat(starts, ntri)
    k = np.arange(ntri.sum()) - np.repeat(np.cumsum(ntri) - ntri, ntri)
    return np.column_stack((first, first + k + 1, first + k + 2)), cell


def _area2(a, b, c):
    """Twice the signed areas of the triangles (a, b, c) of points (..., 2)."""
    return (b[..., 0] - a[..., 0]) * (c[..., 1] - a[..., 1]) - \
        (c[..., 0] - a[..., 0]) * (b[..., 1] - a[..., 1])


def ear_triangles(p):
    """Triangles (index triples into p) of a simple polygon p (n, 2), cut
    off ear by ear (a concave cell, where a fan from its first corner
    would leave the cell); None when it is not simple."""
    n = len(p)
    turn = np.sign(np.sum(_area2(p[0], p[1:-1], p[2:])))
    idx, out = list(range(n)), []
    while len(idx) > 3:
        for k in range(len(idx)):
            a, b, c = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            if np.sign(_area2(p[a], p[b], p[c])) != turn:
                continue                # reflex corner or flat
            rest = [i for i in idx if i not in (a, b, c)]
            q = p[rest]
            if len(q) and np.any(
                    (np.sign(_area2(p[a], p[b], q)) == turn) &
                    (np.sign(_area2(p[b], p[c], q)) == turn) &
                    (np.sign(_area2(p[c], p[a], q)) == turn)):
                continue                # another corner inside the ear
            out.append((a, b, c))
            idx.pop(k)
            break
        else:
            return None
    return out + [tuple(idx)]


def cell_triangles(vx, vlist, nv):
    """Triangles (rows of vlist) of the cells and the cell of each: a fan
    from the first corner, cut ear by ear for the concave cells (a fan
    with triangles of both orientations)."""
    pos, cell = fan_triangles(nv)
    if not len(pos):
        return pos, cell
    p = vx[vlist[pos]]
    a = _area2(p[:, 0], p[:, 1], p[:, 2])
    span = np.ptp(vx, axis=0).max() or 1.0
    sign = np.where(np.abs(a) > 1e-12 * span ** 2, np.sign(a), 0)
    pos_c = np.bincount(cell, sign > 0, len(nv))
    neg_c = np.bincount(cell, sign < 0, len(nv))
    starts = np.concatenate(([0], np.cumsum(nv)[:-1]))
    for c in np.flatnonzero((pos_c > 0) & (neg_c > 0)):
        ears = ear_triangles(vx[vlist[starts[c]:starts[c] + nv[c]]])
        if ears is not None:
            pos[cell == c] = starts[c] + np.asarray(ears)
    return pos, cell


def make_geometry(m):
    vx = np.column_stack((m.vxX, m.vxY)).astype(float)
    vlist = np.asarray(m.vlist) - 1
    pos, cell = cell_triangles(vx, vlist, np.asarray(m.nv))
    offsets = np.cumsum(m.nv)[:-1]
    polygons = np.split(vx[vlist], offsets)
    span = np.ptp(vx, axis=0).max() if len(vx) else 1.0
    area = np.array([0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], -1))
                               - np.dot(p[:, 1], np.roll(p[:, 0], -1)))
                     for p in polygons])
    visible = (np.asarray(m.nv) >= 3) & (area > 1e-12 * span ** 2)
    return Geometry(
        vx=vx, psi=np.asarray(m.psin, float) if m.haspsi else None,
        cells=np.asarray(m.cells), polygons=polygons,
        centres=np.column_stack((m.cx, m.cy)).astype(float),
        region=np.asarray(m.reg), ix=np.asarray(m.ix), iy=np.asarray(m.iy),
        xpoints=np.asarray(m.xpt, float).reshape(-1, 2),
        classical=bool(m.isClassicalGrid), triangles=vlist[pos],
        tri_cell=cell, visible=visible, corners=np.split(vlist, offsets))


MAP_FIT = 0.02                  # psi_N: the map belongs to the grid


def set_psin(geometry, psimap):
    """geometry.psin, psi_N = (psi - psi_O) / (psi_S - psi_O) at the
    vertices, from the flux b2plot sends and the map of rzpsi.dat (None
    without the map or when it does not fit the grid). b2plot sends the
    vertex flux over the flux of the separatrix: psi_N only where psi is 0
    on the magnetic axis, and on some grids with the sign of the flux
    surfaces opposite to that of the vertices. The flux of rzpsi.dat is
    the vertex flux up to its sign and an offset, so psi_N is the affine
    function of the sent values that is 1 at the separatrix point of the
    map (a vertex of the grid) and closest to the map at the vertices.
    Without the vertex flux: the map at the vertices."""
    geometry.psin = None
    if psimap is None:
        return
    vx = geometry.vx
    n = psimap.values(vx[:, 0], vx[:, 1])
    q = geometry.psi
    if q is None:
        geometry.psin = n if np.isfinite(n).any() else None
        return
    ok = np.isfinite(n) & np.isfinite(q)
    if ok.sum() < max(3, ok.size // 2):
        return
    span = np.ptp(vx, axis=0).max() or 1.0
    d = np.hypot(vx[:, 0] - psimap.spoint[0], vx[:, 1] - psimap.spoint[1])
    k = int(np.argmin(d))
    if d[k] <= 1e-6 * span and np.isfinite(q[k]):
        x = q[ok] - q[k]
        a = float(np.dot(x, n[ok] - 1.0) / (np.dot(x, x) or 1.0))
        psin = 1.0 + a * (q - q[k])
    else:
        a, b = np.polyfit(q[ok], n[ok], 1)
        psin = a * q + b
    if np.max(np.abs(psin[ok] - n[ok])) <= MAP_FIT:
        geometry.psin = psin


LOCATIONS = {1: "cells", 2: "triangles", 3: "wall"}


def make_field(name, m, ops=()):
    ncol, n = m.ncol, m.n
    vertex = (np.asarray(m.vertex).reshape(ncol, m.nvx) if m.nvx else None)
    return Field(name=name, label=m.label, columns=list(m.columns),
                 location=LOCATIONS.get(m.location, "triangles"),
                 values=np.asarray(m.values).reshape(ncol, n),
                 vertex=vertex, ops=tuple(ops))


def vector_label(label):
    """Label of a vector from the label of its first component."""
    label = re.sub(r"(?i)\bpoloidal\s+", "", label, count=1)
    label = re.sub(r"(?i)\bcartesian\s+x-", "", label, count=1)
    return label[:1].upper() + label[1:]


def make_vector(name, m, ops=()):
    ncol, n, nvx = m.ncol, m.n, m.nvx
    vxr = np.asarray(m.vxr).reshape(ncol, nvx) if nvx else None
    vxz = np.asarray(m.vxz).reshape(ncol, nvx) if nvx else None
    return Vector(name=name, label=vector_label(m.label),
                  columns=list(m.columns),
                  vr=np.asarray(m.vr).reshape(ncol, n),
                  vz=np.asarray(m.vz).reshape(ncol, n), vxr=vxr, vxz=vxz,
                  location="cells" if m.location == 1 else "triangles",
                  ops=tuple(ops))
