"""The EIRENE files of a structured run (SOLPS-ITER 3.0 and 3.1: grid
and EIRENE on the cells (ix, iy) of B2.5) in the layout of 3.2, on the
cells, faces and triangles of the converted grid (mesh.structured):

- fort.44 (header nx, ny, version): the cell fields hold the nx*ny real
  cells (ix fastest), set on their 3.2 cells, zeros on the guard cells
  (as 3.2 EIRENE writes them); eirdiag holds, after the nsts+1 starts of
  the surfaces in the resolved arrays, the type (1: y = const, 2: x =
  const), position and first and last cell (from 1) of each surface:
  the 3.2 eirdiag keeps the starts, fnmti_b2 lists the B2.5 face of each
  resolved element (-1 for the total of a surface first); the resolved
  arrays lose their last element (3.0 writes one past the last surface);
- fort.33, 34, 35 converted as b2us converts them (conv_triangles): the
  nodes renumbered (the used grid vertices first, at their grid
  coordinates, then the other nodes in their order), the corners on the
  new nodes, the EIRENE cell (column with the extra columns at the cuts,
  row, from 1) of each triangle as the 3.2 cell (-1 outside the cells);
  the face of the first side (iytri of 3.2, unused) is not derived;
- fort.46 (fields per triangle): the 3.2 fields on the cells (the mean
  of the triangles of each cell weighted by their volumes, as EIRENE
  tallies a cell of several triangles: cell_means, also used for the
  per-triangle eirenemovies.nc), then the triangles outside the cells in
  their order; pux, puy, pvx, pvy (on the EIRENE cells, column stride
  ny + 1) on the real 3.2 cells, zeros on the guard cells."""

import functools
import os

import numpy as np

from ..balances.fort44 import Fort44
from ..mesh import structured
from .find import path
from .inputs import B2mn

# the cell fields of a 3.0 fort.44 (gfsub2 of ngread)
CELLS = ("dab2", "tab2", "dmb2", "tmb2", "dib2", "tib2", "rfluxa", "rfluxm",
         "pfluxa", "pfluxm", "refluxa", "refluxm", "pefluxa", "pefluxm",
         "emiss", "emissmol", "srcml", "edissml", "eneutrad", "emolrad",
         "eionrad")


class Grid:
    """What the conversion needs of the converted grid of a run: sizes,
    imapCv, imapFcx, imapFcy ((nx + 2, ny + 2), [ix + 1, iy + 1]), the
    vertices of the cells and their coordinates, and the EIRENE column
    (from 1) of the cells ix = 0 .. nx - 1."""

    def __init__(self, folder, p):
        g = structured.read(folder)
        self.nx, self.ny = g["nx"], g["ny"]
        self.nCv, self.nCi = g["nCv"], g["nCi"]
        self.imapCv, self.imapFcx, self.imapFcy = (
            g[n] for n in ("imapCv", "imapFcx", "imapFcy"))
        self.cvVx, self.vxX, self.vxY = g["cvVx"], g["vxX"], g["vxY"]
        self.isymm = int(g["_file"].scalar("isymm") or 0)
        s = structured.Structured(p)
        shift = np.zeros(self.nx, int)
        cuts = s.leftcut[:s.nncut] + s.rightcut[:s.nncut]
        # the central cuts: real cells of the first row without left
        # neighbour
        cuts += [ix for ix in range(self.nx)
                 if s.leftix[ix + structured.P, structured.P] == -2]
        for c in cuts:
            shift[max(c, 0):] += 1
        self.column = np.arange(1, self.nx + 1) + shift
        b2mn = B2mn(folder)
        self.params = {n: b2mn.get_real(n, d) for n, d in (
            ("conv_triangles_dist", 1.0), ("conv_triangles_old_co", 0),
            ("is_narrow_grid", 0))}

    def real_cells(self):
        """The 3.2 cells (from 0) of the real cells, ix fastest."""
        return self.imapCv[1:self.nx + 1, 1:self.ny + 1].ravel("F") - 1


@functools.lru_cache(maxsize=4)
def _grid(folder, p, stamp):
    return Grid(folder, p)


def grid(folder):
    """The Grid of a structured run, None for a 3.2 run."""
    if not structured.is_structured(folder):
        return None
    p = path(folder, "b2fgmtry")
    st = os.stat(p)
    return _grid(os.path.realpath(folder), p, (st.st_mtime_ns, st.st_size))


# ---------------------------------------------------------------- fort.44
class StructuredFort44(Fort44):
    """A 3.0 fort.44 read as the 3.2 one (balances.fort44.Fort44): the
    header line in the 3.2 form (nCv, version), the converted fields
    made when first asked."""

    def __init__(self, p, grid):
        super().__init__(p)
        head = self.lines[0].split()
        nx, ny, version = (int(v) for v in head[:3])
        if (nx, ny) != (grid.nx, grid.ny):
            raise ValueError("fort.44 for %d x %d cells, grid %d x %d" % (
                nx, ny, grid.nx, grid.ny))
        self.lines = list(self.lines)
        label = self.lines[0].split(None, 3)[3] if len(head) > 3 else ""
        self.lines[0] = "%6d  %8d  %s" % (grid.nCv, version, label)
        self.grid = grid
        self._made = {}
        self._how = {}
        nc = nx * ny
        for name in CELLS:
            if name in self.at and self.at[name][1] % nc == 0:
                i, n = self.at[name]
                self.at[name] = (i, n // nc * grid.nCv)
                self._how[name] = self._cells
        if "eirdiag" not in self.at:
            return
        d = super().block("eirdiag").astype(int)
        nsts = (len(d) - 1) // 5
        self.starts = d[:nsts + 1]
        self.surfaces = d[nsts + 1:].reshape(4, nsts).T
        ncl = int(self.starts[-1])
        at = {}
        for name, (i, n) in self.at.items():
            if name == "eirdiag":
                at[name] = (i, nsts + 1)
                self._how[name] = lambda name: self.starts.astype(float)
                at["fnmti_b2"] = (i, ncl - 1)
                self._how["fnmti_b2"] = self._faces
            elif "_res" in name and ncl > 0 and n % ncl == 0:
                at[name] = (i, n // ncl * (ncl - 1))
                self._how[name] = self._resolved
            else:
                at[name] = (i, n)
        self.at = at

    def block(self, name):
        how = self._how.get(name)
        if how is None:
            return super().block(name)
        if name not in self._made:
            self._made[name] = how(name)
        return self._made[name].copy()

    def _raw(self, name):
        """The values of a field as written (the size of its title)."""
        saved = i, _ = self.at[name]
        self.at[name] = (i, int(self.lines[i].split()[-1]))
        try:
            return super().block(name)
        finally:
            self.at[name] = saved

    def _cells(self, name):
        g = self.grid
        v = self._raw(name)
        k = len(v) // (g.nx * g.ny)
        out = np.zeros((k, g.nCv))
        out[:, g.real_cells()] = v.reshape(k, -1)
        return out.ravel()

    def _resolved(self, name):
        v = self._raw(name)
        ncl = int(self.starts[-1])
        return v.reshape(ncl, -1)[:ncl - 1].ravel()

    def _faces(self, name):
        """fnmti_b2: -1 at the start of each surface, then the faces of
        its cells first .. last (x-faces left of the cells (srf, iy),
        y-faces below the cells (ix, srf); 0 outside the grid)."""
        g = self.grid
        s = self.starts
        out = np.zeros(int(s[-1]) - 1)
        for k, (typ, srf, first, last) in enumerate(self.surfaces):
            if s[k] <= 0:
                continue
            out[s[k] - 1] = -1
            cells = np.arange(first, last + 1)[:max(s[k + 1] - s[k] - 1,
                                                    0)]
            # [along, across] the surface
            a = g.imapFcy if typ == 1 else g.imapFcx.T
            ok = (cells >= 0) & (cells < a.shape[0])
            if 0 <= srf + 1 < a.shape[1]:
                out[s[k] + np.flatnonzero(ok)] = a[cells[ok], srf + 1]
        return out


# ---------------------------------------------------------- triangles
def triangles(grid, x, y, corners, ixtri, iytri):
    """(r, z (m), corners, ixtri, iytri) of the 3.0 triangles (nodes x, y
    in cm, corners from 1, EIRENE column and row of each) converted as
    b2us converts them. iytri (the face of the first side in 3.2) is not
    derived: zeros."""
    used = np.zeros(len(grid.vxX) + 1, bool)
    used[np.asarray(grid.cvVx, int)] = True
    vx = np.flatnonzero(used[1:])
    xs = list(grid.vxX[vx] * 100.0)                 # cm, as b2us has them
    ys = list(grid.vxY[vx] * 100.0)
    npl = len(vx)
    old_new = _match_nodes(xs, ys, x, y, grid.params)
    corners = old_new[np.asarray(corners) - 1] + 1
    r = np.array(xs) / 100.0
    z = np.array(ys) / 100.0
    if grid.params["conv_triangles_old_co"] == 1:
        hit = (old_new >= 0) & (old_new < npl)
        r[old_new[hit]] = x[hit] / 100.0
        z[old_new[hit]] = y[hit] / 100.0
    # B2.5 column of each EIRENE column (-2: an extra column at a cut)
    back = np.full(grid.column.max() + 1, -2)
    back[grid.column] = np.arange(grid.nx)
    ixtri, iytri = np.asarray(ixtri), np.asarray(iytri)
    ixt = np.full(len(ixtri), -2)
    ok = (ixtri >= 1) & (ixtri < len(back)) & (iytri >= 0) & \
        (iytri <= grid.ny + 1)
    ixt[ok] = back[ixtri[ok]]
    cell = np.full(len(ixtri), -1)
    found = ixt != -2
    cell[found] = grid.imapCv[ixt[found] + 1, iytri[found]]
    return r, z, corners, cell, np.zeros(len(ixtri), int)


def _match_nodes(xs, ys, x, y, params):
    """The new node (from 0) of each old one: a node already in the list
    (xs, ys, grown in place) closer than 1e-4 times
    conv_triangles_dist, else a new node at the end (none with
    is_narrow_grid: -1)."""
    tol = 1.0e-4 * params["conv_triangles_dist"]
    narrow = params["is_narrow_grid"] == 1
    bins = {}

    def key(a, b):
        return int(np.floor(a / tol)), int(np.floor(b / tol))

    def add(k, a, b):
        bins.setdefault(key(a, b), []).append(k)

    for k, (a, b) in enumerate(zip(xs, ys)):
        add(k, a, b)
    out = np.full(len(x), -1)
    for i, (a, b) in enumerate(zip(x, y)):
        ka, kb = key(a, b)
        best, dist = -1, tol * tol
        for da in (-1, 0, 1):
            for db in (-1, 0, 1):
                for k in bins.get((ka + da, kb + db), ()):
                    d = (xs[k] - a) ** 2 + (ys[k] - b) ** 2
                    if d < dist:
                        best, dist = k, d
        if best < 0 and not narrow:
            best = len(xs)
            xs.append(a)
            ys.append(b)
            add(best, a, b)
        out[i] = best
    return out


# ---------------------------------------------------------------- fort.46
def weights(r, z, corners, isymm):
    """The volumes of the triangles (nodes r, z, corners from 1) up to a
    constant factor: the area, times the R (isymm 1, 2) or Z (3, 4) of
    the centroid, as B2.5 weighs the triangles of a cell."""
    c = np.asarray(corners) - 1
    r, z = np.asarray(r, float), np.asarray(z, float)
    xa, xb, xc = r[c[:, 0]], r[c[:, 1]], r[c[:, 2]]
    ya, yb, yc = z[c[:, 0]], z[c[:, 1]], z[c[:, 2]]
    w = 0.5 * np.abs((xb - xa) * (yc - ya) - (xc - xa) * (yb - ya))
    if isymm in (1, 2):
        w = w * (xa + xb + xc) / 3.0
    elif isymm in (3, 4):
        w = w * (ya + yb + yc) / 3.0
    return w


def cell_means(v, ixtri, w):
    """Rows v (k, ntri) per triangle as EIRENE tallies them on the 3.2
    cells (triangles of 3.2 cells ixtri, -1 for none): the mean of the
    triangles of each cell weighted by w (weights), then the void
    triangles in their order, (k, cells + void triangles)."""
    v = np.asarray(v, float)
    ixtri = np.asarray(ixtri)
    inside = ixtri > 0
    ncell = int(ixtri.max()) if inside.any() else 0
    void = np.flatnonzero(~inside)
    w = np.asarray(w, float)[inside]
    total = np.bincount(ixtri[inside] - 1, w, minlength=ncell)
    out = np.zeros((v.shape[0], ncell + len(void)))
    for j in range(v.shape[0]):
        s = np.bincount(ixtri[inside] - 1, v[j, inside] * w,
                        minlength=ncell)
        out[j, :ncell] = np.where(total > 0, s / np.where(
            total > 0, total, 1.0), 0.0)
        out[j, ncell:] = v[j, void]
    return out


def fort46(f46, grid, tri):
    """Converts in place a Fort46 (files.eirene) read with the 3.0 sizes
    (fields and pux .. pvy per triangle) to the 3.2 layout for the
    converted triangles tri (files.eirene.Triangles); f46.weights: the
    weights of the triangles in the cell means."""
    f46.weights = weights(tri.r, tri.z, tri.corners, grid.isymm)
    f46.fields = {name: cell_means(v, tri.ixtri, f46.weights)
                  for name, v in f46.fields.items()}
    ixtri = np.asarray(tri.ixtri)
    f46.ncvtot = int(ixtri.max(initial=0)) + int((ixtri <= 0).sum())
    if f46.pux is not None:
        cells = grid.real_cells()
        k = (np.repeat(grid.column[None, :] - 1, grid.ny, 0) * (grid.ny + 1)
             + np.arange(grid.ny)[:, None]).ravel()
        for name in ("pux", "puy", "pvx", "pvy"):
            v = getattr(f46, name)
            out = np.zeros(grid.nCv)
            ok = k < len(v)
            out[cells[ok]] = v[k[ok]]
            setattr(f46, name, out)
    return f46
