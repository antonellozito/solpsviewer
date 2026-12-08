"""Grids of SOLPS-ITER 3.0 and 3.1 runs (a structured b2fgmtry) in the
form of the 3.2 grid file, as b2us writes it when it converts a run:
read(folder) gives what files.geometry.read gives for the b2fgmtry of
the converted run. This module numbers the cells, faces and vertices
(the mapping of the file), mesh.structtubes the flux tubes and flux
surfaces; mesh.structmetric computes their geometry. Grids of the
classical form are converted (quadrilateral cells, guard cells around
them, no unused cells); others raise GridError, as b2us stops on them
or needs cells outside the grid. Index arrays hold the 1-based numbers
of B2.5."""

import os

import numpy as np

from ..files.find import path
from ..files.geometry import ARRAYS, COLUMNS, SIZES, GridError
from ..files.inputs import B2mn
from ..tools.cellfiles import GeometryFile
from . import structmetric, structtubes

# cell types of the cflags record
UNDEFINED, INTERNAL, EXTERNAL, BOUNDARY, GUARD, DEAD = 0, 1, 2, 3, 9, 10
P = 2                 # padding: B2.5 index i is array index i + P
MATCH = 1.0e-9        # distance below which two corners coincide


def is_structured(folder):
    """True when the b2fgmtry of folder is older than 3.2."""
    p = path(folder, "b2fgmtry")
    if p is None:
        return False
    with open(p, errors="replace") as f:
        head = f.readline()
    return head.startswith("VERSION") and head[7:17] < "03.002.000"


def read(folder):
    """dict of the sizes and arrays of the b2fgmtry of folder (3.0, 3.1)
    converted to 3.2, with the other records in "_file"."""
    p = path(folder, "b2fgmtry")
    if p is None:
        raise GridError("no b2fgmtry")
    g = Structured(p)
    m = mapping(g)
    b2mn = B2mn(folder)
    records = m["records"]
    for name, a in structmetric.records(g, m, b2mn).items():
        records[name] = as_written(a)
    f = ConvertedFile(records)
    out = {n: f.scalar(n) for n in SIZES}
    for name in ARRAYS:
        a = f.get(name)
        k = COLUMNS.get(name, 1)
        out[name] = a if k == 1 else a.reshape(k, -1).T
    out["nx"], out["ny"] = g.nx, g.ny
    shape = (g.nx + 2, g.ny + 2)
    for name in ("imapCv", "imapFcx", "imapFcy", "imapVx"):
        out[name] = f.get(name).reshape(shape, order="F")
    out["_file"] = f
    out["topology"] = None
    out["structured"] = True
    return out


def as_written(a):
    """The reals a as a b2fgmtry stores them (14 significant digits),
    what B2.5 reads back from the file b2us writes."""
    return np.char.mod("%.13E", a).astype(float)


class ConvertedFile:
    """The records of the converted grid file: get(name) gives the flat
    array as the file stores it (Fortran order), the text of label,
    None when absent; scalar(name) the integer of a 1-value record."""

    def __init__(self, records):
        self._records = records

    def __contains__(self, name):
        a = self._records.get(name)
        return a is not None and len(a) > 0

    def get(self, name):
        return self._records[name] if name in self else None

    def scalar(self, name):
        a = self.get(name)
        return None if a is None or isinstance(a, str) else int(a[0])

    def table(self, name, n):
        """An array of first dimension n as rows: [k][i] for (i, k)."""
        a = self.get(name)
        return None if a is None or isinstance(a, str) or len(a) % n else \
            a.reshape(-1, n)


# ---------------------------------------------------------------- reading
class Structured:
    """The structured b2fgmtry: arrays indexed [ix + P, iy + P] (B2.5
    indices -1..nx, -1..ny, padded by two rows and columns so that the
    neighbour index -2 or nx + 1 stays inside), with the derived cell
    types and closed-surface flags B2.5 sets when it reads the file."""

    def __init__(self, p):
        f = GeometryFile(p)
        with open(p, errors="replace") as fh:
            self.version = fh.readline()[7:17]
        self.nx, self.ny = f.scalar("nx"), f.scalar("ny")
        if self.nx is None or self.ny is None:
            raise GridError("b2fgmtry without nx, ny")
        self.label = f.get("label") or ""
        self.isymm = f.scalar("isymm")
        self._f = f
        v = self.version
        for name in ("crx", "cry", "ffbz", "bb"):
            setattr(self, name, self._real(name, 4))
        # 3.0 and 3.1 files store psi only (no derivatives)
        self.fpsi = self._real("fpsi", 4)
        for name in ("vol", "hx", "hy"):
            setattr(self, name, self._real(name))
        self.qz = self._real("qz", 2)
        if v >= "03.001.000":
            self.qc, self.qs = self._real("qc", 2), self._real("qs", 2)
        else:
            self.qc = self._real("qc") if v >= "01.001.022" else None
            self.qs = None
        self.gs = self._real("gs", 3)
        self.nlreg = f.scalar("nlreg") or 0
        self.nlregions = [tuple(int(f.get(n)[i]) for n in (
            "nlxlo", "nlxhi", "nlylo", "nlyhi", "nlloc"))
            for i in range(self.nlreg)]
        self.nncut = f.scalar("nncut") or 0
        for name in ("leftcut", "rightcut", "topcut", "bottomcut"):
            a = f.get(name)
            setattr(self, name, [] if a is None else [int(c) for c in a])
        for name in ("leftix", "rightix", "topix", "bottomix", "leftiy",
                     "rightiy", "topiy", "bottomiy"):
            setattr(self, name, self._int(name, fill=-2))
        self.region = self._int("region", 3)
        self.nnreg = [int(c) for c in f.get("nnreg")]
        self.periodic_bc = (f.scalar("periodic_bc") or 0) \
            if v >= "01.001.000" else 0
        if v < "01.001.063" or "pbs" not in f:
            raise GridError("b2fgmtry %s without pbs: not converted" % v)
        self.pbs = self._real("pbs", 2)
        cflags = self._int("cflags", 5, need=False) \
            if v >= "01.001.028" else None
        if cflags is None or not cflags.any():
            cflags = self._default_cflags()
        cflags[:P - 1] = cflags[self.nx + P + 1:] = -1
        cflags[:, :P - 1] = cflags[:, self.ny + P + 1:] = -1
        self.cflags = cflags
        self.ctype = cflags[..., 0]
        self.on_closed_surface = self._closed_surface()

    def _array(self, name, k, kind, fill, need):
        a = self._f.get(name)
        n2 = (self.nx + 2) * (self.ny + 2)
        if a is None or len(a) < n2 * k:
            if need:
                raise GridError("b2fgmtry without %s" % name)
            return None
        shape = (self.nx + 2, self.ny + 2) + ((k,) if k > 1 else ())
        out = np.full((self.nx + 2 * P, self.ny + 2 * P) + shape[2:],
                      fill, kind)
        out[P - 1:self.nx + P + 1, P - 1:self.ny + P + 1] = \
            np.asarray(a[:n2 * k], kind).reshape(shape, order="F")
        return out

    def _real(self, name, k=1, need=True):
        return self._array(name, k, float, 0.0, need)

    def _int(self, name, k=1, fill=0, need=True):
        return self._array(name, k, int, fill, need)

    def cells(self, a):
        """The part of a padded array for the cells -1..nx, -1..ny."""
        return a[P - 1:self.nx + P + 1, P - 1:self.ny + P + 1]

    def _default_cflags(self):
        """The cell types and boundary face labels B2.5 sets for a file
        without them (b2rugm)."""
        nx, ny = self.nx, self.ny
        c = np.zeros((nx + 2 * P, ny + 2 * P, 5), int)
        t = c[..., 0]

        def s(a, b):
            """The padded slice of the B2.5 index range a..b."""
            return slice(a + P, b + P + 1)

        t[s(1, nx - 2), s(1, ny - 2)] = INTERNAL
        t[s(0, 0), s(0, ny - 1)] = BOUNDARY
        t[s(nx - 1, nx - 1), s(0, ny - 1)] = BOUNDARY
        t[s(0, nx - 1), s(0, 0)] = BOUNDARY
        t[s(0, nx - 1), s(ny - 1, ny - 1)] = BOUNDARY
        t[s(-1, -1), s(-1, ny)] = GUARD
        t[s(nx, nx), s(-1, ny)] = GUARD
        t[s(-1, nx), s(-1, -1)] = GUARD
        t[s(-1, nx), s(ny, ny)] = GUARD
        if self.nncut >= 2:
            iy = ny // 2
            for ix in range(1, nx - 1):
                if self.rightix[ix + P, iy + P] == nx + 1:
                    t[s(ix - 1, ix - 1), s(0, ny - 1)] = BOUNDARY
                    t[s(ix, ix), s(-1, ny)] = GUARD
                if self.leftix[ix + P, iy + P] == -2:
                    t[s(ix, ix), s(-1, ny)] = GUARD
                    t[s(ix + 1, ix + 1), s(0, ny - 1)] = BOUNDARY
        # labels of the faces between boundary and guard cells: -10 per
        # side (left, bottom, right, top) minus the cell region
        sides = ((1, 3, self.leftix, self.leftiy),
                 (3, 1, self.rightix, self.rightiy),
                 (4, 2, self.topix, self.topiy),
                 (2, 4, self.bottomix, self.bottomiy))
        for iy in range(-1, ny + 1):
            for ix in range(-1, nx + 1):
                if t[ix + P, iy + P] != BOUNDARY:
                    continue
                for face, other, nbx, nby in sides:
                    jx, jy = nbx[ix + P, iy + P], nby[ix + P, iy + P]
                    if t[jx + P, jy + P] == GUARD:
                        lbl = -10 * face - self.region[ix + P, iy + P, 0]
                        c[ix + P, iy + P, face] = lbl
                        c[jx + P, jy + P, other] = lbl
        return c

    def _closed_surface(self):
        """Cells on closed flux surfaces, by the number of regions."""
        reg = self.region[..., 0]
        n = self.nnreg[0]
        if n == 1:
            return np.full(reg.shape, self.periodic_bc == 1)
        if n in (2, 4, 7):
            return reg == 1
        if n in (5, 8):
            return np.fmod(reg, 4) == 1
        raise GridError("unknown number of regions %d" % n)


def midplane_segments(folder):
    """{"inner": ((R1, Z1), (R2, Z2)), "outer": ...} of a run of 3.0 or
    3.1 (else {}): the segments rzimp and rzomp b2us writes when it
    converts the run with b2us_auto_midplane_det 0 (conv_midplane), the
    midplanes of the run itself: the columns b2mwti_jxi and b2mwti_jxa
    (get_jsep: defaults by the topology, b2mn.dat over them), each the
    line through the centres of the innermost and outermost real cells of
    the column around row jsep, from 0.9 times the smaller R to 1.1 times
    the larger, rounded to 0.01 m as written; a side whose line does not
    run outwards in R is left out (b2us stops there)."""
    p = path(folder, "b2fgmtry")
    if p is None or not is_structured(folder):
        return {}
    try:
        key = (p, os.path.getmtime(p), os.path.getmtime(path(
            folder, "b2mn.dat") or p))
    except OSError:
        return {}
    if key not in _MIDPLANES:
        try:
            _MIDPLANES[key] = _midplanes(Structured(p), B2mn(folder))
        except (GridError, ValueError, IndexError, TypeError):
            _MIDPLANES[key] = {}
    return dict(_MIDPLANES[key])


_MIDPLANES = {}


def _jsep(g, b2mn):
    """(jxi, jxa, jsep) as B2.5 get_jsep: the defaults of the topology,
    b2mwti_jxi and b2mwti_jxa of b2mn.dat over them (b2mwti_jsep too
    for one region)."""
    nx, ny, n = g.nx, g.ny, g.nnreg[0]
    lc, rc, tc = g.leftcut, g.rightcut, g.topcut
    if n in (1, 2):
        # nnreg 2: jsep the last row matching across the cut; any real
        # row of the column gives the same column of cells here
        jxi, jxa, jsep = nx // 4, nx // 2, ny // 2
    elif n in (4, 7):
        x0 = lc[0] + 1 + P
        y_top, y_bot = g.cry[x0, tc[0] + P, 0], g.cry[x0, P, 0]
        lsn = y_top < y_bot or (y_top == y_bot and g.crx[
            x0, tc[0] + P, 0] < g.crx[x0, P, 0]) or n == 7
        q = (rc[0] - lc[0]) // 4
        jxi, jxa = (lc[0] + q, rc[0] - q) if lsn else (rc[0] - q, lc[0] + q)
        jsep = tc[0] - 1
    elif n == 5:
        jxi = lc[0] + (rc[0] - lc[0]) // 4
        jxa = lc[0] + (rc[0] - lc[0]) // 2
        jsep = tc[0] - 1
    elif n == 8:
        jxi, jxa = (lc[0] + lc[1]) // 2, (rc[0] + rc[1]) // 2
        jsep = min(tc[0], tc[1]) - 1
    else:
        raise GridError("unknown number of regions %d" % n)
    if n == 1:
        jsep = b2mn.get_int("b2mwti_jsep", jsep)
    jxi = b2mn.get_int("b2mwti_jxi", jxi)
    jxa = b2mn.get_int("b2mwti_jxa", jxa)
    if not (-1 <= jxi <= nx and -1 <= jxa <= nx and -1 <= jsep <= ny):
        raise ValueError("jxi, jxa or jsep outside the grid")
    return jxi, jxa, jsep


def _midplanes(g, b2mn):
    jxi, jxa, jsep = _jsep(g, b2mn)
    real = (g.ctype == INTERNAL) | (g.ctype == BOUNDARY)

    def centre(ix, iy):
        return (0.25 * g.crx[ix + P, iy + P].sum(),
                0.25 * g.cry[ix + P, iy + P].sum())

    def ends(ix):
        lo = hi = jsep
        while real[ix + P, hi + 1 + P]:
            hi += 1
        while real[ix + P, lo - 1 + P]:
            lo -= 1
        return lo, hi

    def segment(a, b):
        (r1, z1), (r2, z2) = a, b
        if not r2 > r1:
            return None
        ra, rb = r1 * 0.9, r2 * 1.1
        za = z1 + (ra - r1) * (z2 - z1) / (r2 - r1)
        zb = z1 + (rb - r1) * (z2 - z1) / (r2 - r1)
        return tuple((round(float(r), 2), round(float(z), 2))
                     for r, z in ((ra, za), (rb, zb)))

    out = {}
    lo, hi = ends(jxa)
    s = segment(centre(jxa, lo), centre(jxa, hi))
    if s is not None:
        out["outer"] = s
    lo, hi = ends(jxi)
    if g.nnreg[0] == 1 or b2mn.get_int("artificial_slab", 0) == 1:
        lo, hi = hi, lo
    s = segment(centre(jxi, hi), centre(jxi, lo))
    if s is not None:
        out["inner"] = s
    return out


def _points_match(x1, y1, x2, y2):
    return np.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2) < MATCH


# ---------------------------------------------------------------- mapping
def mapping(g):
    """The cells, faces, vertices, flux tubes and flux surfaces of the
    structured grid g, numbered as b2us numbers them: a dict of the
    mapping records of the 3.2 file ("records") and the arrays the
    geometry needs (padded imap arrays, closed-surface flags)."""
    t = g.ctype
    real = (t == INTERNAL) | (t == BOUNDARY)
    if np.isin(g.cells(t), (UNDEFINED, EXTERNAL, DEAD)).any():
        raise GridError("grid with unused cells: not converted")
    x, y = g.crx, g.cry
    for a, b in ((0, 2), (0, 1), (1, 3), (2, 3)):
        if (real & _points_match(x[..., a], y[..., a], x[..., b],
                                 y[..., b])).any():
            raise GridError("grid with triangular cells: not converted")
    m = {}
    corner = _corners(g)
    m["nCi"] = int(np.count_nonzero(g.cells(real)))
    m["nCg"] = int(np.count_nonzero(g.cells(t == GUARD)) -
                   np.count_nonzero(corner))
    m["nCv"] = m["nCi"] + m["nCg"]
    _number_cells(g, m, real, corner)
    _number_faces(g, m, real)
    loc = _vertices(g, m, corner)
    _cells_and_faces(g, m, loc)
    _merge_xpoints(g, m)
    _vertex_lists(g, m)
    _regions(g, m)
    _labels(g, m)
    structtubes.flux_tubes(g, m)
    structtubes.corner_vertices(g, m)
    m["records"] = _records(g, m)
    return m


def _neighbour(g, a, nbx, nby):
    """a at the neighbour (nbx, nby) of each cell (padded arrays)."""
    return a[nbx + P, nby + P]


def _corners(g):
    """Guard cells whose four neighbours are guard cells or missing (the
    corners of the grid), as a padded boolean array."""
    nx, ny = g.nx, g.ny
    t = g.ctype
    count = np.zeros(t.shape, int)
    for nbx, nby, missing in ((g.rightix, g.rightiy, g.rightix == nx + 1),
                              (g.leftix, g.leftiy, g.leftix == -2),
                              (g.topix, g.topiy, g.topiy == ny + 1),
                              (g.bottomix, g.bottomiy, g.bottomiy == -2)):
        guard = _neighbour(g, t, nbx, nby) == GUARD
        count += missing | (~missing & guard)
    corner = (t == GUARD) & (count == 4)
    corner[:P - 1] = corner[nx + P + 1:] = False
    corner[:, :P - 1] = corner[:, ny + P + 1:] = False
    return corner


def _number_cells(g, m, real, corner):
    """imapCv: real cells first, then guard cells (corners dropped),
    each in the order iy, then ix."""
    guard = (g.ctype == GUARD) & ~corner
    imap = np.zeros(g.ctype.shape, int)
    r, s = g.cells(real).ravel("F"), g.cells(guard).ravel("F")
    flat = np.zeros(r.size, int)
    flat[r] = np.arange(1, np.count_nonzero(r) + 1)
    flat[s] = m["nCi"] + np.arange(1, np.count_nonzero(s) + 1)
    g.cells(imap)[...] = flat.reshape(g.cells(imap).shape, order="F")
    m["imapCv"] = imap


def _number_faces(g, m, real):
    """imapFcx, imapFcy: the faces left (x) and below (y) of the cells
    0..nx, 0..ny that are not between two guard cells or at the edge;
    x-faces in the order iy, then ix, then y-faces in the order ix,
    then iy."""
    nx, ny = g.nx, g.ny
    inner = (slice(P, nx + P + 1), slice(P, ny + P + 1))
    left = _neighbour(g, real, g.leftix, g.leftiy)
    below = _neighbour(g, real, g.bottomix, g.bottomiy)
    usex = ~((g.leftix == -2) | (~real & ~left))[inner]
    usey = ~((g.bottomiy == -2) | (~real & ~below))[inner]
    imapx = np.zeros(g.ctype.shape, int)
    imapy = np.zeros(g.ctype.shape, int)
    nfx = int(np.count_nonzero(usex))
    fx = np.zeros(usex.size, int)
    fx[usex.ravel("F")] = np.arange(1, nfx + 1)
    imapx[inner] = fx.reshape(usex.shape, order="F")
    fy = np.zeros(usey.size, int)
    fy[usey.ravel()] = nfx + np.arange(1, np.count_nonzero(usey) + 1)
    imapy[inner] = fy.reshape(usey.shape)
    m["imapFcx"], m["imapFcy"] = imapx, imapy
    m["nFc"] = nfx + int(np.count_nonzero(usey))


def _vertices(g, m, corner):
    """imapVx and the corner neighbours of each cell: the lower left
    corner of each cell is a vertex, except at the guard cells below
    and left of the grid and at the corners without a cell to their
    lower left; the vertex of a guard cell above the grid is the one of
    the cell its upper right corner touches. Returns the neighbour
    arrays (right x, right y, top x, top y) the cell corners follow."""
    nx, ny = g.nx, g.ny
    T = g.ctype.tolist()
    LX, LY = g.leftix.tolist(), g.leftiy.tolist()
    RX, RY = g.rightix.tolist(), g.rightiy.tolist()
    TX, TY = g.topix.tolist(), g.topiy.tolist()
    BX, BY = g.bottomix.tolist(), g.bottomiy.tolist()
    CO = corner.tolist()
    rx, ry = g.rightix.tolist(), g.rightiy.tolist()
    tx, ty = g.topix.tolist(), g.topiy.tolist()
    shape = g.ctype.shape
    removed = np.zeros(shape, bool)
    target = {}                        # removed vertex -> cell (ix, iy)
    count = 0
    outside = "grid needing a vertex outside it (cell %d %d): " \
              "not converted"

    def typ(ix, iy):
        return T[ix + P][iy + P]
    for iy in range(-1, ny + 1):
        for ix in range(-1, nx + 1):
            i, j = ix + P, iy + P
            if T[i][j] == BOUNDARY:
                tix, tiy, rix, riy = TX[i][j], TY[i][j], RX[i][j], RY[i][j]
                if typ(tix, tiy) == GUARD and typ(rix, riy) == GUARD:
                    if RX[tix + P][tiy + P] == nx + 1:
                        raise GridError(outside % (ix, iy))
                    tx[rix + P][riy + P] = RX[tix + P][tiy + P]
                    ty[rix + P][riy + P] = RY[tix + P][tiy + P]
            elif T[i][j] == GUARD and not CO[i][j]:
                if TY[i][j] != ny + 1 and typ(TX[i][j], TY[i][j]) \
                        == BOUNDARY:
                    count += 1                     # guard cell below
                    removed[i, j] = True
                    target.pop((ix, iy), None)
                if RX[i][j] != nx + 1 and typ(RX[i][j], RY[i][j]) \
                        == BOUNDARY:
                    count += 1                     # guard cell left
                    removed[i, j] = True
                    target.pop((ix, iy), None)
                bix, biy = BX[i][j], BY[i][j]
                if biy != -2 and typ(bix, biy) == BOUNDARY:
                    lix, liy = LX[bix + P][biy + P], LY[bix + P][biy + P]
                    if lix != -2:              # guard cell above
                        tix, tiy = TX[lix + P][liy + P], TY[lix + P][liy + P]
                        if tiy != ny + 1 and typ(tix, tiy) != GUARD:
                            rix = RX[tix + P][tiy + P]
                            riy = RY[tix + P][tiy + P]
                            if rix != nx + 1:
                                count += 1
                                removed[i, j] = True
                                target[(ix, iy)] = (rix, riy)
                lix, liy = LX[i][j], LY[i][j]
                if lix != -2 and typ(lix, liy) == BOUNDARY:
                    if not _top_vertex(g, lix, liy, TX, TY, RX, LX, LY):
                        raise GridError(outside % (ix, iy))
            elif T[i][j] == GUARD:
                lix, bix = LX[i][j], BX[i][j]
                keep = (lix != -2 and BY[lix + P][LY[i][j] + P] != -2) or \
                    (BY[i][j] != -2 and LX[bix + P][BY[i][j] + P] != -2)
                if not keep:
                    count += 1
                    removed[i, j] = True
    # the right and top neighbours along the guard cells above and right
    # of the grid
    for iy in range(-1, ny + 1):
        for ix in range(-1, nx + 1):
            i, j = ix + P, iy + P
            if T[i][j] != GUARD or CO[i][j]:
                continue
            bix, biy = BX[i][j], BY[i][j]
            if biy != -2 and typ(bix, biy) == BOUNDARY and \
                    rx[i][j] == nx + 1:
                k, n = RX[bix + P][biy + P] + P, RY[bix + P][biy + P] + P
                rx[i][j], ry[i][j] = tx[k][n], ty[k][n]
            lix, liy = LX[i][j], LY[i][j]
            if lix != -2 and typ(lix, liy) == BOUNDARY and \
                    ty[i][j] == ny + 1:
                k, n = TX[lix + P][liy + P] + P, TY[lix + P][liy + P] + P
                tx[i][j], ty[i][j] = rx[k][n], ry[k][n]
    for iy in range(-1, ny + 1):
        for ix in range(-1, nx + 1):
            i, j = ix + P, iy + P
            bad = rx[i][j] == nx + 1 or ry[i][j] == ny + 1, \
                tx[i][j] == nx + 1 or ty[i][j] == ny + 1
            if T[i][j] in (INTERNAL, BOUNDARY):
                bad = bad[0] or bad[1]
            elif T[i][j] == GUARD and not CO[i][j]:
                bix, biy, lix, liy = BX[i][j], BY[i][j], LX[i][j], LY[i][j]
                bad = (biy != -2 and typ(bix, biy) == BOUNDARY and
                       bad[0]) or \
                    (lix != -2 and typ(lix, liy) == BOUNDARY and bad[1])
            else:
                bad = False
            if bad:
                raise GridError("corner neighbours of cell %d %d not found"
                                % (ix, iy))
    n2 = (nx + 2) * (ny + 2)
    m["nVx"] = n2 - count
    keep = ~g.cells(removed)
    if np.count_nonzero(keep) != m["nVx"]:
        raise GridError("vertex count inconsistent")
    flat = np.zeros(keep.size, int)
    flat[keep.ravel("F")] = np.arange(1, np.count_nonzero(keep) + 1)
    imap = np.zeros(shape, int)
    g.cells(imap)[...] = flat.reshape(keep.shape, order="F")
    # a removed vertex takes the number of the vertex it is moved to
    for iy in range(-1, ny + 1):
        for ix in range(-1, nx + 1):
            jx, jy = ix, iy
            while removed[jx + P, jy + P]:
                jx, jy = target.get((jx, jy), (-2, -2))
                if jx in (-2, nx + 1) or jy in (-2, ny + 1):
                    break
            jx, jy = min(max(jx, -1), nx), min(max(jy, -1), ny)
            imap[ix + P, iy + P] = imap[jx + P, jy + P]
    if (g.cells(imap)[keep] == 0).any():
        raise GridError("vertex mapping incomplete")
    m["imapVx"] = imap
    return (np.array(rx), np.array(ry), np.array(tx), np.array(ty))


def _top_vertex(g, lix, liy, TX, TY, RX, LX, LY):
    """Whether the upper right corner of the boundary cell (lix, liy)
    left of a guard cell is the corner of another cell."""
    nx, ny = g.nx, g.ny
    tix, tiy = TX[lix + P][liy + P], TY[lix + P][liy + P]
    if tiy != ny + 1:
        return RX[tix + P][tiy + P] != nx + 1
    kx, ky = LX[lix + P][liy + P], LY[lix + P][liy + P]
    if TY[kx + P][ky + P] != ny + 1:
        tix, tiy = TX[kx + P][ky + P], TY[kx + P][ky + P]
        return RX[tix + P][tiy + P] != nx + 1
    return False


def _cells_and_faces(g, m, loc):
    """cvFcP, cvFc, cvVxP, cvVx, intcellP, intcellR, fcCv, fcVx."""
    nx, ny = g.nx, g.ny
    nci, ncv, nfc = m["nCi"], m["nCv"], m["nFc"]
    rx, ry, tx, ty = loc
    imc, imx, imy, imv = m["imapCv"], m["imapFcx"], m["imapFcy"], \
        m["imapVx"]
    nfaces = np.where(np.arange(1, ncv + 1) <= nci, 4, 1)
    nverts = np.where(np.arange(1, ncv + 1) <= nci, 4, 2)
    fcp = np.stack([np.cumsum(nfaces) - nfaces + 1, nfaces], axis=1)
    vxp = np.stack([np.cumsum(nverts) - nverts + 1, nverts], axis=1)
    cvfc = np.zeros(4 * nci + (ncv - nci), int)
    cvvx = np.zeros(4 * nci + 2 * (ncv - nci), int)
    intp = np.zeros(cvfc.size)
    intr = np.zeros(cvfc.size)
    c = g.cells(imc)
    ix, iy = np.meshgrid(np.arange(-1, nx + 1) + P, np.arange(-1, ny + 1) +
                         P, indexing="ij")

    def at(a, kx, ky):
        return a[kx + P, ky + P]

    # interior cells: left, right, bottom, top faces; lower left, lower
    # right, upper left, upper right vertices
    inner = (c > 0) & (c <= nci)
    ic = c[inner]
    cx, cy = ix[inner], iy[inner]
    rX, rY = g.rightix[cx, cy], g.rightiy[cx, cy]
    tX, tY = g.topix[cx, cy], g.topiy[cx, cy]
    k = fcp[ic - 1, 0] - 1
    cvfc[k] = imx[cx, cy]
    cvfc[k + 1] = at(imx, rX, rY)
    cvfc[k + 2] = imy[cx, cy]
    cvfc[k + 3] = at(imy, tX, tY)
    intp[k], intp[k + 1] = 1.0, 1.0
    intr[k + 2], intr[k + 3] = 1.0, 1.0
    kv = vxp[ic - 1, 0] - 1
    cvvx[kv] = imv[cx, cy]
    cvvx[kv + 1] = at(imv, rX, rY)
    cvvx[kv + 2] = at(imv, tX, tY)
    lx, ly = tx[cx, cy], ty[cx, cy]
    cvvx[kv + 3] = at(imv, at(rx, lx, ly), at(ry, lx, ly))
    # guard cells: the face to the grid and its two vertices
    t = g.ctype
    for i, j in zip(*np.nonzero(c > nci)):
        cx, cy = i + P - 1, j + P - 1
        ic = c[i, j]
        found = []
        bix, biy = g.bottomix[cx, cy], g.bottomiy[cx, cy]
        if biy != -2 and at(t, bix, biy) == BOUNDARY:     # above
            found.append((imy[cx, cy], imv[cx, cy], imv[rx[cx, cy] + P,
                                                    ry[cx, cy] + P]))
        kx, ky = g.topix[cx, cy], g.topiy[cx, cy]
        if ky != ny + 1 and at(t, kx, ky) == BOUNDARY:    # below
            found.append((at(imy, kx, ky), at(imv, kx, ky),
                          at(imv, at(rx, kx, ky), at(ry, kx, ky))))
        kx, ky = g.leftix[cx, cy], g.leftiy[cx, cy]
        if kx != -2 and at(t, kx, ky) == BOUNDARY:        # right
            found.append((imx[cx, cy], imv[cx, cy], imv[tx[cx, cy] + P,
                                                    ty[cx, cy] + P]))
        kx, ky = g.rightix[cx, cy], g.rightiy[cx, cy]
        if kx != nx + 1 and at(t, kx, ky) == BOUNDARY:    # left
            found.append((at(imx, kx, ky), at(imv, kx, ky),
                          at(imv, at(tx, kx, ky), at(ty, kx, ky))))
        if len(found) != 1:
            raise GridError("guard cell %d %d next to %d boundary cells"
                            % (i - 1, j - 1, len(found)))
        face, v1, v2 = found[0]
        cvfc[fcp[ic - 1, 0] - 1] = face
        intp[fcp[ic - 1, 0] - 1] = intr[fcp[ic - 1, 0] - 1] = 1.0
        cvvx[vxp[ic - 1, 0] - 1:vxp[ic - 1, 0] + 1] = v1, v2
    # faces: x-faces from the left neighbour, y-faces from the one below
    fccv = np.zeros((nfc, 2), int)
    fcvx = np.zeros((nfc, 2), int)
    xs = (slice(P, nx + P + 1), slice(P, ny + P))
    f = imx[xs]
    use = f > 0
    cx, cy = ix[1:, 1:-1][use], iy[1:, 1:-1][use]
    iFc = f[use] - 1
    fccv[iFc, 0] = at(imc, g.leftix[cx, cy], g.leftiy[cx, cy])
    fccv[iFc, 1] = imc[cx, cy]
    fcvx[iFc, 0] = imv[cx, cy]
    fcvx[iFc, 1] = at(imv, tx[cx, cy], ty[cx, cy])
    ys = (slice(P, nx + P), slice(P, ny + P + 1))
    f = imy[ys]
    use = f > 0
    cx, cy = ix[1:-1, 1:][use], iy[1:-1, 1:][use]
    iFc = f[use] - 1
    fccv[iFc, 1] = imc[cx, cy]
    fccv[iFc, 0] = at(imc, g.bottomix[cx, cy], g.bottomiy[cx, cy])
    fcvx[iFc, 1] = imv[cx, cy]
    fcvx[iFc, 0] = at(imv, rx[cx, cy], ry[cx, cy])
    if (cvfc == 0).any() or (cvvx == 0).any() or (fccv == 0).any() or \
            (fcvx == 0).any():
        raise GridError("mapping with undefined cells, faces or vertices")
    m.update(cvFcP=fcp, cvFc=cvfc, cvVxP=vxp, cvVx=cvvx, intcellP=intp,
             intcellR=intr, fcCv=fccv, fcVx=fcvx)


def _merge_xpoints(g, m):
    """The X-point vertex once: the vertex at (rightcut, topcut) becomes
    the one at (leftcut, topcut) when the two coincide."""
    for lc, rc, tc in zip(g.leftcut, g.rightcut, g.topcut):
        i1, i2 = (lc + P, tc + P), (rc + P, tc + P)
        if not _points_match(g.crx[i1][0], g.cry[i1][0], g.crx[i2][0],
                             g.cry[i2][0]):
            continue
        v1, v2 = m["imapVx"][i1], m["imapVx"][i2]
        for name in ("imapVx", "cvVx", "fcVx"):
            a = m[name]
            a[a == v2] = v1


def _vertex_lists(g, m):
    """vxFcP, vxFc: the faces of each vertex (those where it is the
    first vertex, then those where it is the second); vxCvP, vxCv: the
    cells of each vertex in the order of cvVx (lists of the sizes the
    file gives them, zeros at the end)."""
    nvx = m["nVx"]
    nx, ny = g.nx, g.ny
    sizes = {"vxFc": 4 * (nx + 1) * (ny + 1) - 2 * ((nx - 1) + (ny - 1)),
             "vxCv": 4 * (nx + 1) * (ny + 1) + 2 * g.nncut * 4}
    fc = m["fcVx"].ravel("F")
    owner = np.tile(np.arange(1, m["nFc"] + 1), 2)
    cvp = m["cvVxP"]
    cells = np.repeat(np.arange(1, m["nCv"] + 1), cvp[:, 1])
    for name, vx, items in (("vxFc", fc, owner),
                            ("vxCv", m["cvVx"], cells)):
        order = np.argsort(vx, kind="stable")
        counts = np.bincount(vx, minlength=nvx + 1)[1:nvx + 1]
        lst = np.zeros(sizes[name], int)
        lst[:vx.size] = items[order]
        m[name] = lst
        m[name + "P"] = np.stack([np.cumsum(counts) - counts + 1, counts],
                                 axis=1)


def _regions(g, m):
    """cvReg, fcReg (x-face regions first: a negative region of a face
    family belongs to the other one) and the cells on closed flux
    surfaces (not those at the edge of the grid)."""
    nx, ny = g.nx, g.ny
    imc = m["imapCv"]
    use = imc > 0
    cvreg = np.zeros(m["nCv"], int)
    cvreg[imc[use] - 1] = g.region[..., 0][use]
    edge = (g.leftix == -2) | (g.rightix == nx + 1) | \
        (g.bottomiy == -2) | (g.topiy == ny + 1)
    closed = np.zeros(m["nCv"], bool)
    closed[imc[use] - 1] = (g.on_closed_surface & ~edge)[use]
    nxreg = int(g.cells(g.region[..., 1]).max())
    fcreg = np.zeros(m["nFc"], int)
    for name, k, rows, shift in (("imapFcx", 1, (nx + 1, ny), (0, nxreg)),
                                 ("imapFcy", 2, (nx, ny + 1), (nxreg, 0))):
        part = (slice(P, rows[0] + P), slice(P, rows[1] + P))
        f, r = m[name][part], g.region[..., k][part]
        use = f > 0
        f, r = f[use], r[use]
        fcreg[f - 1] = np.where(r > 0, r + shift[0],
                                np.where(r < 0, -r + shift[1], 0))
    m.update(cvReg=cvreg, fcReg=fcreg, cvOnClosedSurface=closed)


def _labels(g, m):
    """fcLbl: the boundary labels of cflags on the faces of each cell."""
    nx, ny = g.nx, g.ny
    lbl = np.zeros(m["nFc"], int)
    imx, imy = m["imapFcx"], m["imapFcy"]
    c = g.cflags
    for iy in range(-1, ny + 1):
        for ix in range(-1, nx + 1):
            i, j = ix + P, iy + P
            faces = []
            if c[i, j, 1]:
                faces.append((imx[i, j], c[i, j, 1]))
            if c[i, j, 3] and g.rightix[i, j] < nx + 1:
                faces.append((imx[g.rightix[i, j] + P, g.rightiy[i, j] + P],
                              c[i, j, 3]))
            if c[i, j, 2]:
                faces.append((imy[i, j], c[i, j, 2]))
            if c[i, j, 4] and g.topiy[i, j] < ny + 1:
                faces.append((imy[g.topix[i, j] + P, g.topiy[i, j] + P],
                              c[i, j, 4]))
            for iFc, value in faces:
                if iFc <= 0:
                    continue
                if lbl[iFc - 1] == 0:
                    lbl[iFc - 1] = value
                elif lbl[iFc - 1] != value:
                    raise GridError("face %d with labels %d and %d" %
                                    (iFc, lbl[iFc - 1], value))
    m["fcLbl"] = lbl
    m["cvLbl"] = np.zeros(m["nCv"], int)


def _records(g, m):
    """The mapping records of the 3.2 file, flat as the file stores
    them, with the header."""
    nx, ny, nci, ncg = g.nx, g.ny, m["nCi"], m["nCg"]
    m["nncut"] = g.nncut
    rec = {"nCi": [nci], "nCg": [ncg], "nCv": [m["nCv"]],
           "nFc": [m["nFc"]], "nVx": [m["nVx"]], "nFs": [m["nFs"]],
           "nFt": [m["nFt"]],
           "nCmxVx": [4 * nci + 2 * ncg], "nCmxFc": [4 * nci + ncg],
           "nVmxCv": [m["vxCv"].size], "nVmxFc": [m["vxFc"].size],
           "nCmx": [9 * (nx + 2) * (ny + 2)], "isClassicalGrid": [1],
           "nx": [nx], "ny": [ny], "nncut": [g.nncut],
           "isymm": [g.isymm]}
    rec = {k: np.array(v, int) for k, v in rec.items()}
    rec["label"] = g.label
    for name in ("cvFcP", "cvFc", "fcCv", "fcVx", "cvVxP", "cvVx",
                 "vxFcP", "vxFc", "vxCvP", "vxCv", "ftCvP", "ftCv",
                 "ftFcP", "ftFc", "cvFt", "fsFcP", "fsFc", "fcReg",
                 "cvReg", "ftReg", "intcellP", "intcellR"):
        rec[name] = np.asarray(m[name]).ravel("F")
    for name in ("imapCv", "imapFcx", "imapFcy", "imapVx"):
        rec[name] = g.cells(m[name]).ravel("F")
    for name in ("icornVx", "fcLbl", "cvLbl", "ftLbl"):
        rec[name] = m[name]
    return rec
