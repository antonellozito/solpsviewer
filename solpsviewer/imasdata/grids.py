"""The grid of an entry against the grid of the run: the same grid (cell
to cell, by the B2.5 cell numbers of both), else the entry's cells sampled
at the centres of the run's cells; the cells along the midplanes and next
to the targets, with their distances, on both grids by the same rules
(profiles); the two cells at the separatrix on the outer midplane and the
strike points (scalars, as B2.5 computes its summary)."""

from dataclasses import dataclass

import numpy as np

from ..tools import cellfiles
from ..tools.wallprofile import target_label, target_names, two_divertors

OUTER_TARGET, INNER_TARGET = 13, 14
OUTER_STRIKE, INNER_STRIKE = 103, 104
OUTER_MIDPLANE, INNER_MIDPLANE = 11, 12
CORE = 22
SAME_DEVICE = 0.05                  # strike points closer than this (m)


def _split(flat, lens):
    out, k = [], 0
    for n in lens:
        out.append(flat[k:k + n])
        k += n
    return out


class EntryGrid:
    """The grid of an entry (reader.grid), numbers from 1 as in the IDS."""

    def __init__(self, g):
        self.nodes = np.asarray(g["nodes"], float)
        self.cell_nodes = _split(np.asarray(g["cell_nodes"], int),
                                 np.asarray(g["cell_lens"], int))
        self.cell_faces = _split(np.asarray(g["cell_faces"], int),
                                 np.asarray(g["cell_face_lens"], int))
        self.face_nodes = _split(np.asarray(g["face_nodes"], int),
                                 np.asarray(g["face_lens"], int))
        self.subsets = {int(k): np.asarray(v, int)
                        for k, v in g["subsets"].items()}
        fg = g.get("face_geometry")
        self.face_geometry = np.asarray(fg, float) if fg is not None and \
            len(fg) else None
        cv = g.get("cell_volume")
        self.volume = np.asarray(cv, float) if cv is not None else None
        self.name = g.get("identifier", "")
        self.ncells = len(self.cell_nodes)
        self.internal = np.array([len(n) >= 3 for n in self.cell_nodes])
        self.centres = np.array([self.nodes[n - 1].mean(0) if len(n) >= 3
                                 else [np.nan, np.nan]
                                 for n in self.cell_nodes])
        self.face_cell = {}
        for c, faces in enumerate(self.cell_faces):
            if self.internal[c]:
                for f in faces:
                    self.face_cell.setdefault(int(f), c)

    @property
    def size(self):
        ok = self.internal
        return int(ok.sum())


def same_grid(eg, geometry):
    """True when the internal cells of the entry are the cells of the run
    with the same numbers and corners."""
    rows = {int(c): k for k, c in enumerate(geometry.cells)}
    internal = np.flatnonzero(eg.internal)
    if not len(internal):
        return False
    extent = float(np.ptp(geometry.vx, axis=0).max()) or 1.0
    for c in internal:
        k = rows.get(c + 1)
        if k is None:
            return False
        poly = np.asarray(geometry.polygons[k], float)
        if not len(poly) or np.hypot(*(poly.mean(0) - eg.centres[c])) > \
                1e-6 * extent:
            return False
    return True


def entry_finder(eg):
    """Points -> entry cell (0-based) containing them, -1 outside."""
    import matplotlib.tri as mtri
    tris, owner = [], []
    for c in np.flatnonzero(eg.internal):
        n = eg.cell_nodes[c] - 1
        for k in range(1, len(n) - 1):
            tris.append((n[0], n[k], n[k + 1]))
            owner.append(c)
    tris, owner = np.array(tris, int), np.array(owner, int)
    xy, same = np.unique(eg.nodes, axis=0, return_inverse=True)
    t = same.reshape(-1)[tris]
    flat = (t[:, 0] == t[:, 1]) | (t[:, 1] == t[:, 2]) | (t[:, 2] == t[:, 0])
    find = mtri.Triangulation(xy[:, 0], xy[:, 1], t,
                              mask=flat).get_trifinder()

    def finder(r, z):
        k = np.asarray(find(np.asarray(r, float), np.asarray(z, float)))
        return np.where(k >= 0, owner[np.maximum(k, 0)], -1)
    return finder


def sampler(eg, geometry):
    """For each cell of the run, the entry cell (0-based) at its centre,
    -1 outside the entry's grid."""
    return entry_finder(eg)(geometry.centres[:, 0], geometry.centres[:, 1])


def on_run(values, mapping):
    """Entry values (per entry cell, numbers from 1) on the run's cells:
    mapping the entry cell of each run cell (-1: no value)."""
    v = np.asarray(values, float)
    return np.where(mapping >= 0, v[np.maximum(mapping, 0)], np.nan)


def identity(eg, geometry):
    """The mapping of the same grid: run cell row -> entry cell."""
    return np.asarray(geometry.cells, int) - 1


# ----------------------------------------------------------------- midplanes
def _shared_r(points_a, points_b, coords):
    """The mean R of the corners two cells share: the same vertices, or
    vertices at the same place (unstructured grids can have one vertex per
    patch where patches meet)."""
    pa = np.asarray(coords)[np.asarray(points_a, int)]
    pb = np.asarray(coords)[np.asarray(points_b, int)]
    tol = 1e-7 * max(float(np.ptp(np.asarray(coords), axis=0).max()), 1.0)
    d = np.hypot(pa[:, None, 0] - pb[None, :, 0],
                 pa[:, None, 1] - pb[None, :, 1])
    common = pa[(d < tol).any(1)]
    if len(common) < 2:
        return None
    return float(common[:, 0].mean())


@dataclass
class Line:
    """Cells along a midplane or a target: the cells (run rows or entry
    cells 0-based), their distances, the separatrix (or strike) point."""
    cells: np.ndarray
    x: np.ndarray
    name: str = ""
    where: tuple = None             # (R, Z) of the separatrix or strike


def _midplane(cells, r, inside, corners, coords, outer):
    """A midplane Line: cells ordered by the distance from the separatrix,
    x positive outwards (towards the wall: larger R on the outer midplane,
    smaller R on the inner one); the separatrix the face shared by the core
    cell and the next one where the core ends along the midplane."""
    order = np.argsort(r)
    cells, r, inside = cells[order], r[order], np.asarray(inside)[order]
    trans = [i for i in range(len(cells) - 1)
             if inside[i] != inside[i + 1] and
             (inside[i] if outer else inside[i + 1])]
    if not trans:
        return None
    i = trans[0] if outer else trans[-1]
    rsep = _shared_r(np.asarray(corners(cells[i])),
                     np.asarray(corners(cells[i + 1])), coords)
    if rsep is None:        # cells meeting along part of a face only
        rsep = 0.5 * float(r[i] + r[i + 1])
    x = (r - rsep) if outer else (rsep - r)
    k = np.argsort(x)
    return Line(cells[k], x[k], "outer midplane" if outer else
                "inner midplane", (rsep, None))


def entry_midplane(eg, outer=True):
    """The cells of the entry's midplane subset, x the distance from the
    separatrix (positive outwards), core: the entry's CORE subset."""
    cells = eg.subsets.get(OUTER_MIDPLANE if outer else INNER_MIDPLANE)
    if cells is None or not len(cells):
        return None
    cells = np.asarray(cells, int) - 1
    cells = cells[eg.internal[cells]]       # B2.5 lists the guard cells too
    core = set((eg.subsets.get(CORE, np.zeros(0, int)) - 1).tolist())
    inside = [c in core for c in cells]
    return _midplane(cells, eg.centres[cells, 0], inside,
                     lambda c: eg.cell_nodes[c] - 1, eg.nodes, outer)


def _cell_psin(geometry):
    if geometry.psin is None or geometry.corners is None:
        return None
    return np.array([np.nanmean(geometry.psin[c]) if len(c) else np.nan
                     for c in geometry.corners])


def _core_side(geometry):
    """The sign of psi_N - 1 in the core (the cells of B2.5 region 1):
    psi_N of b2plot can grow inwards or outwards; inside the separatrix
    (core and private flux regions) psi_N - 1 has this sign. None without
    psi_N or core cells."""
    psin = _cell_psin(geometry)
    if psin is None:
        return None
    core = np.asarray(geometry.region) == 1
    if not core.any():
        return None
    s = np.sign(np.nanmean(psin[core]) - 1.0)
    return s if s else None


def crossed_cells(geometry, p0, p1):
    """Rows of the cells (with an area) whose edges the segment p0-p1
    crosses or touches: the cells B2.5 lists along rzomp and rzimp."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    lo, hi = np.minimum(p0, p1), np.maximum(p0, p1)
    out = []
    vis = geometry.visible
    for k, poly in enumerate(geometry.polygons):
        if vis is not None and not vis[k]:
            continue
        p = np.asarray(poly, float)
        if len(p) < 3 or (p.max(0) < lo).any() or (p.min(0) > hi).any():
            continue
        a, e = p, np.roll(p, -1, 0) - p
        den = d[0] * e[:, 1] - d[1] * e[:, 0]
        w = a - p0
        ok = den != 0
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (w[:, 0] * e[:, 1] - w[:, 1] * e[:, 0]) / den
            u = (w[:, 0] * d[1] - w[:, 1] * d[0]) / den
        if np.any(ok & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)):
            out.append(k)
    return np.array(out, int)


def run_midplane(run, outer=True):
    """The run's cells crossed by rzomp (rzimp) of b2.user.parameters (the
    cells B2.5 lists), x as for the entry (core: psi_N on the side of the
    core, _core_side)."""
    seg = cellfiles.midplane_points(run.rundir).get(
        "outer" if outer else "inner")
    g = run.geometry
    if seg is None or g.corners is None:
        return None
    cells = crossed_cells(g, seg[0], seg[1])
    if len(cells) < 2:
        return None
    r = np.array([np.asarray(g.polygons[k], float).mean(0)[0]
                  for k in cells])
    side = _core_side(g)
    if side is None:
        inside = np.asarray(g.region)[cells] == 1
    else:
        inside = np.sign(_cell_psin(g)[cells] - 1.0) == side
    return _midplane(cells, r, inside, lambda c: g.corners[c], g.vx, outer)


def separatrix_cells(line):
    """The two cells at the separatrix of a midplane Line (the last with
    x < 0 and the next)."""
    if line is None:
        return None
    k = np.flatnonzero(line.x < 0)
    if not len(k) or k.max() + 1 >= len(line.x):
        return None
    return int(line.cells[k.max()]), int(line.cells[k.max() + 1])


# ------------------------------------------------------------------- targets
def _nearest_vertex(vx, pts):
    d = ((vx[None, :, :] - pts[:, None, :]) ** 2).sum(-1)
    return d.argmin(1)


def run_targets(run):
    """{layer key: Line} of the run's targets: the cells next to the
    target faces, x = distance along the target from the strike point
    (the target vertex with psi_N closest to 1), positive towards the
    scrape-off layer (psi_N - 1 of the sign opposite to the core's: the
    private flux region is on the side of the core); name the full name
    of the target; strike the vertex (row of geometry.vx)."""
    g = run.geometry
    side = _core_side(g)
    names = target_names(run)
    two = two_divertors(names)
    out = {}
    for key, code in names.items():
        seg = np.asarray(run.layers[key], float).reshape(-1, 4)
        if not len(seg):
            continue
        mid = 0.5 * (seg[:, :2] + seg[:, 2:])
        d = seg[:, 2:] - seg[:, :2]
        length = np.hypot(d[:, 0], d[:, 1])
        nrm = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(length, 1e-30
                                                             )[:, None]
        cells = np.full(len(seg), -1, int)
        for sign in (1.0, -1.0):
            p = mid + sign * 1e-3 * length[:, None] * nrm
            tri = g.finder(p[:, 0], p[:, 1])
            ok = (tri >= 0) & (cells < 0)
            cells[ok] = g.tri_cell[tri[ok]]
        ends = np.vstack([seg[:, :2], seg[:, 2:]])
        verts = np.unique(_nearest_vertex(g.vx, ends))
        strike, direction = None, None
        if g.psin is not None:
            ps = g.psin[verts]
            strike = int(verts[np.nanargmin(np.abs(ps - 1.0))])
            sol = -side if side else 1.0
            far = int(verts[np.nanargmax(sol * (ps - 1.0))])
            direction = g.vx[far] - g.vx[strike]
        if strike is None:
            strike = int(verts[0])
            direction = mid[-1] - mid[0]
        direction = direction / (np.hypot(*direction) or 1.0)
        x = (mid - g.vx[strike]) @ direction
        ok = cells >= 0
        line = Line(cells[ok], x[ok], target_label(code, two),
                    tuple(g.vx[strike]))
        line.strike, line.direction = strike, direction
        out[key] = line
    return out


def entry_targets(eg, run_lines=None):
    """{subset: Line} of the entry's inner and outer targets (cells next
    to the faces, x from the strike point of the entry); each oriented as
    the run's target with the nearest strike point when that is the same
    device (closer than SAME_DEVICE), else along the subset's faces; the
    run's layer key of that target in line.match (None: another device)."""
    out = {}
    for sub, strike_sub in ((INNER_TARGET, INNER_STRIKE),
                            (OUTER_TARGET, OUTER_STRIKE)):
        faces = eg.subsets.get(sub)
        snode = eg.subsets.get(strike_sub)
        if faces is None or not len(faces) or snode is None or \
                not len(snode):
            continue
        sp = eg.nodes[int(snode[0]) - 1]
        mids, cells = [], []
        for f in faces:
            c = eg.face_cell.get(int(f))
            if c is None:
                continue
            mids.append(eg.nodes[eg.face_nodes[int(f) - 1] - 1].mean(0))
            cells.append(c)
        if not cells:
            continue
        mids = np.array(mids)
        match = None
        direction = mids[-1] - mids[0]
        if run_lines:
            key, line = min(run_lines.items(), key=lambda kv: np.hypot(
                *(np.asarray(kv[1].where) - sp)))
            if np.hypot(*(np.asarray(line.where) - sp)) < SAME_DEVICE:
                match, direction = key, line.direction
        direction = direction / (np.hypot(*direction) or 1.0)
        name = "Inner target" if sub == INNER_TARGET else "Outer target"
        ln = Line(np.array(cells, int), (mids - sp) @ direction, name,
                  tuple(sp))
        ln.match, ln.direction = match, direction
        out[sub] = ln
    return out
