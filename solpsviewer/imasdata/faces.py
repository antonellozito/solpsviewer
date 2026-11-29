"""The faces of both grids: the run's (b2plot guifgeom, model.Faces) and
the entry's (its grid: nodes, cells, the face areas B2.5 writes); the faces
along the targets, across the midplanes and on the separatrix where the
core ends, picked by the same rules on both sides; flux values on them as
the writer forms them (per projected area; outward per real area)."""

from dataclasses import dataclass

import numpy as np

QE = 1.602176634e-19


@dataclass
class FaceSet:
    """Faces of one side: midpoints (n, 2), the two cells of each face
    (rows of the side's cell list, -1: none or a guard cell), real area,
    projected areas (n, 2) where known."""
    mid: np.ndarray
    cells: np.ndarray
    area: np.ndarray
    projected: np.ndarray = None

    def of_cells(self):
        """{cell row: [faces]} of the cells with a row."""
        out = {}
        for f, (a, b) in enumerate(self.cells):
            for c in (a, b):
                if c >= 0:
                    out.setdefault(int(c), []).append(f)
        return out


def run_faces(run, faces):
    """FaceSet of the run (faces: model.Faces); cells as rows of the
    run's geometry, guard cells (numbers beyond nCi) -1 as in the entry."""
    g = run.geometry
    nci = run.info.get("nCi") or 0
    rows = {int(c): k for k, c in enumerate(g.cells)
            if not nci or int(c) <= nci}
    vx = np.asarray(g.vx, float)
    mid = 0.5 * (vx[faces.vx[:, 0]] + vx[faces.vx[:, 1]])
    cells = np.vectorize(lambda c: rows.get(int(c), -1))(faces.cells) \
        if len(faces.cells) else np.zeros((0, 2), int)
    return FaceSet(mid, np.asarray(cells, int), np.asarray(faces.area),
                   faces.area[:, None] * np.abs(faces.qalf))


def entry_faces(eg):
    """FaceSet of an entry grid (grids.EntryGrid): cells 0-based entry
    cells (internal ones only), projected and real areas as written."""
    n = len(eg.face_nodes)
    mid = np.array([eg.nodes[fn - 1].mean(0) if len(fn) else [np.nan] * 2
                    for fn in eg.face_nodes])
    cells = np.full((n, 2), -1, int)
    for c, fs in enumerate(eg.cell_faces):
        if not eg.internal[c]:
            continue
        for f in fs:
            k = 0 if cells[f - 1, 0] < 0 else 1
            cells[f - 1, k] = c
    geo = eg.face_geometry
    return FaceSet(mid, cells, geo[:, 2] if geo is not None else
                   np.full(n, np.nan), geo[:, :2] if geo is not None
                   else None)


# ---------------------------------------------------------------- values
def run_density(faces, arrays, comp):
    """Flux per projected area of component comp on every face (the
    writer's divide_by_area) of the summed face arrays (nFc, 2)."""
    total = sum(arrays)
    a = faces.area * faces.qalf[:, comp]
    return np.where(a != 0, total[:, comp] / np.where(a != 0, a, 1.0), 0.0)


def outward_sign(faces):
    """+1 where the flux from the first to the second cell leaves the
    grid (the second cell is the guard cell: the larger number), as b2plot
    takes the wall fluxes."""
    c = faces.cells
    return np.where(c[:, 1] == c.max(1), 1.0, -1.0)


def run_outward(faces, arrays):
    """max(0, outward flux through the face, both components) per real
    area: the wall fluxes of the writer (fill_wall_data)."""
    total = sum(arrays)
    s = outward_sign(faces) * (total[:, 0] + total[:, 1])
    return np.maximum(s, 0.0) / np.where(faces.area > 0, faces.area, np.nan)


def electron_flux(fna, fch, charges):
    """B2.5's electron flux: sum Z_s fna_s - fch / e (per face, both
    components), Z the charge of each species."""
    out = -np.asarray(fch, float) / QE
    for z, f in zip(charges, fna):
        if z:
            out = out + z * np.asarray(f, float)
    return out


# ---------------------------------------------------------------- lines
@dataclass
class FaceLine:
    """Faces along a target, across a midplane or on the separatrix: face
    rows of the side, their abscissa, the faces of each point (for a mean
    of several, e.g. the two poloidal faces of a midplane cell)."""
    faces: list                 # list of arrays of face rows per point
    x: np.ndarray
    name: str = ""


def match_segments(fs, segments, tol=1e-6):
    """Face rows of the faces whose midpoints are the midpoints of the
    segments (n, 4) of a layer (the same vertices: closer than tol m), -1
    where none."""
    seg = np.asarray(segments, float).reshape(-1, 4)
    mid = 0.5 * (seg[:, :2] + seg[:, 2:])
    out = np.full(len(mid), -1, int)
    if not len(fs.mid):
        return out
    for k, p in enumerate(mid):
        d = np.hypot(*(fs.mid - p).T)
        j = int(np.nanargmin(d))
        if d[j] < tol:
            out[k] = j
    return out


def target_line(fs, face_rows, strike, direction, name):
    """A FaceLine of target faces, x the distance of their midpoints from
    the strike point along direction."""
    rows = np.asarray(face_rows, int)
    rows = rows[rows >= 0]
    x = (fs.mid[rows] - np.asarray(strike, float)) @ np.asarray(direction,
                                                                 float)
    k = np.argsort(x)
    return FaceLine([np.array([r]) for r in rows[k]], x[k], name)


def midplane_lines(fs, line, outer, rsep):
    """(radial, poloidal) FaceLines of a midplane Line of cells (rows,
    sorted by x): the faces between consecutive cells (x of the face
    midpoint), the other faces of each cell between two cells of the grid
    (its poloidal faces, x of the cell)."""
    if line is None or len(line.cells) < 2:
        return None, None
    by_cell = fs.of_cells()
    cells = [int(c) for c in line.cells]
    radial, rx = [], []
    shared = set()
    for a, b in zip(cells[:-1], cells[1:]):
        common = sorted(set(by_cell.get(a, [])) & set(by_cell.get(b, [])))
        if not common:
            continue
        shared.update(common)
        radial.append(np.array(common))
        r = fs.mid[common, 0].mean()
        rx.append((r - rsep) if outer else (rsep - r))
    pol, px = [], []
    for c, x in zip(cells, line.x):
        own = [f for f in by_cell.get(c, []) if f not in shared and
               (fs.cells[f] >= 0).all()]
        if own:
            pol.append(np.array(own))
            px.append(x)
    return (FaceLine(radial, np.array(rx), "radial") if radial else None,
            FaceLine(pol, np.array(px), "poloidal") if pol else None)


def separatrix_line(fs, faces_rows, xpoint):
    """FaceLine of the separatrix faces around the core (rows), x the
    poloidal length along them from the X-point, normalised to 1, going
    first along the side of smaller R (the high-field side)."""
    rows = np.asarray(faces_rows, int)
    if len(rows) < 3:
        return None
    p = fs.mid[rows]
    c = p.mean(0)
    xp = np.asarray(xpoint, float) if xpoint is not None else \
        p[np.argmin(p[:, 1])]
    a0 = np.arctan2(*(xp - c)[::-1])
    ang = np.mod(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]) - a0,
                 2 * np.pi)
    k = np.argsort(ang)
    p, rows = p[k], rows[k]
    # high-field side first: the first half of the way on smaller R
    if p[: len(p) // 2, 0].mean() > p[len(p) // 2:, 0].mean():
        p, rows = p[::-1], rows[::-1]
    seg = np.hypot(*np.diff(np.vstack([xp, p, xp]), axis=0).T)
    s = np.cumsum(seg)[:-1]
    return FaceLine([np.array([r]) for r in rows], s / seg.sum(),
                    "separatrix")


def values_on(line, values):
    """The values (per face row) at the points of a FaceLine (the mean
    over the faces of each point)."""
    v = np.asarray(values, float)
    return np.array([np.nanmean(v[f]) for f in line.faces])
