"""The faces of the boundary conditions (b2.boundary.parameters) and of
the recycling strata (b2.neutrals.parameters) as label ranges. Kind A
names them by the range of the face labels. The kinds S, N, E and W of a
classical grid name a row (S, N) or column (E, W) of guard cells at pos,
from start to end: their faces, without an end cell whose neighbour
inside is a guard cell too (a corner), as B2.5 takes them when it reads
such input and then writes them back as kind A, with the range of the
labels of those faces."""

import numpy as np

# the offset (ix, iy) of the cell inside next to a guard cell of a kind
_INSIDE = dict(S=(0, 1), N=(0, -1), E=(-1, 0), W=(1, 0))

# a range of no label
EMPTY = (1, 0)


def guard_faces(mesh, kind, pos, start, end):
    """The faces (from 0) of the guard cells of kind S, N, E or W at pos
    from start to end on a classical grid."""
    if mesh.isClassicalGrid != 1:
        raise ValueError("boundary kind %s on a grid without (ix, iy)"
                         % kind)
    dx, dy = _INSIDE[kind]

    def cell(ix, iy):
        if -1 <= ix <= mesh.nx and -1 <= iy <= mesh.ny:
            return int(mesh.imapCv[ix + 1, iy + 1])
        return 0

    line = [(i, pos) if kind in "SN" else (pos, i)
            for i in range(start, end + 1)]
    if line and cell(line[0][0] + dx, line[0][1] + dy) > mesh.nCi:
        line = line[1:]
    if line and cell(line[-1][0] + dx, line[-1][1] + dy) > mesh.nCi:
        line = line[:-1]
    faces = []
    for ix, iy in line:
        c = cell(ix, iy)
        if c <= mesh.nCi:
            raise ValueError("boundary kind %s at %d: cell (%d, %d) is "
                             "no guard cell" % (kind, pos, ix, iy))
        faces.append(mesh.cvFc[mesh.cvFcP[c - 1, 0] - 1] - 1)
    return np.array(faces, int)


def label_ranges(mesh, specs):
    """[(lo, hi)]: the face labels of each (kind, pos, start, end) of
    specs; kind A its own range, S N E W that of the labels of its guard
    faces, EMPTY for the others or without faces."""
    out = []
    for kind, pos, start, end in specs or []:
        if kind == "A":
            out.append((start, end))
        elif kind in _INSIDE:
            lbl = mesh.fcLbl[guard_faces(mesh, kind, pos, start, end)]
            out.append((int(lbl.min()), int(lbl.max())) if lbl.size
                       else EMPTY)
        else:
            out.append(EMPTY)
    return out
