"""The flux tubes and flux surfaces of a structured (3.0, 3.1) grid and
the corner vertices of its private flux and wall boundaries, numbered
as b2us numbers them when it converts a run (mesh.structured numbers
the cells, faces and vertices first)."""

import numpy as np

from ..files.geometry import GridError

# padding and cell types as in mesh.structured
P = 2
INTERNAL, BOUNDARY, GUARD = 1, 3, 9


def _side_targets(g):
    """The columns of the additional targets of double null grids (the
    cut of the row between the two X-points), as B2.5 finds them."""
    nx = g.nx
    nxtl, nxtr = -2, nx + 1
    if g.nnreg[0] < 7:
        return nxtl, nxtr
    iygap = max(g.topcut[0], g.topcut[1])
    t = g.ctype

    def realt(ix):
        return t[ix + P, iygap + P] in (INTERNAL, BOUNDARY)

    starts = [ix for ix in range(g.leftcut[1], g.rightcut[1])
              if not realt(ix) and (ix == g.leftcut[1] or realt(ix - 1))]
    if len(starts) == 1:
        return starts[0], starts[0] + 1
    if starts:
        raise GridError("double null branch cut not found")
    nxtl = 0
    while g.rightix[nxtl + P, iygap + P] != nx + 1 and nxtl < nx:
        nxtl += 1
    nxtr = nxtl
    while g.leftix[nxtr + P, iygap + P] != -2 and nxtr < nx:
        nxtr += 1
    return nxtl, nxtr


def _tube_layout(g):
    """The rows of each radial zone and, per poloidal zone, its region
    and its column ranges, in the order B2.5 walks them."""
    nx, ny = g.nx, g.ny
    lc, rc, tc = g.leftcut, g.rightcut, g.topcut
    if g.nncut == 0:
        return [((-1, ny), [(1, [(-1, nx)])])]
    if g.nncut == 1:
        return [((-1, tc[0] - 1), [(3, [(-1, lc[0] - 1), (rc[0], nx)]),
                                   (1, [(lc[0], rc[0] - 1)])]),
                ((tc[0], ny), [(2, [(-1, nx)])])]
    nxtl, nxtr = _side_targets(g)
    low, high = min(tc[0], tc[1]), max(tc[0], tc[1])
    zones = [((-1, low - 1),
              [(3, [(-1, lc[0] - 1), (rc[0], nx)]),
               (1, [(lc[0], lc[1] - 1), (rc[1], rc[0] - 1)]),
               (3, [(nxtr - 1, rc[1] - 1), (lc[1], nxtl - 1)])])]
    k = 0 if tc[0] >= tc[1] else 1          # the X-point of this zone
    inner, outer = (2, 3) if tc[0] > tc[1] else (3, 2)
    if tc[0] == tc[1]:
        zones.append(((low, high - 1), []))
    else:
        zones.append(((low, high - 1),
                      [(inner, [(nxtr - 1, rc[k] - 1), (lc[k], nxtl - 1)]),
                       (outer, [(-1, lc[k] - 1), (rc[k], nx)])]))
    zones.append(((high, ny), [(2, [(-1, nxtl - 1)]),
                               (2, [(nxtr - 1, nx)])]))
    return zones


def flux_tubes(g, m):
    """Flux tubes (the cells of each poloidal row of a zone, with the
    faces between them and the faces to the guard cells at their ends)
    and flux surfaces (the runs of y-faces along a row that are not on
    a wall), in the order B2.5 walks the grid."""
    nx = g.nx
    T = g.ctype
    imc, imx, imy = m["imapCv"], m["imapFcx"], m["imapFcy"]
    closed, lbl = g.on_closed_surface, m["fcLbl"]
    ftcv = np.zeros(m["nCv"], int)
    ftfc = np.zeros(m["nFc"], int)
    fsfc = np.zeros(m["nFc"], int)
    cvft = np.zeros(m["nCv"], int)
    ftcvp, ftfcp, fsfcp, ftreg, ftlbl = [], [], [], [], []
    ncv = nfc = nfs = 0
    for (row0, row1), xzones in _tube_layout(g):
        for iy in range(row0, row1 + 1):
            for reg, segments in xzones:
                tube = surface = False
                for ix0, ix1 in segments:
                    for ix in range(ix0, ix1 + 1):
                        i, j = ix + P, iy + P
                        ic, typ = imc[i, j], T[i, j]
                        open_end = typ == BOUNDARY and not closed[i, j]
                        if typ in (INTERNAL, BOUNDARY):
                            if not tube:
                                if open_end:
                                    lx, ly = g.leftix[i, j], g.leftiy[i, j]
                                    if lx == -2 or \
                                            T[lx + P, ly + P] != GUARD:
                                        raise GridError(
                                            "flux tube at %d %d without "
                                            "guard cell" % (ix, iy))
                                    _no_tube(cvft, imc[lx + P, ly + P])
                                elif not closed[i, j]:
                                    raise GridError(
                                        "unexpected flux tube start at "
                                        "%d %d" % (ix, iy))
                                if imx[i, j] == 0:
                                    raise GridError("flux tube face "
                                                    "missing")
                                ftcvp.append([ncv + 1, 0])
                                ftfcp.append([nfc + 1, 0])
                                ftreg.append(reg)
                                ftlbl.append(iy + 2)
                                tube = True
                            elif imx[i, j] == 0:
                                raise GridError("flux tube face missing")
                            ftcv[ncv] = ic
                            ftfc[nfc] = imx[i, j]
                            ncv, nfc = ncv + 1, nfc + 1
                            cvft[ic - 1] = len(ftcvp)
                            ftcvp[-1][1] += 1
                            ftfcp[-1][1] += 1
                            if open_end:
                                rx, ry = g.rightix[i, j], g.rightiy[i, j]
                                if rx == nx + 1:
                                    raise GridError(
                                        "flux tube at %d %d without "
                                        "guard cell" % (ix, iy))
                                if T[rx + P, ry + P] == GUARD:
                                    _no_tube(cvft, imc[rx + P, ry + P])
                                    ftfc[nfc] = imx[rx + P, ry + P]
                                    nfc += 1
                                    ftfcp[-1][1] += 1
                                    tube = False
                        iFc = imy[i, j]
                        if iFc == 0 or lbl[iFc - 1] > 0:
                            surface = False
                        elif not surface:
                            fsfcp.append([nfs + 1, 1])
                            fsfc[nfs] = iFc
                            nfs += 1
                            surface = True
                        else:
                            fsfc[nfs] = iFc
                            nfs += 1
                            fsfcp[-1][1] += 1
    m.update(nFt=len(ftcvp), nFs=len(fsfcp), ftCv=ftcv, ftFc=ftfc,
             fsFc=fsfc, cvFt=cvft, ftCvP=np.array(ftcvp, int).reshape(-1, 2),
             ftFcP=np.array(ftfcp, int).reshape(-1, 2),
             fsFcP=np.array(fsfcp, int).reshape(-1, 2),
             ftReg=np.array(ftreg, int), ftLbl=np.array(ftlbl, int))


def _no_tube(cvft, ic):
    """The guard cell ic at the end of a flux tube is in none."""
    if ic > 0:
        cvft[ic - 1] = 0


def _sorted_vertices(m, label):
    """The vertices of the faces of a label as a line (sort_vertices):
    a chain grown from its first face at both ends, the first face
    oriented with its outward normal on the right."""
    faces = list(np.flatnonzero(m["fcLbl"] == label) + 1)
    fcvx, fccv, nci = m["fcVx"], m["fcCv"], m["nCi"]
    used = [False] * len(faces)
    out = []
    start = 0
    while not all(used):
        f = faces[start]
        used[start] = True
        v1, v2 = fcvx[f - 1]
        if fccv[f - 1, 0] > nci:
            v1, v2 = v2, v1
        chain = [[v1, v2]]
        grown = True
        while grown:
            grown = False
            for k in range(1, len(faces)):
                if used[k]:
                    continue
                a, b = sorted(fcvx[faces[k] - 1])
                if chain[0][0] in (a, b):
                    chain.insert(0, [a + b - chain[0][0], chain[0][0]])
                elif chain[-1][1] in (a, b):
                    chain.append([chain[-1][1], a + b - chain[-1][1]])
                else:
                    continue
                used[k] = grown = True
                break
        out += [c[0] for c in chain] + [chain[-1][1]]
        start = used.index(False) if not all(used) else start
    return out, len(faces)


def corner_vertices(g, m):
    """icornVx: the corners of the private flux and wall boundaries (the
    ends of the face lists of their labels), in pairs."""
    lbl = m["fcLbl"]

    def has(k):
        return bool(np.any(lbl == k))

    pf = []
    for label, last in ((-23, False), (-24, True), (-27, False),
                        (-28, True)):
        if has(label):
            v, n = _sorted_vertices(m, label)
            pf.append(v[n] if last else v[0])
    wall = []
    for group in ((-43, -42, -44), (-47, -46, -48)):
        if not any(has(k) for k in group):
            continue
        first = second = 0
        started = False
        for label in group:
            if has(label):
                v, n = _sorted_vertices(m, label)
                if not started:
                    first = v[n]
                second = v[0]
                started = True
        wall += [first, second]
    corners = np.zeros(g.nx, int)
    if len(wall) == len(pf):
        corners[0:2 * len(pf):2] = pf
        corners[1:2 * len(pf):2] = wall
    else:
        corners[:len(pf) + len(wall)] = pf + wall
    m["icornVx"] = corners
