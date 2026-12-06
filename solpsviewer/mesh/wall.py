"""Wall elements of b2plot: the B2.5 wall elements (init_wall_elements:
the boundary faces of the open flux tubes, chained along the boundary)
and, with the EIRENE output, the elements of the EIRENE wall after them
(eirene_wall_init: the faces of the non-default standard surfaces that
are not wall elements, then the additional surfaces)."""

import numpy as np


class Wall:
    """Ends (r1, z1, r2, z2) of the elements, nbnd B2.5 ones first, and
    the count n_ewall of the EIRENE wall (0 without it)."""

    def __init__(self, r1, z1, r2, z2, nbnd, nsegments, imapfc):
        self.r1, self.z1, self.r2, self.z2 = r1, z1, r2, z2
        self.nbnd = nbnd
        self.nsegments = nsegments
        self.imapfc = imapfc
        self.n_ewall = 0

    def segments(self):
        """(n, 4) ends of the elements gui_send_wall sends."""
        n = max(self.nbnd, self.n_ewall)
        return np.column_stack((self.r1[:n], self.z1[:n], self.r2[:n],
                                self.z2[:n]))


def init_wall_elements(m):
    """The B2.5 wall elements of mesh m: the faces of the guard cells
    whose inner cell is not on a closed flux surface, each turned so that
    its inner cell lies on its left, chained end to start along the
    boundary; open chains first, then closed ones; a new segment at every
    chain start and every change of boundary condition."""
    # the boundary faces, in the order of their guard cells
    guards = np.arange(m.nCi + 1, m.nCv + 1)
    faces = m.cvFc[m.cvFcP[guards - 1, 0] - 1]
    inner = m.fcCv[faces - 1].min(axis=1)
    keep = ~m.cvOnClosedSurface[inner - 1]
    guards, faces, inner = guards[keep], faces[keep], inner[keep]
    key = np.where(m.fcBcNo[faces - 1] > 0, m.fcBcNo[faces - 1],
                   -m.fcLbl[faces - 1])
    start, end = m.fcVx[faces - 1, 0].copy(), m.fcVx[faces - 1, 1].copy()
    dx = m.vxX[end - 1] - m.vxX[start - 1]
    dy = m.vxY[end - 1] - m.vxY[start - 1]
    right = ((m.cvX[inner - 1] - m.vxX[start - 1]) * dy -
             (m.cvY[inner - 1] - m.vxY[start - 1]) * dx) < 0.0
    start[right], end[right] = end[right], start[right].copy()
    n = len(faces)
    # the element where each element ends (the first one starting
    # there); an element keeps a successor only if it is the first to
    # claim it
    first_at = {}
    for k, v in enumerate(start):
        first_at.setdefault(int(v), k)
    nxt = [first_at.get(int(v), -1) for v in end]
    has_prev = [False] * n
    for k in range(n):
        j = nxt[k]
        if j == k:
            nxt[k] = -1
        elif j >= 0:
            if has_prev[j]:
                nxt[k] = -1
            else:
                has_prev[j] = True
    # the element of the guard cell (0, ny) on a classical grid, where a
    # closed chain starts
    corner = -1
    if m.isClassicalGrid == 1:
        g = int(m.imapCv[1, m.ny + 1])          # (ix, iy) = (0, ny)
        ix, iy = np.nonzero(m.imapCv == g)
        last = np.lexsort((ix, iy))[-1] if ix.size else None
        # only if (0, ny) is its last place in the map (iy, then ix)
        if last is not None and (ix[last], iy[last]) == (1, m.ny + 1):
            hit = np.flatnonzero(guards == g)
            corner = int(hit[-1]) if hit.size else -1
    order, breaks, done = [], [], [False] * n
    for closed in (False, True):
        for k0 in range(n):
            if done[k0] or (not closed and has_prev[k0]):
                continue
            chain, k = [], k0
            while k >= 0 and not done[k]:
                chain.append(k)
                done[k] = True
                k = nxt[k]
            j0 = 0
            if closed:
                changes = [j for j in range(len(chain))
                           if key[chain[j]] != key[chain[j - 1]]]
                j0 = changes[0] if changes else 0
                if corner in chain:
                    j0 = chain.index(corner)
            chain = chain[j0:] + chain[:j0]
            for j, k in enumerate(chain):
                order.append(k)
                breaks.append(j == 0 or key[k] != key[chain[j - 1]])
    order = np.array(order, int)
    s0, s1 = start[order] - 1, end[order] - 1
    return Wall(m.vxX[s0], m.vxY[s0], m.vxX[s1], m.vxY[s1], len(order),
                int(np.count_nonzero(breaks)), faces[order])


def eirene_wall(m, wall, f44):
    """Extends wall by the EIRENE wall of fort.44 f44 (balances.fort44
    Fort44, read as ngread reads it) as eirene_wall_init does; console
    line returned."""
    if f44 is None or not f44.has("wlarea"):
        return None
    nlimi = f44.nlim
    eird = f44.block("eirdiag").astype(int) if f44.has("eirdiag") else \
        np.zeros(0, int)
    nstsi = len(eird) - 1 if len(eird) else 0
    if nlimi + nstsi <= 0:
        return None
    onwall = np.zeros(m.nFc + 1, bool)
    onwall[wall.imapfc] = True
    r1, z1, r2, z2 = (list(a) for a in (wall.r1, wall.z1, wall.r2,
                                         wall.z2))
    n = wall.nbnd
    if f44.has("sarea_res") and f44.has("fnmti_b2"):
        fnmti = f44.block("fnmti_b2").astype(int)
        for i_s in range(nstsi):
            if eird[i_s] <= 0:
                continue
            for i in range(eird[i_s] + 1, eird[i_s + 1]):
                iFc = fnmti[i - 1]
                if iFc <= 0 or iFc > m.nFc or onwall[iFc]:
                    continue
                n += 1
                a, b = m.fcVx[iFc - 1] - 1
                r1.append(m.vxX[a])
                z1.append(m.vxY[a])
                r2.append(m.vxX[b])
                z2.append(m.vxY[b])
    n0, nshare = n, 0
    ends = f44.walls() if f44.has("wall_geometry") else np.zeros((0, 2, 2))
    tol = 1.0e-6

    def same(e, ra, za, rb, zb):
        return (abs(r1[e] - ra) < tol and abs(z1[e] - za) < tol and
                abs(r2[e] - rb) < tol and abs(z2[e] - zb) < tol)

    for ix in range(nlimi):
        (pa, qa), (pb, qb) = ends[ix]
        if any(same(e, pa, qa, pb, qb) or same(e, pb, qb, pa, qa)
               for e in range(n0, n)):
            nshare += 1
            continue
        n += 1
        r1.append(pa)
        z1.append(qa)
        r2.append(pb)
        z2.append(qb)
    wall.r1, wall.z1, wall.r2, wall.z2 = (np.array(a) for a in
                                          (r1, z1, r2, z2))
    wall.n_ewall = n
    return (" EIRENE wall:%6d elements (%6d B2.5 wall elements,%6d "
            "additional surfaces,%6d sharing an element)" % (
                n, wall.nbnd, nlimi, nshare))
