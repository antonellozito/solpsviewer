"""The scalars of the IMAS tab: the run's values computed as the writer
(b2mod_ual_io) computes those of the summary and divertors IDSs, from the
fields b2plot sends (cells, vertices) and the face arrays (guiface)."""

import re

import numpy as np

from . import faces as face_tools
from .pairs import charge, plain

EV = 1.602176634e-19
ELEMENTS = {"H": "hydrogen", "D": "deuterium", "T": "tritium",
            "He": "helium_4", "Li": "lithium", "Be": "beryllium",
            "B": "boron", "C": "carbon", "N": "nitrogen", "O": "oxygen",
            "Ne": "neon", "Ar": "argon", "Fe": "iron", "Kr": "krypton",
            "Xe": "xenon", "W": "tungsten"}
# cell labels of b2plot the scalars need
LABELS = ("te", "ti", "ne", "ni", "zeff", "na", "b2ra", "b2br", "neutrad",
          "molrad", "ionrad", "vol")
FACES = ("fhj", "fhp", "fch", "fna_32", "fna_52")


def element(name):
    m = re.match(r"[A-Za-z]+", plain(name))
    return m.group(0) if m else ""


def element_columns(species):
    """{IMAS element name: [columns of its charged states]}."""
    out = {}
    for k, s in enumerate(species):
        z = charge(s)
        el = ELEMENTS.get(element(s))
        if el is None or not z:
            continue
        out.setdefault(el, []).append(k)
    return out


def _col(fields, lab, col=0):
    f = fields.get(lab)
    if f is None or col >= f.values.shape[0]:
        return None
    return np.asarray(f.values[col], float)


def _vertex(fields, lab, col, vx):
    f = fields.get(lab)
    if f is None or f.vertex is None or col >= f.vertex.shape[0]:
        return None
    return float(f.vertex[col][vx])


def cell_quantities(fields, species):
    """{key: values per run cell} of the separatrix quantities."""
    out = {"t_e": _col(fields, "te"), "t_i_average": _col(fields, "ti"),
           "n_e": _col(fields, "ne"), "zeff": _col(fields, "zeff"),
           "n_i_total": _col(fields, "ni", 1)}
    na = fields.get("na")
    for el, cols in element_columns(species).items():
        if na is not None:
            out["n_i/" + el] = np.sum([np.asarray(na.values[c], float)
                                       for c in cols], 0)
    return out


def separatrix_pair(line, fs, rows):
    """The two cells of the separatrix face at the outer midplane as B2.5
    takes it (ifsepomp): the first cell along the midplane (from the
    core) with a face on the separatrix around the core (rows), its
    last such face (the largest number); None without."""
    if line is None or rows is None or not len(rows):
        return None
    on_sep = set(int(r) for r in rows)
    by_cell = fs.of_cells()
    for c in line.cells[np.argsort(line.x)]:
        mine = [f for f in by_cell.get(int(c), []) if f in on_sep]
        if mine:
            a, b = fs.cells[max(mine)]
            return int(a), int(b)
    return None


def separatrix(quantities, pair):
    """The mean of the two cells at the separatrix of the outer
    midplane (summary separatrix)."""
    if pair is None:
        return {}
    return {k: 0.5 * float(v[pair[0]] + v[pair[1]])
            for k, v in quantities.items() if v is not None}


def core_faces(fs, region):
    """Faces between a core cell (region 1) and a cell of another region
    of the grid: the separatrix around the core (rows of fs)."""
    reg = np.asarray(region)
    c = fs.cells
    ok = (c >= 0).all(1)
    r0 = np.where(ok, reg[np.maximum(c[:, 0], 0)], -1)
    r1 = np.where(ok, reg[np.maximum(c[:, 1], 0)], -1)
    keep = ok & ((r0 == 1) ^ (r1 == 1)) & (r0 > 0) & (r1 > 0)
    return np.flatnonzero(keep)


def target(fields, species, strike):
    """The values at the strike vertex (summary divertor_target)."""
    out = {"t_e": _vertex(fields, "te", 0, strike),
           "t_i_average": _vertex(fields, "ti", 0, strike),
           "n_e": _vertex(fields, "ne", 0, strike),
           "zeff": _vertex(fields, "zeff", 0, strike),
           "n_i_total": _vertex(fields, "ni", 1, strike)}
    na = fields.get("na")
    if na is not None and na.vertex is not None:
        for el, cols in element_columns(species).items():
            out["n_i/" + el] = float(sum(na.vertex[c][strike]
                                         for c in cols))
    return out


def radiated(fields, geometry, nci, outside=True):
    """Radiation of the cells outside the core (power_radiated_outside_
    lcfs: B2.5 line and bremsstrahlung and the EIRENE neutral, molecule
    and molecular ion terms, which b2plot gives with the sign of a
    radiated power) or of the scrape-off layer (region 2, the EIRENE atom
    term only: scrape_off_layer power_radiated)."""
    reg = np.asarray(geometry.region)
    inner = np.asarray(geometry.cells) <= nci
    keep = inner & ((reg != 1) & (reg > 0) if outside else (reg == 2))
    total = 0.0
    for lab in ("b2ra", "b2br"):
        f = fields.get(lab)
        if f is None:
            return None
        total += float(np.asarray(f.values, float)[:, keep].sum())
    for lab in (("neutrad", "molrad", "ionrad") if outside else
                ("neutrad",)):
        f = fields.get(lab)
        if f is None:
            continue
        total += float(np.asarray(f.values, float)[:, keep].sum())
    return total


def divertor(arrays, faces_raw, fs, rows, fields, species):
    """The power split onto one target (divertors IDS): convected,
    recombination of the plasma, currents and the current, over the
    target faces rows, as the writer sums them (the conducted part needs
    fht, which b2plot has from b2fplasma: not the writer's)."""
    need = ("fhj", "fhp", "fch", "fna_32", "fna_52")
    if any(arrays.get(n) is None for n in need) or rows is None or \
            not len(rows):
        return {}
    te, ti = _col(fields, "te"), _col(fields, "ti")
    if te is None or ti is None:
        return {}
    rows = np.asarray(rows, int)
    sg = face_tools.outward_sign(faces_raw)[rows]
    # the cell inside the grid: the smaller B2.5 number
    first = faces_raw.cells[rows, 0] < faces_raw.cells[rows, 1]
    inner = np.where(first, fs.cells[rows, 0], fs.cells[rows, 1])
    te_c, ti_c = te[inner] * EV, ti[inner] * EV
    a = {n: arrays[n].values for n in need}

    def both(arr, col=0):
        return arr[col][rows, 0] + arr[col][rows, 1]
    conv = rec = 0.0
    for js, s in enumerate(species):
        z = charge(s)
        if z is None:
            return {}
        if z == 0:
            continue
        conv += np.sum(sg * (ti_c + te_c * z) * (
            1.5 * both(a["fna_32"], js) + 2.5 * both(a["fna_52"], js)))
        rec += np.sum(sg * both(a["fhp"], js))
    return {"power_convected": float(conv),
            "power_recombination_plasma": float(rec),
            "power_currents": float(np.sum(sg * both(a["fhj"]))),
            "current_incident": float(np.sum(sg * both(a["fch"])))}
