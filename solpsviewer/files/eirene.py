"""EIRENE files as b2plot reads them at its start: fort.44 (ngread, found
by find_file); when fort.46 is there, the triangles of fort.33, fort.34
and fort.35 in the folder itself (ntread opens them by unit number; when
one is missing there, or a link to nothing, as find_file finds it: a run
copied from elsewhere keeps them in its baserun) and
the fields of fort.46; the masses of the EIRENE species from its input
fort.1, and its species and reaction cards for runs without
eirene_physics_model.input.json. Those of a structured run (3.0, 3.1)
come in the layout of 3.2 (files.eirene_structured)."""

import json
import math
import os

import numpy as np

from ..balances.fort44 import Fort44
from . import eirene_structured as structured
from . import find
from .find import find_file

DEFAULTS = (6, 3, 3)            # DEF_NATM, DEF_NMOL, DEF_NION of B2.5


def fort44(folder):
    """Fort44 of the run, or None without fort.44."""
    rel = find_file(folder, "fort.44")
    if rel is None:
        return None
    p = os.path.join(folder, rel)
    g = structured.grid(folder)
    if g is not None and _words(p, 3)[2] >= 900000:
        return structured.StructuredFort44(p, g)
    return Fort44(p)


def face_surfaces(folder):
    """[(B2.5 face, non-default standard surface)] (from 1) of a
    structured run, what the triangle sides of a 3.2 fort.35 tell: the
    faces of each surface of fort.44 (eirdiag, fnmti_b2); None for a 3.2
    run or without fort.44."""
    if structured.grid(folder) is None:
        return None
    f = fort44(folder)
    if f is None:
        return None
    return [(int(face) + 1, k + 1)
            for k, faces in enumerate(f.standard_faces()) for face in faces]


def _words(p, n):
    """The first n numbers of the first line of a file (0 for none)."""
    out = [0] * n
    with open(p, errors="replace") as f:
        for k, w in enumerate(f.readline().split()[:n]):
            try:
                out[k] = int(w)
            except ValueError:
                break
    return out


def dimensions(folder, f44):
    """(natm, nmol, nion) of the EIRENE species: those of fort.44 (EIRENE
    writes the ones of its input, which b2plot takes from fort.1), the
    B2.5 defaults without it."""
    if f44 is None:
        return DEFAULTS
    return f44.natm, f44.nmol, f44.nion


class Triangles:
    """Nodes (r, z in m) and corners (from 1) of the EIRENE triangles, and
    the cell (ix, from 1, 0 or less for none) and iy of each."""

    def __init__(self, r, z, corners, ixtri, iytri):
        self.r, self.z, self.corners = r, z, corners
        self.ixtri, self.iytri = ixtri, iytri


def _first_int(path):
    try:
        with open(path) as f:
            return int(f.readline().split()[0])
    except (OSError, ValueError, IndexError):
        return 0


def triangles(folder):
    """The triangles b2plot reads (ntread), None when it reads none (no
    fort.46, or no triangles in fort.34)."""
    raw = _triangles(folder)
    if raw is None:
        return None
    x, y, c, n = raw
    g = structured.grid(folder)
    if g is not None:
        return Triangles(*structured.triangles(g, x, y, c[:, 1:4],
                                               n[:, 0], n[:, 1]))
    return Triangles(x / 100.0, y / 100.0, c[:, 1:4], n[:, 0], n[:, 1])


def _triangles(folder):
    """(x, y (cm), the lines of fort.34 and the cells of fort.35 as
    ntread reads them), None without triangles."""
    if find_file(folder, "fort.46") is None:
        return None
    p33, p34, p35 = (find.path(folder, "fort.%d" % k) or
                     os.path.join(folder, "fort.%d" % k)
                     for k in (33, 34, 35))
    ntrii = _first_int(p34)
    if _first_int(p35) != ntrii:
        raise ValueError("Mismatch between fort.34 and fort.35 files!")
    nrknot = _first_int(p33)
    if ntrii <= 0:
        return None
    with open(p33) as f:
        f.readline()
        first = f.readline()
        words = first.split() + f.read().split()
    if len(first.split()) == 3:             # "i x y" lines
        a = np.array([w.replace("D", "E") for w in words[:3 * nrknot]],
                     float).reshape(nrknot, 3)
        x, y = a[:, 1], a[:, 2]
    else:                                   # all x, then all y
        a = np.array([w.replace("D", "E") for w in words[:2 * nrknot]],
                     float)
        x, y = a[:nrknot], a[nrknot:]
    with open(p34) as f:
        f.readline()
        c = np.array(f.read().split()[:4 * ntrii], np.int64).reshape(
            ntrii, 4)
    with open(p35) as f:
        f.readline()
        n = np.array([line.split()[10:12] for _, line in zip(range(ntrii),
                                                             f)], np.int64)
    return x, y, c, n


FIELDS = tuple(q + s for q in ("pden", "eden", "vxden", "vyden", "vzden")
               for s in "ami")
TITLE = "*eirene data field"


class Fort46:
    """fort.46 as ntread reads it: version, the numbers of atoms,
    molecules and test ions with their names, the 15 fields of FIELDS
    (densities in cm^-3, energy densities in eV.cm^-3, momentum
    densities in g.cm^-2.s^-1; (max(n, 1), ncvtot) each, the cells and
    void triangles) and from version 20170930 the triangle volumes (m^3)
    and pux, puy, pvx, pvy on the ncv cells (else None)."""

    def __init__(self, path, ntrii, ncv):
        with open(path) as f:
            lines = f.read().splitlines()
        head = lines[0].split()
        self.ncvtot, self.version = int(head[0]), int(head[1])
        line = lines[1].ljust(16)
        self.natmi, self.nmoli, self.nioni = (
            int(line[k:k + 4].strip() or 0) for k in (0, 6, 12))
        k = 2
        self.names = []
        for n in (self.natmi, self.nmoli, self.nioni):
            self.names.append([t[:16] for t in lines[k:k + n]])
            k += n
        self._lines, self._at = lines, k
        sizes = dict(a=self.natmi, m=self.nmoli, i=self.nioni)
        self.fields = {}
        for name in FIELDS:
            n = max(sizes[name[-1]], 1)
            self.fields[name] = self._block(n * self.ncvtot).reshape(
                n, self.ncvtot)
        self.volumes = self.pux = self.puy = self.pvx = self.pvy = None
        if self.version >= 20170930:
            self.volumes = self._block(ntrii) / 1.0e6
            self.pux, self.puy, self.pvx, self.pvy = (
                self._block(ncv) for _ in range(4))
        del self._lines

    def _block(self, count):
        """The next count values (6e15.7), after an optional title."""
        lines, k = self._lines, self._at
        if k < len(lines) and TITLE in lines[k][:80]:
            k += 1
        nl = -(-count // 6)
        text = " ".join(lines[k:k + nl])
        self._at = k + nl
        # E15.7 drops the E of three-digit exponents
        words = [w if "E" in w or "e" in w else
                 w[0] + w[1:].replace("+", "E+").replace("-", "E-")
                 for w in text.split()]
        return np.array(words[:count], float)


def fort46(folder, tri, ncv):
    """Fort46 of the run, or None without fort.46 or triangles."""
    rel = find_file(folder, "fort.46")
    if rel is None or tri is None:
        return None
    p, ntrii = os.path.join(folder, rel), len(tri.corners)
    g = structured.grid(folder)
    if g is not None and _words(p, 1)[0] == ntrii:      # per triangle
        return structured.fort46(Fort46(p, ntrii, ntrii), g, tri)
    return Fort46(p, ntrii, ncv)


def species_masses(folder):
    """The masses (amu) of the EIRENE atoms, molecules and test ions, as
    find_param reads them from the input fort.1 (fixed format: block 4,
    the species cards), else from input.dat, of which fort.1 is the copy
    made when EIRENE runs (a run copied without it); None without either
    or in another format."""
    rel = find_file(folder, "fort.1") or find_file(folder, "input.dat")
    if rel is None:
        return None
    with open(os.path.join(folder, rel), errors="replace") as f:
        lines = [line.rstrip("\n") for line in f]
    if not lines or not lines[0].startswith("*"):
        return None
    try:
        return _block4_masses(lines)
    except (ValueError, IndexError):
        return None


# the species cards of input.dat as eirene_physics_model.input.json
# names them: per kind its suffix; the card fields (I3 from column 12)
# and those of each reaction (I6), with the energies under it (E12)
CARD = ("NMASS", "NCHAR", "NPRT", "NCHRG", "ISRF", "ISRT", "NFOL", "NRC")
REACTION = ("IREAC", "IBULK", "ISCD1", "ISCD2", "ISCDE", "IESTM", "IBGK")
ENERGY = ("EELEC", "EBULK", "ESCD1", "ESCD2", "FREAC", "EDPOT")


def physics_model(folder):
    """The EIRENE species and reaction cards of a run without
    eirene_physics_model.input.json (structured runs, 3.0 and 3.1), read
    from block 4 (reactions, atoms, molecules, test ions) and 5a (bulk
    ions) of input fort.1, else input.dat, in the layout of that file
    ({"SPECIES_SPEC": ..., "BACKGROUND": ...}); {} without either or in
    another format."""
    rel = find_file(folder, "fort.1") or find_file(folder, "input.dat")
    if rel is None:
        return {}
    with open(os.path.join(folder, rel), errors="replace") as f:
        lines = [line.rstrip("\n") for line in f]
    try:
        return _physics_model(lines)
    except (ValueError, IndexError):
        return {}


def _species(lines, k, kind):
    """Species cards of one kind from line k (its count line): (cards as
    the json gives them, line after them)."""
    n = int(lines[k].split()[0])
    k += 1
    out = []
    for _ in range(n):
        card = lines[k].ljust(47)
        sp = {"SPECIES": card[3:11]}
        sp.update({name + kind: _i3(card, 12 + 3 * i)
                   for i, name in enumerate(CARD)})
        reactions = []
        for j in range(sp["NRC" + kind]):
            ints = lines[k + 1 + 2 * j].split()
            reals = lines[k + 2 + 2 * j].split()
            r = {name + kind: int(v) for name, v in zip(REACTION, ints)}
            r.update({name + kind: float(v) for name, v in zip(ENERGY,
                                                               reals)})
            # the json: the energy of both secondaries in ESCD1
            r["ESCD1" + kind] += r.pop("ESCD2" + kind, 0.0)
            reactions.append(r)
        sp["REACTIONS"] = reactions
        out.append(sp)
        k += 1 + 2 * len(reactions)
    return out, k


def _physics_model(lines):
    starts = [i for i, line in enumerate(lines) if line.startswith("***")]
    four = next(i for i in starts if lines[i][3:].strip().startswith("4"))
    five = next(i for i in starts if lines[i][3:].strip().startswith("5"))
    k = four + 1
    while lines[k].startswith("*"):
        k += 1
    if "INCLUDE" in lines[k].upper():
        return {}
    k += 1                                       # NREACI
    first = k
    while not lines[k].startswith("*"):          # reaction cards
        k += 1
    spec = {"REACTIONS": {"ClassicReactionStrings": lines[first:k]}}
    for name, kind in (("ATOMS", "A"), ("MOLECULES", "M"),
                       ("TEST_IONS", "I")):
        while lines[k].startswith("*"):
            k += 1
        spec[name] = {"SPECIES": _species(lines, k, kind)[0]}
        k = _species(lines, k, kind)[1]
    k = five + 1
    while lines[k].startswith("*"):
        k += 1
    bulk = _species(lines, k, "P")[0]
    return {"SPECIES_SPEC": spec,
            "BACKGROUND": {"BULK_IONS": {"SPECIES": bulk}}}


def _i3(line, a):
    """An I3 field from column a (1-based), blank as 0."""
    return int(line[a - 1:a + 2].strip() or 0)


def _block4_masses(lines):
    k = 0
    while lines[k].startswith("*"):              # block 1 header
        k += 1
    headers = [i for i in range(k, len(lines)) if lines[i].startswith("***")]
    k = headers[3] + 1                           # blocks 2, 3a, 3b, 4
    first = lines[k]
    if "INCLUDE" in first.upper():
        return None
    k += 2                                       # comment, NREACI
    while not lines[k].startswith("*"):          # reaction cards
        k += 1
    masses = []
    for kind in range(3):
        while lines[k].startswith("*"):
            k += 1
        n = int(lines[k].split()[0])
        k += 1
        found = []
        for _ in range(n):
            card = lines[k].ljust(47)
            found.append(_i3(card, 12))
            k += 1 + 2 * _i3(card, 33)
        masses.append(found)
    return masses


class Surface:
    """An EIRENE surface of eirene.input.json: iliin, material Z, mass A,
    temperature T (K), transmissions (2), ends P1 P2 (cm, 4)."""

    def __init__(self, iliin, z, a, t, tr, p):
        self.iliin, self.z, self.a, self.t = iliin, z, a, t
        self.tr, self.p = tr, p


def _nint(x):
    return int(math.copysign(math.floor(abs(x) + 0.5), x))


def surfaces(folder, ev, kbolt):
    """(standard, additional) Surfaces of the run's eirene.input.json
    (the non-default standard surfaces; the additional ones of the file
    INCLUDE names, else its own), None without the file. A surface takes
    ZNML, EWALL and TRANSP of its SURFMOD (REFLECTION_MODELS) when it
    names one; Z = ZNML mod 100, A = ZNML div 100, T = |EWALL| e/k."""
    from .find import path
    p = path(folder, "eirene.input.json")
    if p is None:
        return None
    try:
        with open(p) as f:
            inp = json.load(f)
    except (OSError, ValueError):
        return None
    models = {}
    for m in inp.get("REFLECTION_MODELS", {}).get("SURFMODS", []) or []:
        models.setdefault(str(m.get("NAME", "")).strip(), m)

    def pair(v):
        try:
            return [float(v[0]), float(v[1])]
        except (TypeError, ValueError, IndexError):
            return [0.0, 0.0]

    def surface(s):
        iliin = _nint(float(s["ILIIN"])) if "ILIIN" in s else 0
        name = str(s.get("SURFMOD", "")).strip()
        if name:
            m = models.get(name)
            src = m if m is not None else {}
            znml = float(src.get("ZNML", 0.0)) if m else 0.0
            ewall = float(src.get("EWALL", 0.0)) if m else 0.0
            tr = pair(src.get("TRANSP")) if m else [0.0, 0.0]
        else:
            znml = float(s.get("ZNML", 0.0))
            ewall = float(s.get("EWALL", 0.0))
            tr = pair(s.get("TRANSP"))
        k = _nint(znml)
        z = int(math.fmod(k, 100))
        a = float(int(k / 100))
        ends = pair(s.get("P1")) + pair(s.get("P2"))
        return Surface(iliin, z, a, abs(ewall) * ev / kbolt, tr, ends)

    std = [surface(s) for s in
           inp.get("NONDEF_STD_SURFACES", {}).get("SURFACES", []) or []]
    add = inp.get("ADDITIONAL_SURFACES")
    adds = []
    if add is not None:
        inc = str(add.get("INCLUDE", "")).strip()
        if inc:
            q = path(folder, inc)
            if q is not None:
                try:
                    with open(q) as f:
                        adds = json.load(f).get("ADDITIONAL_SURFACES",
                                                {}).get("SURFACES", [])
                except (OSError, ValueError):
                    adds = []
        else:
            adds = add.get("SURFACES", [])
    return std, [surface(s) for s in adds or []]
