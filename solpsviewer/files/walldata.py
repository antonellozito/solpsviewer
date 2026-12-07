"""The wall material data B2.5 reads (read_b2mod_wall): incatm (atomic
mass, surface binding energy and density of each element), the
Surface_properties and Bulk_properties files of a material, found as
B2.5's open_file finds them (data.local, then modules/B2.5/Database)."""

from .atomic import open_data

AREAS = "data.local|modules/B2.5/Database"


class Records:
    """The values of a file as Fortran list-directed reads take them:
    each read starts at the next line, blank lines are skipped, the rest
    of a line after the values read is ignored."""

    def __init__(self, path):
        with open(path, errors="replace") as f:
            self.lines = f.read().splitlines()
        self.k = 0

    def _words(self):
        while self.k < len(self.lines):
            line = self.lines[self.k]
            self.k += 1
            words = _split(line)
            if words:
                return words
        raise EOFError

    def text(self):
        return self._words()[0]

    def number(self, kind=float, n=1):
        """n numbers (more lines when one holds fewer); ValueError when
        one is not a number."""
        out = []
        while len(out) < n:
            for w in self._words():
                out.append(_number(w, kind))
                if len(out) == n:
                    break
        return out if n > 1 else out[0]


def _split(line):
    out, i, n = [], 0, len(line)
    while i < n:
        c = line[i]
        if c in " \t,":
            i += 1
        elif c in "'\"":
            j = line.find(c, i + 1)
            j = n if j < 0 else j
            out.append(line[i + 1:j])
            i = j + 1
        elif c == "/":
            break
        else:
            j = i
            while j < n and line[j] not in " \t,":
                j += 1
            out.append(line[i:j])
            i = j
    return out


def _number(word, kind):
    w = word.replace("d", "e").replace("D", "E")
    if kind is int:
        return int(w)
    return float(w)


def incatm(folder):
    """{Z: (atomic mass, surface binding energy, density)} of the 94
    rows of incatm (a later row of the same Z wins), {} without it."""
    p, _ = open_data(folder, "incatm", AREAS)
    out = {}
    if p is None:
        return out
    r = Records(p)
    for _ in range(94):
        w = r._words()
        out[int(w[1])] = (float(w[2]), float(w[3]), float(w[4]))
    return out


SURFACE = ("chemsput_erel", "blackbody_emiss", "vapprs_A", "vapprs_B",
           "stick_coef", "vapor_temp", "heat_sublim")
BULK = ("target_density", "Kappa_KA", "Kappa_KB", "Kappa_A1", "Kappa_A2",
        "Kappa_A3", "Kappa_A4", "Kappa_A5", "Cp_B1", "Cp_B2", "Cp_B3",
        "Cp_B4")
PERP = ("Kappa_perp_A1", "Kappa_perp_A2", "Kappa_perp_A3",
        "Kappa_perp_A4", "Kappa_perp_A5")


def surface_properties(folder, name):
    """The Surface_properties file of material name: dict of long_name,
    nconstituents, z and rel (lists) and SURFACE, None without it."""
    p, _ = open_data(folder, "Surface_properties/" + name, AREAS)
    if p is None:
        return None
    r = Records(p)
    out = dict(long_name=r.text())
    n = r.number(int)
    out["nconstituents"] = n
    out["z"] = _as_list(r.number(int, n))
    out["rel"] = _as_list(r.number(int, n))
    for k in SURFACE:
        out[k] = r.number()
    return out


def bulk_properties(folder, name):
    """The Bulk_properties file of material name: dict of long_name,
    temp_unit, format, BULK and PERP (the perpendicular conductivity,
    that of Kappa when the file has none or its first value is 0), None
    without it."""
    p, _ = open_data(folder, "Bulk_properties/" + name, AREAS)
    if p is None:
        return None
    r = Records(p)
    out = dict(long_name=r.text(), temp_unit=r.text(),
               format=r.number(int))
    for k in BULK:
        out[k] = r.number()
    for k in PERP:
        out[k] = 0.0
    try:
        out[PERP[0]] = r.number()
    except (ValueError, EOFError):
        pass
    else:
        for k in PERP[1:]:
            out[k] = r.number()
    if out[PERP[0]] == 0.0:
        for k, a in zip(PERP, ("Kappa_A1", "Kappa_A2", "Kappa_A3",
                               "Kappa_A4", "Kappa_A5")):
            out[k] = out[a]
    return out


def _as_list(v):
    return v if isinstance(v, list) else [v]
