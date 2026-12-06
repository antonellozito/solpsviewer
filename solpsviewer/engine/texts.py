"""Texts of b2plot answers: the graph label written from a description
(TeX-like codes to the '@' function codes of the plot labels, as the GUI
reads them) and the component names of the fields (species, electrons,
vector components, ...)."""

import os

# backslash codes and what they become
_ESCAPES = {"R": "@R@", "G": "@G@", "d": "@F0@", "g": "@F33@", "r": "@F25@",
            "n": "@N@", "h": "@Z150@", "t": "@Z50@", "m": "@F18@"}
LABEL = 256                       # the length of a graph label


# chemical symbols and nuclear masses of the elements (b2mod_elements)
ELEMENTS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe "
    "Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In "
    "Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf "
    "Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U").split()
NUCLEAR_MASS = (
    1, 4, 7, 9, 11, 12, 14, 16, 18, 20, 23, 24, 27, 28, 31, 32, 35, 40, 39,
    40, 45, 48, 51, 52, 55, 56, 59, 58, 63, 64, 70, 73, 75, 80, 80, 84, 85,
    88, 89, 90, 93, 96, 98, 100, 103, 106, 108, 112, 115, 118, 122, 128,
    127, 132, 133, 138, 139, 140, 141, 144, 145, 152, 152, 156, 159, 162,
    165, 167, 169, 174, 175, 180, 181, 184, 187, 192, 193, 195, 197, 200,
    205, 208, 209, 209, 210, 222, 223, 226, 227, 232, 231, 238)


def plot_label(text, runtime=0.0, run_label=""):
    """The graph label of a description: \\R \\G \\d \\g \\r \\n \\h \\t \\m
    switch fonts, ^{..} and _{..} raise and lower, ${name} is the time,
    the run label or an environment variable; '@@' pairs are removed and
    the result cut to 256 characters."""
    s = text.rstrip()
    out, i, n = [], 0, len(s)
    while i < n:
        c = s[i]
        if c == "\\" and s[i + 1:i + 2] in _ESCAPES:
            out.append(_ESCAPES[s[i + 1]])
            i += 2
        elif s[i:i + 2] in ("^{", "_{"):
            out.append("@S@" if c == "^" else "@B@")
            i += 2
            j = s.find("}", i)
            if j < 0:                   # unclosed: the rest as it is
                out.append(s[i:])
                break
            out.append(s[i:j] + "@N@")
            i = j + 1
        elif s[i:i + 2] == "${":
            j = s.find("}", i + 2)
            j = n if j < 0 else j
            out.append(_variable(s[i + 2:j], runtime, run_label))
            i = j + 1
        elif c == "`":                  # a shell command: not run here
            j = s.find("`", i + 1)
            i = n if j < 0 else j + 1
        else:
            out.append(c)
            i += 1
    t = "".join(out)[:LABEL]
    while "@@" in t:
        t = t.replace("@@", "", 1)
    return t.rstrip()


def _variable(name, runtime, run_label):
    if name.lower() == "time":
        if (0 < runtime < 1e-6) or runtime >= 100:
            return fortran_g(runtime, 11, 4)
        return "%9.6f" % runtime
    if name.lower() == "label":
        return run_label.strip()
    return os.environ.get(name, "").strip()


def fortran_g(x, w, d):
    """Fortran 1pg w.d of a positive number (as the label of the time)."""
    s = ("%." + str(d - 1) + "E") % x
    mant, exp = s.split("E")
    return ("%sE%+03d" % (mant, int(exp))).rjust(w)


def e15_8(x):
    """Fortran '(1pe15.8)' of a real."""
    s = "%.8E" % x
    mant, exp = s.split("E")
    e = int(exp)
    return ("%sE%s%02d" % (mant, "+" if e >= 0 else "-", abs(e))).rjust(15)


class Texts:
    """The component names b2plot gives the fields of a run."""

    def __init__(self, species):
        ns = len(species)
        self.ns = ns
        self.blank = [" "]
        self.species = list(species)                       # textpl
        self.species_el = list(species) + [" el"]           # textplel
        self.heavies = ["All heavies", "Ions only"]         # textni
        self.components = [" x (poloidal)", " y", " z (toroidal)",
                           " (total)"]
        self.digits = [" 0", " 1", " 2", " 3"]              # text0123
        self.corners = [" Bottom left", " Bottom right", " Top left",
                        " Top right"]
        self.pairs = [[self.species_el[a].rstrip() + " -" +
                       self.species_el[b].rstrip()
                       for b in range(ns + 1)] for a in range(ns + 1)]
