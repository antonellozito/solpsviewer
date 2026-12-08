"""The EIRENE atomic and molecular databases (AMJUEL, HYDHEL, METHANE,
AMMONX) as b2plot reads them: the file EIRENE takes (the CFILE card of
the EIRENE input of the run, else the B2.5 search for data files) and
one reaction of it: its fit coefficients (a polynomial in ln T, or a
double polynomial in ln T and ln n or ln E), its validity ranges and
how the fit is continued beyond them."""

import functools
import math
import os
import re

import numpy as np

from .atomic import open_data

# database handle of the file name given to b2plot: (handle, file name);
# ELAST, not of b2plot: the elastic collisions of the neutrals as the
# MATLAB tools read them, whatever file the run takes for AMMONX
HANDLES = (("AMJUEL", "AMJUEL"), ("METHAN", "METHANE"),
           ("HYDHEL", "HYDHEL"), ("AMMONX", "AMMONX"),
           ("ELAST", "AMdata/AMMONX_Arrh-elast.tex"))
SINGLE = (0, 1, 2, 5, 8, 11)       # fits in one parameter (H.0 ... H.11)
DOUBLE = (3, 4, 6, 7, 9, 10, 12)   # fits in two parameters
BACK = "\\"


# --------------------------------------------------------- the file
def cfile_path(folder, handle):
    """The path of the last CFILE card of the handle in the EIRENE input
    of the run (fort.1, else input.dat; a JSON input: eirene.input.json,
    else that file), '' without one."""
    hnd = handle[:6]
    name = next((n for n in ("fort.1", "input.dat")
                 if os.path.isfile(os.path.join(folder, n))), None)
    if name is None:
        return ""
    try:
        with open(os.path.join(folder, name), errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        return ""
    if not lines:
        return ""
    if lines[0][:1] == "{":
        return _json_cfile(folder, name, hnd)
    path = ""
    for line in lines:
        if line[:5] == "*** 2":
            break
        i = line.find("CFILE")
        if line[:1] == "*" or i < 0:
            continue
        rest = line[i + 5:]
        word_at = len(rest) - len(rest.lstrip(" "))
        if word_at == len(rest):
            continue
        word = rest[word_at:].split(" ")[0]
        after = rest[word_at + len(word):].lstrip(" ")
        if word[:6].ljust(6) in hnd.ljust(6) and after:
            path = after.split(" ")[0]
    return path


def _json_cfile(folder, name, hnd):
    """cfile_path for a JSON input: the PATH of the CFILE entry whose
    FILE is part of the handle."""
    if os.path.isfile(os.path.join(folder, "eirene.input.json")):
        name = "eirene.input.json"
    block = ""
    with open(os.path.join(folder, name), errors="replace") as f:
        for line in f:
            line = line.rstrip("\n")
            if not block:
                i = line.find('"CFILE"')
                if i >= 0:
                    block = line[i:].rstrip()
            elif len(block) + len(line.strip()) < 4000:
                block += line.strip()
            if "]" in block:
                break
    path = ""
    end = block.find("]")
    for obj in re.findall(r"\{[^}]*\}", block[:end if end >= 0 else None]):
        token = _json_text(obj, '"FILE"')
        if token and token in hnd:
            path = _json_text(obj, '"PATH"')
    return path


def _json_text(text, key):
    m = re.search(re.escape(key) + r'[^:]*:[^"]*"([^"]*)"', text)
    return m.group(1) if m else ""


def open_eirene_data(folder, handle, fname):
    """(path or None, console) of the database file of a handle as
    EIRENE takes it: the CFILE path as given (in the run folder when
    relative), under $SOLPSTOP/modules/Eirene or under $SOLPSTOP;
    without it the file fname found as B2.5 finds data files."""
    console = []
    path = cfile_path(folder, handle)
    if path:
        top = os.environ.get("SOLPSTOP", "").strip()
        tries = [os.path.join(folder, path)]
        if path[0] != "/":
            tries += [top + "/modules/Eirene/" + path, top + "/" + path]
        for p in tries:
            if os.path.isfile(p):
                return os.path.normpath(p), console
        console.append("CFILE path of %s not found: %s\n" % (handle, path))
    found, c = open_data(folder, fname, "data.local|modules/Eirene/Database")
    return found, console + c


@functools.lru_cache(maxsize=8)
def _lines(path, mtime):
    with open(path, errors="replace") as f:
        return f.read().splitlines()


# ------------------------------------------------- Fortran number reads
_NUM = re.compile(r"([+-]?)(\d*)(\.?)(\d*)(?:[EeDdQq]?([+-]?\d+))?$")


def eread(field, d):
    """A real read with the edit descriptor Ew.d from the characters of
    field (blanks ignored; without a decimal point the last d digits are
    the fraction); None when Fortran would refuse it."""
    s = field.replace(" ", "")
    if not s:
        return 0.0
    m = _NUM.match(s)
    if not m or not (m.group(2) or m.group(4)):
        return None
    sign, whole, point, frac, expo = m.groups()
    digits = whole + frac
    scale = -len(frac) if point else -d
    v = float("%s%se%d" % (sign, digits or "0",
                           scale + int(expo or 0)))
    return v


def list_items(lines, k, n):
    """n values of a list-directed read from lines[k] on (the values may
    go on over the next lines); (values, next line)."""
    out = []
    while len(out) < n:
        line = lines[k]
        k += 1
        for item in re.split(r"[\s,]+", line.strip()):
            if not item:
                continue
            if item[0] == "/":
                return out + [None] * (n - len(out)), k
            out.append(item)
            if len(out) == n:
                break
    return out, k


def list_number(item):
    """A list-directed real item."""
    if "*" in item:
        item = item.split("*", 1)[1]
    return float(item.replace("D", "E").replace("d", "e"))


# --------------------------------------------------------- a reaction
class NoData(Exception):
    """The reaction is not in the file (or the file ends in its data)."""


class Reaction:
    """One reaction of a database file as b2plot reads it. creac (9, 10):
    the coefficients (single fits in column 1, H.1 in column 0; double
    fits [ln T power, ln n or ln E power + 1]); earrh: Arrhenius energy;
    rc1mn, rc1mx, rc2mn, rc2mx: ln of the validity ranges; if1mn, if1mx,
    if2mn, if2mx: the continuations (0 the fit at the limit, <0 linear in
    ln, 1 zero, 4 the value at the limit, 5 the quadratic of fp1l ...);
    fp1l, fp1r, fp2l, fp2r: their coefficients; console."""

    def __init__(self, path, h123, reac, filnam):
        self.creac = np.zeros((9, 10))
        self.earrh = 0.0
        self.rc1mn, self.rc1mx = -np.finfo(float).max, np.finfo(float).max
        self.rc2mn, self.rc2mx = -np.finfo(float).max, np.finfo(float).max
        self.if1mn = self.if1mx = self.if2mn = self.if2mx = 0
        self.fp1l, self.fp1r = [0.0] * 3, [0.0] * 3
        self.fp2l, self.fp2r = [0.0] * 3, [0.0] * 3
        self.console = []
        self.isw = isw = int(h123[2]) if h123[3] == " " else int(h123[2:4])
        letter = ("pabcdefghijkl"[isw] if 0 <= isw <= 12 else "l")
        self.letter = letter
        ch1 = (letter + "l0", letter + "r0") if 1 <= isw <= 12 \
            else ("ll0", "lr0")
        ch2 = (letter + "b0", letter + "t0") if isw in DOUBLE \
            else ("ll0", "lr0")
        c1 = ("ELABMIN", "ELABMAX") if isw == 1 else \
            ("P1MIN", "P1MAX") if isw in (11, 12) else \
            ("T1MIN", "T1MAX") if 2 <= isw <= 10 else ("XXMIN", "XXMAX")
        c2 = {3: "E2", 6: "E2", 9: "E2", 4: "N2", 7: "N2", 10: "N2",
              12: "P2"}.get(isw)
        c2 = (c2 + "MIN", c2 + "MAX") if c2 else ("YYMIN", "YYMAX")
        if path is not None and not reac.strip():
            raise ValueError("No reaction name specified")
        if path is None:
            # a constant (no database): REAC is the value
            const = eread(reac[:9], 2) or 0.0
            if isw in SINGLE:
                self.creac[0, 0 if isw == 1 else 1] = const
            else:
                self._nodata(h123, reac, filnam)
            return
        raw = _lines(path, os.path.getmtime(path))
        lines = [(ln[:80] + " " * 80)[:80] for ln in raw]
        try:
            k = self._find(lines, h123, reac)
            k = self._coefficients(lines, raw, k, isw, letter)
            if isw != 0:
                self._asymptotics(lines, k, letter, ch1, ch2, c1, c2)
        except (NoData, IndexError, StopIteration):
            self._nodata(h123, reac, filnam)

    def _nodata(self, h123, reac, filnam):
        self.console.append(" NO DATA FOUND FOR REACTION %s %s IN DATASET "
                            "%s\n" % (h123, reac, filnam))

    @staticmethod
    def _find(lines, h123, reac):
        """The line after the 'Reaction <reac> ' line of the section of
        h123 (after the data begin)."""
        k = next(i for i, ln in enumerate(lines)
                 if "##BEGIN DATA HERE##" in ln) + 1
        last_tex = ""
        while True:
            ln = lines[k]
            k += 1
            if h123 not in ln:
                if BACK in ln:
                    last_tex = ln
                continue
            if BACK + "section" in last_tex or BACK + "section" in ln:
                break
        word = reac.strip().split(" ")[0]
        key = " " + word + " "
        while True:
            ln = lines[k]
            k += 1
            if "H." in ln and "section" in ln:
                raise NoData
            if "Reaction " in ln and key in ln:
                return k

    def _coefficients(self, lines, raw, k, isw, letter):
        """Read the fit; the index of the line the asymptotics start at
        (ZEILE of b2plot: the line read last)."""
        chr_, chra = " %s0 " % letter, " %s-1" % letter
        iftflg = 0
        if isw in SINGLE:
            i0 = 0 if isw == 1 else 1
            while True:
                ln = lines[k]
                k += 1
                indff = ln.find("fit-flag ") + 1
                if chr_ not in ln and chra not in ln and indff == 0:
                    continue
                if indff > 0:
                    iftflg = int(list_number(
                        list_items([ln[indff + 7:]], 0, 1)[0][0]))
                    continue
                if chra in ln:
                    self.earrh = list_number(
                        list_items([ln[7:]], 0, 1)[0][0])
                    continue
                break
            if iftflg % 100 == 10:
                ind = ln.find(letter) + 1
                self.creac[0, 1] = self._e20(ln, ind + 1)
                return k - 1
            for j in range(3):
                ind = 0
                for i in range(3):
                    add = ln[ind:].find(letter) + 1
                    if add == 0:
                        return k - 1
                    ind += add
                    if isw != 0:
                        self.creac[j * 3 + i, i0] = self._e20(ln, ind + 1)
                ln = lines[k]
                k += 1
            return k - 1
        if isw in DOUBLE:
            for j in range(3):
                while True:
                    ln = lines[k]
                    k += 1
                    indff = ln.find("fit-flag ") + 1
                    if "Index" not in ln and indff == 0:
                        continue
                    if indff > 0:
                        iftflg = int(list_number(
                            list_items([ln[indff + 7:]], 0, 1)[0][0]))
                        continue
                    break
                k += 1
                if iftflg % 100 == 10:
                    vals, k = list_items(raw, k, 2)
                    self.creac[0, 1] = list_number(vals[1])
                    break
                for i in range(9):
                    vals, k = list_items(raw, k, 4)
                    for c, v in enumerate(vals[1:]):
                        if v is not None:
                            self.creac[i, j * 3 + 1 + c] = list_number(v)
            return k
        return k - 1

    @staticmethod
    def _e20(ln, start):
        v = eread(ln[start:start + 20], 12)
        if v is None:
            raise NoData
        return v

    def _asymptotics(self, lines, k, letter, ch1, ch2, c1, c2):
        """The validity ranges and continuations up to the \\end line."""
        got = dict(l1=False, r1=False, l2=False, r2=False)
        fparm = [0.0] * 3
        while True:
            ln = lines[k]
            if BACK + "end" in ln:
                return
            up = ln.upper()
            for card, attr, flag in ((ch1[0], "fp1l", "l1"),
                                     (ch1[1], "fp1r", "r1"),
                                     (ch2[0], "fp2l", "l2"),
                                     (ch2[1], "fp2r", "r2")):
                if card in ln:
                    fparm = self._coeffs(ln, letter, fparm)
                    setattr(self, attr, list(fparm))
                    got[flag] = True
            for key, rc, iff, flag in ((c1[0], "rc1mn", "if1mn", "l1"),
                                       (c1[1], "rc1mx", "if1mx", "r1"),
                                       (c2[0], "rc2mn", "if2mn", "l2"),
                                       (c2[1], "rc2mx", "if2mx", "r2")):
                if key in up:
                    rng, ifx = self._range(up, key)
                    setattr(self, rc, math.log(rng) if rng > 0.0 else
                            (-math.inf if rng == 0.0 else math.nan))
                    if ifx == 0 and got[flag]:
                        ifx = 5
                    setattr(self, iff, ifx or 4)
            k += 1

    @staticmethod
    def _coeffs(ln, ch, fp):
        """Up to three continuation coefficients after the letter ch."""
        fp = list(fp)
        ind = 0
        for i in range(3):
            inc = ln[ind:].find(ch) + 1
            if inc > 0:
                ind += inc
                v = eread(ln[ind + 2:ind + 22], 12)
                if v is None:
                    raise NoData
                fp[i] = v
        return fp

    @staticmethod
    def _range(up, key):
        """(range, extrapolation flag) of a range card KEY = value."""
        rng, ifx = 0.0, 0
        indg = up.find("=") + 1
        tail = up[indg:]
        stop = next((i for i, c in enumerate(tail)
                     if c not in "+-0123456789DEed. "), None)
        inde = indg + stop if stop is not None else indg - 1
        indp = tail.find(".") + 1
        indx = next((i + 1 for i, c in enumerate(tail) if c in "EDed"), 0)
        inda = next((i + 1 for i, c in enumerate(tail)
                     if c in "+-0123456789."), 0)
        w, d = indx + 3 - inda + 1, indx - indp - 1
        field = up[indg + inda - 1:inde]
        v = eread(field[:max(w, 0)], max(d, 0)) if field and w > 0 else None
        if v is None:
            raise NoData
        rng = v
        ind2 = up.find("EXT-FLG") + 1
        if ind2 > 0:
            items, _ = list_items([up[ind2 + 6:]], 0, 1)
            ifx = int(list_number(items[0]))
        return rng, ifx


@functools.lru_cache(maxsize=64)
def reaction(path, h123, reac, filnam, mtime):
    """Reaction of the file (cached while the file is unchanged)."""
    return Reaction(path, h123, reac, filnam)
