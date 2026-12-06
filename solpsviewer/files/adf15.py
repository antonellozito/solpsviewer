"""ADAS adf15 photon emissivity coefficient files as b2plot finds and
reads them: filelist.adas.adf15 (the ADAS folder, then per element a
group, an extension and the metastable indices of the excitation,
recombination and charge exchange blocks), the file of an ion
(<folder>/adf15/<group>/<group>_<extension>#<element><charge>.dat) and
its blocks (a wavelength, the keys of the header line, densities in cm-3,
temperatures in eV and the coefficients in cm3/s)."""

import functools
import os

import numpy as np

from .amjuel import eread
from .atomic import _list_words, open_data
from .find import find_file
from ..engine.texts import ELEMENTS

NSTORE = 500
NTDIM, NDDIM = 35, 26


class DataError(RuntimeError):
    """A file b2pl.exe stops on (xerrab): the console lines."""


def streql(a, b):
    """streql of B2.5: equal ignoring case, the longer one blank after
    the shorter."""
    n = min(len(a), len(b))
    if a[:n].lower() != b[:n].lower():
        return False
    return (a[n:] + b[n:]).strip(" \0") == ""


def filelist(folder, nc, st, local=True):
    """InitADAS: the ADAS folder (uid), group (grp), extension (ext) and
    metastable indices (mie, mir, mic) of the element of nuclear charge nc
    in filelist.adas.adf15 (local: also the data.local copy), written
    into st as far as they are read; (console, err): err None when the
    file is not found, 1 when it names no data for the element, else 0."""
    areas = "data.local/adas|modules/adas" if local else "modules/adas"
    path, console = open_data(folder, "filelist.adas.adf15", areas)
    if path is None:
        return console, None
    with open(path, errors="replace") as f:
        lines = f.read().splitlines()
    uid = _list_words(lines[0])[0][:80]
    if uid[:8] == "SOLPSTOP":
        top = os.environ.get("SOLPSTOP", "").strip()
        rest = uid[9:] if uid[8:9] == "/" else uid[8:]
        uid = top + "/" + rest.strip()
    st["uid"] = uid
    if int(_list_words(lines[1])[0]) < nc:
        return console + [" InitADAS: Specified data not supported\n"], 1
    words = (_list_words(lines[1 + nc]) + [""] * 5)[:5]
    for key, w, n in zip(("grp", "ext", "mie", "mir", "mic"), words,
                         (8, 3, 2, 2, 2)):
        st[key] = w.ljust(n)[:n]
    if st["grp"] == "none    ":
        return console + [" InitADAS: Specified data not supported\n"], 1
    return console, 0


def file_name(uid, grp, ext, iz0, iz):
    """E3FILE: the name of the file of charge iz of element iz0, or None
    for a charge out of 0..99."""
    if iz < 0 or iz >= 100:
        return None
    esym = ELEMENTS[iz0 - 1].lower() if 1 <= iz0 <= len(ELEMENTS) else ""
    hash_ = "#" if ext.strip() else ""
    return "%s/adf15/%s/%s_%s%s%s%d.dat" % (
        uid.strip(), grp.strip(), grp.strip(), ext.strip(), hash_,
        esym.strip(), iz)


def find(folder, name):
    """find_file of the name (relative names from the run folder)."""
    if os.path.isabs(name):
        return name if os.path.exists(name) else None
    rel = find_file(folder, name)
    return None if rel is None else os.path.join(folder, rel)


def hkey(text, key, brk, n):
    """XXHKEY: the answer (cut to n characters) after 'key =' in text,
    the key at the start or after a blank or brk, the answer up to the
    next brk; blank when absent."""
    t = " " + text                      # 1-based positions
    lt, ikey = len(text), len(key.rstrip())
    blank = " " * n
    if ikey == 0:
        return blank
    key = key[:ikey]
    p1 = 1
    while True:
        k = t.find(key, p1)
        p1 = k if k > 0 else p1 - 1
        p2 = p1 + ikey
        if p2 > lt:
            return blank
        if p1 == 1:
            p1 = p2
        elif p1 != 0:
            p1 -= 1
            if t[p1] not in (" ", brk):
                return blank
            p1 = p2
        else:
            return blank
        k = t.find("=", p1)
        p2 = k - p1 + 1 if k > 0 else 0
        p3 = p2 + p1
        if p3 > lt:
            return blank
        if p2 == 1:
            p2 = p3
            break
        if p2 == 0:
            return blank
        if t[p1:p3 - 1].strip() == "":
            p2 = p3
            break
    k = t.find(brk, p2)
    if k <= 0:
        p3 = lt
    elif k == p2:
        return blank
    else:
        p3 = k - 1
    first = next((i for i in range(p2, p3 + 1) if t[i] != " "), 0)
    if first == 0:
        return blank
    if p3 - first + 1 > n:
        p3 = first + n - 1
    return t[first:p3 + 1].ljust(n)[:n]


def i4fctn(s):
    """(value, ok) of ADAS I4FCTN: an integer, a colon and blanks
    between the sign and the digits allowed."""
    i1 = next((i for i, c in enumerate(s) if c != " "), None)
    if i1 is None:
        return 0, False
    if s[i1] == ":":
        i1 += 1
    sign = 1 if s[i1:i1 + 1] in ("+", "-") else 0
    start = found = False
    last = len(s) - 1
    for i in range(i1 + sign, len(s)):
        c = s[i]
        if found:
            if c != " ":
                return 0, False
        elif c == " ":
            found = start
        else:
            start, last = True, i
            if not c.isdigit():
                return 0, False
    if not start:
        return 0, False
    field = s[i1:last + 1][:99].replace(" ", "")
    return int(field), True


def _reals(lines, k, n):
    """READ (8D9.2): n values, 8 fields of 9 characters per line;
    (values, next line)."""
    out = []
    while len(out) < n:
        line = lines[k] if k < len(lines) else ""
        k += 1
        for j in range(8):
            if len(out) == n:
                break
            v = eread(line[9 * j:9 * j + 9], 2)
            if v is None:
                raise DataError(" solpsviewer: faulty number in an adf15 "
                                "file: %s\n" % line[9 * j:9 * j + 9])
            out.append(v)
    return np.array(out), k


class Adf15:
    """E3DATA: iz0, iz, nbsel and per block cwavel, cfile, ctype,
    cindm, isela, ita, ida, teta, teda, pec[temperature, density];
    console."""

    def __init__(self, path):
        with open(path, errors="replace") as f:
            lines = [ln[:80].ljust(80) for ln in f.read().splitlines()]
        self.console = []
        c80 = lines[0]
        self.nbsel = int(_list_words(c80)[0])
        p1 = c80.find("/") + 1
        ion = c80[p1:p1 + 5].ljust(5)
        esym = ion[0] + " " if ion[1] in "+:" else ion[:2]
        self.iz0 = next((i + 1 for i, e in enumerate(ELEMENTS)
                         if e.lower() == esym.strip().lower()), 0)
        self.iz, ok = i4fctn(ion[2:5])
        if not ok:
            self.iz, ok = i4fctn(ion[2:4])
        if self.nbsel > NSTORE:
            self.nbsel = NSTORE
        self.cwavel, self.cfile, self.ctype, self.cindm = [], [], [], []
        self.isela, self.ita, self.ida = [], [], []
        self.teta, self.teda, self.pec = [], [], []
        k = 1
        for iblk in range(self.nbsel):
            c80 = lines[k] if k < len(lines) else " " * 80
            k += 1
            if c80[0] == "C":
                self.nbsel = iblk
                break
            ia, isl = c80.find("A") + 1, c80.find("/")
            if ia == 0:
                ia, cw = 11, c80[:10]
            elif ia > 10:
                cw = c80[:10]
            else:
                cw = c80[:ia - 1]
            self.cwavel.append(cw.ljust(10))
            items = c80[ia:isl].replace(",", " ").split()
            ida, ita = int(items[0]), int(items[1])
            self.cfile.append(self._key(c80, ("FILMEM",), 8))
            self.ctype.append(self._key(c80, ("TYPE",), 8))
            self.cindm.append(self._key(c80, ("INDM", "ISPB", "ISPP"), 2))
            self.isela.append(i4fctn(self._key(c80, ("ISEL",), 2))[0])
            if ita > NTDIM or ida > NDDIM:
                raise DataError(" E3DATA ERROR: %s block %d: too many "
                                "temperatures or densities\n" % (path,
                                                                 iblk + 1))
            teda, k = _reals(lines, k, ida)
            teta, k = _reals(lines, k, ita)
            pec = np.empty((ita, ida))
            for itd in range(ida):
                pec[:, itd], k = _reals(lines, k, ita)
            self.ita.append(ita)
            self.ida.append(ida)
            self.teda.append(teda)
            self.teta.append(teta)
            self.pec.append(pec)

    @staticmethod
    def _key(c80, keys, n):
        """The answer of the first key found (upper, then lower case);
        ISPP's 't' is the total, +T."""
        for key in keys:
            for k in (key, key.lower()):
                ans = hkey(c80, k.ljust(6), "/", n)
                if key == "ISPP" and streql(ans, "t"):
                    ans = "+T"
                if not streql(ans, " "):
                    return ans
        return " " * n

    def wavelength(self, ib):
        """read(CWAVEL,'(f8.1)') of block ib (0-based)."""
        v = eread(self.cwavel[ib][:8], 1)
        return 0.0 if v is None else v


@functools.lru_cache(maxsize=32)
def adf15(path, mtime):
    """Adf15 of the file (cached while the file is unchanged)."""
    return Adf15(path)
