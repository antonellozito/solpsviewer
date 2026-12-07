"""b2mn.dat as b2pl.exe reads it: the run label (*label) and the code
parameters after *endphy ('name' 'value', the last one given counts);
the variables of the namelist files (b2.boundary.parameters, ...)."""

import os
import re
import shlex


class B2mn:
    def __init__(self, folder):
        self.label = ""
        self.params = {}
        with open(os.path.join(folder, "b2mn.dat"), errors="replace") as f:
            lines = f.read().splitlines()
        k = 0
        while k < len(lines):
            line = lines[k]
            if line[:6].lower() == "*label" and k + 1 < len(lines):
                words = shlex.split(lines[k + 1], posix=True)
                self.label = words[0] if words else ""
            if line[:7] == "*endphy":
                break
            k += 1
        for line in lines[k + 1:]:
            s = line.strip()
            if not s or line[0] in "#*!":     # is_comment
                continue
            try:
                words = shlex.split(s, posix=True)
            except ValueError:
                continue
            if len(words) >= 2:
                self.params[words[0].lower()] = words[1]

    def get_int(self, name, default):
        """ipgeti: the integer value of name, default without it."""
        v = self.params.get(name.lower())
        if v is None:
            return default
        try:
            return int(float(v.replace("d", "e").replace("D", "E")))
        except ValueError:
            return default


    def get_real(self, name, default):
        """ipgetr: the real value of name, default without it."""
        v = self.params.get(name.lower())
        if v is None:
            return default
        try:
            return float(v.replace("d", "e").replace("D", "E"))
        except ValueError:
            return default


def namelist(folder, filename, group, names, lower=None):
    """{name: {index: value}} of the variables names (lower case) of the
    namelist &group of a run file (found as B2.5 finds it), None without
    the file. Values are int, float or text (quotes removed); n*value
    repeats; an indexed assignment name(k) starts at k, a plain one at
    the lower bound of the array (lower: {name: bound}, else 1)."""
    from .find import path
    p = path(folder, filename)
    if p is None:
        return None
    with open(p, errors="replace") as f:
        text = f.read()
    m = re.search(r"&%s\b(.*?)(^\s*/|&end)" % group, text,
                  re.I | re.S | re.M)
    found = {}
    if m is None:
        return found
    body = re.sub(r"!.*", "", m.group(1))
    for name, first, values in _ASSIGN.findall(body):
        name = name.lower()
        if name not in names:
            continue
        start = int(first.split(",")[0]) if first else \
            (lower or {}).get(name, 1)
        items = []
        for word in re.findall(r"\d+\*'[^']*'|'[^']*'|\"[^\"]*\"|[^\s,]+",
                               values):
            n, v = 1, word
            r = re.fullmatch(r"(\d+)\*(.+)", word)
            if r:
                n, v = int(r.group(1)), r.group(2)
            items += [_value(v)] * n
        arr = found.setdefault(name, {})
        for k, v in enumerate(items):
            arr[start + k] = v
    return found


def _value(word):
    if word[:1] in "'\"":
        return word[1:-1]
    try:
        return int(word)
    except ValueError:
        pass
    try:
        return float(word.replace("d", "e").replace("D", "E"))
    except ValueError:
        return word


def boundary_specs(folder, filename="b2.boundary.parameters"):
    """[(bcchar, bcpos, bcstart, bcend)] of each boundary condition of the
    namelist &boundary, None without the file (the faces they name:
    mesh.specs)."""
    return _specs(folder, filename, "boundary",
                  ("nbc", "bcchar", "bcpos", "bcstart", "bcend"))


def recycling_specs(folder, filename="b2.neutrals.parameters"):
    """[(crcstra, rcpos, rcstart, rcend)] of each stratum of the namelist
    &neutrals, None without the file."""
    return _specs(folder, filename, "neutrals",
                  ("nstrai", "crcstra", "rcpos", "rcstart", "rcend"))


def _specs(folder, filename, group, names):
    found = namelist(folder, filename, group, names)
    if found is None:
        return None
    n = int(found.get(names[0], {}).get(1, 0))
    kind, pos, lo, hi = (found.get(k, {}) for k in names[1:])
    return [(str(kind.get(i, " ")).strip().upper()[:1] or " ",
             int(pos.get(i, -2)), int(lo.get(i, 0)), int(hi.get(i, 0)))
            for i in range(1, n + 1)]


def boundary_potentials(folder, filename="b2.boundary.parameters"):
    """[(bcchar, bcpot, potpar(ib,1), potpar(ib,2))] of each boundary
    condition of the namelist &boundary, None without the file."""
    found = namelist(folder, filename, "boundary",
                     ("nbc", "bcchar", "bcpot"))
    if found is None:
        return None
    nbc = found.get("nbc", {}).get(1, 0)
    pot = {1: {}, 2: {}}
    from .find import path
    with open(path(folder, filename), errors="replace") as f:
        text = f.read()
    m = re.search(r"&boundary\b(.*?)(^\s*/|&end)", text, re.I | re.S | re.M)
    body = re.sub(r"!.*", "", m.group(1)) if m else ""
    for name, first, values in _ASSIGN.findall(body):
        if name.lower() != "potpar":
            continue
        k = [int(v) for v in first.split(",")] if first else [1, 1]
        start, col = k[0], (k[1] if len(k) > 1 else 1)
        items = []
        for word in re.findall(r"[^\s,]+", values):
            r = re.fullmatch(r"(\d+)\*(.+)", word)
            n, v = (int(r.group(1)), r.group(2)) if r else (1, word)
            items += [_value(v)] * n
        for j, v in enumerate(items):
            pot.setdefault(col, {})[start + j] = v
    ch, bp = found.get("bcchar", {}), found.get("bcpot", {})
    return [(str(ch.get(i, " ")).strip()[:1] or " ", int(bp.get(i, 0)),
             float(pot[1].get(i, 0.0)), float(pot[2].get(i, 0.0)))
            for i in range(1, nbc + 1)]


# name, optional (indices), and the values up to the next assignment
_ASSIGN = re.compile(r"(\w+)\s*(?:\(([^)]*)\))?\s*=\s*"
                     r"((?:(?!\w+\s*(?:\([^)]*\))?\s*=).)*)", re.S)
