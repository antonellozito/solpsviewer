"""b2mn.dat as b2pl.exe reads it: the run label (*label) and the code
parameters after *endphy ('name' 'value', the last one given counts);
the ranges of structure labels of the boundary conditions."""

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


def boundary_ranges(folder, filename="b2.boundary.parameters"):
    """(bcstart, bcend) of each boundary condition of the namelist
    &boundary (found as B2.5 finds it), or None without the file. Only
    nbc, bcstart and bcend are read; values may repeat as n*value."""
    from .find import path
    p = path(folder, filename)
    if p is None:
        return None
    with open(p, errors="replace") as f:
        text = f.read()
    m = re.search(r"&boundary\b(.*?)(^\s*/|&end)", text, re.I | re.S | re.M)
    if m is None:
        return []
    body = re.sub(r"!.*", "", m.group(1))
    found = {}
    for name, first, values in _ASSIGN.findall(body):
        name = name.lower()
        if name not in ("nbc", "bcstart", "bcend"):
            continue
        start = int(first.split(",")[0]) if first else 1
        items = []
        for word in re.split(r"[\s,]+", values.strip()):
            if not word:
                continue
            if "*" in word:
                n, v = word.split("*", 1)
                items += [int(v)] * int(n)
            else:
                items.append(int(word))
        arr = found.setdefault(name, {})
        for k, v in enumerate(items):
            arr[start + k] = v
    nbc = found.get("nbc", {}).get(1, 0)
    lo, hi = found.get("bcstart", {}), found.get("bcend", {})
    return [(lo.get(i, 0), hi.get(i, 0)) for i in range(1, nbc + 1)]


# name, optional (indices), and the values up to the next assignment
_ASSIGN = re.compile(r"(\w+)\s*(?:\(([^)]*)\))?\s*=\s*"
                     r"((?:(?!\w+\s*(?:\([^)]*\))?\s*=).)*)", re.S)
