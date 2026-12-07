"""The additional radiation sources of param.dg (the DG output file, found
as B2.5 finds it): the power of the group (radpower, MW) and the (R, Z)
of its points (sources, mm), read as B2.5 reads the file: lines of 72
characters, a line that starts with a letter names the data that follow
it on the line and on the next lines that start with a digit, a blank or
a sign; numbers in single precision, the last entry of a name counts."""

import numpy as np

from .find import path

LINE = 72
MAXKEY = 8
DATA = set("1234567890 ,.+-()")
MAXSRC = 400                    # points at most


def _numbers(text):
    """The numbers of the data, n*x repeated; None at a word that is not
    one (B2.5 stops reading the entry there)."""
    out = []
    for word in text.replace(",", " ").replace("(", " ").replace(
            ")", " ").split():
        count, _, value = word.rpartition("*")
        try:
            x = float(np.float32(float(value.replace("d", "e").replace(
                "D", "E"))))
            n = int(count) if count else 1
        except ValueError:
            return out, False
        out.extend([x] * max(n, 1))
    return out, True


def _entries(lines):
    """{name: numbers} of the names radpower and sources."""
    found = {}
    name, data = None, []
    for line in lines + ["finish"]:
        line = line[:LINE]
        if line[:1] in DATA or not line:
            if name is not None:
                data.append(line)
            continue
        if name is not None:
            found[name] = _numbers(" ".join(data))[0]
        key = line.split(" ")[0][:MAXKEY]
        if key.lower() == "finish":
            break
        name = key.lower() if key.lower() in ("radpower", "sources") \
            else None
        data = [line[len(key):]]
    return found


def extra_sources(folder):
    """(power of the group in MW, [(R, Z) in m]) of the additional
    sources, None without param.dg or without power or points."""
    p = path(folder, "param.dg")
    if p is None:
        return None
    with open(p, errors="replace") as f:
        found = _entries(f.read().splitlines())
    power = found.get("radpower", [0.0])[:1] or [0.0]
    xy = found.get("sources", [])[:2 * MAXSRC]
    n = len(xy) // 2
    if n <= 0 or power[0] <= 0.0:
        return None
    return (power[0], [(0.001 * xy[2 * i], 0.001 * xy[2 * i + 1])
                       for i in range(n)])
