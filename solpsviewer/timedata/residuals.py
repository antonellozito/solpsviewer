"""The residuals of b2ftrace: the norms of the residuals of the equations
B2.5 solves, a row each time it writes them (each inner iteration of a
time step, all with the counter of their time step), read as the
Residuals tab of the Run tracing shows them."""

import re

import numpy as np

from .files import Item

TRACE = "b2ftrace"
FIELD = re.compile(r"(ares\w+?)(?:\(\s*(\d+)\))?$")    # aresco(  0)
LEFT_OUT = {"aresmt", "areszt"}     # not in the table
EQUATION = re.compile(r"norm of residual of (?:the )?(.*?)(?: equation)?"
                      r"(?:, species\s+\d+)?$")


def _blocks(path):
    """[(name, text)] of the blocks of the file (*cf: type n name)."""
    out, name, lines = [], None, []
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith("*cf:"):
                if name is not None:
                    out.append((name, " ".join(lines)))
                name, lines = line.split()[3], []
            elif name is not None:
                lines.append(line.strip())
    if name is not None:
        out.append((name, " ".join(lines)))
    return out


class Residuals:
    """The residuals of a b2ftrace: their quantities (Item), the time step
    and the place of each row (inner iterations between the steps)."""

    def __init__(self, path):
        self.path = path
        blocks = _blocks(path)
        head = dict(blocks[:3])
        self.ns = int(head["ns"])
        n = int(head["nfld"])
        # per field: linlog, title, label
        fields = blocks[3:3 + 3 * n]
        if len(fields) < 3 * n:
            raise ValueError("%s: %d fields announced, fewer found" %
                             (path, n))
        labels = [fields[3 * k + 2][1].strip() for k in range(n)]
        titles = [fields[3 * k + 1][1].strip() for k in range(n)]
        rows = [np.array(v.split(), float) for name, v in
                blocks[3 + 3 * n:] if name == "data"]
        rows = [r for r in rows if r.size == n]     # a row being written
        if not rows:
            raise ValueError("no residuals in %s yet" % path)
        self.data = np.array(rows)
        self.step = self.data[:, labels.index("itim")]
        self.columns, self.items = {}, []
        for k, (label, title) in enumerate(zip(labels, titles)):
            m = FIELD.match(label)
            if not m or m.group(1) in LEFT_OUT:
                continue
            name = m.group(1)
            if name not in self.columns:
                what = EQUATION.match(title)
                what = what.group(1) if what else title
                self.items.append(Item(
                    name, what[:1].upper() + what[1:] + " equation",
                    "Residuals", "", TRACE, "residual",
                    dim="ns" if m.group(2) is not None else ""))
                self.columns[name] = {}
            self.columns[name][int(m.group(2) or 0)] = k

    def inner(self):
        """Whether some time steps have several rows (inner iterations)."""
        return len(np.unique(self.step)) < len(self.step)

    def rows(self, inner):
        """(rows, x) of the rows shown: all (inner) or the last of each
        time step; x the time step, the inner iterations of a step spread
        evenly up to it (its last at the step)."""
        s = self.step
        last = np.append(s[1:] != s[:-1], True)
        if not inner:
            k = np.flatnonzero(last)
            return k, s[k]
        x = np.empty(len(s))
        first = np.flatnonzero(np.insert(s[1:] != s[:-1], 0, True))
        for a, b in zip(first, np.append(first[1:], len(s))):
            x[a:b] = s[a] - 1 + np.arange(1, b - a + 1) / (b - a)
        return np.arange(len(s)), x

    def values(self, item, species, inner):
        """(x, y) of the residual of item (of the species species: one, or
        the sum of their norms, a column per species)."""
        k, x = self.rows(inner)
        cols = self.columns[item.name]
        y = sum(self.data[k, cols[c]] for c in species if c in cols) \
            if item.dim else self.data[k, cols[0]]
        return x, np.asarray(y, float)
