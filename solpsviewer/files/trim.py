"""The TRIM tables of B2.5 (read_sputter_data, range_table): the
physical sputtering yields (<projectile><target>.y) and energy yields
(.ye) of sputter.data, the particle (.rn) and energy (.re) reflection
coefficients of refl.data and the mean ranges (.1m) of range.data, one
column of incidence angle each, found as B2.5's open_file finds them
(data.local/trim.data, then modules/B2.5/Database/trim.data)."""

from .atomic import open_data
from .walldata import _number, _split

ANGLES = (0.0, 15.0, 30.0, 45.0, 55.0, 65.0, 75.0, 80.0, 85.0)


def _areas(kind):
    return ("data.local/trim.data/%s|modules/B2.5/Database/trim.data/%s"
            % (kind, kind))


class Lines:
    """The records of a file as Fortran reads them: skip() passes one
    record, numbers(n) is a list-directed read (from the next record,
    over blank ones and more records when one holds fewer, the rest of
    the last record ignored)."""

    def __init__(self, path):
        with open(path, errors="replace") as f:
            self.lines = f.read().splitlines()
        self.k = 0

    def skip(self):
        if self.k >= len(self.lines):
            raise EOFError
        self.k += 1
        return self.lines[self.k - 1]

    def numbers(self, n):
        out = []
        while len(out) < n:
            if self.k >= len(self.lines):
                raise EOFError
            words = _split(self.lines[self.k])
            self.k += 1
            for w in words:
                out.append(_number(w, float))
                if len(out) == n:
                    break
        return out


def _after(line, key, n):
    """The number in the n characters after key on line (as B2.5 reads
    Es= and rho= of the title line, 80 characters long)."""
    line = line[:80]
    i = line.find(key)
    p = (i if i >= 0 else -1) + len(key)
    return _number(_split(line[p:p + n])[0], float)


class Table:
    """One TRIM table: energies (eV) and coefficients of the column."""

    def __init__(self, energy, value):
        self.energy, self.value = energy, value

    def __len__(self):
        return len(self.energy)


def _rows(lines, column):
    e, v = [], []
    while True:
        try:
            row = lines.numbers(column + 1)
        except EOFError:
            break
        e.append(row[0])
        v.append(row[column])
    return Table(e, v)


def _second(folder, name, kind, column):
    """The .ye or .re table after six records, None without the file."""
    p, _ = open_data(folder, name, _areas(kind))
    if p is None:
        return None
    lines = Lines(p)
    for _ in range(6):
        lines.skip()
    return _rows(lines, column)


def sputter(folder, name, column, angles):
    """(Es, rho, theta, yields, energy yields or None) of name.y and
    name.ye, None without name.y; angles (a list) takes the angles of
    the file (B2.5 keeps them for the targets without a file)."""
    p, _ = open_data(folder, name + ".y", _areas("sputter.data"))
    if p is None:
        return None
    lines = Lines(p)
    lines.skip()
    title = lines.skip()
    es, rho = _after(title, "Es=", 5), _after(title, "rho=", 5)
    lines.skip()
    lines.skip()
    angles[:] = lines.numbers(9)
    theta = angles[column - 1]
    lines.skip()
    return (es, rho, theta, _rows(lines, column),
            _second(folder, name + ".ye", "sputter.data", column))


def reflection(folder, name, column, angles, title):
    """(Es, rho, theta, coefficients, energy coefficients or None) of
    name.rn and name.re, None without name.rn; Es, rho and theta from
    the file only with title (the targets that are wall materials),
    else None."""
    p, _ = open_data(folder, name + ".rn", _areas("refl.data"))
    if p is None:
        return None
    lines = Lines(p)
    lines.skip()
    es = rho = theta = None
    if title:
        line = lines.skip()
        es, rho = _after(line, "Es=", 5), _after(line, "rho=", 5)
        lines.skip()
        lines.skip()
        angles[:] = lines.numbers(9)
        theta = angles[column - 1]
        lines.skip()
    else:
        for _ in range(4):
            lines.skip()
    return (es, rho, theta, _rows(lines, column),
            _second(folder, name + ".re", "refl.data", column))


def ranges(folder, name, column):
    """The mean ranges (Angstrom) of name.1m: energies and the column
    (1 to 9) of the lines with 10 numbers, lines starting with c left
    out; empty without the file."""
    p, _ = open_data(folder, name + ".1m", _areas("range.data"))
    e, d = [], []
    if p is None:
        return Table(e, d)
    col = min(max(column, 1), 9)
    with open(p, errors="replace") as f:
        for line in f.read().splitlines():
            if line[:1] in ("c", "C"):
                continue
            try:
                v = [_number(w, float) for w in _split(line)[:10]]
            except ValueError:
                continue
            if len(v) < 10:
                continue
            e.append(v[0])
            d.append(v[col])
    return Table(e, d)
