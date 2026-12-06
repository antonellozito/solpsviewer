"""The extra files b2plot draws or uses for the GUI, read as b2plot reads
them (Fortran list-directed reads; find_file): mesh.extra,
structure.dat, rzpsi.dat and the chord files *.chords."""

import glob
import os
import re

import numpy as np

from .find import find_file

_TOKEN = re.compile(r"'[^']*'|\"[^\"]*\"|[^\s,]+")


def _number(tok):
    return float(tok.replace("d", "e").replace("D", "E"))


def tokens(line):
    """The values of a record for a list-directed read (a slash ends
    it)."""
    out = []
    for t in _TOKEN.findall(line):
        if t.startswith("/"):
            break
        out.append(t[1:-1] if t[0] in "'\"" else t)
    return out


class Records:
    """A text file read record by record as Fortran reads it."""

    def __init__(self, path):
        with open(path, errors="replace") as f:
            self.lines = f.read().splitlines()
        self.k = 0

    def line(self):
        """read(u,'(a)'): the next record (EOFError at the end)."""
        if self.k >= len(self.lines):
            raise EOFError
        self.k += 1
        return self.lines[self.k - 1]

    def values(self, n):
        """read(u,*) of n values from the next record on (they may span
        records; the rest of the last record is skipped)."""
        out = []
        while len(out) < n:
            out.extend(tokens(self.line()))
        return out[:n]

    def numbers(self, n):
        return [_number(t) for t in self.values(n)]

    def skip_to(self, key):
        """gui_skip_to: past the first record containing key."""
        while True:
            if key in self.line():
                return


def mesh_extra(folder):
    """The records of mesh.extra (4 numbers each) in order; None without
    the file, [] when it is empty."""
    rel = find_file(folder, "mesh.extra")
    if rel is None:
        return None
    rec = Records(os.path.join(folder, rel))
    out = []
    try:
        while True:
            out.append(rec.numbers(4))
    except (EOFError, ValueError):
        pass
    return out


def structure(folder):
    """(polylines, warning) of structure.dat as gui_send_structure reads
    it: one (n, 2) array per structure of at least 2 points; None without
    the file."""
    rel = find_file(folder, "structure.dat")
    if rel is None:
        return None
    rec = Records(os.path.join(folder, rel))
    try:
        nstr = int(_number(rec.values(1)[0]))
        rec.skip_to("$structures")
    except (EOFError, ValueError):
        return [], "structure.dat: no $structures section"
    lines, error = [], False
    for _ in range(nstr):
        try:
            rec.skip_to("Structure")
            n = abs(int(_number(rec.values(1)[0])))
        except (EOFError, ValueError):
            error = True            # b2plot reports any stop as an error
            break
        try:
            xy = np.array(rec.numbers(2 * n), float).reshape(n, 2) if n \
                else np.zeros((0, 2))
        except (EOFError, ValueError):
            error = True
            break
        if n >= 2:
            lines.append(xy)
    return lines, "structure.dat: read error" if error else None


def rzpsi(folder):
    """(r, z, psi[nr, nz], warning) of rzpsi.dat as gui_send_psimap reads
    it; None without the file."""
    rel = find_file(folder, "rzpsi.dat")
    if rel is None:
        return None
    rec = Records(os.path.join(folder, rel))
    try:
        nr, nz = (int(_number(t)) for t in rec.values(2))
    except (EOFError, ValueError):
        nr = nz = 0
    if nr < 3 or nz < 3:
        return None, None, None, "rzpsi.dat: bad dimensions"
    try:
        rec.skip_to("nr=")
        r = np.array(rec.numbers(nr))
        rec.skip_to("nz=")
        z = np.array(rec.numbers(nz))
        rec.skip_to("$psi")
        psi = np.array(rec.numbers(nr * nz)).reshape(nz, nr).T
    except (EOFError, ValueError):
        return None, None, None, "rzpsi.dat: read error"
    return r, z, psi, None


MAXCGRP = 10000


def chord_set_name(label):
    """The group name of a chord set (chord_set_name)."""
    name = label.lstrip()
    chars = [c if (c.isascii() and c.isalnum()) or c in "_-+." else "_"
             for c in name.rstrip()]
    if chars and chars[0] in "-+.":
        chars[0] = "_"
    return "".join(chars)


def chord_files(folder):
    """The chord files b2plot reads (ls -1 *.chords; ls -1 ../*.chords),
    one of .. left out when the folder has one of the same name."""
    here = sorted(os.path.basename(p) for p in
                  glob.glob(os.path.join(folder, "*.chords")))
    up = sorted("../" + os.path.basename(p) for p in
                glob.glob(os.path.join(folder, os.pardir, "*.chords")))
    files = list(here)
    for f in up:
        if f[3:] not in files:
            files.append(f)
    return files[:MAXCGRP]


def _read_chord_file(path):
    """(label, np, [(x1 y1 z1 x2 y2 z2 value)]) or (None, message)."""
    try:
        with open(path, errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        return None, "cdfchord: cannot open chord file %s" % path
    label, npnt, rows = None, 0, []
    for iline, line in enumerate(lines, 1):
        if not line.strip():
            continue
        t = tokens(line)
        try:
            if npnt == 0:
                label, npnt = t[0], int(_number(t[1]))
                if npnt == 0:
                    raise ValueError
                npnt = abs(npnt)
            else:
                rows.append([_number(v) for v in t[:7]])
                if len(rows[-1]) < 7:
                    raise ValueError
        except (ValueError, IndexError):
            return None, ("cdfchord: format error in %s (line %6d), chord "
                          "file skipped" % (path, iline))
        if len(rows) > MAXCGRP:
            return None, ("cdfchord: more than %d chords, chord file "
                          "skipped: %s" % (MAXCGRP, path))
    if not rows:
        return None, "cdfchord: no chords, chord file skipped: %s" % path
    return (label, npnt, np.array(rows)), None


def chords(folder):
    """(sets, console): sets [(label, (n, 7) array)] of the chord files
    as read_chord_files reads them; two sets of one name raise
    ValueError (b2plot stops)."""
    sets, console = chord_sets(folder)
    return [(label, rows) for label, _, rows in sets], console


def chord_sets(folder):
    """(sets, console) as chords, with the number of points of each set:
    sets [(label, npoints, (n, 7) array)]."""
    sets, names, console = [], {}, []
    for name in chord_files(folder):
        got, msg = _read_chord_file(os.path.join(folder, name))
        if got is None:
            console.append(msg)
            continue
        label, npnt, rows = got
        group = chord_set_name(label)
        if not group:
            console.append("cdfchord: empty label, chord file skipped: "
                           + name)
            continue
        if group in names:
            raise ValueError("two chord files with the same label (%s and "
                             "%s: %s)" % (names[group], name, group))
        names[group] = name
        sets.append((label, npnt, rows))
    return sets, console
