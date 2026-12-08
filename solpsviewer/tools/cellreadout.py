"""Cell readout: a box following the mouse over the 2D plot (the button
Cell readout under Cell geometry) with, for the B2.5 cell under the cursor, the electron
density and the electron and ion temperatures, and for the quantities
plotted (final state only) the value of the plasma quantity with its
gradients and decay lengths, poloidal, parallel and radial, and the
net outflow of the flux of the vector quantity through the faces of the
cell, poloidal and radial.

The grid is that of the cell inspector (b2fgmtry, a structured grid as
converted by mesh.structured), so the same for every kind of run.
Gradients as B2.5 computes them in cell centres (gradc_div_p,
gradc_div_r, gradc_div_par: the divergence theorem over the faces of the
cell), for the cell under the cursor only: the value on each face
interpolated as intface (weights fcVol of b2mndr_fcVol_style), then
(sum of face value * w - value of the cell * sum of w) / cvVol over the
faces of the cell, each counted from its first cell to its second (div0),
w = fcS * fcQalf(:,0) poloidal, fcS * fcQalf(:,1) radial, fcPbs
parallel. The signs of fcQalf and fcPbs carry the directions on every
grid (radial outwards, poloidal along the x direction of the grid,
parallel along B), not the order of the cells of a face (on unstructured
grids both ways). gradc_div_r of B2.5 subtracts the value of the cell
times the sum of fcS * fcQalf(:,0), not (:,1) (a constant would have a
radial gradient): here (:,1), as gradc_div_p does with (:,0). Guard
cells: no gradient (zero in B2.5). Decay length: |value / gradient|.
Outflow: the face array of the flux (guiface), its poloidal and radial
parts (B2.5 fna(:,0), fna(:,1)) out of the cell (div0)."""

import re

import numpy as np

from .. import catalog, labels, theme
from ..qt import QtWidgets, Qt
from . import inspect

ROLE = "cellreadout"                # the requests of the readout
CORE = (("ne", "n<sub>e</sub>"), ("te", "T<sub>e</sub>"),
        ("ti", "T<sub>i</sub>"))
# face arrays of the flux vectors (poloidal component name without its
# x) and their units: the flux through a face, not per area
FACES = {"fna": "s^-1", "fne": "s^-1", "fni": "s^-1", "fhe": "W",
         "fhi": "W", "fht": "W", "fhj": "W", "fhm": "W", "fhp": "W",
         "fhn": "W", "fch": "A", "fmo": "N"}
OFFSET = 18                         # pixels from the cursor
GAP = 4                             # pixels between the lines of the box


def _fcvol_style(rundir):
    """b2mndr_fcVol_style of the b2mn.dat of the run (0 without it)."""
    try:
        from ..files.inputs import B2mn
        return B2mn(rundir).get_int("b2mndr_fcVol_style", 0)
    except (OSError, ValueError):
        return 0


# a power or an index of a plain label: a signed number or a name
_POWER = re.compile(r"([\^_])([-+]?\d+(?:\.\d+)?|-?[A-Za-z]\w*)")


def _rich(text):
    """A b2plot label, unit or species in either form ('m^{-3}', 'm@S@-3',
    'm^-3', 'D^{+1}') as rich text, the powers raised and the indices
    lowered."""
    t = labels.any_to_plain(text or "").replace("&", "&amp;").replace(
        "<", "&lt;")
    return _POWER.sub(lambda m: "<{0}>{1}</{0}>".format(
        "sup" if m.group(1) == "^" else "sub", m.group(2)), t)


def _blocks(rows):
    """The rows of the box as blocks (a table as itself), GAP pixels
    above each but the first."""
    out = []
    for k, row in enumerate(rows):
        gap = 0 if k == 0 else GAP
        if row.startswith("<table"):
            out.append(row.replace("<table", "<table style='margin-top: "
                                   "%dpx'" % gap, 1) if "style=" not in
                       row[:80] else row.replace("style='", "style='margin-"
                                                 "top: %dpx; " % gap, 1))
        else:
            out.append("<p style='margin-top: %dpx; margin-bottom: 0'>%s"
                       "</p>" % (gap, row))
    return "".join(out)


def _num(v):
    return "--" if v is None or not np.isfinite(v) else "%.3g" % v


class Grid:
    """What the readout needs of the grid of a run: the two cells of each
    face, the weights of the gradients (poloidal, radial, parallel), the
    weights of intface, the volumes, the number of inner cells."""

    def __init__(self, geo, fcvol_style=0):
        ncv, nfc = geo.scalar("nCv"), geo.scalar("nFc")
        cv = geo.table("fcCv", nfc)
        q = geo.table("fcQalf", nfc)
        area, pbs = geo.get("fcS"), geo.get("fcPbs")
        self.vol = geo.get("cvVol")
        if cv is None or q is None or area is None or self.vol is None:
            raise ValueError("no faces in the geometry")
        self.a, self.b = cv[0] - 1, cv[1] - 1
        self.w = (area * q[0], area * q[1], pbs)
        if fcvol_style == 1:
            self.fcvol = np.full((2, nfc), 0.5)
        else:
            self.fcvol = 0.5 * self.vol[cv - 1]
        self.inner = geo.scalar("nCi") or ncv

    def faces(self, i):
        """(faces, sign: +1 where i is the first cell)."""
        f = np.flatnonzero((self.a == i) | (self.b == i))
        return f, np.where(self.a[f] == i, 1.0, -1.0)

    def gradients(self, i, values):
        """(poloidal, radial, parallel) gradients of the cell values at
        cell i as gradc_div_p, gradc_div_r, gradc_div_par (radial: see
        the module); None in a guard cell or where a weight is missing."""
        if i >= self.inner or not self.vol[i] > 0:
            return None, None, None
        f, s = self.faces(i)
        a, b = self.a[f], self.b[f]
        v1, v2 = self.fcvol[0][f], self.fcvol[1][f]
        face = (v1 * values[b] + v2 * values[a]) / (v1 + v2)    # intface
        out = []
        for w in self.w:
            if w is None:
                out.append(None)
                continue
            g = (np.sum(s * face * w[f]) - values[i] * np.sum(s * w[f])) \
                / self.vol[i]
            out.append(float(g) if np.isfinite(g) else None)
        return tuple(out)

    def outflow(self, i, flux):
        """(poloidal, radial) net flux out of cell i, flux (nFc, 2) the
        poloidal and radial parts through every face from its first cell
        to its second."""
        f, s = self.faces(i)
        return float(np.sum(s * flux[f, 0])), float(np.sum(s * flux[f, 1]))


class CellReadout:
    """The readout of a Tab2D: on or off (set_on: its button in the
    commands of the plot), its box over the canvas, the data it asked for
    (role ROLE: ne, te, ti, face arrays), kept per run."""

    def __init__(self, tab):
        self.tab, self.on = tab, False
        self.box = QtWidgets.QLabel(tab.canvas)
        self.box.setTextFormat(Qt.RichText)
        self.box.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.box.hide()
        self.set_run()

    def set_run(self):
        self.data, self.asked, self.grid = {}, set(), None
        self.box.hide()

    def usable(self):
        """Only in the Final state tab (the data of the box)."""
        tb = self.tab.time_box
        return tb.source.currentIndex() == 0 and tb.final()

    def follow(self):
        """Its button grey outside the Final state tab, the box hidden."""
        b = self.tab.commands.buttons.get("readout")
        if b is not None:
            b.setEnabled(self.usable())
        if not self.usable():
            self.box.hide()

    def set_on(self, on):
        self.on = bool(on)
        if not on:
            self.box.hide()
        else:
            self._ask()

    # --------------------------------------------------------------- data
    def _ask(self, face=None):
        """ne, te, ti of the final state (and the face array face) asked
        for once per run."""
        tab = self.tab
        if tab.run is None:
            return
        wants = [q for q in tab.final_quantities
                 if q.name in dict(CORE) and q.source == "matrix"]
        if face:
            wants.append(catalog.Quantity(face, face, "", "faces"))
        for q in wants:
            if q.name not in self.asked:
                self.asked.add(q.name)
                tab.request.emit((ROLE, q, (), None))

    def deliver(self, q, data):
        if data is not None:
            self.data[q.name] = data

    def _grid(self):
        if self.grid is None:
            geo = inspect.files(self.tab.run)[0]
            try:
                self.grid = Grid(geo, _fcvol_style(self.tab.run.rundir)) \
                    if geo is not None else False
            except (ValueError, TypeError, IndexError, OSError):
                self.grid = False
        return self.grid or None

    # -------------------------------------------------------------- mouse
    def hide(self):
        self.box.hide()

    def move(self, event):
        """The box for the cell under the event, beside the cursor; hidden
        off the cells."""
        tab = self.tab
        if not self.on or not self.usable() or tab.run is None or \
                event.inaxes is not tab.plot.ax or event.xdata is None:
            self.box.hide()
            return
        row = inspect.at(tab.plot, event.xdata, event.ydata)[0]
        if row < 0:
            self.box.hide()
            return
        self.box.setText(self.text(int(tab.run.geometry.cells[row]) - 1))
        self._style()
        self.box.adjustSize()
        self._place(event)
        self.box.show()
        self.box.raise_()

    def _place(self, event):
        c = self.tab.canvas
        k = getattr(c, "device_pixel_ratio", 1.0) or 1.0
        x, y = event.x / k, c.height() - event.y / k
        w, h = self.box.width(), self.box.height()
        px = x + OFFSET if x + OFFSET + w <= c.width() else x - OFFSET - w
        py = y + OFFSET if y + OFFSET + h <= c.height() else y - OFFSET - h
        self.box.move(int(max(px, 0)), int(max(py, 0)))

    def _style(self):
        c = theme.COLORS[theme.name()]
        self.box.setStyleSheet(
            "QLabel { background-color: %s; color: %s; border: 1px solid "
            "%s; border-radius: 4px; padding: 4px 6px; }"
            % (c["control"], c["text"], c["border"]))

    # --------------------------------------------------------------- text
    def text(self, i):
        """The rich text of the box for cell i (0-based)."""
        grid = self._grid()
        rows = ["<b>B2.5 cell %d</b>%s" % (
            i + 1, " (guard cell)" if grid and i >= grid.inner else "")]
        self._ask(self._face_name())
        core = []
        for name, sym in CORE:
            d = self.data.get(name)
            v = float(d.values[0][i]) if d is not None else None
            unit = _rich(d.unit) if d is not None else "…"
            core.append("%s = %s %s" % (sym, _num(v), unit))
        rows.append("&nbsp;&nbsp;&nbsp;".join(core))
        rows += self._plasma(i, grid) + self._vector(i, grid)
        return _blocks(rows)

    def _plasma(self, i, grid):
        plot = self.tab.plot
        d = plot.data
        if d is None or d.source is not None:
            return []
        name = _rich(d.title)
        col = min(max(plot.style.column, 0), len(d.columns) - 1)
        species = _rich(d.columns[col].strip()) if \
            len(d.columns) > 1 else ""
        unit = _rich(d.unit)
        head = "<b>%s</b>%s" % (name, " [%s]" % species if species else "")
        if d.location != "cells":
            return [head + ": not on the B2.5 cells, no gradients"]
        values = np.asarray(d.values[col], float)
        v = float(values[i])
        out = [head + " = %s %s" % (_num(v), unit)]
        if grid is None:
            return out + ["no grid faces: no gradients"]
        if i >= grid.inner:
            return out + ["guard cell: no gradients"]
        gp, gr, gpar = grid.gradients(i, values)
        per = "%s/m" % unit if unit else "1/m"
        rows = ["<tr><th></th><th align=right>gradient (%s)</th>"
                "<th align=right>decay length (m)</th></tr>" % per]
        for what, g in (("poloidal", gp), ("parallel", gpar),
                        ("radial", gr)):
            length = abs(v / g) if g else None
            rows.append("<tr><td>%s</td><td align=right>%s</td>"
                        "<td align=right>%s</td></tr>" % (
                            what, _num(g), _num(length)))
        ways = "as B2.5: poloidal along grid x, parallel along B, " \
            "radial outwards"
        border = theme.COLORS[theme.name()]["border"]
        return out + ["<table border=1 cellspacing=0 cellpadding=3 "
                      "style='border-collapse: collapse; border-color: %s; "
                      "border-style: solid'>%s</table>"
                      % (border, "".join(rows)), "<small>%s</small>" % ways]

    def _face_name(self):
        """The face array of the vector quantity plotted, or None."""
        vec = self.tab.plot.vectors
        if not vec or vec[0] is None or vec[0].location != "cells":
            return None
        first = vec[0].name.split()[0]
        return first[:-1] if first.endswith("x") and first[:-1] in FACES \
            else None

    def _vector(self, i, grid):
        vec = self.tab.plot.vectors
        if not vec or vec[0] is None or vec[0].source is not None:
            return []
        d, st = vec
        face = self._face_name()
        head = "<b>%s</b>" % _rich(d.label.split(" (")[0]
                                                 if d.label else d.name)
        if face is None:
            return [head + ": no face array of this flux, no outflow"]
        f = self.data.get(face)
        if f is None or grid is None:
            return [head + ": outflow …"]
        col = min(max(st.column, 0), f.values.shape[0] - 1)
        flux = f.values[col]
        if flux.shape[0] != len(grid.a):
            return [head + ": faces differ from the grid, no outflow"]
        pol, rad = grid.outflow(i, flux)
        unit = _rich(FACES[face])
        species = _rich(f.columns[col].strip()) if \
            len(f.columns) > 1 else ""
        vol = float(grid.vol[i]) if grid.vol is not None else 0.0
        rows = [("poloidal", pol, ""), ("radial", rad, ""),
                ("total", pol + rad, "")]
        if vol > 0:
            rows.append(("per volume", (pol + rad) / vol,
                         " " + _rich("m^-3")))
        cells = "".join("<tr><td>%s</td><td align=right>%s %s%s</td></tr>"
                        % (w, _num(v), unit, extra) for w, v, extra in rows)
        return [head + (" [%s]" % species if species else "") +
                ", net outflow",
                "<table cellspacing=0 cellpadding=1>%s</table>" % cells]
