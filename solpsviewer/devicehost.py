"""What solpsviewer offers the page of a device tab (devices.py: the
extension's page(host)): the Qt modules, the run as plain data, its cell
fields through b2plot (role "device"), plots as those of the other pages
(FigureView: Save plot, Export), the places compared glowing on the 2D
plot, lines of sight with their places drawn there and a quantity of the
run plotted there (only while the tab is shown), settings kept between sessions, the status line."""

import json

import numpy as np
from matplotlib.collections import LineCollection

import solpspy.qt as qt
from solpspy import theme
from solpspy.b2plot import labels
from . import catalog, runstate
from .panels.timebox import AUG
from .timedata.files import B2TIME
from .timedata.marks import ZORDER as MARKS_ZORDER, Marks
from .tools import cellfiles
from .tools.figure import FigureView


class DeviceHost:
    qt = qt

    def __init__(self, tab):
        self.tab = tab
        self.marks = Marks(tab)         # the places compared, glowing
        self.place = None               # (points, label) of them
        self.lines = []                 # the lines of sight (show_lines)
        self.line_artists = []
        self.on_line = None
        tab.sightlines.changed.connect(self.line_changed)
        self.shown = False
        self.fields, self.asked, self.waiting = {}, set(), []

    # ------------------------------------------------------------ the run
    def set_run(self, run):
        self.fields, self.asked, self.waiting = {}, set(), []
        self.place = None
        self.lines = []
        self.tab.sightlines.set_items([])
        self.marks.clear()

    def run_info(self):
        """The run as plain data, or None: rundir, state (finished,
        crashed, running, stopped), files {name: path}: the movie files and
        b2time.nc of its latest run (as the Run movies and Run tracing tabs
        take them: those b2mn writes in b2mn.exe.dir first; of an earlier
        run left out), species, the grid as plotted (cells: B2.5 numbers, polygons,
        centres, region, classical), psi_n(R, Z) of its psi map or None,
        segments {"outer"|"inner": ((R1, Z1), (R2, Z2))} of
        b2.user.parameters."""
        run = self.tab.run
        if run is None:
            return None
        g = run.geometry
        kind = run.state[0]
        files = {name: path for name, (path, why) in runstate.movies(
            run.rundir, kind, runstate.MOVIES + (B2TIME,)).items() if not why}
        psimap = getattr(run, "psimap", None)
        return {"rundir": run.rundir, "state": kind, "files": files,
                "species": list(run.info.get("species", [])),
                "cells": np.asarray(g.cells), "polygons": g.polygons,
                "centres": np.asarray(g.centres),
                "region": np.asarray(g.region), "classical": g.classical,
                "psi_n": None if psimap is None else psimap.values,
                "segments": cellfiles.midplane_points(run.rundir)}

    def request_fields(self, names, then):
        """then({name: (n_comp, n_rows) array or None}) once the run's cell
        fields of names are here (asked from b2plot)."""
        missing = [n for n in names if n not in self.fields]
        if not missing:
            then({n: self.fields[n] for n in names})
            return
        self.waiting.append((tuple(names), then))
        for n in missing:
            if n not in self.asked:
                self.asked.add(n)
                q = catalog.Quantity(n, n, "device", "matrix")
                self.tab.request.emit(("device", q, (), None))

    def delivered(self, q, data):
        self.asked.discard(q.name)
        self.fields[q.name] = None if data is None else np.atleast_2d(
            np.asarray(data.values, float))
        ready = [w for w in self.waiting if all(n in self.fields
                                                for n in w[0])]
        self.waiting = [w for w in self.waiting if w not in ready]
        for names, then in ready:
            then({n: self.fields[n] for n in names})

    # ---------------------------------------------------------- the page
    def figure_view(self):
        return FigureView(self.tab.settings)

    def show_place(self, points, label=""):
        """The places compared (points (n, 2) along a line) glowing on the
        2D plot while the tab is shown."""
        self.place = None if points is None else (
            np.asarray(points, float), label)
        self.draw()

    def show_lines(self, sets, changed=None, *_):
        """Lines of sight on the 2D plot while the tab is shown, a set per
        measurement: {"key", "name", "lines": [(name, (n, 2) R, Z)],
        "places": (m, 2) where it measured, "look": {show, colour, width,
        style (matplotlib), kind ("lines", "points": its places alone,
        "both"), points (its places drawn), marker, marker_colour,
        marker_size}}; listed in the panel Lines of sight above the layers,
        changed(key, look) after the user changed one there."""
        self.lines = list(sets or [])
        self.on_line = changed
        self.tab.sightlines.set_items(
            [(s["key"], s["name"], s["look"]) for s in self.lines])
        self.tab.sightlines.setVisible(self.shown and bool(self.lines))
        self.draw()
        mode3d = getattr(self.tab, "mode3d", None)
        if mode3d is not None:          # the 3D view too
            mode3d.follow()

    def lines3d(self):
        """The lines of sight in space while the tab is shown, for the 3D
        view: [(key, [(n, 3) x, y, z], (m, 3) places, look)] (sets with
        "lines3d" and "places3d")."""
        if not self.shown:
            return []
        return [(s["key"], s.get("lines3d") or [],
                 s.get("places3d", np.empty((0, 3))), s["look"])
                for s in self.lines if s.get("lines3d") or len(
                    s.get("places3d", ()))]

    def line_changed(self, key, look):
        if self.on_line is not None:
            self.on_line(key, look)

    def _draw_lines(self):
        for a in self.line_artists:
            try:
                a.remove()
            except (ValueError, NotImplementedError):   # axes cleared
                pass
        self.line_artists = []
        if not self.shown:
            return
        ax = self.tab.plot.ax
        z = MARKS_ZORDER - 0.5          # under the places compared
        for s in self.lines:
            look = s["look"]
            if not look.get("show", True):
                continue
            colour = theme.rgb(look.get("colour", "#000000"))
            parts = [np.asarray(xy, float) for _, xy in s.get("lines", ())]
            if parts:
                c = LineCollection(parts, colors=[colour],
                                   linewidths=look.get("width", 1.0),
                                   linestyles=look.get("style", "-"),
                                   zorder=z)
                ax.add_collection(c, autolim=False)
                self.line_artists.append(c)
            xy = np.asarray(s.get("places", np.empty((0, 2))), float)
            marker = look.get("marker", "o")
            if look.get("points", True) and len(xy) and marker != "None":
                dots, = ax.plot(xy[:, 0], xy[:, 1], linestyle="none",
                                marker=marker,
                                markersize=look.get("marker_size", 3.0),
                                color=theme.rgb(look.get("marker_colour",
                                                         "#000000")),
                                zorder=z + 0.1)
                self.line_artists.append(dots)

    def show_quantity(self, name, column=None, time=None):
        """The quantity of the run with this name (ne, te, ti, na; None:
        none) on the 2D plot while the tab is shown, of the B2.5 species
        of that column (na): of the final state (time None), else of the
        frame of the movie files at that time (s; none when they have no
        frame then)."""
        species = ""
        if column is not None:
            names = self.tab._species() or []
            if 0 <= column < len(names):
                species = labels.species_text(names[column])
        self.tab.show_on_plot(AUG, name, None, None, species,
                              None if time is None else ([time], False,
                                                         None))

    def set_shown(self, on):
        self.shown = bool(on)
        self.marks.set_shown(self.shown)
        self.tab.sightlines.setVisible(self.shown and bool(self.lines))
        self.draw()                     # drawn at once, cleared when hidden

    def draw(self):
        """The places on the 2D plot (after each redraw of the tab)."""
        if not self.shown or self.place is None:
            self.marks.clear()
        else:
            self.marks.show(place=("line", self.place[0]),
                            label=self.place[1])
        self._draw_lines()
        self.tab.canvas.draw_idle()

    def status(self, text):
        self.tab.status.emit(text)

    def dark(self):
        return theme.is_dark()

    def value(self, key, default=None):
        """A setting kept between sessions (JSON), default if none."""
        text = self.tab.settings.value("device/" + key)
        if text is None:
            return default
        try:
            return json.loads(text)
        except (TypeError, ValueError):
            return default

    def set_value(self, key, value):
        self.tab.settings.setValue("device/" + key, json.dumps(value))
