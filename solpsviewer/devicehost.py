"""What solpsviewer offers the page of a device tab (devices.py: the
extension's page(host)): the Qt modules, the run as plain data, its cell
fields through b2plot (role "device"), plots as those of the other pages
(FigureView: Save plot, Export), the places compared glowing on the 2D
plot, lines of sight with their places drawn there and a quantity of the
run, or a field the page computes, plotted there (only while the tab is
shown), settings kept between sessions, the status line;
the face arrays, the faces of the grid targets and the wall quantities
through b2plot; the EIRENE triangles and their fields; the line shapes of
the spectra (lineshape())."""

import json
from dataclasses import replace

import numpy as np
from matplotlib import patheffects
from matplotlib.collections import LineCollection

from . import catalog, labels, qt, runstate, theme
from .balances.style import glow
from .model import Field
from .panels.timebox import AUG
from .plot.overlays import wall_segments, wall_values
from .timedata.files import B2TIME
from .timedata.marks import ZORDER as MARKS_ZORDER, Marks
from .tools import cellfiles
from .tools.figure import FigureView

HOT_PX = 6                      # a line of sight this near the mouse (px)
ARROW_PT = 18                   # arrows of a set: this long on the screen


def _topology(run):
    """{"xpoints": [(R, Z, rho_p, side)], "opoint": (R, Z) or None}."""
    from .tools.wallprofile import xpoints
    try:
        o, xps = xpoints(run)
    except (AttributeError, ValueError, TypeError, IndexError):
        return {"xpoints": [], "opoint": None}
    return {"xpoints": [(float(x[0]), float(x[1]), rho, side)
                        for x, rho, side in xps],
            "opoint": (float(o[0]), float(o[1]))}


class DeviceHost:
    qt = qt

    def __init__(self, tab):
        self.tab = tab
        self.marks = Marks(tab)         # the places compared, glowing
        self.place = None               # (points, label) of them
        self.lines = []                 # the lines of sight (show_lines)
        self.line_artists = []
        self.on_line = None
        self.hot, self.hot_artists = None, []   # the line under the mouse
        tab.sightlines.changed.connect(self.line_changed)
        tab.canvas.mpl_connect("motion_notify_event", self._hover)
        self.shown = False
        self.fields, self.asked, self.waiting = {}, set(), []
        self.field = None               # (Field, unit, title): show_field

    # ------------------------------------------------------------ the run
    def set_run(self, run):
        self.fields, self.asked, self.waiting = {}, set(), []
        self.place = None
        self.field = None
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
        b2.user.parameters, the X-points [(R, Z, rho_p or None, "upper"
        or "lower")] by increasing rho_p (the first the primary one) and
        the O-point (R, Z) as the topology of the grid finds them."""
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
                "segments": cellfiles.midplane_points(run.rundir),
                **_topology(run)}

    def request_fields(self, names, then):
        """then({name: (n_comp, n_rows) array or None}) once the run's cell
        fields of names are here (asked from b2plot)."""
        self._ask([("matrix", n) for n in names],
                  lambda got: then({n: got[("matrix", n)] for n in names}))

    def request_triangles(self, names, then):
        """then({name: (values (n_comp, n_triangles), component names) or
        None}) once the run's fields of names on the EIRENE triangles
        (pdena, tempa, vxa, massa, ...; order of triangles()) are here."""
        self._ask([("eirene", n) for n in names],
                  lambda got: then({n: got[("eirene", n)] for n in names}))

    def triangles(self):
        """The EIRENE triangles of the run: (R, Z of the nodes, (n, 3)
        node rows of each triangle), or None without them."""
        run = self.tab.run
        t = None if run is None else run.trimesh
        if t is None:
            return None
        return (np.asarray(t.x, float), np.asarray(t.y, float),
                np.asarray(t.triangles, int))

    def request_faces(self, names, then):
        """then(arrays, targets) once here (asked from b2plot): arrays
        {name: (ncol, nFc, 2) face array of the plasma state (guiface:
        fni, ft3d, ...; index: B2.5 face number - 1) or None}; targets the
        faces of the grid targets (guitface), a list of dicts as
        model.TargetFaces with R, Z (the middles of the faces) and ends
        ((n, 2, 2) R, Z of both ends of each face) added, or None (a
        b2pl.exe without guitface or guifgeom)."""
        keys = [("faces", n) for n in names] + [("tfaces", ""),
                                                ("faces", "")]

        def done(got):
            then({n: got[("faces", n)] for n in names},
                 self._targets(got[("tfaces", "")], got[("faces", "")]))
        self._ask(keys, done)

    def request_wall(self, names, then):
        """then({name: (values (n,), segments (n, 4) R, Z of both ends)
        or None}) once the run's wall quantities of names (walldep,
        wallrad, ...: on their own segments, else on the first wall
        elements of b2plot, the B2.5 ones for a B2.5 quantity) are here
        (asked from b2plot); values: the first column."""
        self._ask([("wall", n) for n in names],
                  lambda got: then({n: got[("wall", n)] for n in names}))

    def first_wall(self):
        """The first wall of the run as drawn (its structure, else its
        vessel): segments (n, 4) R0, Z0, R1, Z1 in m, or None."""
        run = self.tab.run
        if run is None:
            return None
        seg = next((s for s in (run.layers.get(k) for k in (
            "structure", "vessel")) if s is not None and len(s)), None)
        return None if seg is None else np.asarray(seg, float)[:, :4]

    def _targets(self, tfaces, faces):
        run = self.tab.run
        if tfaces is None or faces is None or run is None:
            return None
        vx = np.asarray(run.geometry.vx, float)
        out = []
        for t in tfaces.targets:
            ends = vx[faces.vx[t["face"] - 1]]
            mid = ends.mean(axis=1)
            out.append(dict(t, R=mid[:, 0], Z=mid[:, 1], ends=ends))
        return out

    def _ask(self, keys, then):
        missing = [k for k in keys if k not in self.fields]
        if not missing:
            then({k: self.fields[k] for k in keys})
            return
        self.waiting.append((tuple(keys), then))
        for k in missing:
            if k not in self.asked:
                self.asked.add(k)
                q = catalog.Quantity(k[1], k[1] or k[0], "device", k[0])
                self.tab.request.emit(("device", q, (), None))

    def delivered(self, q, data):
        key = (q.source, q.name)
        self.asked.discard(key)
        if data is None or q.source == "tfaces" or (q.source == "faces"
                                                    and not q.name):
            self.fields[key] = data
        elif q.source == "wall":        # B2.5 ones: the first wall elements
            run = self.tab.run
            seg = np.asarray(wall_segments(run, data), float) if run is not \
                None else np.zeros((0, 4))
            values = np.asarray(wall_values(data, (0,)), float)
            self.fields[key] = (values, seg[:values.size]) if len(seg) >= \
                values.size else None
        elif q.source == "eirene":       # with the species of the columns
            self.fields[key] = (np.atleast_2d(np.asarray(data.values, float)),
                                [str(c).strip() for c in data.columns])
        else:
            self.fields[key] = np.asarray(data.values, float)
            if q.source == "matrix":
                self.fields[key] = np.atleast_2d(self.fields[key])
        ready = [w for w in self.waiting if all(k in self.fields
                                                for k in w[0])]
        self.waiting = [w for w in self.waiting if w not in ready]
        for keys, then in ready:
            then({k: self.fields[k] for k in keys})

    # ---------------------------------------------------------- the page
    def figure_view(self):
        return FigureView(self.tab.settings)

    def lineshape(self):
        """The line shapes of the spectra of solpsviewer (tools.lineshape:
        profiles, grid, line_curves, continua, mass, centre), for the
        synthetic spectra of a device page."""
        from .tools import lineshape
        return lineshape

    def show_place(self, points, label=""):
        """The places compared (points (n, 2) along a line, or a list of
        such arrays: several lines, each its own) glowing on the 2D plot
        while the tab is shown."""
        if points is None:
            self.place = None
        elif isinstance(points, (list, tuple)):
            self.place = ([np.asarray(p, float) for p in points], label)
        else:
            self.place = (np.asarray(points, float), label)
        self.draw()

    def show_lines(self, sets, changed=None, *_):
        """Lines of sight on the 2D plot while the tab is shown, a set per
        measurement: {"key", "name", "lines": [(name, (n, 2) R, Z)],
        "places": (m, 2) where it measured, "look": {show, colour, width,
        style (matplotlib), kind ("lines", "points": its places alone,
        "both"), points (its places drawn), marker, marker_colour,
        marker_size}, "above": drawn over the places compared (optional:
        measurements on them), "names": a line under the mouse glows with
        its name on it (optional), "arrows": each line an arrow ARROW_PT
        long on the screen at any zoom, ending at its last point, in the
        direction from its first point to its last (optional)}; listed in
        the panel Lines of sight above the layers, changed(key, look)
        after the user changed one there."""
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

    def _hover(self, event):
        """The line of sight under the mouse (sets with "names"): glowing,
        its name on it."""
        hit = None
        if self.shown and event.inaxes is self.tab.plot.ax and \
                event.x is not None:
            hit = self._line_at(event.x, event.y)
        if (hit and hit[:2]) == (self.hot and self.hot[:2]):
            return
        self._unhot()
        self.hot = hit
        if hit is not None:
            self._draw_hot()
        self.tab.canvas.draw_idle()

    def _line_at(self, x, y):
        """(set, line, (R, Z) of it nearest the mouse) of the line of sight
        nearest the pixel x, y within HOT_PX, or None."""
        ax, best = self.tab.plot.ax, None
        for i, s in enumerate(self.lines):
            look = s["look"]
            if not s.get("names") or not look.get("show", True) or \
                    look.get("kind", "lines") == "points":
                continue
            for j, (_, xy) in enumerate(s.get("lines", ())):
                xy = np.asarray(xy, float)
                if len(xy) < 2:
                    continue
                if s.get("arrows"):         # as drawn: fixed on the screen
                    pix = self._arrow_pixels(xy)
                    xy = ax.transData.inverted().transform(pix)
                else:
                    pix = ax.transData.transform(xy)
                a, d = pix[:-1], np.diff(pix, axis=0)
                t = np.clip(((x - a[:, 0]) * d[:, 0] + (y - a[:, 1]) *
                             d[:, 1]) / np.maximum((d * d).sum(1), 1e-12),
                            0.0, 1.0)
                gap = np.hypot(a[:, 0] + t * d[:, 0] - x,
                               a[:, 1] + t * d[:, 1] - y)
                k = int(np.argmin(gap))
                if gap[k] <= HOT_PX and (best is None or gap[k] < best[0]):
                    at = xy[k] + t[k] * (xy[k + 1] - xy[k])
                    best = (gap[k], i, j, at)
        return None if best is None else best[1:]

    def _draw_hot(self):
        i, j, at = self.hot
        s = self.lines[i]
        name, xy = s["lines"][j]
        xy = np.asarray(xy, float)
        look = s["look"]
        colour = look.get("colour", "#000000")
        width = look.get("width", 1.0)
        ax = self.tab.plot.ax
        if s.get("arrows"):
            line = self._arrow(ax, xy, theme.rgb(colour), width + 0.8,
                               "-", MARKS_ZORDER + 1)
        else:
            line, = ax.plot(xy[:, 0], xy[:, 1], color=theme.rgb(colour),
                            linewidth=width + 0.8, zorder=MARKS_ZORDER + 1,
                            scalex=False, scaley=False)     # the view kept
        line.set_path_effects(glow(width + 0.8, colour, strong=True,
                                   on_map=True))
        text = ax.annotate(name, at, xytext=(6, 6),
                           textcoords="offset points", fontsize="small",
                           color=theme.rgb(colour), zorder=MARKS_ZORDER + 1,
                           clip_on=True)
        text.set_path_effects([patheffects.withStroke(
            linewidth=3, foreground="#ffffff")])
        self.hot_artists = [line, text]

    def _unhot(self):
        for a in self.hot_artists:
            try:
                a.remove()
            except (ValueError, NotImplementedError):   # axes cleared
                pass
        self.hot, self.hot_artists = None, []

    def _draw_lines(self):
        self._unhot()
        for a in self.line_artists:
            try:
                a.remove()
            except (ValueError, NotImplementedError):   # axes cleared
                pass
        self.line_artists = []
        if not self.shown:
            return
        ax = self.tab.plot.ax
        for s in self.lines:
            look = s["look"]
            z = MARKS_ZORDER + (0.5 if s.get("above") else -0.5)   # under the places compared
            if not look.get("show", True):
                continue
            colour = theme.rgb(look.get("colour", "#000000"))
            parts = [np.asarray(xy, float) for _, xy in s.get("lines", ())]
            if parts and s.get("arrows"):
                width = look.get("width", 1.0)
                for xy in parts:
                    if len(xy) < 2:
                        continue
                    self.line_artists.append(self._arrow(
                        ax, xy, colour, width, look.get("style", "-"), z))
            elif parts:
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

    def _arrow(self, ax, xy, colour, width, style, z):
        """An arrow ARROW_PT long on the screen ending at the last point
        of xy, in the direction from its first point (at any zoom)."""
        u = self._direction(xy)
        a = ax.annotate("", xy=tuple(xy[-1]), xycoords="data",
                        xytext=(-ARROW_PT * u[0], -ARROW_PT * u[1]),
                        textcoords="offset points", annotation_clip=True,
                        arrowprops=dict(arrowstyle="-|>", color=colour,
                                        linewidth=width, linestyle=style,
                                        mutation_scale=8.0 + 3.0 * width,
                                        shrinkA=0, shrinkB=0),
                        zorder=z)
        return a

    def _direction(self, xy):
        d = np.diff(self.tab.plot.ax.transData.transform(
            np.asarray(xy, float)[[0, -1]]), axis=0)[0]
        return d / max(float(np.hypot(*d)), 1e-12)

    def _arrow_pixels(self, xy):
        """The ends (pixels) of the arrow of xy as drawn."""
        ax = self.tab.plot.ax
        end = ax.transData.transform(np.asarray(xy, float)[-1])
        n = ARROW_PT * ax.figure.dpi / 72.0
        return np.array([end - n * self._direction(xy), end])

    def show_quantity(self, name, column=None, time=None, vector=None):
        """The quantity of the run with this name (ne, te, ti, na, fnax;
        None: none) on the 2D plot while the tab is shown, the vector
        quantity of that name over it (e.g. "fnax fnay"; None: none), of
        the B2.5 species of that column (na, fnax): of the final state
        (time None), else of the frame of the movie files at that time (s;
        none when they have no frame then)."""
        self.field = None
        species = ""
        if column is not None:
            names = self.tab._species() or []
            if 0 <= column < len(names):
                species = labels.species_text(names[column])
        self.tab.show_on_plot(AUG, name, vector, None, species,
                              None if time is None else ([time], False,
                                                         None))

    def show_field(self, values, title="", unit="", location="cells"):
        """values computed by the page (None: none) on the 2D plot while
        the tab is shown, in place of a quantity of the run
        (show_quantity), with this title and unit (colour bar): (n,) of
        every cell in the order of the cells of run_info, or with
        location "triangles" of every EIRENE triangle (triangles())."""
        if values is None:
            self.field = None
        else:
            v = np.asarray(values, float).ravel()
            run = self.tab.run
            if location == "cells" and run is not None:   # by cell number
                cells = np.asarray(run.geometry.cells, int)
                full = np.full(int(cells.max()), np.nan)
                full[cells - 1] = v
                v = full
            self.field = (Field("device", title, location, [""],
                                v[None, :]), unit, title)
            self.tab.show_on_plot(AUG, None)     # no quantity of the run
        if self.shown:
            self.tab.redraw()

    def draw_field(self):
        """The field of the page on the 2D plot, alone (Tab2D._redraw on
        the device tab while there is one)."""
        tab = self.tab
        field, unit, title = self.field
        style = replace(tab.quantity.style(), column=0)
        try:
            tab.plot.show(field, style, unit or None, None)
        except Exception as err:        # a bad option must not end the GUI
            tab.status.emit("Cannot draw %s: %s" % (title, err))
            return
        tab.plot.set_labels(tab.quantity.labels_box.style(), title,
                            tab.label_values())
        if tab.plot.mappable is not None:
            norm = tab.plot.mappable.norm
            tab.quantity.set_range(norm.vmin, norm.vmax)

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
            self.marks.show(place=("lines" if isinstance(self.place[0], list)
                                   else "line", self.place[0]),
                            label=self.place[1])
        self._draw_lines()
        self.tab.canvas.draw_idle()

    def status(self, text):
        self.tab.status.emit(text)

    def dark(self):
        return theme.is_dark()

    def colours(self):
        """The colours of the theme shown ({name: "#rrggbb"}: text,
        disabled, disabled_text, border, ...)."""
        return dict(theme.COLORS[theme.name()])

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
