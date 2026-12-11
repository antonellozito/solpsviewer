"""The scene of the 3D view on a PyVista plotter, from a Snapshot of what
the 2D tab shows (plot3d/data): the machine (the closed parts of the
structure as opaque solids with their cut faces and outlines, the outer
boundary of the grid as a transparent vessel, walls, targets, rings at the
X- and O-points, grids and midplanes on the cut faces), the plasma quantity
on the cut faces, the separatrices and flux surfaces as transparent shells
in the colour of the flux surfaces with their lines on the cut faces in the
colours of their layers, the wall quantity on the wall elements turned around the axis, the
vector quantity as tracers, the chords, the traced field lines and the
directions of B and of the plasma current. Each actor belongs to a group
whose opacity multiplies its own; a part is built again only when its data
or the sector change."""

import re
import textwrap

import numpy as np

import pyvista as pv
from matplotlib import colors as mcolors

from . import GROUPS, SHELL_RHO, meshes
from ..plot.styles import LAYERS
from ..tools import births, fieldlines, revolve
from ..tools.tracers import FADE, Tracers, colour_range

STRUCTURE = (0.62, 0.64, 0.68)
SOLID = {False: (150 / 255.0,) * 3,     # closed parts of the structure and
         True: (0.562,) * 3}            # their cuts (light, dark theme)
VESSEL = (0.70, 0.74, 0.80)
PLANE_OFFSET = np.radians(0.035)        # cut planes just outside the sector
LINE_OFFSET = np.radians(0.055)         # lines on them, over the quantity
SOLID_OFFSET = np.radians(0.045)        # the structure over the quantity on
#                                         them (as in 2D), under the lines
SEP_OFFSET = np.radians(0.07)           # separatrices over flux surfaces
FLUX_WIDTH, SEP_WIDTH = 1.85, 3.0       # their widths (pixels)
RING_PX = 1.5                   # X-, O-point rings: pixels per point
MARK_SIZE = 0.006               # wall marks: half diamond (machine sizes)
POINTER = 0.06                  # arrow at the wall under the mouse on
#                                 the wall profile (machine sizes)


def line_width(lay, key):
    """Width (pixels) of the lines of the separatrices or the flux
    surfaces: their layer width (points) on the scale of these widths for
    the default layer widths."""
    base = {"separatrices": SEP_WIDTH, "flux": FLUX_WIDTH}[key]
    return base * lay[key].get("width", LAYERS[key][1].width) / \
        LAYERS[key][1].width
SHELL_OPACITY = (0.40, 0.36, 0.32, 0.28, 0.24, 0.22, 0.20, 0.18, 0.16,
                 0.14, 0.12, 0.10)     # shell opacity against SHELL_RHO
OPEN = 1.001                    # rho_p above it: open (a separatrix is
#                                 a little over 1)
PEELS = (4, 0.12)               # depth peeling: peels, occlusion ratio
PEELS_ALPHA = (24, 0.0)         # with a transparency mode: exact
EXACT_GROUPS = ("Plasma quantity", "Wall quantity")     # and with these
#                                 less than opaque
PICKED = ("m:solids", "m:caps", "m:walls", "m:targets", "p:", "w:", "d:")
#                                 the opaque parts the view turns around
BAR_PIXELS = 96                 # width of a colour bar with its labels
BAR_TITLE = 13                  # characters per line of its title
BAR_GAP = 8                     # pixels between its title and the bar
BEHIND_VESSEL = ("Plasma quantity", "Wall quantity")    # cut at the vessel
#                                 of a device that has one (its clearance)


def _lit(q, spec):
    """Shading of a surface of a quantity: spec, none in the transparency
    mode (its colour exactly the one chosen, only its opacity varying)."""
    return dict(lighting=False) if q is not None and \
        q.get("transparent") else spec


def _nan(q, colour):
    """Where a quantity has no value: the colour given, transparent in
    the transparency mode."""
    return dict(nan_opacity=0.0) if q.get("transparent") else \
        dict(nan_color=colour)


SUPERSCRIPT = str.maketrans("0123456789-+.", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺·")


def _superscripts(text):
    """The exponents of units (m^-3, m^{-2}) as superscripts: the titles
    of the colour bars are plain text."""
    return re.sub(r"\^\{?([-+]?\d+(?:\.\d+)?)\}?",
                  lambda m: m.group(1).translate(SUPERSCRIPT), text or "")


def _bar_font():
    """A font file with the superscripts (DejaVu Sans of matplotlib), ""
    if none."""
    try:
        from matplotlib import font_manager
        return font_manager.findfont("DejaVu Sans", fallback_to_default=True)
    except Exception:
        return ""


def _offset(actor, factor=-3.0, units=-6.0):
    """Drawn over coincident surfaces (cut planes, lines on them)."""
    m = actor.GetMapper()
    m.SetRelativeCoincidentTopologyPolygonOffsetParameters(factor, units)
    m.SetRelativeCoincidentTopologyLineOffsetParameters(factor, units)


class Scene3D:
    """The actors of the scene on plotter, in their groups."""

    def __init__(self, plotter):
        self.pl = plotter
        self.actors = {}                # name -> (actor, group, opacity)
        self.bars = {}                  # name -> title of its colour bar
        self.factor = {g: 1.0 for g in GROUPS}
        self.keys = {}                  # part -> what it was built from
        self.sector = (0.0, np.pi)
        self.smooth = True
        self.text = (0.0, 0.0, 0.0)     # colour of the bar texts
        self.tracers = None
        self.fresh = False              # settle in the next frame's field
        self.tracer_opts = dict(n=5000, tail=10, size=1.5, speed=1.0,
                                log=True, born="quantity", fade=True)
        self.rng = np.random.default_rng(7)
        self.snap = None
        self.zcut = (None, None)        # heights kept (vertical cut)
        self.dark = False               # the theme (the device's colours)
        self.off_at_zero = set()        # groups not drawn at 0 % (device)

    # ----------------------------------------------------------- actors
    def add(self, name, mesh, group, opacity=1.0, offset=False, **kw):
        self.remove(name)
        if self.zcut != (None, None) and group != "Tracers" and \
                not name.startswith("h:"):  # the vertical cut (not on it)
            mesh = meshes.zclip(mesh, *self.zcut)
        device = None if self.snap is None else self.snap.device
        if group in BEHIND_VESSEL and device is not None and \
                device.vessel3d:        # the vessel first
            mesh = device.clip(mesh, group)
        if mesh is None or mesh.n_points == 0:
            return None
        if group in self.off_at_zero and self.factor.get(group, 1.0) <= 0.0:
            return None                 # a device's group at 0 %: off
        kw.setdefault("pickable", name.startswith(PICKED))
        kw.setdefault("show_scalar_bar", False)
        a = self.pl.add_mesh(mesh, name=name, opacity=opacity *
                             self.factor.setdefault(group, 1.0),
                             render=False, **kw)
        if offset:
            _offset(a)
        bar = kw.get("scalar_bar_args") if kw["show_scalar_bar"] else None
        if bar is not None:
            self.bars[name] = bar["title"]
            b = self.pl.scalar_bars[bar["title"]]
            b.SetBarRatio(0.25)
            b.SetUseOpacity(True)       # the transparency mode as drawn
            b.SetTextPositionToPrecedeScalarBar()   # labels inside
            b.SetVerticalTitleSeparation(BAR_GAP)   # title off the bar
            font = _bar_font()          # one with the superscripts
            for t in (b.GetTitleTextProperty(), b.GetLabelTextProperty()) \
                    if font else ():
                t.SetFontFamily(4)      # VTK_FONT_FILE
                t.SetFontFile(font)
        self.actors[name] = (a, group, opacity)
        return a

    def remove(self, name):
        if name in self.actors:
            self.pl.remove_actor(self.actors.pop(name)[0], render=False)
        title = self.bars.pop(name, None)   # else kept for the next one
        if title is not None and title in self.pl.scalar_bars:
            self.pl.remove_scalar_bar(title, render=False)

    def remove_part(self, prefix):
        for name in [n for n in self.actors if n.startswith(prefix)]:
            self.remove(name)

    def _peeling(self):
        """The see-through layers sorted exactly in the transparency mode
        and while a quantity is less than opaque (else its cut faces are
        lost among the shells behind them), else the faster peeling."""
        exact = getattr(self, "alpha", False) or any(
            self.factor.get(g, 1.0) < 1.0 for g in EXACT_GROUPS)
        if exact != getattr(self, "exact", None):
            self.exact = exact
            self.pl.enable_depth_peeling(*(PEELS_ALPHA if exact else PEELS))

    def set_factor(self, group, f):
        """The opacity of a group (0 to 1), multiplying each actor's."""
        self.factor[group] = f
        self._peeling()
        for a, g, base in self.actors.values():
            if g == group:
                (a.GetTextProperty() if hasattr(a, "GetTextProperty")
                 else a.GetProperty()).SetOpacity(base * f)

    def bar(self, title):
        """The colour bar of the quantity shown, at the right."""
        w = min(0.3, BAR_PIXELS / max(self.pl.window_size[0], 1))
        return dict(title=textwrap.fill(_superscripts(title), BAR_TITLE),
                    vertical=True,
                    n_labels=5, fmt="%.3g", position_x=0.99 - w,
                    position_y=0.08, width=w, height=0.80, color=self.text,
                    title_font_size=11, label_font_size=11,
                    unconstrained_font_size=True)

    # ------------------------------------------------------------ build
    def update(self, snap, sector=None, zcut=None):
        """Build the parts that changed since the last update (all of
        them for another sector or vertical cut)."""
        if sector is not None and sector != self.sector:
            self.sector, self.keys = sector, {}
        if zcut is not None and tuple(zcut) != self.zcut:
            self.zcut, self.keys = tuple(zcut), {}
        self.snap = snap
        p0, p1 = self.sector
        self.alpha = any((getattr(snap, k) or {}).get("transparent") for k
                         in ("plasma", "wall", "vector"))
        self._peeling()
        for part, key, build in (
                ("machine", snap.machine_key, self._machine),
                ("plasma", snap.plasma_key, self._plasma),
                ("flux", snap.flux_key, self._flux),
                ("cut", (snap.machine_key, snap.plasma_key, snap.flux_key),
                 self._cut),
                ("wall", snap.wall_key, self._wall),
                ("vector", snap.vector_key, self._vector),
                ("chords", snap.chords_key, self._chords),
                ("sightlines", snap.sightlines_key, self._sightlines),
                ("magnetic", (snap.magnetic_key, snap.flux_key),
                 self._magnetic)):
            if self.keys.get(part) != key:
                self.keys[part] = key
                build(snap, p0, p1)
        v = snap.vector
        if v is not None and v.get("movie") and self.tracers is not None \
                and v["field"] is not self.tracers.target:
            self._frame(v)              # another frame of the movie

    def _ends(self, p0, p1):
        return (p0,) if revolve.full(p0, p1) else (p0, p1)

    def _planes(self, p0, p1, offset=PLANE_OFFSET):
        """The planes of the plasma quantity and of the grids on the cut
        faces (offset: of the flux surface lines, over them): just outside
        the sector, over the end caps."""
        if revolve.full(p0, p1):
            return (p0 - offset,)
        return (p0 - offset, p1 + offset)

    def _machine(self, s, p0, p1):
        self.remove_part("m:")
        lay = s.layers
        ends = self._ends(p0, p1)
        q0, q1 = (p0, p1) if revolve.full(p0, p1) else \
            (p0 - SOLID_OFFSET, p1 + SOLID_OFFSET)     # the structure:
        solid_ends = self._ends(q0, q1)     # its cut faces over the quantity
        spec = dict(smooth_shading=self.smooth, split_sharp_edges=True,
                    specular=0.6, specular_power=18.0, ambient=0.2,
                    diffuse=0.8)
        self.remove_part("d:")
        device = s.device
        if device is None or not device.vessel3d:   # else the device's
            vessel = [revolve.offset(p, 0.004 * s.size) for p in s.outer] \
                + s.vessel
            self.add("m:vessel", meshes.surface(vessel, p0, p1,
                                                closed=True),
                     "Vessel", 0.2, color=VESSEL, **spec)
            self.add("m:vessel_out", meshes.outlines(vessel, ends),
                     "Vessel", 0.55, color="black", line_width=0.8)
        if device is not None:          # its parts (machine, coils)
            for name, group, mesh, opacity, kw in device.parts3d(
                    q0, q1, self.dark):
                kw = dict(kw, color={"structure": SOLID[self.dark],
                                     "cap": SOLID[self.dark]}.get(
                    kw.get("color"), kw.get("color")))
                self.add("d:" + name, mesh, group, opacity, **kw)
        if lay["structure"]["visible"]:
            self.add("m:solids", meshes.surface(s.solids, q0, q1,
                                                closed=True),
                     "Structure", 1.0, color=SOLID[self.dark], **spec)
            if not revolve.full(p0, p1):
                self.add("m:caps", meshes.caps(s.solids, solid_ends),
                         "Structure", 0.98, color=SOLID[self.dark],
                         lighting=False, offset=True)
                self.add("m:cut", meshes.outlines(s.solids, solid_ends),
                         "Structure", 0.55, color="black", line_width=1.0,
                         offset=True)
            self.add("m:walls", meshes.surface(s.walls, q0, q1),
                     "Structure", 1.0, color=STRUCTURE, **spec)
        if lay["targets"]["visible"] and s.targets is not None:
            self.add("m:targets", meshes.wall_strip(s.targets[0], None, p0,
                                                    p1, *s.targets[1:]),
                     "Structure", 1.0, color=lay["targets"]["color"],
                     **spec)
        for key in ("xpoints", "opoints"):
            if lay[key]["visible"]:
                for k, (r, z) in enumerate(getattr(s, key)):
                    self.add("m:%s%d" % (key, k), meshes.ring(r, z, p0, p1),
                             "Structure", 1.0, color=lay[key]["color"],
                             line_width=RING_PX * lay[key]["ring"],
                             render_lines_as_tubes=True)
        for key in ("midplanes", "grid", "eirene"):
            seg = getattr(s, key)
            if lay[key]["visible"] and seg is not None and len(seg):
                self.add("m:" + key, meshes.segments(seg, self._planes(
                    p0, p1)), "Structure", 0.9 if key == "midplanes" else
                    0.15,
                         color=lay[key]["color"],
                         line_width=1.5 if key == "midplanes" else 0.5,
                         offset=True)

    def _flux(self, s, p0, p1):
        """Separatrices and flux surfaces: their lines on the cut faces,
        each in the colour of its layer (the separatrices over the flux
        surfaces), and transparent shells (opacity by rho_p, no shell for
        a separatrix on a flux surface shown) in the colour of the flux
        surfaces, or with a plasma quantity in its colours (its values
        along the surface). In the transparency mode the open flux
        surfaces (rho_p > 1) are shells of the quantity of their own, at
        the rho_p of SHELL_RHO (shown or not as flux surfaces), instead of
        those of the layer: the quantity is seen through the whole angle
        shown in the scrape-off layer too."""
        self.remove_part("f:")
        lay, q = s.layers, s.plasma
        alpha = q is not None and q.get("transparent") and bool(s.shells)
        shown = [rho for rho, _ in s.flux] if lay["flux"]["visible"] else []
        spec = dict(smooth_shading=self.smooth, specular=0.6,
                    specular_power=18.0, ambient=0.2, diffuse=0.8)
        for k, (rho, ln) in enumerate(s.shells if alpha else ()):
            if rho > OPEN:        # open: its own shells
                self._shell("f:q%d" % k, rho, ln, q, lay, spec, p0, p1)
        for key, lines, width in (
                ("separatrices", s.separatrices,
                 line_width(lay, "separatrices")),
                ("flux", s.flux, line_width(lay, "flux"))):
            if not lay[key]["visible"] or not lines:
                continue
            sep = key == "separatrices"
            mesh = meshes.outlines([ln for _, ln in lines], self._planes(
                p0, p1, SEP_OFFSET if sep else LINE_OFFSET), closed=False)
            if mesh is not None:
                a = self.add("f:%s_lines" % key, mesh, "Flux surfaces", 1.0,
                             line_width=width, offset=True,
                             color=lay[key]["color"])
                if sep and a is not None:
                    _offset(a, -4.0, -12.0)
            for k, (rho, ln) in enumerate(lines):
                if sep and any(abs(f - rho) <= 1e-4 for f in shown) or \
                        alpha and rho > OPEN:
                    continue
                self._shell("f:%s%d" % (key, k), rho, ln, q, lay, spec,
                            p0, p1)

    def _shell(self, name, rho, ln, q, lay, spec, p0, p1):
        """The shell of a flux surface line: in the colour of the flux
        surfaces, or the values of the plasma quantity q along it."""
        if np.hypot(*np.diff(ln, axis=0).T).sum() <= 0.04:
            return
        op = float(np.interp(rho, SHELL_RHO, SHELL_OPACITY)) if \
            np.isfinite(rho) else SHELL_OPACITY[-1]
        if q is not None:
            self.add(name, meshes.shell(ln, meshes.along(q["plane"], ln),
                                        p0, p1),
                     "Flux surfaces", op, scalars="values", cmap=q["cmap"],
                     clim=q["clim"], log_scale=q["log"],
                     **_nan(q, lay["flux"]["color"]), **_lit(q, spec))
        else:
            self.add(name, meshes.surface([ln], p0, p1), "Flux surfaces",
                     op, color=lay["flux"]["color"], **spec)

    def _plasma(self, s, p0, p1):
        """The plasma quantity on the cut faces, just outside the sector,
        interpolated between the nodes, unlit, and on its borders (outer,
        core boundary, the flux surfaces of its band of rho_p) turned
        around the axis; opaque (no value: the background). In the
        transparency mode only on the cut faces (its borders would close
        the plasma in shells hiding it: through the angle shown it is on
        the flux surfaces, _flux), no value transparent."""
        self.remove_part("p:")
        q = s.plasma
        if q is None:
            return
        kw = dict(scalars="values", cmap=q["cmap"], clim=q["clim"],
                  log_scale=q["log"], **_nan(q, s.background))
        for k, phi in enumerate(self._planes(p0, p1)):
            self.add("p:%d" % k, meshes.field(q["plane"], phi),
                     "Plasma quantity", 1.0, lighting=False,
                     smooth_shading=False, offset=True,
                     show_scalar_bar=k == 0,
                     scalar_bar_args=self.bar(q["label"]), **kw)
        for k, border in enumerate(() if q.get("transparent") else
                                   q["borders"]):   # transparency: closed
            self.add("p:border%d" % k, meshes.shell(*border, p0, p1),
                     "Plasma quantity", 1.0, **_lit(q, dict(
                         smooth_shading=self.smooth, specular=0.6,
                         specular_power=18.0, ambient=0.2, diffuse=0.8)),
                     **kw)

    def _cut(self, s, p0, p1):
        """On each height of the vertical cut: the closed parts of the
        structure filled where it cuts them, the plasma quantity (its
        values along the cut, turned around the axis), the separatrices
        and flux surfaces crossing it as arcs in the colours of their
        lines."""
        self.remove_part("h:")
        lay, q = s.layers, s.plasma
        for k, z in enumerate(h for h in self.zcut if h is not None):
            name = "h:%d:" % k
            if lay["structure"]["visible"]:
                rings = []
                for p in s.solids:
                    r = np.sort(meshes.crossings(np.vstack((p, p[:1])), z))
                    rings += [(a, b, 0.0, 0.0) for a, b in
                              zip(r[0::2], r[1::2])]
                self.add(name + "caps", meshes.annuli(rings, z, p0, p1),
                         "Structure", 0.98, color=SOLID[self.dark],
                         lighting=False,
                         offset=True)
            if q is not None:
                cut = q["plane"].slice(normal="y", origin=(0.0, z, 0.0))
                if cut.n_cells:
                    ends = cut.lines.reshape(-1, 3)[:, 1:]
                    r, v = cut.points[:, 0], cut.point_data["values"]
                    rings = [(r[a], r[b], v[a], v[b]) for a, b in ends]
                    self.add(name + "plasma", meshes.annuli(rings, z, p0, p1),
                             "Plasma quantity", 1.0, scalars="values",
                             cmap=q["cmap"], clim=q["clim"],
                             log_scale=q["log"], lighting=False,
                             offset=True, **_nan(q, s.background))
            for key, lines, width in (
                    ("separatrices", s.separatrices,
                     line_width(lay, "separatrices")),
                    ("flux", s.flux, line_width(lay, "flux"))):
                if not lay[key]["visible"] or not lines:
                    continue
                radii = []
                for _, ln in lines:
                    radii += list(meshes.crossings(ln, z))
                mesh = meshes.arcs(radii, z, p0, p1)
                if mesh is None:
                    continue
                a = self.add(name + key, mesh, "Flux surfaces", 1.0,
                             line_width=width, offset=True,
                             color=lay[key]["color"])
                if key == "separatrices" and a is not None:
                    _offset(a, -4.0, -12.0)     # over the flux surfaces

    def _wall(self, s, p0, p1):
        """The wall quantity on the wall elements turned around the axis,
        just off them towards the plasma, over the structure (the wall
        heat along the tiles, with their gaps and tilts)."""
        self.remove_part("w:")
        q = s.wall
        if q is None:
            return
        mesh = meshes.tile_strip(q["segments"], q["tiles"], p0, p1,
                                 q["normals"], q["lifts"]) if \
            q.get("tiles") is not None else meshes.wall_strip(
                q["segments"], q["values"], p0, p1, q["normals"],
                q["lifts"])
        a = self.add("w:strip", mesh, "Wall quantity", 1.0,
                     scalars="values", cmap=q["cmap"], clim=q["clim"],
                     log_scale=q["log"], lighting=False,
                     show_scalar_bar=True, **_nan(q, STRUCTURE),
                     scalar_bar_args=self.bar(q["label"]))
        if a is not None:
            _offset(a, -6.0, -60.0)     # wins over the surfaces it lies on
        sep = s.layers["separatrices"]  # midplanes, strike points: on the
        d = MARK_SIZE * s.size          # cut faces, over the quantity there
        for k, ((r, z), colour) in enumerate(q.get("marks", ())):
            for j, phi in enumerate(self._planes(p0, p1, 1.5 * LINE_OFFSET)):
                corners = revolve.on_plane([(r + d, z), (r, z + d), (r - d, z),
                                            (r, z - d)], phi)
                self.add("w:mark%d_%d" % (k, j), pv.PolyData(
                    corners, faces=[4, 0, 1, 2, 3]), "Wall quantity", 1.0,
                    color=colour, lighting=False)
                self.add("w:markedge%d_%d" % (k, j), meshes.polylines(
                    [np.vstack((corners, corners[:1]))]), "Wall quantity",
                    1.0, color=s.background[:3], line_width=1.5)

    def pointer(self, place):
        """The place of the wall under the mouse on the wall profile
        ((point, inward unit normal) in R, Z, or None): an arrow inside the
        wall pointing at it, normal to it, on each cut plane shown, over
        what is there."""
        self.remove_part("w:pointer")
        if place is None or self.snap is None or self.sector is None:
            return
        p, n = (np.asarray(v, float) for v in place)
        length = POINTER * self.snap.size
        t = np.array((-n[1], n[0]))
        base = p + 0.4 * length * n
        tail = p + length * n
        head = [p, base + 0.2 * length * t, base - 0.2 * length * t]
        shaft = [base + 0.06 * length * t, tail + 0.06 * length * t,
                 tail - 0.06 * length * t, base - 0.06 * length * t]
        outline = [p, head[1], shaft[0], shaft[1], shaft[2], shaft[3],
                   head[2], p]
        p0, p1 = self.sector
        for j, phi in enumerate(self._planes(p0, p1, 2.0 * LINE_OFFSET)):
            corners = revolve.on_plane(head + shaft, phi)
            a = self.add("w:pointer%d" % j, pv.PolyData(
                corners, faces=[3, 0, 1, 2, 4, 3, 4, 5, 6]), "Wall quantity",
                1.0, color=self.text, lighting=False)
            if a is not None:
                _offset(a, -10.0, -100.0)
            a = self.add("w:pointeredge%d" % j, meshes.polylines(
                [np.asarray(revolve.on_plane(outline, phi))]),
                "Wall quantity", 1.0, color=self.snap.background[:3],
                line_width=1.5)
            if a is not None:
                _offset(a, -10.0, -100.0)

    def _chords(self, s, p0, p1):
        """The chords: straight lines between their ends (an end on a cut
        face moved in front of the plasma quantity there), a ball at the
        start, a cone at the end, the number beyond it (out of the sector
        for an end on a cut face: in front of the plasma quantity)."""
        self.remove_part("c:")
        h = 0.025 * s.size
        for k, a, b, (colour, width, _, number) in s.chords:
            ends, out = [], None     # out of the sector at the end
            for r, z, phi in (a, b):
                if abs(phi - p0) < 1e-9:
                    out = np.array([np.sin(p0), -np.cos(p0), 0.0])
                    phi = p0 - 2.0 * PLANE_OFFSET
                elif abs(phi - p1) < 1e-9:
                    out = np.array([-np.sin(p1), np.cos(p1), 0.0])
                    phi = p1 + 2.0 * PLANE_OFFSET
                else:
                    out = None
                ends.append(np.array(revolve.on_plane([(r, z)], phi)[0]))
            d = ends[1] - ends[0]
            length = float(np.linalg.norm(d))
            if not length > 0:
                continue
            d = d / length
            c = "c:%d:" % k
            self.add(c + "line", meshes.polylines([np.array(ends)]),
                     "Chords", 1.0, color=colour, line_width=2.0 + 2.0 * width,
                     render_lines_as_tubes=True)
            self.add(c + "start", pv.PolyData(ends[0][None]), "Chords", 1.0,
                     color=colour, point_size=8.0 + 3.0 * width,
                     render_points_as_spheres=True)
            self.add(c + "end", pv.Cone(center=ends[1] - 0.5 * h * d,
                                        direction=d, height=h,
                                        radius=0.3 * h, resolution=16),
                     "Chords", 1.0, color=colour)
            if number:
                self._text(c + "number", ends[1] + 0.8 * h * (
                    d if out is None else out), "%d" % k, colour, "Chords")

    def _sightlines(self, s, p0, p1):
        """The lines of sight of a device page (straight lines in space,
        as they are, not cut by the sector) and the places where its
        channels measured, in their looks."""
        self.remove_part("s:")
        for k, lines, places, look in s.sightlines:
            if not look.get("show", True):
                continue
            c = "s:%s:" % k
            mesh = meshes.polylines(lines)
            if mesh is not None:
                self.add(c + "lines", mesh, "Lines of sight", 1.0,
                         color=mcolors.to_rgb(look.get("colour", "#000000")),
                         line_width=1.0 + look.get("width", 1.0),
                         render_lines_as_tubes=True)
            if look.get("points", True) and look.get("marker") != "None" \
                    and len(places):
                self.add(c + "places", pv.PolyData(np.asarray(places, float)),
                         "Lines of sight", 1.0,
                         color=mcolors.to_rgb(look.get("marker_colour", "#000000")),
                         point_size=2.0 + look.get("marker_size", 3.0),
                         render_points_as_spheres=True)

    def _magnetic(self, s, p0, p1):
        """The field line picked in 3D as a helix (in its colour, or in
        its colour map of the parallel or poloidal length or the toroidal
        turns from where it starts, anticlockwise in the 2D plot), a ball
        at the point picked; rings at the O-point with cones along the
        plasma current and, above it, along the toroidal field, cones of
        the poloidal field on a circle around it in front of the first cut
        face."""
        self.remove_part("g:")
        m = s.magnetic
        if m is None:
            return
        h = 0.02 * s.size
        if m["line"] is not None:
            line, phi0, look, by = m["line"]
            pts, k0 = line.anticlockwise()
            mesh = meshes.polylines([fieldlines.to_3d(pts, phi0)])
            kw = dict(color=look[0])
            if by is not None:
                mesh.point_data["v"] = fieldlines.along(pts)[by]
                kw = dict(scalars="v", cmap=look[3])
            self.add("g:line", mesh, "Field lines", 1.0,
                     line_width=1.5 + 1.5 * look[1],
                     render_lines_as_tubes=True, **kw)
            self.add("g:start", pv.PolyData(fieldlines.to_3d(
                pts[k0:k0 + 1], phi0)), "Field lines", 1.0,
                color=look[0], point_size=6.0 + 3.0 * look[1],
                render_points_as_spheres=True)
        d, dst = m["directions"], m["dstyle"]
        if d is not None:
            self._directions(d, dst, h, p0, p1)

    def _directions(self, d, st, h, p0, p1):
        (r0, z0), rr = d["hole"]
        rr = max(rr, 0.05)
        phis = np.linspace(p0, p1, 9)[1:-1] if not revolve.full(p0, p1) \
            else np.linspace(0.0, 2.0 * np.pi, 9)[:-1]
        for name, z, sign, label in (("ip", z0, d["ip"], "I_p"),
                                     ("bt", z0 + 0.5 * rr, d["btor"],
                                      "B_tor")):
            self.add("g:%s_ring" % name, meshes.ring(r0, z, p0, p1),
                     "Field lines", st.alpha, color=st.color,
                     line_width=1.5 + 1.5 * st.width,
                     render_lines_as_tubes=True)
            for k, phi in enumerate(phis):     # +: clockwise from above
                c = np.array([r0 * np.cos(phi), r0 * np.sin(phi), z])
                t = -sign * np.array([-np.sin(phi), np.cos(phi), 0.0])
                self.add("g:%s%d" % (name, k), pv.Cone(
                    center=c, direction=t, height=1.5 * h, radius=0.5 * h,
                    resolution=16), "Field lines", st.alpha,
                    color=st.color)
            self._text("g:%s_label" % name, revolve.on_plane(
                [(r0, z + 0.25 * rr)], phis[len(phis) // 2])[0], label,
                st.color, "Field lines")
        a = np.linspace(0.0, 2.0 * np.pi, 7)[:-1]
        sense = -1.0 if d["bpol_clockwise"] else 1.0
        phi = p0 - 2.0 * LINE_OFFSET            # in front of the cut face
        t = np.linspace(0.0, 2.0 * np.pi, 73)
        self.add("g:bp_circle", meshes.polylines([revolve.on_plane(
            np.column_stack((r0 + 0.65 * rr * np.cos(t),
                             z0 + 0.65 * rr * np.sin(t))), phi)]),
            "Field lines", st.alpha, color=st.color,
            line_width=1.5 + 1.5 * st.width, render_lines_as_tubes=True)
        for k, t in enumerate(a):
            rz = (r0 + 0.65 * rr * np.cos(t), z0 + 0.65 * rr * np.sin(t))
            drz = sense * np.array([-np.sin(t), np.cos(t)])
            c = revolve.on_plane([rz], phi)[0]
            v = np.array([drz[0] * np.cos(phi), drz[0] * np.sin(phi),
                          drz[1]])
            self.add("g:bp%d" % k, pv.Cone(center=c, direction=v,
                                           height=1.5 * h, radius=0.5 * h,
                                           resolution=16),
                     "Field lines", st.alpha, color=st.color)
        self._text("g:bp_label", revolve.on_plane([(r0, z0 + 0.8 * rr)],
                                                  phi)[0], "B_pol", st.color,
                   "Field lines")

    def _text(self, name, point, text, colour, group):
        """text facing the screen at the point (x, y, z), hidden where
        something is in front of it (depth tested), in group."""
        from vtkmodules.vtkRenderingCore import vtkBillboardTextActor3D
        self.remove(name)
        a = vtkBillboardTextActor3D()
        a.SetInput(text)
        a.SetPosition(*np.asarray(point, float))
        tp = a.GetTextProperty()
        tp.SetColor(*mcolors.to_rgb(colour))
        tp.SetFontSize(14)
        tp.SetJustificationToCentered()
        tp.SetVerticalJustificationToCentered()
        tp.SetOpacity(self.factor[group])
        self.pl.add_actor(a, name=name, reset_camera=False, render=False)
        self.actors[name] = (a, group, 1.0)

    # ---------------------------------------------------------- tracers
    def _vector(self, s, p0, p1):
        self.remove_part("t:")
        self.tracers = None
        v = s.vector
        if v is None or v.get("field") is None:
            return
        o = self.tracer_opts
        f = v["field"]
        self.clim = self._clim(f, v["range"], v["log"])
        lines = s.lines.get(o["born"]) if o["born"] in births.LINES \
            else None
        if o["born"] in births.LINES and not lines:
            return                      # no such line: no tracers
        self.fresh = False              # made warm: steady already
        tr = self.tracers = Tracers(f, int(o["n"]), int(o["tail"]), p0, p1,
                                    self.rng, self.zcut,
                                    births.weight(o["born"]),
                                    FADE if o["fade"] else 0.0, lines,
                                    self.vref(), o["log"],
                                    v["range"][0] if v["range"] else 0.0,
                                    self.clim[0] if v["log"] else None,
                                    volume=o["born"] == "random",
                                    allowed=self._allowed(s.device),
                                    movie=bool(v.get("movie")))
        tr.warm_up(self.vref(), o["log"])     # no transient on screen
        n, t = tr.n, tr.tail
        idx = (np.arange(t)[None, :] * n + np.arange(n)[:, None])
        cells = np.hstack((np.full((n, 1), t), idx)).ravel()
        self.tails = pv.PolyData(tr.hist.reshape(-1, 3), lines=cells)
        self.tails.point_data["rgb"] = self._tail_colours()
        self.heads = pv.PolyData(tr.hist[0].copy())
        self.heads.point_data["speed"] = np.maximum(tr.mag, 1e-300)
        size = float(o["size"])
        self.add("t:tails", self.tails, "Tracers", 1.0, scalars="rgb",
                 rgb=True, render_lines_as_tubes=True,
                 line_width=2.5 * size)   # rgba in the transparency mode
        self.add("t:heads", self.heads, "Tracers", 1.0, scalars="speed",
                 cmap=v["cmap"], clim=self.clim, log_scale=v["log"],
                 render_points_as_spheres=True, point_size=7.0 * size,
                 show_scalar_bar=True,
                 scalar_bar_args=self.bar(v["label"]))

    def _frame(self, v):
        """The tracers go on towards the field of another frame (blended
        over the time a frame is shown), the colours in its range."""
        f = v["field"]
        self.clim = self._clim(f, v["range"], v["log"])
        if self.fresh:                  # a movie starts at this frame
            self.fresh = False
            self.tracers.settle_in(f, self.vref(), self.tracer_opts["log"])
        else:
            self.tracers.go_to(f, v.get("span", 0.0))
        a = self.actors.get("t:heads")
        if a is not None:
            a[0].mapper.scalar_range = self.clim

    @staticmethod
    def _allowed(device):
        """Where tracers may be: before the vessel of the device."""
        if device is None or not device.vessel3d:
            return None
        return lambda pts: np.asarray(device.clearance(pts)) >= 0.0

    def vref(self):
        f = self.snap.vector["field"]
        return float(self.tracer_opts["speed"]) * f.size / 4.0

    @staticmethod
    def _clim(f, given, log):
        return colour_range(f, given, log)

    def _tail_colours(self):
        v, tr = self.snap.vector, self.tracers
        lo, hi = self.clim
        m = np.clip(np.where(np.isfinite(tr.mag), tr.mag, lo), lo, hi)
        x = np.log(m / lo) / np.log(hi / lo) if v["log"] \
            else (m - lo) / (hi - lo)
        rgba = np.asarray(v["cmap"](x))
        if v.get("transparent"):        # one colour, fading out along the
            c = tr.colors(rgba[:, :3], rgba[:, :3])     # tail
            a = tr.colors(rgba[:, 3:], np.zeros(1))
            return (np.clip(np.hstack((c, a)), 0, 1) * 255).astype(np.uint8)
        c = tr.colors(rgba[:, :3], np.asarray(self.snap.background)[:3])
        return (np.clip(c, 0, 1) * 255).astype(np.uint8)

    def step(self, dt):
        """Move the tracers by dt seconds; True if there are any (none
        while the scene is built again without a vector: they wait)."""
        tr = self.tracers
        if tr is None or self.snap is None or self.snap.vector is None:
            return False
        tr.step(dt, self.vref(), self.tracer_opts["log"])
        self.tails.points = tr.hist.reshape(-1, 3)
        self.tails.point_data["rgb"] = self._tail_colours()
        self.heads.points = tr.hist[0].copy()
        self.heads.point_data["speed"] = np.maximum(tr.mag, 1e-300)
        return True

    def restart(self, now):
        """A movie starts at its first position: the tracers in a steady
        state of its frame, now (it is the frame shown) or when it is
        drawn."""
        tr = self.tracers
        if tr is None or not tr.movie or self.snap is None or \
                self.snap.vector is None:
            return
        self.fresh = not now
        if now:
            tr.settle_in(tr.target, self.vref(), self.tracer_opts["log"])
            self.step(0.0)

    def rebuild_tracers(self):
        if self.snap is not None:
            self.keys.pop("vector", None)
            self.update(self.snap)
