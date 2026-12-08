"""The device of a run, recognised from its geometry: the tab of a device
only for its runs, and only with the data library of the device in the
Python of the GUI (install_solpsviewer AUG: pyaug; pip install <clone>
--config-settings devices=AUG, libraries.py); without the library nothing
is checked. Only ASDEX Upgrade (AUG) for now.

The checks follow the machine, not one equilibrium or grid: the magnetic
axis, the first wall (structure.dat or mesh.extra) seen from the middle of
the vessel, the separatrix at the height of the axis and the divertor
targets, each within several centimetres, so that any topology (single or
double null, limiter), grid extent and wall detail of the device passes.
Every check the run allows must hold, and the wall or the separatrix must
be known.

For a recognised run, the library of the device may add graphics of the
machine (extension): its module MODULES[device] has attach(solids,
domain[, structure]), solids the closed parts of the structure as the 2D
plot fills them, domain the boundary loops of the EIRENE triangles (of the
B2.5 cells without EIRENE: where the run has values), both (n, 2) polygons
R, Z in m, structure all its segments (n, 4: R0, Z0, R1, Z1, m; passed
when attach takes it), returning None (nothing to add) or an object
with:
  covers: indices of the solids it draws itself (neither filled in 2D nor
      built in 3D by the GUI);
  covers3d: indices of the solids it draws itself in 3D only;
  draw2d(ax, dark, zorder): its artists on the 2D plot (added to ax at
      that zorder, in the colours of the theme), drawn with the structure;
  groups3d: [(name, default %)] opacity groups of its own (a slider each,
      3D view, under the vessel, from 0 %: at 0 % the group is not drawn);
  options3d: [(key, label, tooltip)] its on/off options (check boxes of the
      3D view, only for it); option(key), set_option(key, on): their
      states (kept by it, per run); its 3D parts follow them;
  vessel3d: True when its 3D parts hold the vessel (then not the outer
      boundary of the grid);
  parts3d(phi0, phi1, dark): its 3D parts over the sector (radians; the
      cut planes at both ends): [(name, group, mesh, opacity, options of
      add_mesh; the colours "structure" and "cap" those of the GUI's
      structure)], group one of plot3d.GROUPS or of groups3d;
  clip(mesh, group): a mesh of the plasma or wall quantity (group) of the
      3D view as the device shows it (cut before its vessel: the vessel
      first; the device may cut or extend it further);
  clearance(points): for points (n, 3) the free space before the vessel
      (m, < 0 in or behind it): tracers are shown only where it is >= 0;
  switch (optional): (label, tooltip) of a check box in the group Plot
      under View (only for it), unchecked at first: its graphics (2D and
      3D) only while checked, else the plots of any device;
  page(host) (optional): the page of the device tab (a widget), host the
      DeviceHost of devicehost.py (the run as plain data, its cell fields,
      plots, the places compared glowing on the 2D plot, the line shapes
      of the spectra, settings)."""

import importlib
import importlib.util
import inspect
import sys
import traceback

import numpy as np

from .libraries import LIBRARIES    # device: its data library

MODULES = {"AUG": "pyaug.solpsviewer"}  # device: its graphics module

AUG_AXIS = ((1.55, 1.85), (-0.20, 0.30))    # R, Z of the magnetic axis (m)
AUG_CENTRE = (1.70, 0.05)       # rays from here to the first wall
# direction of the ray (degrees from +R, anticlockwise): the distance to
# the first wall (m), lowest and highest: the top, the inner wall above,
# at and below the midplane, the lower divertor (DivI to DivIII); not
# outwards, where the outer limiters are missing in some structures
AUG_WALL = ((90, 0.97, 1.14), (135, 0.75, 0.89), (180, 0.60, 0.72),
            (225, 0.78, 0.94), (270, 0.85, 1.12))
AUG_SEPARATRIX = ((1.00, 1.35), (1.95, 2.25))   # R inner, outer at the axis
AUG_DIVERTORS = (((1.05, 1.85), (-1.30, -0.55)),    # R, Z of the target
                 ((1.05, 1.85), (0.70, 1.30)))      # middles: lower, upper
FAN = np.radians(np.linspace(-6.0, 6.0, 13))    # rays around each one


def installed(device):
    """The data library of the device in this Python (not imported)."""
    try:
        return importlib.util.find_spec(LIBRARIES[device]) is not None
    except (ImportError, ValueError):
        return False


def recognise(run):
    """The device of the run ("AUG") when its library is installed and
    the run looks like one of that device, else None."""
    if run is None or not installed("AUG"):
        return None
    try:
        checks = aug_checks(run)
    except Exception:               # whatever the run holds: no device
        return None
    return "AUG" if passed(checks) else None


SHOWN = [False]                 # the check box of a device's switch


def graphics(run):
    """extension(run), but None while its switch is unchecked."""
    g = extension(run)
    if g is not None and getattr(g, "switch", None) and not SHOWN[0]:
        return None
    return g


def extension(run):
    """The graphics of the device of the run (the object of its module's
    attach, module docstring), or None: another device, no library, no
    module (an older library) or nothing to add; built once per run."""
    if run is None:
        return None
    if "device_graphics" not in vars(run):
        run.device_graphics = None
        device = recognise(run)
        name = MODULES.get(device)
        if name is not None and importlib.util.find_spec(name) is not None:
            from .plot import shapes
            from .tools import revolve
            seg = next((s for s in (run.layers.get(k) for k in (
                "structure", "vessel")) if s is not None and len(s)),
                np.zeros((0, 4)))
            g, t = run.geometry, run.trimesh
            edges = revolve.boundary_edges(
                np.asarray(t.x), np.asarray(t.y), t.triangles) if t is not \
                None else revolve.boundary_edges(g.vx[:, 0], g.vx[:, 1],
                                                 g.triangles)
            try:
                attach = importlib.import_module(name).attach
                args = (shapes.solid(seg, g.centres), revolve.loops(edges))
                if len(inspect.signature(attach).parameters) > 2:
                    args += (np.asarray(seg, float),)   # the structure too
                run.device_graphics = attach(*args)
            except Exception:           # the GUI goes on without them
                print("solpsviewer: no %s graphics (%s):" % (device, name),
                      file=sys.stderr)
                traceback.print_exc()
    return run.device_graphics


def passed(checks):
    """Every check holds, the wall or the separatrix among them."""
    return all(c[1] for c in checks) and any(
        c[0].startswith(("wall", "separatrix")) for c in checks)


def aug_checks(run):
    """[(check, passed, value)] of the checks the run allows."""
    out = []
    o = None
    if run.psimap is not None:
        o = np.asarray(run.psimap.opoint, float)
        (r0, r1), (z0, z1) = AUG_AXIS
        out.append(("axis", bool(r0 <= o[0] <= r1 and z0 <= o[1] <= z1),
                    (round(float(o[0]), 3), round(float(o[1]), 3))))
    wall = _segments(run, "structure")
    if wall is None:
        wall = _segments(run, "vessel")
    if wall is not None:
        c = np.asarray(AUG_CENTRE, float)
        for deg, lo, hi in AUG_WALL:
            d = _first(wall, c, np.radians(deg))
            if np.isfinite(d):
                out.append(("wall %d" % deg, lo <= d <= hi, round(d, 3)))
    sep = _segments(run, "separatrices")
    if sep is not None:
        z = o[1] if o is not None else AUG_CENTRE[1]
        r = _crossings(sep, z)
        mid = o[0] if o is not None else AUG_CENTRE[0]
        inner, outer = r[r < mid], r[r > mid]
        if len(inner) and len(outer):
            (a0, a1), (b0, b1) = AUG_SEPARATRIX
            ri, ro = float(inner.max()), float(outer.min())
            out.append(("separatrix", a0 <= ri <= a1 and b0 <= ro <= b1,
                        (round(ri, 3), round(ro, 3))))
    if len(np.asarray(run.geometry.xpoints).reshape(-1)):
        for k, v in sorted(run.layers.items()):
            if not k.startswith("target: ") or v is None or not len(v):
                continue
            t = np.asarray(v, float).reshape(-1, 4)
            m = 0.5 * (t[:, :2] + t[:, 2:]).mean(0)
            out.append((k, any(r0 <= m[0] <= r1 and z0 <= m[1] <= z1 for
                               (r0, r1), (z0, z1) in AUG_DIVERTORS),
                        (round(float(m[0]), 3), round(float(m[1]), 3))))
    return out


def _segments(run, name):
    v = run.layers.get(name)
    if v is None or not len(v):
        return None
    return np.asarray(v, float).reshape(-1, 4)


def _first(seg, o, ang):
    """Distance from o to the first segment along the ray at ang: the
    median of a fan of rays around it (gaps and ports ignored); NaN when
    most rays meet nothing."""
    a, e = seg[:, :2] - o, seg[:, 2:] - seg[:, :2]
    out = []
    for f in ang + FAN:
        d = np.array([np.cos(f), np.sin(f)])
        den = d[0] * e[:, 1] - d[1] * e[:, 0]
        ok = np.abs(den) > 1e-12
        den = np.where(ok, den, 1.0)
        t = (a[:, 0] * e[:, 1] - a[:, 1] * e[:, 0]) / den
        u = (a[:, 0] * d[1] - a[:, 1] * d[0]) / den
        hit = ok & (t > 1e-9) & (u >= 0.0) & (u <= 1.0)
        out.append(t[hit].min() if hit.any() else np.nan)
    out = np.asarray(out)
    return float(np.median(out[np.isfinite(out)])) if \
        np.isfinite(out).sum() > len(out) // 2 else np.nan


def _crossings(seg, z):
    """R where the segments cross the height z."""
    z0, z1 = seg[:, 1], seg[:, 3]
    k = (np.minimum(z0, z1) <= z) & (np.maximum(z0, z1) > z)
    s = seg[k]
    f = (z - s[:, 1]) / (s[:, 3] - s[:, 1])
    return s[:, 0] + f * (s[:, 2] - s[:, 0])
