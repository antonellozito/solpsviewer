"""The 3D view in the place of the 2D plot: a PyVista render window (drawn
off screen into an image when Qt has no screen), its scene (plot3d/scene),
the camera in parallel projection, at first facing the cut face at the
start of the sector as the 2D plot shows the poloidal plane (R to the
right, Z up, the same extent), turned around its focal point by the
vertical and horizontal angles, moved with the mouse and the keys
(plot3d/navigate), the rendering options and the tracers moved by a
timer. While the camera of the Camera section is placed in it
(look_through), a perspective camera at its position instead, its moves
signalled (looked)."""

import os
import time

import numpy as np

from ..qt import QtCore, QtGui, QtWidgets, Signal
from .navigate import Navigator
from .scene import Scene3D
from ..tools.tracers import FRAME

FRAME_MS = round(1000 * FRAME)  # tracers: about 30 frames a second
DISTANCE = 3.2                  # camera distance, in sizes of the scene
MARGIN = 1.03                   # room around the scene fitted in the view
TEXT = {False: (0.0, 0.0, 0.0), True: (0.93, 0.93, 0.93)}  # dark theme
HARDWARE = ("Vessel", "Structure")  # made transparent: no SSAA (depth)
EXPORT_DPI = 150.0              # Save image: the window size at this dpi


class View3D(QtWidgets.QWidget):
    """The render window of the 3D view with its scene; orientation: the
    angles (vertical, horizontal) turned with the mouse."""

    orientation = Signal(float, float)
    looked = Signal()                   # the perspective camera moved

    def __init__(self, parent=None, image=False):
        super().__init__(parent)
        if image:                       # no OpenGL window here (a remote X
            os.environ.setdefault(      # display): EGL off screen
                "VTK_DEFAULT_OPENGL_WINDOW", "vtkEGLRenderWindow")
        import pyvista as pv
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.batch = QtWidgets.QApplication.platformName() in (
            "offscreen", "minimal")     # no window at all: no animation
        self.headless = self.batch or image
        if self.headless:               # no OpenGL in the window: an image
            self.pl = pv.Plotter(off_screen=True, window_size=(900, 700))
            self.pl.show(auto_close=False)  # renders from now on
            self.image = QtWidgets.QLabel()
            self.image.setAlignment(QtCore.Qt.AlignCenter)
            self.image.setSizePolicy(QtWidgets.QSizePolicy.Ignored,
                                     QtWidgets.QSizePolicy.Ignored)
            lay.addWidget(self.image)
            if image:                   # the mouse on the image
                self.navigator = Navigator(self, self.image)
        else:
            from pyvistaqt import QtInteractor
            self.pl = QtInteractor(self, auto_update=False)
            lay.addWidget(self.pl.interactor)
            self.pl.disable()           # the camera moved by Navigator
            self.navigator = Navigator(self, self.pl.interactor)
        self.scene = Scene3D(self.pl)
        self._fitted = False            # camera placed once there is a scene
        self._extent = None             # half width, height fitted, aspect
        self.pl.hide_axes()
        self.pl.enable_lightkit()
        self.pl.enable_parallel_projection()
        self.pl.enable_depth_peeling(number_of_peels=4, occlusion_ratio=0.12)
        self.angles = (0.0, 0.0)        # vertical, horizontal (degrees)
        self.looking = False            # the perspective camera of a tool
        self.aa = None                  # anti-aliasing applied
        self.render_opts = dict(aa="ssaa", smooth=True, edl=False,
                                ssao=False)
        self.set_rendering(**self.render_opts)
        self.dark = None
        self.paused = False
        self._last = None
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(FRAME_MS)
        self.timer.timeout.connect(self._tick)

    # ------------------------------------------------------------ scene
    def show_snapshot(self, snap, sector=None, dark=False, zcut=None):
        """The scene of snap (a sector (phi0, phi1) in radians: built again
        over it, the camera placed again; zcut: the heights kept, None no
        limit)."""
        if dark != self.dark:           # bars and background of the theme
            self.dark = dark
            self.scene.text = TEXT[dark]
            self.scene.dark = dark      # colours of a device's parts
            self.scene.keys = {}
        self.pl.set_background(snap.background)
        moved = sector is not None and sector != self.scene.sector
        self.scene.update(snap, sector, zcut)
        self._anti_aliasing()           # a transparency mode: no SSAA
        if (moved or not self._fitted) and not self.looking:
            self.restore()
        elif self.looking:
            self.pl.reset_camera_clipping_range()
        self._animate()
        self.render()

    def set_factor(self, group, f):
        sc = self.scene
        was = sc.factor.get(group, 1.0)
        sc.set_factor(group, f)
        if group in sc.off_at_zero and (was <= 0.0) != (f <= 0.0) and \
                sc.snap is not None:    # a device's group on or off
            sc.keys.pop("machine", None)
            sc.update(sc.snap)
        self._anti_aliasing()
        self.render()

    def set_tracers(self, **opts):
        """Tracer options (n, tail, size, speed, log); a new number or
        tail starts them again."""
        old = dict(self.scene.tracer_opts)
        self.scene.tracer_opts.update(opts)
        if any(old[k] != self.scene.tracer_opts[k] for k in
               ("n", "tail", "size", "log", "born", "fade")):
            self.scene.rebuild_tracers()
        self._animate()
        self.render()

    def set_paused(self, on):
        self.paused = bool(on)
        self._animate()

    # -------------------------------------------------------- rendering
    def _anti_aliasing(self):
        """The anti-aliasing asked for, but none while the plasma quantity
        is less than opaque, whatever is asked, and MSAA for SSAA while a
        quantity is in its transparency mode or the vessel or the structure
        is made transparent (SSAA drops the depth peeling: the see-through
        layers would be drawn over each other in any order)."""
        mode = self.render_opts["aa"]
        sc = self.scene
        if sc.factor.get("Plasma quantity", 1.0) < 0.999:
            mode = "none"
        elif mode == "ssaa" and (getattr(sc, "alpha", False) or any(
                sc.factor.get(g, 1.0) < 0.999 for g in HARDWARE)):
            mode = "msaa"
        if mode == self.aa:
            return
        pl = self.pl
        try:
            if mode == "none":
                pl.disable_anti_aliasing()
            else:
                if self.aa not in (None, "none", mode):
                    pl.disable_anti_aliasing()
                pl.enable_anti_aliasing(mode)
            self.aa = mode
        except Exception:               # a context without MSAA or SSAA
            try:
                pl.disable_anti_aliasing()
                self.aa = "none"
            except Exception:
                pass

    def set_rendering(self, aa="ssaa", smooth=True, edl=False, ssao=False):
        """Anti-aliasing (none, fxaa, msaa, ssaa), smooth shading,
        eye-dome lighting, ambient occlusion."""
        pl = self.pl
        o = self.render_opts
        o["aa"] = aa
        self._anti_aliasing()
        for on, enable, disable in (
                (edl, pl.enable_eye_dome_lighting,
                 pl.disable_eye_dome_lighting),
                (ssao, pl.enable_ssao, pl.disable_ssao)):
            try:
                enable() if on else disable()
            except (AttributeError, ValueError, RuntimeError):
                pass
        if smooth != o.get("smooth") and self.scene.snap is not None:
            self.scene.smooth = smooth
            for part in ("machine", "flux"):
                self.scene.keys.pop(part, None)
            self.scene.update(self.scene.snap)
        self.scene.smooth = smooth
        o.update(aa=aa, smooth=smooth, edl=edl, ssao=ssao)
        self.render()

    def _size(self):
        """The render window as large as the widget (off screen)."""
        if self.headless:
            w, h = max(self.width(), 64), max(self.height(), 64)
            if tuple(self.pl.window_size) != (w, h):
                self.pl.window_size = [w, h]

    def render(self):
        if not self.headless:
            self.pl.render()
            return
        self._size()
        self._rescale()
        self.pl.render()
        img = np.ascontiguousarray(self.pl.screenshot(return_img=True))
        self._img = img
        qi = QtGui.QImage(img.data, img.shape[1], img.shape[0],
                          3 * img.shape[1], QtGui.QImage.Format_RGB888)
        self.image.setPixmap(QtGui.QPixmap.fromImage(qi.copy()))

    def grab(self):
        """The view as shown: an RGB array (a frame of a movie file)."""
        self.render()
        if self.headless:
            return self._img[..., :3]
        return np.ascontiguousarray(np.asarray(self.pl.screenshot(
            return_img=True))[..., :3])

    def mark(self, point):
        """A small red ball at point (x, y, z) (the first end of a line
        drawn), or none."""
        self.pl.remove_actor("mark", render=False)
        if point is not None:
            import pyvista as pv
            self.pl.add_mesh(pv.PolyData(np.asarray(point, float)[None]),
                             name="mark", color="red", point_size=12.0,
                             render_points_as_spheres=True, pickable=False,
                             render=False)
        self.render()

    def screenshot(self, dpi):
        """The view as a QImage for a file of dpi dots per inch: rendered in
        tiles at a whole multiple of the window (VTK enlarges the texts
        with them; the line widths and point sizes of the scene enlarged
        here), smoothly reduced to the window times dpi / EXPORT_DPI. The
        window is never resized (on screen that changes what it shows)."""
        k = max(1.0, float(dpi) / EXPORT_DPI)
        n = int(np.ceil(k - 1e-9))
        self._widths(n)
        try:
            img = np.ascontiguousarray(np.asarray(self.pl.screenshot(
                return_img=True, scale=n))[..., :3])
        finally:
            self._widths(1.0 / n)
            self.render()
        h, w = img.shape[:2]
        qi = QtGui.QImage(img.data, w, h, 3 * w,
                          QtGui.QImage.Format_RGB888).copy()
        size = (max(1, round(w * k / n)), max(1, round(h * k / n)))
        if size != (w, h):
            qi = qi.scaled(size[0], size[1], QtCore.Qt.IgnoreAspectRatio,
                           QtCore.Qt.SmoothTransformation)
        return qi

    def _widths(self, f):
        """The line widths and point sizes of the scene times f."""
        if f == 1.0:
            return
        for a, _, _ in self.scene.actors.values():
            if hasattr(a, "GetProperty") and not hasattr(a,
                                                          "GetTextProperty"):
                prop = a.GetProperty()
                prop.SetLineWidth(prop.GetLineWidth() * f)
                prop.SetPointSize(prop.GetPointSize() * f)

    # ----------------------------------------------------------- camera
    def _direction(self):
        """(from the focal point to the camera, view up) of the angles:
        horizontal 0 faces the cut face at the start of the sector from
        outside it; the view up is Z, but for a camera within 3 degrees of
        the vertical the direction away from it."""
        v, h = self.angles
        az = self.scene.sector[0] - 0.5 * np.pi + np.radians(h)
        el = np.radians(v)
        d = np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el),
                      np.sin(el)])
        up = (-np.cos(az), -np.sin(az), 0.0) if abs(np.cos(el)) < 0.05 \
            else (0.0, 0.0, 1.0)
        return d, up

    def set_angles(self, vertical, horizontal):
        """The view turned to the angles around the focal point, at the
        same distance (zoom and pan kept)."""
        self.angles = (float(vertical), float(horizontal))
        cam = self.pl.camera
        f = np.asarray(cam.focal_point, float)
        dist = float(np.linalg.norm(np.asarray(cam.position, float) - f))
        if not np.isfinite(dist) or dist <= 1e-9:
            self.restore()
        else:
            d, up = self._direction()
            cam.position = tuple(f + dist * d)
            cam.up = up
            self.pl.reset_camera_clipping_range()
        self.render()
        if self.looking:
            self.looked.emit()

    def restore_view(self):
        if self.looking:
            return
        self.restore()
        self.render()

    def look_through(self, position, focal, up, view_angle):
        """A perspective camera at position (x, y, z) looking at focal,
        view up up, vertical view angle (degrees): the camera of the
        Camera section seen in the 3D view."""
        self.looking = True
        self.pl.disable_parallel_projection()
        self.pl.renderer.SetNearClippingPlaneTolerance(1e-4)
        cam = self.pl.camera
        cam.position = tuple(float(v) for v in position)
        cam.focal_point = tuple(float(v) for v in focal)
        cam.up = tuple(float(v) for v in up)
        cam.view_angle = float(view_angle)
        self.pl.reset_camera_clipping_range()
        self.render()

    def pose(self):
        """Position, focal point, view up and vertical view angle of the
        camera."""
        cam = self.pl.camera
        return (np.asarray(cam.position, float),
                np.asarray(cam.focal_point, float),
                np.asarray(cam.up, float), float(cam.view_angle))

    def stop_looking(self):
        """Back to the parallel projection, placed as at first."""
        if not self.looking:
            return
        self.looking = False
        self.pl.renderer.SetNearClippingPlaneTolerance(0.01)
        self.pl.enable_parallel_projection()
        self.restore()
        self.render()

    def restore(self):
        """The camera at the angles looking at the centre of the cut face
        at the start of the sector, the 2D extent of the poloidal plane
        fitted in."""
        snap = self.scene.snap
        b = np.asarray(self.pl.bounds, float)
        if snap is None or not np.all(np.isfinite(b)) or b[1] <= b[0]:
            return
        span = float(np.max(b[1::2] - b[0::2]))
        p0 = self.scene.sector[0]
        r0, r1, z0, z1 = snap.box
        c, s = np.cos(p0), np.sin(p0)
        focal = np.array([0.5 * (r0 + r1) * c, 0.5 * (r0 + r1) * s,
                          0.5 * (z0 + z1)])
        d, vup = self._direction()
        cam = self.pl.camera
        cam.focal_point = tuple(focal)
        cam.position = tuple(focal + DISTANCE * span * d)
        cam.up = vup
        corners = np.array([[r * c, r * s, z] for r in (r0, r1)
                            for z in (z0, z1)]) - focal
        right = np.cross(-d, vup)
        right /= max(np.linalg.norm(right), 1e-12)
        up = np.cross(right, -d)
        w, h = np.abs(corners @ right).max(), np.abs(corners @ up).max()
        self._size()
        aspect = self._aspect()
        self._extent = (w, h, aspect)
        cam.parallel_scale = self._fit(aspect)
        self.pl.reset_camera_clipping_range()
        self._fitted = True

    def _aspect(self):
        ws = self.pl.window_size
        return max(ws[0] / max(ws[1], 1), 1e-3)

    def _fit(self, aspect):
        w, h, _ = self._extent
        return max(h, w / aspect) * MARGIN

    def _rescale(self):
        """Another shape of the window: the zoom kept, relative to the
        scene fitted in it."""
        if self._extent is None:
            return
        aspect = self._aspect()
        old = self._extent[2]
        if abs(aspect - old) < 1e-3:
            return
        cam = self.pl.camera
        cam.parallel_scale *= self._fit(aspect) / self._fit(old)
        self._extent = self._extent[:2] + (aspect,)

    # ---------------------------------------------------------- tracers
    def _animate(self):
        """The timer runs while there are tracers, not paused, shown."""
        on = self.scene.tracers is not None and not self.paused and \
            self.isVisible() and not self.batch
        if on and not self.timer.isActive():
            self._last = None
            self.timer.start()
        elif not on:
            self.timer.stop()

    def _tick(self):
        now = time.monotonic()
        dt = 0.0 if self._last is None else min(now - self._last, 0.1)
        self._last = now
        if self.scene.step(dt):
            self.render()
        else:
            self.timer.stop()

    def step(self, dt):
        """The tracers moved by dt seconds (drawn off screen)."""
        if self.scene.step(dt):
            self.render()

    def showEvent(self, event):
        super().showEvent(event)
        self._animate()

    def hideEvent(self, event):
        super().hideEvent(event)
        self.timer.stop()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.scene.snap is not None:   # once the window has its size
            QtCore.QTimer.singleShot(0, lambda: (self._rescale(),
                                                 self.render()))

    def close_view(self):
        self.timer.stop()
        try:
            self.pl.close()
        except (AttributeError, RuntimeError):
            pass
