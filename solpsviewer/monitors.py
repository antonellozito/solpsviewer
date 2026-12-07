"""The area of one monitor for a window. Qt gives a screen per monitor,
except on some X11 displays reached through ssh -X/-Y (XQuartz, servers
without the newer RandR): there one screen spans all the monitors, and a
window fitted to it would be as wide as all of them together. Then the
monitors are asked of the X server (Xinerama, through the X libraries of
the system); when they are not known either, a screen wider than any
single monitor (more than 32:9) is taken as monitors of 16:9 side by
side. Elsewhere (Windows, macOS, Wayland, a screen per monitor) the area
is that of the window's screen, as Qt gives it."""

import ctypes
import ctypes.util

from .qt import QtCore, QtGui

WIDEST = 32 / 9 + 0.05              # aspect of the widest single monitor
MONITOR = 16 / 9                    # aspect assumed for the guessed ones
_heads = None


def area(window, first=False):
    """The available area (a QRect) for the window: that of its screen,
    or, when the screen spans several monitors, that of the monitor under
    the centre of the window (the first monitor when first: at the start,
    where a window opens on a single monitor); None without a screen."""
    screen = window.screen() or QtGui.QGuiApplication.primaryScreen()
    if screen is None:
        return None
    room = screen.availableGeometry()
    if QtGui.QGuiApplication.platformName() != "xcb":
        return room
    heads = _split(screen)
    if len(heads) < 2:
        return room
    centre = window.frameGeometry().center()
    head = heads[0] if first else next(
        (h for h in heads if h.contains(centre)), heads[0])
    return room.intersected(head)


def _split(screen):
    """The monitors inside a screen (QRects, in Qt's coordinates)."""
    whole = screen.geometry()
    k = screen.devicePixelRatio() or 1.0
    heads = [QtCore.QRect(round(x / k), round(y / k), round(w / k),
                          round(h / k)) for x, y, w, h in x11()]
    heads = [h for h in heads if whole.contains(h.center())]
    if heads or whole.width() <= WIDEST * whole.height():
        return heads
    n = max(1, round(whole.width() / (MONITOR * whole.height())))
    w = whole.width() // n
    return [QtCore.QRect(whole.x() + i * w, whole.y(), w, whole.height())
            for i in range(n)]


def x11():
    """The monitors of the X display, (x, y, width, height) in pixels,
    asked once; empty when Xinerama or the X libraries are missing."""
    global _heads
    if _heads is None:
        try:
            _heads = _xinerama()
        except (OSError, AttributeError):
            _heads = []
    return _heads


class _Head(ctypes.Structure):
    _fields_ = [("screen_number", ctypes.c_int), ("x_org", ctypes.c_short),
                ("y_org", ctypes.c_short), ("width", ctypes.c_short),
                ("height", ctypes.c_short)]


def _library(name):
    return ctypes.CDLL(ctypes.util.find_library(name) or
                       "lib%s.so.%d" % (name, 6 if name == "X11" else 1))


def _xinerama():
    x, xin = _library("X11"), _library("Xinerama")
    x.XOpenDisplay.restype = ctypes.c_void_p
    x.XOpenDisplay.argtypes = [ctypes.c_char_p]
    x.XCloseDisplay.argtypes = [ctypes.c_void_p]
    x.XFree.argtypes = [ctypes.c_void_p]
    xin.XineramaIsActive.argtypes = [ctypes.c_void_p]
    xin.XineramaQueryScreens.argtypes = [ctypes.c_void_p,
                                         ctypes.POINTER(ctypes.c_int)]
    xin.XineramaQueryScreens.restype = ctypes.POINTER(_Head)
    display = x.XOpenDisplay(None)
    if not display:
        return []
    try:
        if not xin.XineramaIsActive(display):
            return []
        n = ctypes.c_int(0)
        p = xin.XineramaQueryScreens(display, ctypes.byref(n))
        if not p:
            return []
        heads = [(p[i].x_org, p[i].y_org, p[i].width, p[i].height)
                 for i in range(n.value)]
        x.XFree(p)
        return heads
    finally:
        x.XCloseDisplay(display)
