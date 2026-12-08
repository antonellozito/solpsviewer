"""Interpreter and module check of solpsviewer (no fallbacks), the Python
it runs with and the Qt libraries of its windows: the checks of the
SOLPS-ITER Python tools (their module requirements), with the same
messages; the Qt system libraries that the system lacks are provided by
solpsviewer itself (qtlibs.py) instead of install_python.

Runs on any Python 3 (no f-strings, standard library only), so that the
error message is printed even by an old interpreter. The module list must
match PYTHON_MODULES of scripts/install_python.
"""

import glob
import json
import os
import shutil
import sys

REQUIRED_PYTHON = (3, 9)
REQUIRED = [("PySide6", "6.4"), ("numpy", "1.21"), ("matplotlib", "3.8")]
# distributions that provide a module (PySide6-Essentials: the Qt modules of
# the windows, without the add-ons of the whole PySide6)
DISTRIBUTIONS = {"PySide6": ("PySide6_Essentials", "PySide6")}

# Name in messages, the program whose Python graphics are checked, how to
# run it without windows and its part of the manual, set by the program
# started
NAME = "b2plot"
GRAPHICS_OF = "b2plot"
NO_WINDOW = ""
MANUAL = "the SOLPS-ITER manual, chapter \"b2plot manual\", section " \
    "\"Python graphics\""

# Settings of other Python, Qt and matplotlib installations that would
# reach the Python graphics: removed for its Python, given back to the
# executables it starts (child_environment)
FOREIGN = ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE",
           "QT_PLUGIN_PATH", "QT_QPA_PLATFORM_PLUGIN_PATH",
           "QML2_IMPORT_PATH", "QML_IMPORT_PATH", "MPLBACKEND",
           "MATPLOTLIBRC", "LD_PRELOAD", "DYLD_LIBRARY_PATH",
           "DYLD_FRAMEWORK_PATH", "DYLD_FALLBACK_LIBRARY_PATH",
           "DYLD_FALLBACK_FRAMEWORK_PATH", "DYLD_INSERT_LIBRARIES")
SAVED = "SOLPS_PY_ENV"
STAGE = "SOLPS_PY_REEXEC"

# Qt platforms without windows, to which Qt falls back when it cannot use
# the display
WINDOWLESS = ("offscreen", "minimal", "minimalegl", "linuxfb", "eglfs",
              "vkkhrdisplay")
_PROBE = ("from PySide6.QtWidgets import QApplication; "
          "a = QApplication(['solps']); "
          "print('SOLPS_QT_PLATFORM=' + a.platformName())")

# Linux: system libraries for the Qt windows that the system lacks, put
# there by qtlibs.py at the start of solpsviewer (in SOLPS-ITER also by
# install_python), the second when the Python cannot be written to
QT_LIBS = os.path.join(sys.prefix, "qtlibs", "lib")
USER_QT_LIBS = os.path.join(
    os.environ.get("XDG_DATA_HOME") or os.path.join(
        os.path.expanduser("~"), ".local", "share"),
    "solpsviewer", "qtlibs", "lib")
PROVIDED = "SOLPS_QT_PROVIDED"   # set once qtlibs.py has run


def _tuple(version):
    out = []
    for part in version.split("."):
        digits = ""
        for c in part:
            if not c.isdigit():
                break
            digits += c
        out.append(int(digits or 0))
    return tuple(out)


def local_python():
    """The local SOLPS-ITER-specific Python of install_python, or None."""
    env = os.environ
    if not (env.get("SOLPSTOP") and env.get("HOST_NAME")
            and env.get("COMPILER")):
        return None
    path = os.path.join(env["SOLPSTOP"], "lib", "%s.%s" % (
        env["HOST_NAME"], env["COMPILER"]), "python", "bin", "python3")
    return path if os.access(path, os.X_OK) else None


def _saved():
    return json.loads(os.environ.get(SAVED, "{}"))


def _other_python_lib(folder):
    """True for the library folder of another Python installation (a conda
    environment, another interpreter), which holds its own Qt, ICU, ..."""
    real = os.path.realpath(folder)
    if real.startswith(os.path.realpath(sys.prefix) + os.sep):
        return False
    return bool(glob.glob(os.path.join(real, "python3*", "os.py"))
                or os.path.isdir(os.path.join(real, "..", "conda-meta")))


def _library_path(path):
    """LD_LIBRARY_PATH for the Python graphics on Linux: the libraries of
    PySide6 first, since LD_LIBRARY_PATH comes before the RUNPATH of its
    wheel, then the system libraries of qtlibs.py, and without the library
    folders of other Python installations."""
    first = []
    try:
        import importlib.util
        for name, subs in (("PySide6", ("Qt/lib", "")), ("shiboken6", ("",))):
            spec = importlib.util.find_spec(name)
            if spec is not None and spec.submodule_search_locations:
                root = list(spec.submodule_search_locations)[0]
                first += [os.path.join(root, d) if d else root for d in subs]
    except Exception:
        pass
    first = [d for d in first + [QT_LIBS, USER_QT_LIBS] if os.path.isdir(d)]
    rest = [d for d in path.split(os.pathsep)
            if d and d not in first and not _other_python_lib(d)]
    return os.pathsep.join(first + rest)


def reexec_with_session_python():
    """Run the Python graphics under the SOLPS-ITER Python, whatever other
    Python is installed: the local installation of install_python (else
    $PYTHON, else this interpreter) in isolated mode (no PYTHONPATH,
    PYTHONHOME or user site-packages), without the settings of FOREIGN and,
    on Linux, with the library path of _library_path. At most two re-runs;
    the executables started later get the original environment back."""
    env = os.environ
    stage = env.get(STAGE)
    if stage is None:
        target = local_python()
        if target is None and env.get("PYTHON"):
            target = shutil.which(env["PYTHON"])
            if target is None or not os.access(target, os.X_OK):
                fail(["PYTHON is set to " + env["PYTHON"]
                      + ", which is not executable"])
        target = target or sys.executable
        saved = dict((name, env.get(name)) for name in FOREIGN + ("QT_API",))
        for name in FOREIGN:
            env.pop(name, None)
        env["QT_API"] = "pyside6"
        env[SAVED] = json.dumps(saved)
        env[STAGE] = "1"
        os.execv(target, [target, "-I"] + sys.argv)
    if stage == "1" and sys.platform.startswith("linux"):
        path = env.get("LD_LIBRARY_PATH", "")
        new = _library_path(path)
        if new != path:
            saved = _saved()
            saved["LD_LIBRARY_PATH"] = path or None
            env[SAVED] = json.dumps(saved)
            env["LD_LIBRARY_PATH"] = new
            env[STAGE] = "2"
            os.execv(sys.executable, [sys.executable, "-I"] + sys.argv)


def child_environment(**extra):
    """Environment for the executables: the original one of the user, as
    before reexec_with_session_python, plus extra."""
    env = dict(os.environ)
    saved = json.loads(env.pop(SAVED, "{}"))
    env.pop(STAGE, None)
    env.pop(PROVIDED, None)
    for name, value in saved.items():
        if value is None:
            env.pop(name, None)
        else:
            env[name] = value
    env.update(extra)
    return env


def module_version(name):
    """Version of the installed module name: of the distribution that
    provides it, else its __version__ (an exception if it is missing)."""
    import importlib
    import importlib.metadata
    for dist in DISTRIBUTIONS.get(name, (name,)):
        try:
            return importlib.metadata.version(dist)
        except Exception:
            pass
    return importlib.import_module(name).__version__


def problems(gui, extra=()):
    """List of missing or too old requirements (empty if all is fine);
    extra: (module, minimum version) needed on top of REQUIRED."""
    found = []
    if sys.version_info < REQUIRED_PYTHON:
        return ["Python (need >= %d.%d)" % REQUIRED_PYTHON]
    import importlib
    for name, minimum in REQUIRED + list(extra):
        if name == "PySide6" and not gui:
            continue   # Qt only for windows: files need numpy and matplotlib
        try:
            version = module_version(name)
            importlib.import_module(name)
        except Exception:
            found.append("%s (need >= %s)" % (name, minimum))
            continue
        if _tuple(version) < _tuple(minimum):
            found.append("%s %s (need >= %s)" % (name, version, minimum))
    if gui and not found:
        os.environ["QT_API"] = "pyside6"
        try:
            from PySide6 import QtCore, QtGui, QtWidgets  # noqa: F401
            import matplotlib.backends.backend_qtagg  # noqa: F401
        except Exception as err:
            found.append("Qt for matplotlib (" + str(err) + ")")
        else:
            problem = window_problem()
            if problem:
                found.append("Qt for matplotlib (" + problem + ")")
    return found


def _ldd(path, env=None):
    """[(name, path or None)] of the libraries the system loader finds for
    the library path (None: not found)."""
    import subprocess
    try:
        out = subprocess.run(["ldd", path], stdout=subprocess.PIPE,
                             stderr=subprocess.DEVNULL, env=env,
                             universal_newlines=True, timeout=60).stdout
    except Exception:
        return []
    found = []
    for line in out.splitlines():
        words = line.split()
        if len(words) >= 3 and words[1] == "=>":
            found.append((words[0], None if words[2] == "not" else words[2]))
    return found


def qt_dependencies(library_path=None):
    """[(name, path or None)] of the system libraries that the Qt of
    PySide6 links for windows (Linux, from ldd, with library_path as
    LD_LIBRARY_PATH; the current one if None); [] elsewhere."""
    if not sys.platform.startswith("linux") or shutil.which("ldd") is None:
        return []
    import importlib.util
    try:
        spec = importlib.util.find_spec("PySide6")
        root = os.path.join(list(spec.submodule_search_locations)[0], "Qt")
    except Exception:
        return []
    env = dict(os.environ)
    if library_path is not None:
        env["LD_LIBRARY_PATH"] = library_path
    found = {}
    for pattern in ("plugins/platforms/libqxcb.so", "lib/libQt6XcbQpa.so.*",
                    "lib/libQt6Gui.so.*", "lib/libQt6Widgets.so.*"):
        for path in glob.glob(os.path.join(root, pattern)):
            for name, where in _ldd(path, env):
                found.setdefault(name, where)
    return list(found.items())


def missing_qt_libraries(library_path=None):
    """System libraries that the Qt of PySide6 needs for windows and that
    the library loader cannot find (qt_dependencies)."""
    return [name for name, where in qt_dependencies(library_path)
            if where is None]


# the libraries loaded by preload_qt_libraries, for the window probe too,
# and the families it loads: the X client and keyboard libraries, whose
# members must come from one version and which the Python itself never
# needs (its libz, libexpat, libstdc++, ... stay its own)
PRELOADED = []
X_FAMILIES = ("libxkbcommon", "libxcb", "libX", "libSM.", "libICE.")


def preload_qt_libraries():
    """Linux: the X libraries of the Qt windows (X_FAMILIES) that the
    library folder of this Python also holds (a conda Python), loaded first
    from where the system loader finds them for Qt. Such a Python searches
    its folder (the RPATH of python) before the library path for every
    library without a search path of its own: a system library of Qt
    (libxkbcommon-x11) could otherwise get the copy of the folder of
    another one (libxkbcommon) of another version, and Qt crashes at its
    start. Each is loaded after the ones of these it needs itself."""
    if PRELOADED or not sys.platform.startswith("linux"):
        return
    own = []
    for top in (os.path.dirname(os.path.dirname(os.path.realpath(
            sys.executable))), sys.base_prefix, sys.prefix):
        lib = os.path.realpath(os.path.join(top, "lib"))
        if os.path.isdir(lib) and lib not in own:
            own.append(lib)
    shadowed = {}
    for name, where in qt_dependencies():
        mine = where and os.path.realpath(where)
        if mine and name.startswith(X_FAMILIES) and \
                any(os.path.exists(os.path.join(d, name)) for d in own) and \
                not any(mine.startswith(d + os.sep) for d in own):
            shadowed[name] = where
    needs = dict((name, [n for n, _ in _ldd(where)
                         if n in shadowed and n != name])
                 for name, where in shadowed.items())
    import ctypes
    left = sorted(shadowed)
    while left:
        ready = [n for n in left if not set(needs[n]) & set(left)] or \
            list(left)
        for name in ready:      # all of a cycle as they come
            left.remove(name)
            PRELOADED.append(shadowed[name])
            try:
                ctypes.CDLL(shadowed[name])
            except OSError:
                pass


def own_qt_plugins():
    """The plugins of the Qt of PySide6 for every Qt started from here:
    another Qt in the same Python environment (a conda Qt puts qt6.conf
    next to python) would otherwise give its own plugins, which the Qt of
    PySide6 cannot load. Paths set by the user are kept."""
    import importlib.util
    spec = importlib.util.find_spec("PySide6")
    if spec is None or not spec.submodule_search_locations:
        return
    plugins = os.path.join(list(spec.submodule_search_locations)[0], "Qt",
                           "plugins")
    if not os.path.isdir(os.path.join(plugins, "platforms")):
        return
    os.environ.setdefault("QT_QPA_PLATFORM_PLUGIN_PATH",
                          os.path.join(plugins, "platforms"))
    paths = [p for p in os.environ.get("QT_PLUGIN_PATH", "").split(
        os.pathsep) if p]
    if plugins not in paths:
        os.environ["QT_PLUGIN_PATH"] = os.pathsep.join([plugins] + paths)


def window_problem():
    """None if Qt can open windows here, else the reason. Checked in a
    separate process: Qt stops a process that cannot use the display, or
    falls back to a platform without windows (WINDOWLESS)."""
    import subprocess
    own_qt_plugins()
    try:
        probe = ("import ctypes; [ctypes.CDLL(p) for p in %r]; "
                 % PRELOADED if PRELOADED else "") + _PROBE
        r = subprocess.run([sys.executable, "-I", "-c", probe],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True, timeout=120)
    except Exception as err:
        return "Qt could not be started (%s)" % err
    platform = ""
    for line in r.stdout.splitlines():
        if line.startswith("SOLPS_QT_PLATFORM="):
            platform = line.split("=", 1)[1].strip()
    wanted = os.environ.get("QT_QPA_PLATFORM", "")
    if r.returncode == 0 and platform and (platform not in WINDOWLESS
                                           or wanted.startswith(platform)):
        return None
    text = "Qt cannot open windows on this display"
    if platform:
        text += " (it fell back to its %s platform)" % platform
    reasons = [l.strip() for l in r.stderr.splitlines()
               if l.startswith("qt.") or "platform plugin" in l][:3]
    if reasons:
        text += ": " + " ".join(reasons)
    missing = missing_qt_libraries()
    if missing:
        text += "; system libraries not found: " + ", ".join(missing)
    return text


def fail(found, extra=()):
    v = sys.version_info
    need = ", ".join("%s >= %s" % r for r in REQUIRED + list(extra))
    lines = [
        "%s: %s cannot run the Python graphics of %s."
        % (NAME, "the Python of this SOLPS-ITER session" if local_python()
           else "this Python", GRAPHICS_OF),
        "  Interpreter: %s (Python %d.%d.%d)" % (sys.executable, v[0], v[1],
                                                 v[2]),
        "  Missing or too old: " + "; ".join(found),
        "The Python graphics of %s need Python >= %d.%d with: %s"
        % ((GRAPHICS_OF,) + REQUIRED_PYTHON + (need,)),
    ]
    local = os.path.join(os.environ.get("SOLPSTOP", ""), "lib",
                         "%s.%s" % (os.environ.get("HOST_NAME", ""),
                                    os.environ.get("COMPILER", "")),
                         "python")
    if found and "cannot open windows" in found[0]:
        if "system libraries" in found[0]:
            lines += ["The windows need a display that Qt can use (DISPLAY "
                      "on Linux) and the system",
                      "  libraries listed above, which could not be fetched "
                      "from conda-forge (said",
                      "  above): install them with the package manager of "
                      "the system."]
        else:
            lines += ["The windows need a display that Qt can use (DISPLAY "
                      "on Linux)."]
        if NO_WINDOW:
            lines.append("  " + NO_WINDOW)
    elif found and all(f.startswith("Qt for matplotlib") for f in found):
        lines += ["PySide6 is installed, but its Qt libraries cannot be "
                  "loaded: another Qt",
                  "  found first by the system library loader is the usual "
                  "cause; look for one",
                  "  in the library path (%s)." % (
                      "DYLD_LIBRARY_PATH" if sys.platform == "darwin"
                      else "LD_LIBRARY_PATH")]
    elif os.environ.get("SOLPSTOP") and os.path.realpath(
            sys.executable).startswith(os.path.realpath(local) + os.sep):
        lines += ["The local SOLPS-ITER-specific Python installation is "
                  "incomplete:",
                  "  run install_python again; it adds the missing modules."]
    else:
        lines += ["Create the local SOLPS-ITER-specific Python installation, "
                  "which has all of them:",
                  "  1. run:  install_python   (also run by "
                  "install_dependencies)",
                  "     and answer y to \"Do you want to install a local "
                  "SOLPS-ITER-specific Python installation?\"",
                  "  2. close the shell, open a new one and source setup.csh "
                  "again."]
    lines.append("See %s." % MANUAL)
    sys.stderr.write("\n".join(lines) + "\n")
    sys.exit(2)


def provide_qt_libraries(found):
    """Linux, windows that Qt cannot open for lack of system libraries:
    they are fetched once (qtlibs.py) and the program started again with
    them in its library path; returns when that is not possible."""
    env = os.environ
    if not (found and "cannot open windows" in found[0]
            and sys.platform.startswith("linux")) or env.get(PROVIDED):
        return
    missing = missing_qt_libraries()
    if not missing:
        return
    env[PROVIDED] = "1"
    from . import qtlibs
    if not qtlibs.provide(missing):
        return
    path = env.get("LD_LIBRARY_PATH", "")
    saved = _saved()
    if "LD_LIBRARY_PATH" not in saved:
        saved["LD_LIBRARY_PATH"] = path or None
        env[SAVED] = json.dumps(saved)
    env["LD_LIBRARY_PATH"] = _library_path(path)
    env[STAGE] = "2"
    os.execv(sys.executable, [sys.executable, "-I"] + sys.argv)


def check(gui):
    """Re-exec under $PYTHON if needed, provide missing Qt system libraries,
    then stop on any missing module."""
    reexec_with_session_python()
    if gui:
        preload_qt_libraries()
    found = problems(gui)
    provide_qt_libraries(found)
    if found:
        fail(found)
