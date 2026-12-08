"""The command line of solpsviewer (__main__.py): its options, the checks
of the Python and its modules, then the window.

Any Python 3 syntax up to the requirements check, so that an old
interpreter still prints the requirements message.
"""

import argparse
import os
import sys

from . import __version__, environment, solps

NAME = "solpsviewer"
TOP = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
# the clone, or the repository of solpsviewer when installed by pip
DOCS = ("README.md and docs/manual.md in %s" % TOP
        if os.path.isfile(os.path.join(TOP, "README.md")) else
        "README.md and docs/manual.md of the solpsviewer repository")

DESCRIPTION = """\
Opens solpsviewer, the GUI of SOLPS-ITER runs, on the run directory;
started anywhere else, the window opens empty and Open run chooses a run.
solpsviewer reads the files of the run and computes every value itself."""

EPILOG = """\
Needs the Python modules installed by install_solpsviewer; SOLPSTOP (the
SOLPS-ITER installation: atomic data, the runs folder) is asked for in the
window when it is not set.
See %s.""" % DOCS


def parser():
    ap = argparse.ArgumentParser(
        prog=NAME, description=DESCRIPTION, epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-r", "--run", dest="rundir", default=".",
                    metavar="DIR", help="run directory (default .)")
    ap.add_argument("--version", action="version",
                    version="%s %s" % (NAME, __version__))
    ap.add_argument("--info", action="store_true",
                    help="print versions and paths")
    ap.add_argument("--missing-modules", action="store_true",
                    help="list the Python modules that this interpreter "
                    "lacks for solpsviewer, as pip specifications (used "
                    "by install_solpsviewer)")
    ap.add_argument("--build-kernels", action="store_true",
                    help="build the Fortran kernels for this interpreter "
                    "(used by install_solpsviewer; again after an update "
                    "of solpsviewer, else their Python versions are used)")
    return ap


def _version(name):
    try:
        return environment.module_version(
            "PySide6" if name.startswith("PySide6") else
            {"QtPy": "qtpy"}.get(name, name))
    except Exception:
        return "missing"


def _commit():
    """The commit of this clone of solpsviewer, "" if unknown."""
    import subprocess
    try:
        return subprocess.run(["git", "-C", TOP, "describe", "--always",
                               "--dirty"], stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, timeout=10,
                              universal_newlines=True).stdout.strip()
    except Exception:
        return ""


def _kernels():
    """Which groups of Fortran kernels this Python uses."""
    from . import kernels
    from .kernels import build
    names = build.groups()
    kernels._stale.update(names)        # said here, not as notes
    old = [g for g in names if kernels.load(g) is None]
    if not old:
        return "all %d groups built" % len(names)
    return "%d of %d groups use their Python versions (%s): solpsviewer " \
        "--build-kernels" % (len(old), len(names), " ".join(old))


def info(args):
    """--info: versions and paths."""
    v = sys.version_info
    rows = [("solpsviewer", "%s  %s %s" % (__version__, TOP, _commit())),
            ("Python", "%d.%d.%d  %s" % (v[0], v[1], v[2], sys.executable))]
    for name, minimum in solps.modules():
        rows.append((name, "%s (need >= %s)" % (_version(name), minimum)))
    found = solps.missing_modules()
    rows.append(("Modules", "missing: " + " ".join(found) if found
                 else "complete"))
    rows.append(("Fortran kernels", _kernels()))
    for name in ("SOLPSTOP", "PYTHON"):
        rows.append((name, os.environ.get(name, "(not set)")))
    rows.append(("Run directory", os.path.abspath(args.rundir)))
    width = max(len(key) for key, _ in rows)
    for key, value in rows:
        print("%-*s  %s" % (width, key, value))
    return 0


def prepare(argv=None):
    """The command line and the Python checked: the options, or the exit
    status when nothing more is to run (--info, --missing-modules,
    --build-kernels). Started from a clone (python <package folder>, as
    bin/solpsviewer does) it runs again under the SOLPS-ITER Python;
    installed by pip it stays with the Python it was installed for."""
    argv = sys.argv[1:] if argv is None else list(argv)
    environment.NAME = environment.GRAPHICS_OF = NAME
    environment.MANUAL = DOCS
    if "--missing-modules" in argv:     # of this interpreter: no re-run
        args = parser().parse_args(argv)
        for spec in solps.missing_modules():
            print(spec)
        return 0
    if "--build-kernels" in argv:       # for this interpreter: no re-run
        parser().parse_args(argv)
        from .kernels import build
        return build.main([])
    if os.path.isdir(sys.argv[0]):
        environment.reexec_with_session_python()
    args = parser().parse_args(argv)
    if args.info:
        return info(args)
    environment.check(True)
    if not os.path.isdir(args.rundir):
        sys.stderr.write("%s: run directory %s not found\n"
                         % (NAME, args.rundir))
        return 2
    # matplotlib defaults, whatever matplotlibrc the user or the run
    # directory has
    import matplotlib
    matplotlib.rcdefaults()
    return args


def main(argv=None):
    import faulthandler
    faulthandler.enable()   # a crash of Qt, VTK, ... says where it was
    args = prepare(argv)
    if isinstance(args, int):
        return args
    from . import app
    return app.main(args)
