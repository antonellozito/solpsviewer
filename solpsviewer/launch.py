"""The command line of solpsviewer (__main__.py): its options, the checks
of the Python, of the SOLPS-ITER session and of the b2plot it starts
(b2pl.exe of the B2.5 build, built with the Python graphics), then the
window. The b2plot commands made for solpsviewer are checked on the
catalogue of b2pl.exe when a run opens (solps.NEEDED).

Any Python 3 syntax up to the requirements check, so that an old
interpreter still prints the requirements message.
"""

import argparse
import os
import sys

from solpspy.b2plot import build as b2build
from . import environment, solps

NAME = "solpsviewer"
TOP = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))

DESCRIPTION = """\
Opens solpsviewer, the GUI of SOLPS-ITER runs, on the run directory;
started anywhere else, the window opens empty and Open run chooses a run.
All values are computed by b2plot (b2pl.exe of the B2.5 build, started
through $SOLPSTOP/scripts/b2plot)."""

EPILOG = """\
Needs a SOLPS-ITER session (source setup.csh), a B2.5 build with the Python
graphics (the default, not USE_NCAR) and the Python modules installed by
install_python and install_solpsviewer. See README.md and docs/manual.md
in %s.""" % TOP


def parser():
    ap = argparse.ArgumentParser(
        prog=NAME, description=DESCRIPTION, epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-s", action="store_true", dest="standalone",
                    help="request a stand-alone run (without Eirene)")
    ap.add_argument("-d", nargs="?", const="", dest="debugger",
                    metavar="DEBUGGER", help="run b2pl.exe under DEBUGGER "
                    "(default $DBX)")
    ap.add_argument("-r", "--run", dest="rundir", default=".",
                    metavar="DIR", help="run directory (default .)")
    ap.add_argument("-n", action="store_true", dest="dry_run",
                    help="dry run: show the commands that would start "
                    "b2pl.exe")
    ap.add_argument("--info", action="store_true",
                    help="print versions, paths and the build to be used")
    ap.add_argument("--record", metavar="FILE",
                    help="save the raw message stream of b2pl.exe")
    ap.add_argument("--exe", metavar="EXE",
                    help="development: run EXE in the run directory "
                    "instead of b2pl.exe of the build")
    ap.add_argument("--missing-modules", action="store_true",
                    help="list the Python modules that this interpreter "
                    "lacks for solpsviewer, as pip specifications (used "
                    "by install_solpsviewer)")
    # what the b2plot data channel reads (solpspy.b2plot.backend)
    ap.set_defaults(target="b2pl", exec=None)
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


def info(args):
    """--info: versions, paths and the build that would be used."""
    v = sys.version_info
    rows = [("solpsviewer", "%s %s" % (TOP, _commit())),
            ("Python", "%d.%d.%d  %s" % (v[0], v[1], v[2], sys.executable))]
    for name, minimum in solps.modules():
        rows.append((name, "%s (need >= %s)" % (_version(name), minimum)))
    found = solps.missing_modules()
    rows.append(("Modules", "missing: " + " ".join(found) if found
                 else "complete"))
    for name in ("SOLPSTOP", "HOST_NAME", "COMPILER", "MAKE", "PYTHON"):
        rows.append((name, os.environ.get(name, "(not set)")))
    rows.append(("SOLPS-ITER Python", os.path.dirname(
        sys.modules["solpspy"].__file__)))
    wrapper = os.path.join(os.environ["SOLPSTOP"], "scripts", "b2plot")
    rows.append(("Wrapper", wrapper + ("" if os.path.isfile(wrapper)
                                       else " (not found)")))
    build = b2build.build_dir(args.standalone, args.debugger is not None)
    rows.append(("Build", build))
    rows.append(("Graphics", {"python": "Python", "ncar":
                              "NCAR Graphics (USE_NCAR)"}.get(
                                  b2build.graphics(build),
                                  "unknown (no stamp file)")))
    exe = os.path.join(build, "b2pl.exe")
    rows.append(("b2pl.exe", "found" if os.path.isfile(exe)
                 else "not built (run make in modules/B2.5)"))
    rows.append(("Run directory", os.path.abspath(args.rundir)))
    width = max(len(key) for key, _ in rows)
    for key, value in rows:
        print("%-*s  %s" % (width, key, value))
    return 0


def _not_executable(args):
    exe = os.path.join(b2build.build_dir(args.standalone,
                                         args.debugger is not None),
                       "b2pl.exe")
    return [] if os.access(exe, os.X_OK) else ["%s is not executable" % exe]


def prepare(argv=None):
    """The command line and the session checked: the options, or the exit
    status when nothing more is to run (--info, -n, --missing-modules)."""
    argv = sys.argv[1:] if argv is None else list(argv)
    environment.NAME = NAME
    b2build.requirements.NAME = NAME    # the name in its messages
    if "--missing-modules" in argv:     # of this interpreter: no re-run
        args = parser().parse_args(argv)
        for spec in solps.missing_modules():
            print(spec)
        return 0
    environment.reexec_with_session_python()
    args = parser().parse_args(argv)
    if args.info:
        return info(args)
    environment.check(True)
    if args.debugger == "":
        args.debugger = os.environ.get("DBX", "")
        if not args.debugger:
            b2build.fail_environment(["-d: no debugger given and DBX "
                                      "is not set"])
    if not args.exe:
        found = b2build.environment_problems(
            args.standalone, args.debugger is not None, ["b2pl"],
            built=not args.dry_run, tool="b2plot")
        if not found and not args.dry_run:
            found = _not_executable(args)
        if found:
            b2build.fail_environment(found)
    if not os.path.isdir(args.rundir):
        b2build.fail_environment(["run directory %s not found"
                                  % args.rundir])
    if args.dry_run:
        from solpspy.b2plot import command
        return command.dry_run(args)
    # matplotlib defaults, whatever matplotlibrc the user or the run
    # directory has
    import matplotlib
    matplotlib.rcdefaults()
    return args


def main(argv=None):
    args = prepare(argv)
    if isinstance(args, int):
        return args
    from . import app
    return app.main(args)
