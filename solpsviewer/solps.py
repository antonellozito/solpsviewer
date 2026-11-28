"""The SOLPS-ITER installation solpsviewer runs in ($SOLPSTOP): its Python
tools (lib/python) loaded as the package solpspy, the Python modules
solpsviewer needs, and the b2plot commands made for it, which the b2pl.exe
of the B2.5 build must have (checked on the catalogue b2pl.exe sends when a
run opens, at no cost at the start).

Any Python 3 syntax (no f-strings, standard library only), so that an old
interpreter still prints the messages.
"""

import os
import sys

# The modules of $SOLPSTOP/lib/python that solpsviewer imports: a SOLPS-ITER
# installation without one of them is too old for it
SOLPSPY = ("qt.py", "theme.py", "scaling.py", "requirements.py",
           os.path.join("b2plot", "backend.py"),
           os.path.join("b2plot", "protocol.py"),
           os.path.join("b2plot", "labels.py"),
           os.path.join("run_plots", "geometry.py"))

# The b2plot commands and labels made for solpsviewer: a b2pl.exe without
# one of them was built from an older B2.5. A command solpsviewer starts to
# use goes here.
NEEDED = ("guigeom", "guifield", "guiefld", "guivect", "guievect", "guiclv",
          "guieclv", "guimvinf", "guiwfld", "guitraj", "mvframe", "mvframev",
          "mvfrstd", "mvfrstep", "samju", "npec", "chmf", "ewsurf", "wradel",
          "wradsrc", "wradreg", "wrad3d", "wthget", "wthset", "csaw")

# The Python modules solpsviewer needs on top of those of the SOLPS-ITER
# Python tools (requirements.REQUIRED of lib/python), one "name>=minimum"
# per line (install_solpsviewer installs them with pip)
MODULES = os.path.join(os.path.dirname(os.path.dirname(
    os.path.realpath(__file__))), "requirements.txt")


class Missing(ImportError):
    """No SOLPS-ITER installation solpsviewer can run in."""


def lib_python():
    """$SOLPSTOP/lib/python, else Missing with the reason."""
    top = os.environ.get("SOLPSTOP", "")
    if not top:
        raise Missing("SOLPSTOP is not set: source setup.csh (or setup.ksh) "
                      "of the SOLPS-ITER installation first")
    path = os.path.join(top, "lib", "python")
    if not os.path.isfile(os.path.join(path, "__init__.py")):
        raise Missing("SOLPSTOP=%s has no Python tools of SOLPS-ITER (no "
                      "lib/python): not a SOLPS-ITER installation" % top)
    old = [m for m in SOLPSPY if not os.path.isfile(os.path.join(path, m))]
    if old:
        raise Missing("the SOLPS-ITER installation SOLPSTOP=%s is too old "
                      "for solpsviewer (lib/python has no %s): update it"
                      % (top, ", ".join(old)))
    return path


def load():
    """The Python tools of $SOLPSTOP/lib/python as the package solpspy
    (not its modules as top-level modules), once."""
    if "solpspy" in sys.modules:
        return sys.modules["solpspy"]
    path = lib_python()
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "solpspy", os.path.join(path, "__init__.py"),
        submodule_search_locations=[path])
    module = importlib.util.module_from_spec(spec)
    sys.modules["solpspy"] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules["solpspy"]
        raise
    return module


def modules():
    """(pip name, minimum version) of every module solpsviewer needs: those
    of the SOLPS-ITER Python tools, then MODULES."""
    from solpspy import requirements
    out = [(requirements.DISTRIBUTIONS.get(n, (n,))[0].replace("_", "-"), v)
           for n, v in requirements.REQUIRED]
    with open(MODULES) as f:
        for line in f:
            line = line.split("#")[0].strip()
            if line:
                name, _, minimum = line.partition(">=")
                out.append((name.strip(), minimum.strip()))
    return out


def missing_modules():
    """pip specifications ("name>=minimum") of the modules of modules() that
    this interpreter lacks or has too old."""
    from solpspy import requirements
    import importlib.util
    out = []
    for name, minimum in modules():
        module = "PySide6" if name.startswith("PySide6") else {
            "QtPy": "qtpy"}.get(name, name)
        try:
            version = requirements.module_version(module)
            found = importlib.util.find_spec(module) is not None
        except Exception:
            found = False
        if not found or (minimum and requirements._tuple(version)
                         < requirements._tuple(minimum)):
            out.append(name + (">=" + minimum if minimum else ""))
    return out


def missing_commands(catalog):
    """The NEEDED commands that the catalogue of b2pl.exe (the categories
    of its CATALOG message) lacks."""
    names = set(n.strip() for _, entries in catalog for n, _, _ in entries)
    return [n for n in NEEDED if n not in names]
