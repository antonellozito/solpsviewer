"""The Python modules solpsviewer needs (those of the SOLPS-ITER Python
tools and those of requirements.txt) and the ones this interpreter lacks.

Any Python 3 syntax (no f-strings, standard library only), so that an old
interpreter still prints the messages.
"""

import os

# The Python modules solpsviewer needs on top of those of the SOLPS-ITER
# Python tools (environment.REQUIRED), one "name>=minimum"
# per line (install_solpsviewer installs them with pip): requirements.txt
# of the clone, or its copy inside the package installed by pip
_HERE = os.path.dirname(os.path.realpath(__file__))
MODULES = os.path.join(_HERE, "requirements.txt")
if not os.path.isfile(MODULES):
    MODULES = os.path.join(os.path.dirname(_HERE), "requirements.txt")


def modules():
    """(pip name, minimum version) of every module solpsviewer needs: those
    of the SOLPS-ITER Python tools, then MODULES."""
    from . import environment
    out = [(environment.DISTRIBUTIONS.get(n, (n,))[0].replace("_", "-"), v)
           for n, v in environment.REQUIRED]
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
    from . import environment
    import importlib.util
    out = []
    for name, minimum in modules():
        module = "PySide6" if name.startswith("PySide6") else {
            "QtPy": "qtpy"}.get(name, name)
        try:
            version = environment.module_version(module)
            found = importlib.util.find_spec(module) is not None
        except Exception:
            found = False
        if not found or (minimum and environment._tuple(version)
                         < environment._tuple(minimum)):
            out.append(name + (">=" + minimum if minimum else ""))
    return out
