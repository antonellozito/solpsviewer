"""Whether the IMAS tab can work: an IMAS environment (IMAS_VERSION and
AL_VERSION or UAL_VERSION, the switch of the SOLPS-ITER build) and a Python
with IMAS-Python 2 or later and imas_core to run the reader: the Python of
the GUI when it has them (the SOLPS-ITER Python after install_imas), else,
as on clusters with an IMAS module, a python3 of the user's environment
(with its PYTHONPATH) or the Python of the module ($EBROOTPYTHON)."""

import importlib.util
import os
import subprocess
import sys

from solpspy import requirements

PROBE = ("import sys, imas, imas_core; v = getattr(imas, '__version__', '0');"
         " sys.exit(0 if hasattr(imas, 'DBEntry') and hasattr(imas, "
         "'IDSFactory') and int(v.split('.')[0]) >= 2 else 3)")


def environment():
    """(True, versions text) or (False, why) from the IMAS variables."""
    env = os.environ
    dd = env.get("IMAS_VERSION")
    al = env.get("AL_VERSION") or env.get("UAL_VERSION")
    if not dd or not al:
        return False, "No IMAS environment: IMAS_VERSION and AL_VERSION " \
            "are not set (a SOLPS-ITER session without IMAS)"
    return True, "IMAS %s, access layer %s" % (dd, al)


def _candidates():
    env = requirements.child_environment()
    seen, out = set(), []
    for folder in env.get("PATH", "").split(os.pathsep):
        for name in ("python3", "python"):
            path = os.path.join(folder, name)
            if os.access(path, os.X_OK):
                real = os.path.realpath(path)
                if real not in seen:
                    seen.add(real)
                    out.append(path)
    root = env.get("EBROOTPYTHON")
    if root:
        path = os.path.join(root, "bin", "python3")
        if os.access(path, os.X_OK) and os.path.realpath(path) not in seen:
            out.append(path)
    return out, env


def reader_python():
    """(command, environment) of the Python that runs the reader, or
    (None, why)."""
    if importlib.util.find_spec("imas") is not None and \
            importlib.util.find_spec("imas_core") is not None:
        cmd = [sys.executable, "-I"]
        try:
            ok = subprocess.run(cmd + ["-c", PROBE], timeout=120,
                                capture_output=True).returncode == 0
        except (OSError, subprocess.SubprocessError):
            ok = False
        if ok:
            return cmd, requirements.child_environment()
    paths, env = _candidates()
    own = os.path.realpath(sys.executable)
    for path in paths:
        if os.path.realpath(path) == own:
            continue
        try:
            r = subprocess.run([path, "-c", PROBE], env=env, timeout=120,
                               capture_output=True)
        except (OSError, subprocess.SubprocessError):
            continue
        if r.returncode == 0:
            return [path], env
    return None, "No Python with IMAS-Python (2 or later) and imas_core: " \
        "install_imas installs them into the SOLPS-ITER Python; on a " \
        "cluster the IMAS module provides them"
