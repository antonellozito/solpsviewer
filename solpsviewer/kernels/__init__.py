"""Fortran versions of solpsviewer's heavy computations, one compiled
module per group (a folder of .f90 sources here), built by
python -m solpsviewer.kernels.build (also solpsviewer --build-kernels and
pip install). Each kernel has a Python version of the same algorithm with
the same results, used when the group is not built for this Python and
platform, when its sources changed after the build, or when
SOLPSVIEWER_NO_FORTRAN is set. With more than one OpenMP thread
(OMP_NUM_THREADS, all cores when unset) the OpenMP build of a group is
used, else its serial build."""

import hashlib
import importlib.util
import os
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUFFIXES = (".so", ".pyd")
FLAGS = "-O2 -ffp-contract=off -ffree-line-length-none"
STAMP = ".sources"          # beside each module: digest() at its build
_modules = {}
_digests = {}
_stale = set()


def tag():
    """The folder of the builds for this Python and platform."""
    machine = platform.machine().lower()
    machine = {"aarch64": "arm64", "amd64": "x86_64"}.get(machine, machine)
    return "%s-%d%d-%s-%s" % (sys.implementation.name, sys.version_info[0],
                              sys.version_info[1], platform.system().lower(),
                              machine)


def digest(group):
    """SHA-256 of the sources of a group and the compiler flags: a module
    built from other sources is not used."""
    if group not in _digests:
        h = hashlib.sha256(FLAGS.encode())
        for path in sorted((HERE / group).glob("*.f90")):
            h.update(path.name.encode() + b"\0" + path.read_bytes())
        _digests[group] = h.hexdigest()
    return _digests[group]


def threads():
    text = os.environ.get("OMP_NUM_THREADS", "").split(",")[0].strip()
    try:
        return max(1, int(text))
    except ValueError:
        return os.cpu_count() or 1


def load(group):
    """The compiled module of a group, or None for the Python version."""
    if os.environ.get("SOLPSVIEWER_NO_FORTRAN"):
        return None
    variants = ("openmp", "serial") if threads() > 1 else ("serial",
                                                            "openmp")
    key = (group, variants[0])
    if key not in _modules:
        _modules[key] = next((m for m in map(lambda v: _import(group, v),
                                             variants) if m), None)
    return _modules[key]


def _import(group, variant):
    name = "_%s_%s" % (group, variant)
    for path in sorted((HERE / "bin" / tag()).glob(name + ".*")):
        if path.suffix in SUFFIXES:
            if not _current(group, path):
                return None
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            try:
                spec.loader.exec_module(module)
            except ImportError:
                return None
            return module
    return None


def _current(group, path):
    """Whether the module at path was built from today's sources; else a
    note once per group (the Python version is used)."""
    try:
        built = path.with_name(path.name.split(".")[0] + STAMP).read_text()
    except OSError:
        built = ""
    if built.strip() == digest(group):
        return True
    if group not in _stale:
        _stale.add(group)
        sys.stderr.write(
            "solpsviewer: the Fortran kernels of %s are older than their "
            "sources, so their Python versions are used: solpsviewer "
            "--build-kernels builds them again\n" % group)
    return False
