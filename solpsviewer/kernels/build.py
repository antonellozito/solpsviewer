"""Builds the Fortran kernels:

    python -m solpsviewer.kernels.build [group ...]

(solpsviewer --build-kernels and pip install do the same.) For every group
(all when none is named) a serial and an OpenMP module for this Python,
into bin/<python-platform>: numpy.f2py writes the Python interface of the
routines (C), the Fortran compiler compiles the sources and links the
module, the C compiler compiles the interface. Nothing else is needed (no
build tool, no network).

Compilers: SOLPSVIEWER_FC (else gfortran: the flags are those of gfortran,
whatever FC a SOLPS-ITER session sets) and SOLPSVIEWER_CC (else the C
compiler this Python was built with, else cc); SOLPSVIEWER_FFLAGS and
SOLPSVIEWER_LDFLAGS are added to the Fortran compile and link lines.
Contraction of products and sums is off: the sources fuse
a product with a sum only where they say so (ieee_fma), where the Python
versions do too, so both give the same numbers; a compiler without
ieee_fma (Fortran 2018: gfortran before 13) compiles them with the fma of
the C library in its place, rounded the same way. Every routine is marked
threadsafe: f2py lets the other threads (the window) run while it
computes; the kernels keep no state between calls. Each module is loaded
once after its build; beside it the digest of its sources, so that a
module older than its sources is not used."""

import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import FLAGS, HERE, STAMP, digest, tag

INTRINSIC = "use, intrinsic :: ieee_arithmetic, only: ieee_fma"
PROBE = """program probe
  %s
  print *, ieee_fma(2d0, 3d0, 1d0)
end program probe
""" % INTRINSIC
OWN = "use solpsviewer_fma, only: ieee_fma"
FMA = """module solpsviewer_fma
  ! ieee_fma for compilers without it (Fortran 2018; gfortran before 13):
  ! fma of the C library, fused and rounded once as ieee_fma
  use, intrinsic :: iso_c_binding, only: c_double
  implicit none
  interface
    pure real(c_double) function ieee_fma(a, b, c) bind(c, name="fma")
      import :: c_double
      real(c_double), value :: a, b, c
    end function ieee_fma
  end interface
end module solpsviewer_fma
"""
LOAD = """import importlib.util, sys
spec = importlib.util.spec_from_file_location(sys.argv[1], sys.argv[2])
spec.loader.exec_module(importlib.util.module_from_spec(spec))"""


def groups():
    return sorted(p.name for p in HERE.iterdir()
                  if p.is_dir() and any(p.glob("*.f90")))


def compilers():
    """(Fortran compiler, C compiler) as found, or a message."""
    env = os.environ
    fc = env.get("SOLPSVIEWER_FC") or "gfortran"
    found = shutil.which(fc)
    if not found:
        return "no Fortran compiler %s: set SOLPSVIEWER_FC" % fc
    cc = env.get("SOLPSVIEWER_CC")
    if not cc:
        cc = (sysconfig.get_config_var("CC") or "cc").split()[0]
        cc = cc if shutil.which(cc) else "cc"
    if not shutil.which(cc):
        return "no C compiler %s: set SOLPSVIEWER_CC" % cc
    machine = _machine(subprocess.run(
        [found, "-dumpmachine"], capture_output=True,
        text=True).stdout.split("-")[0])
    python = _machine(platform.machine())
    if machine and machine != python:
        return ("%s makes code for %s, but this Python runs on %s: set "
                "SOLPSVIEWER_FC to a Fortran compiler for %s"
                % (found, machine, python, python))
    return found, shutil.which(cc)


def _machine(name):
    name = name.lower()
    return {"aarch64": "arm64", "amd64": "x86_64"}.get(name, name)


def has_fma(fc):
    """Whether the Fortran compiler knows ieee_fma; else the sources are
    compiled with FMA in its place (_sources)."""
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "probe.f90").write_text(PROBE)
        return subprocess.run([fc, "-c", "probe.f90"], cwd=tmp,
                              capture_output=True).returncode == 0


def _sources(sources, tmp):
    """The sources to compile in tmp without ieee_fma: FMA first, then
    each source that uses ieee_fma as a copy that takes it from FMA."""
    Path(tmp, "fma.f90").write_text(FMA)
    out = ["fma.f90"]
    for k, src in enumerate(sources):
        text = Path(src).read_text()
        if "ieee_fma" in text:
            src = str(Path(tmp, "src%d_%s" % (k, Path(src).name)))
            text = text.replace(INTRINSIC, OWN)
            # the whole module (Fortran 2003) gives no ieee_fma there
            text = re.sub(r"(?m)^( *)(use, intrinsic :: ieee_arithmetic)"
                          r" *$", r"\1\2\n\1" + OWN, text)
            Path(src).write_text(text)
        out.append(src)
    return out


def _run(command, cwd):
    done = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError("%s\n%s%s" % (" ".join(command),
                                         done.stdout[-4000:],
                                         done.stderr[-4000:]))


def build(group, openmp, out, tools):
    fc, cc, f2py, numpy_include, fma = tools
    name = "_%s_%s" % (group, "openmp" if openmp else "serial")
    sources = [str(p) for p in sorted((HERE / group).glob("*.f90"))]
    fflags = (FLAGS.split() + ["-fPIC"] + (["-fopenmp"] if openmp else [])
              + shlex.split(os.environ.get("SOLPSVIEWER_FFLAGS", "")))
    if sys.platform == "darwin":
        link = ["-bundle", "-undefined", "dynamic_lookup"]
    else:
        link = ["-shared"]
        lib = subprocess.run([fc, "-print-file-name=libgfortran.so"],
                             capture_output=True, text=True).stdout.strip()
        if os.path.isabs(lib):        # found when the compiler is not
            link += ["-Wl,-rpath," + os.path.dirname(lib)]
    link += shlex.split(os.environ.get("SOLPSVIEWER_LDFLAGS", ""))
    target = out / (name + (sysconfig.get_config_var("EXT_SUFFIX")
                            or ".so"))
    with tempfile.TemporaryDirectory() as tmp:
        try:
            # -E: the modules of this Python, whatever pip puts first
            _run([sys.executable, "-E", "-m", "numpy.f2py", "-m", name]
                 + sources, tmp)
            wrappers = sorted(str(p) for p in Path(tmp).glob(
                name + "-f2pywrappers*"))
            compiled = sources if fma else _sources(sources, tmp)
            for k, src in enumerate(compiled + wrappers):
                _run([fc] + fflags + ["-c", src, "-o", "f%d.o" % k], tmp)
            _run([cc, "-O2", "-fPIC", "-I" + sysconfig.get_paths()["include"],
                  "-I" + numpy_include,
                  "-I" + os.path.join(f2py, "src"), "-c",
                  name + "module.c", os.path.join(f2py, "src",
                                                  "fortranobject.c")], tmp)
            objects = sorted(str(p) for p in Path(tmp).glob("*.o"))
            _run([fc] + link + (["-fopenmp"] if openmp else []) + objects
                 + ["-o", name + ".so"], tmp)
            _run([sys.executable, "-E", "-c", LOAD, name, name + ".so"], tmp)
        except RuntimeError as e:
            print("%s: not built\n%s" % (name, e))
            return False
        for old in out.glob(name + ".*"):
            old.unlink()
        shutil.move(os.path.join(tmp, name + ".so"), str(target))
        (out / (name + STAMP)).write_text(digest(group) + "\n")
    print("%s: %s" % (name, target))
    return True


def _numpy():
    """The folder of numpy.f2py and the C headers of numpy, of the numpy of
    this Python (not that of pip's build environment)."""
    done = subprocess.run([sys.executable, "-E", "-c",
                           "import os, numpy, numpy.f2py; print(os.path."
                           "dirname(numpy.f2py.__file__)); "
                           "print(numpy.get_include())"],
                          capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError("numpy is not installed for %s"
                           % sys.executable)
    return tuple(done.stdout.split("\n")[:2])


def main(names, out=None):
    """Builds the groups named (all when none) into out (bin/<tag> of this
    folder by default); 0 when all are built."""
    found = compilers()
    if isinstance(found, str):
        print("The Fortran kernels are not built: %s; solpsviewer uses "
              "their Python versions." % found)
        return 1
    try:
        tools = found + _numpy() + (has_fma(found[0]),)
    except RuntimeError as e:
        print("The Fortran kernels are not built: %s; solpsviewer uses "
              "their Python versions." % e)
        return 1
    out = Path(out) if out else HERE / "bin" / tag()
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(g, omp) for g in names or groups() for omp in (False, True)]
    with ThreadPoolExecutor(min(len(jobs), os.cpu_count() or 1)) as pool:
        ok = list(pool.map(lambda j: build(j[0], j[1], out, tools), jobs))
    if not all(ok):
        print("%d of %d kernel modules not built (see above): solpsviewer "
              "uses the Python versions of those." % (ok.count(False),
                                                      len(ok)))
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
