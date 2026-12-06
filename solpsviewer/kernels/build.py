"""Builds the Fortran kernels:

    python -m solpsviewer.kernels.build [group ...]

For every group (all when none is named) a serial and an OpenMP module,
made by numpy.f2py with the Fortran compiler FC (gfortran when unset)
into bin/<python-platform>. Contraction of products and sums is off: the
sources fuse a product with a sum only where they say so (ieee_fma),
where the Python versions do too, so both give the same numbers."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from . import HERE, SUFFIXES, tag

FLAGS = "-O2 -ffp-contract=off -ffree-line-length-none"


def groups():
    return sorted(p.name for p in HERE.iterdir()
                  if p.is_dir() and any(p.glob("*.f90")))


def build(group, openmp, out):
    name = "_%s_%s" % (group, "openmp" if openmp else "serial")
    sources = [str(p) for p in sorted((HERE / group).glob("*.f90"))]
    env = dict(os.environ, FFLAGS=FLAGS + (" -fopenmp" if openmp else ""))
    env.setdefault("FC", "gfortran")
    if openmp:
        # the OpenMP library of the Fortran compiler, named to the linker
        # (the C compiler may not know -fopenmp, as clang on macOS)
        lib = subprocess.run([env["FC"], "-print-file-name=libgomp" +
                              (".dylib" if sys.platform == "darwin" else
                               ".so")], capture_output=True, text=True)
        folder = os.path.dirname(lib.stdout.strip())
        env["LDFLAGS"] = (env.get("LDFLAGS", "") + " -L%s -lgomp -Wl,-rpath,%s"
                          % (folder, folder)).strip()
    with tempfile.TemporaryDirectory() as tmp:
        done = subprocess.run([sys.executable, "-m", "numpy.f2py", "-c",
                               "-m", name] + sources, cwd=tmp, env=env,
                              capture_output=True, text=True)
        built = [p for p in Path(tmp).glob(name + ".*")
                 if p.suffix in SUFFIXES]
        if done.returncode or not built:
            print(done.stdout[-8000:] + done.stderr[-4000:])
            print("%s: not built" % name)
            return False
        for old in out.glob(name + ".*"):
            old.unlink()
        shutil.move(str(built[0]), str(out / built[0].name))
    print("%s: %s" % (name, out / built[0].name))
    return True


def main(names):
    out = HERE / "bin" / tag()
    out.mkdir(parents=True, exist_ok=True)
    ok = [build(g, omp, out) for g in names or groups()
          for omp in (False, True)]
    return 0 if all(ok) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
