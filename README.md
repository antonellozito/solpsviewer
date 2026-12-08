# solpsviewer

The graphical interface of SOLPS-ITER runs: the final
state, the run movies, the time traces and the balances of a run, in 2D and
3D, chosen with lists and buttons instead of b2plot commands. For runs of
SOLPS-ITER 3.0, 3.1 and 3.2 solpsviewer computes the grid, the plasma
quantities, the EIRENE neutral fields, the frames of the run movies, the
neoclassical quantities, the atomic data (ADAS, AMJUEL, line emission), the
chord weights, the wall quantities and the wall heat from the run files
itself, as b2plot computes them; it needs neither B2.5 nor b2plot. The
heavy loops have Fortran versions with the same results (`solpsviewer/kernels`,
built at the installation with gfortran), used when they are built.
It draws them with matplotlib, Qt and PyVista.

It runs on the SOLPS-ITER Python, or on any Python it is installed into
with pip; the SOLPS-ITER installation (`$SOLPSTOP`) gives the atomic data
and the runs folder. Without `SOLPSTOP` (standalone) nothing is asked: each
run opened takes its atomic data from the SOLPS-ITER installation it lies
in (a folder above it with `setup.csh`).

## Install

In a SOLPS-ITER session (`source setup.csh`):

```
install_solpsviewer
```

It clones this repository into `$SOLPSTOP/lib/$HOST_NAME.$COMPILER/solpsviewer`,
installs the Python modules of [`requirements.txt`](requirements.txt) into the
local SOLPS-ITER-specific Python installation (`install_python`), or checks
that another Python has them, builds the Fortran kernels for that Python,
and puts `solpsviewer` in the PATH of every SOLPS-ITER session. Run it
again to update. `install_solpsviewer AUG` also installs the AUG
experimental data library (`pyaug`, into `modules/pyaug`).

Into any other Python 3.9 or newer, from a clone of this repository:

```
python3 -m pip install <clone>
```

installs the package, its modules and the `solpsviewer` command, with the
Fortran kernels built for that Python (gfortran or `SOLPSVIEWER_FC`; nothing
is downloaded for the build). `pip install -e <clone>` runs the clone
itself.

A virtual environment of its own keeps solpsviewer and its modules apart
from the other Python work of the machine. Create it with any Python 3.9
or newer (3.11 or newer for the AUG library below), activate it, and
install into it, numpy first so that pip builds the Fortran kernels:

```
python3 -m venv ~/venvs/solpsviewer
source ~/venvs/solpsviewer/bin/activate
python3 -m pip install --upgrade pip numpy
python3 -m pip install <clone>
```

(in csh or tcsh `source ~/venvs/solpsviewer/bin/activate.csh`; any folder
in place of `~/venvs/solpsviewer`). `solpsviewer` then runs in every shell
where the environment is activated (`deactivate` leaves it), or as
`~/venvs/solpsviewer/bin/solpsviewer` without activating it. The updates,
the devices and the kernels below are installed the same way, with the
environment activated. Deleting the folder removes it all.

On Linux the Qt windows need some system libraries (`libxcb-cursor.so.0`
since Qt 6.5, ...). When the system lacks some, solpsviewer fetches them
by itself at its first start, prebuilt from conda-forge (a private
micromamba, no root), into `qtlibs/lib` of its Python (else, when that
Python cannot be written to, `~/.local/share/solpsviewer/qtlibs/lib`), and
uses them for itself only: nothing in the environment of the user changes.
Without internet access it says which ones to install with the package
manager of the system. With a conda Python (miniforge, ...), whose own
library folder holds other versions of the X libraries, solpsviewer loads
the X libraries Qt uses from where Qt finds them before anything else, so
that Qt does not mix two versions (a crash at its start).

Devices named at the installation get their experimental data libraries
installed alongside, into the same Python (as `install_solpsviewer AUG`):

```
python3 -m pip install <clone> --config-settings devices=AUG
```

also installs the AUG experimental data library (`pyaug`, Python 3.11 or
newer), which the `AUG` tab needs. When that Python already has `pyaug`, it
is updated where it lives: the git clone pip installed it from is pulled
(`git pull --ff-only`) and installed again, or, for `pip install -e` or a
source folder on the path, the clone the Python runs is pulled. Else it is
cloned over SSH from `git@gitlab.mpcdf.mpg.de:azito/pyaug.git` (an SSH key
known to that server is needed) into `modules/pyaug` of the solpsviewer
clone (`~/.local/share/solpsviewer/modules` when that clone is unknown)
and installed from there. In both cases pip installs it without its own
dependencies, then its `requirements-reduced.txt`. Its messages appear on
the terminal: where `pyaug` is imported from and the clone it updates.
When `pyaug` cannot be fetched or updated (no SSH key known to the server,
changes made by hand in its clone), the message says why, and solpsviewer
is installed all the same. The same command again updates both. Without
`devices` nothing of `pyaug` is installed or updated; solpsviewer finds a
`pyaug` installed in its Python by itself and shows the `AUG` tab. AUG is
the only device known so far (an unknown one stops the installation).

### The Fortran kernels in such an installation

The kernels are optional: without them solpsviewer uses the Python
versions of the same computations (same results, slower). To build them
the Python solpsviewer runs with needs:

- numpy (its `numpy.f2py` writes the Python interface of the kernels);
- a Fortran compiler: `gfortran` on the PATH (any version; one older than
  13 is fine), or the one `SOLPSVIEWER_FC` names. On macOS e.g.
  `brew install gcc`, in a conda environment `conda install -c conda-forge
  gfortran`, on a cluster the module of a GCC;
- a C compiler: the one the Python was built with, else `cc`
  (`SOLPSVIEWER_CC` names another). On macOS the Xcode command line tools
  (`xcode-select --install`), on Linux gcc.

The compiler must make code for the machine of the Python (an x86_64
gfortran is refused for an arm64 Python). pip builds the kernels while it
installs, but says nothing about it, and skips them when numpy was not
installed yet. Build them, or build them again (after an update of the
clone, or with another compiler), with the Python solpsviewer runs with:

```
python3 -m solpsviewer --build-kernels
```

It prints each module built (a serial and an OpenMP one per group, into
`solpsviewer/kernels/bin/<python-platform>`) or the compiler error of one
that failed. `SOLPSVIEWER_FFLAGS` and `SOLPSVIEWER_LDFLAGS` add flags.
`solpsviewer --info` shows which kernels are used; a kernel older than its
sources is not used until it is built again.

## Run

```
cd <run directory>
solpsviewer
```

`solpsviewer -h` lists the options, `solpsviewer --info` shows the Python, its
modules, the Fortran kernels and the SOLPS-ITER installation it uses. At
the start it checks the Python and its modules.

## Manual

[docs/manual.md](docs/manual.md): requirements, installation, start and
messages, how it works, and the whole interface.
