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
and the runs folder, and is asked for in the window when `SOLPSTOP` is not
set; a run that lies inside a SOLPS-ITER installation then takes its atomic
data from that one.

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
