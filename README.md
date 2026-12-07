# solpsviewer

The graphical interface of SOLPS-ITER runs: the final
state, the run movies, the time traces and the balances of a run, in 2D and
3D, chosen with lists and buttons instead of b2plot commands. For runs of
SOLPS-ITER 3.2 solpsviewer computes the grid, the plasma quantities, the EIRENE
neutral fields, the frames of the run movies, the neoclassical quantities, the
atomic data (ADAS, AMJUEL, line emission), the chord weights, the wall
quantities and the wall heat from the run files itself; the other values (older
runs) come from the Fortran b2plot of the SOLPS-ITER installation (b2pl.exe).
The
heavy loops have Fortran versions with the same results (`solpsviewer/kernels`,
built with `python -m solpsviewer.kernels.build`), used when they are built.
It draws them with matplotlib, Qt and PyVista.

solpsviewer is not a pip package. It works only inside a SOLPS-ITER
installation: it runs on the SOLPS-ITER Python and imports the b2plot data
channel of the Python tools of the installation (`$SOLPSTOP/lib/python`).

## Install

In a SOLPS-ITER session (`source setup.csh`), with B2.5 built with the Python
graphics (the default, not `USE_NCAR`):

```
install_solpsviewer
```

It clones this repository into `$SOLPSTOP/lib/$HOST_NAME.$COMPILER/solpsviewer`,
installs the Python modules of [`requirements.txt`](requirements.txt) into the
local SOLPS-ITER-specific Python installation (`install_python`), or checks
that another Python has them, and puts `solpsviewer` in the PATH of every
SOLPS-ITER session. Run it again to update. `install_solpsviewer AUG` also
installs the AUG experimental data library (`pyaug`, into `modules/pyaug`).

## Run

```
cd <run directory>
solpsviewer
```

`solpsviewer -h` lists the options, `solpsviewer --info` shows the Python, the
SOLPS-ITER installation and the B2.5 build it uses. At the start it checks
`SOLPSTOP`, the Python, the B2.5 build and its b2pl.exe; when a run opens it
checks that b2pl.exe has the b2plot commands made for solpsviewer.

## Manual

[docs/manual.md](docs/manual.md): requirements, installation, start and
messages, how it works, and the whole interface.
