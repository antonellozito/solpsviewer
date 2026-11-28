"""solpsviewer, the GUI of SOLPS-ITER runs: Qt windows and panels, data
client, catalogue, 2D and 3D plots and export pages. It runs inside a
SOLPS-ITER installation only: importing it loads the Python tools of
$SOLPSTOP/lib/python as the package solpspy (solps.load), whose Qt setup,
b2plot data channel, theme and checks it uses."""

from . import solps

solps.load()
